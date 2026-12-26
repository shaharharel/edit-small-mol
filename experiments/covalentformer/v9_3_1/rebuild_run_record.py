"""Rebuild a run record and queries manifest for a generation that finished but did not record.

Why this exists: the DrugAssist Mode B run delivered all 2,300 attempts and then raised
AttributeError while BUILDING its run record (`payload.get` on a bare-list panel), so
predictions.jsonl, manifest.json and the report were never written for work that had already
succeeded. Re-running generation would cost 2.2 GPU-hours to recover a provenance string.

The discipline this script is built around: every field is either DERIVED from the stored
attempts, PARSED from the run log, or absent with a stated reason. Nothing is inferred from a
default, and the output declares its own provenance -- a reconstructed record that presents as
an original is precisely the artifact-asserting-a-property-it-lacks failure this project keeps
hitting. Each field carries `_basis` so a reader can see where it came from.
"""
import argparse, collections, hashlib, json, os, re, sys


def _sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def derive_from_attempts(atts):
    """Fields that are facts about the stored rows, not guesses."""
    qs = collections.Counter(a["query_id"] for a in atts)
    cks = {a.get("checkpoint") for a in atts if a.get("checkpoint")}
    seeds = {a.get("seed") for a in atts if a.get("seed") is not None}
    meths = {a.get("method_id") for a in atts if a.get("method_id")}
    conds = {a.get("condition_id") for a in atts if a.get("condition_id")}
    if len(cks) != 1:
        sys.exit("REFUSED: %d distinct checkpoints in one stream: %s" % (len(cks), sorted(cks)))
    if len(meths) != 1:
        sys.exit("REFUSED: %d distinct method_ids in one stream: %s" % (len(meths), sorted(meths)))
    budgets = set(qs.values())
    return {
        "method_id": sorted(meths)[0],
        "checkpoint_id": sorted(cks)[0],
        "condition_id": sorted(conds)[0] if len(conds) == 1 else sorted(conds),
        "seed": sorted(seeds)[0] if len(seeds) == 1 else sorted(seeds),
        "n_queries": len(qs),
        "attempts_total": len(atts),
        "attempts_per_query": sorted(budgets)[0] if len(budgets) == 1 else sorted(budgets),
        "attempts_per_query_uniform": len(budgets) == 1,
        "status_counts": dict(collections.Counter(a.get("status") for a in atts)),
        "parse_tier_counts": dict(collections.Counter(a.get("parse_tier") for a in atts)),
        "hit_token_limit": sum(1 for a in atts if a.get("hit_token_limit")),
        "backend_error_rows": sum(1 for a in atts if a.get("backend_error")),
    }


def parse_from_log(text):
    """Fields recoverable from the run log, each returned with the line it came from."""
    out = {}
    m = re.search(r"loaded in ([0-9.]+)s\s+gpu=(\{.*?\})", text)
    if m:
        out["load_seconds"] = float(m.group(1))
        try:
            out["gpu"] = json.loads(m.group(2).replace("'", '"'))
        except Exception:
            out["gpu"] = m.group(2)
    m = re.search(r"decoding: (\{.*?\})", text)
    if m:
        try:
            out["decoding"] = json.loads(m.group(1).replace("'", '"')
                                        .replace("True", "true").replace("False", "false"))
        except Exception:
            out["decoding"] = m.group(1)
    hits = re.findall(r"\[(\d+)/(\d+)\]\s+(\d+)s", text)
    if hits:
        last = hits[-1]
        out["wall_seconds_at_last_query"] = int(last[2])
        out["queries_completed_in_log"] = "%s/%s" % (last[0], last[1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempts", required=True)
    ap.add_argument("--run-log", required=True)
    ap.add_argument("--queries", required=True, help="the delivered panel the run was given")
    ap.add_argument("--reason", required=True, help="why the original record is missing")
    a = ap.parse_args()

    atts = [json.loads(l) for l in open(a.attempts) if l.strip()]
    if not atts:
        sys.exit("REFUSED: no attempts in %s -- there is nothing to rebuild a record FROM, and "
                 "an empty record would read as a run that produced nothing." % a.attempts)
    log = open(a.run_log, errors="replace").read() if os.path.isfile(a.run_log) else ""

    rec = {"_reconstructed": True, "_reconstruction_reason": a.reason,
           "_reconstructed_by": os.path.basename(__file__),
           "_field_basis": {"derived_from_attempts": "facts about the stored rows",
                            "parsed_from_run_log": "text of the generation log",
                            "absent": "not recoverable from either; listed, not defaulted"}}
    rec.update(derive_from_attempts(atts))
    rec["derived_from_attempts"] = sorted(derive_from_attempts(atts))
    parsed = parse_from_log(log)
    rec.update(parsed)
    rec["parsed_from_run_log"] = sorted(parsed)
    rec["absent"] = sorted(f for f in ("peak_memory_allocated_bytes", "peak_memory_reserved_bytes",
                                       "run_fingerprint", "torch", "python", "platform", "git_rev")
                           if f not in rec)
    rec["attempts_sha256"] = _sha256(a.attempts)
    rec["queries_sha256"] = _sha256(a.queries)

    panel = json.load(open(a.queries))
    qids = sorted({x["join_keys"]["query_id"] for x in panel}) if isinstance(panel, list) \
        else sorted(panel.get("queries") or [])
    att_q = {x["query_id"] for x in atts}
    missing = sorted(att_q - set(qids))
    if missing:
        sys.exit("REFUSED: %d attempt query_id(s) are not in the panel: %s" % (len(missing), missing[:3]))
    man = {"_reconstructed": True, "_reconstruction_reason": a.reason,
           "queries": qids, "n_queries": len(qids),
           "source_panel": os.path.relpath(a.queries),
           "source_panel_sha256": rec["queries_sha256"],
           "basis": "query_ids read from the delivered panel's join_keys, not invented"}

    rp = a.attempts + ".run_record.json"
    mp = os.path.join(os.path.dirname(a.attempts) or ".", "queries_manifest.json")
    json.dump(rec, open(rp, "w"), indent=1, sort_keys=True)
    json.dump(man, open(mp, "w"), indent=1, sort_keys=True)
    print("wrote %s" % rp)
    print("wrote %s" % mp)
    print("  derived from attempts : %d fields" % len(rec["derived_from_attempts"]))
    print("  parsed from run log   : %s" % (", ".join(rec["parsed_from_run_log"]) or "none"))
    print("  ABSENT (not defaulted): %s" % ", ".join(rec["absent"]))
    print("  queries in manifest   : %d, all %d attempt query_ids covered"
          % (len(qids), len(att_q)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
