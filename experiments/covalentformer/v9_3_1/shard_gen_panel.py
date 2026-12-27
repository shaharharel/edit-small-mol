#!/usr/bin/env python3
"""Shard a generation panel so a long `cli.py infer` run has restart points.

WHY THIS EXISTS. `cli.py infer` accumulates every row in memory and writes once at the end.
A 46-query panel at --k 50 is 2,300 generations behind a single terminal write: if it dies at
attempt 2,100 the run is lost entirely, and that is not something to discover at attempt 2,100.
`run_frozen_sharded.py` has work-splitting but CANNOT carry an adapter (it accepts no adapter
argument at all), so a trained arm cannot be sharded through it. Splitting the panel is the only
route that gives restartability without a second loading policy.

THE RESUME GATE KEYS ON COMPLETE, NOT ON PRESENT. A shard killed mid-write leaves a file on disk.
A resume that skips any existing output silently drops that shard's queries, and the concatenated
artifact then has fewer queries than the panel while parsing perfectly -- 46 in, 43 out, nothing
said. `check` answers "is this shard finished", and `concat` independently re-derives the union of
query_ids against the panel. Either alone is insufficient: `check` can pass a shard whose file was
never written, and `concat` cannot tell a missing shard from a short one.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

JOIN_KEY = "query_id"


class PanelError(RuntimeError):
    """Refusal. Never downgraded to a warning: a short panel parses."""


# ---- reading the panel, in either of the two shapes it ships in -------------------------

def _looks_nested(path: str) -> bool:
    """Sniffed from the first non-blank byte, not from the extension -- neither name is a
    contract, and the E1Dev panel ships as .json while the dev panel ships as .jsonl."""
    # A MISSING INPUT PANEL IS A REFUSAL, NOT A CRASH, and the distinction is the whole point of
    # the exit codes. Previously this fell through to FileNotFoundError, which main() did not
    # catch, so a typo'd --shard-in exited 1 with a traceback -- indistinguishable, to an
    # unattended loop, from the ordinary "not yet run, go generate" that is also 1. The
    # coordinator measured both at 1 and asked for the refusal to be 4 as documented.
    if not os.path.exists(path):
        raise PanelError(
            f"the input panel {path!r} does not exist. This is the panel being SHARDED, not a "
            "shard's output: an absent output means not-yet-run, an absent input means the "
            "invocation is wrong and generating would be pointless")
    with open(path) as fh:
        for line in fh:
            s = line.strip()
            if s:
                return s.startswith("[")
    raise PanelError(f"{path} is empty, so there is no panel to shard")


def load_panel(path: str) -> Tuple[List[dict], bool]:
    nested = _looks_nested(path)
    if nested:
        recs = json.load(open(path))
        if not isinstance(recs, list):
            raise PanelError(f"{path} parsed as {type(recs).__name__}, expected a list")
    else:
        recs = [json.loads(l) for l in open(path) if l.strip()]
    if not recs:
        raise PanelError(f"{path} holds zero records")
    return recs, nested


def query_id_of(rec: dict) -> str:
    """The id may sit at the top level or inside join_keys, depending on the panel shape."""
    if JOIN_KEY in rec:
        return str(rec[JOIN_KEY])
    jk = rec.get("join_keys") or {}
    if JOIN_KEY in jk:
        return str(jk[JOIN_KEY])
    raise PanelError(
        f"a panel record carries no {JOIN_KEY} at the top level or in join_keys, so its rows "
        f"could never be matched back to it; keys present: {sorted(rec)}")


def panel_ids(recs: List[dict]) -> List[str]:
    ids = [query_id_of(r) for r in recs]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise PanelError(
            f"the panel repeats {len(dupes)} {JOIN_KEY}(s): {dupes[:5]}. Sharding would put one "
            "id in two shards and the union check could not distinguish a duplicate from a loss")
    return ids


# ---- split -----------------------------------------------------------------------------

def write_shard(path: str, recs: List[dict], nested: bool) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as fh:
        if nested:
            json.dump(recs, fh, indent=1, sort_keys=True)
        else:
            for r in recs:
                fh.write(json.dumps(r, sort_keys=True) + "\n")


def split(panel: str, out_dir: str, n_shards: int) -> List[str]:
    recs, nested = load_panel(panel)
    ids = panel_ids(recs)
    if n_shards < 1:
        raise PanelError(f"--n-shards must be >= 1, got {n_shards}")
    if n_shards > len(recs):
        raise PanelError(
            f"--n-shards {n_shards} exceeds the panel's {len(recs)} queries; an empty shard would "
            "produce an output file with zero rows, which `check` cannot distinguish from a shard "
            "whose queries all failed")
    ext = ".json" if nested else ".jsonl"
    paths = []
    for s in range(n_shards):
        part = recs[s::n_shards]          # strided, so every shard spans the panel's whole range
        p = os.path.join(out_dir, f"shard{s:02d}_of{n_shards:02d}{ext}")
        write_shard(p, part, nested)
        paths.append(p)
        print(f"[split] {p}  {len(part)} queries", flush=True)
    assert sum(len(recs[s::n_shards]) for s in range(n_shards)) == len(ids)
    return paths


def _flushed_ids(path: str) -> set:
    """query_ids already flushed by a shard that did not reach its terminal write.

    A truncated final line is EXPECTED -- the process died mid-write -- so a line that does
    not parse ends the scan rather than raising: the queries before it are still real. An
    absent file is an empty set and never an error, because not-started is the common case.
    """
    out = set()
    if not os.path.exists(path):
        return out
    try:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    break   # killed mid-write: earlier rows stand, this one never finished
                qid = row.get("query_id")
                if qid:
                    out.add(str(qid))
    except OSError:
        return set()
    return out


def check_stream(shard_in: str, stream_path: str, k: int) -> Tuple[bool, str]:
    """COMPLETE for a SCORED-PATH shard, which has no ``infer_<TASK>.json`` and no marker at all.

    The gate path writes one terminal artifact whose existence means "finished". The scored
    path writes a per-attempt JSONL stream and nothing else, so a checker keyed on the gate's
    marker reads a FINISHED scored shard as incomplete and can re-dispatch completed work.
    The two conventions fail in opposite directions: the gate's run directory exists from the
    start, while a scored shard's directory does not exist until its first write, so directory
    existence reads a running shard as not started.

    COUNTING ROWS IS NOT ENOUGH, and this is the part that bites. A shard directory can hold
    two similarly-named streams where one carries the products and the other has an EMPTY
    product field on every row. Row counts pass identically on both. So the product-bearing
    count is measured and REPORTED BESIDE the verdict, and a stream whose rows carry no
    product at all is refused as empty rather than accepted as complete -- an accept count is
    not a presence count.
    """
    recs, _ = load_panel(shard_in)
    want = set(panel_ids(recs))
    if not os.path.exists(stream_path):
        return False, f"absent: not yet run ({len(want)} queries pending)"
    seen: dict = {}
    with_product = 0
    n_rows = 0
    try:
        with open(stream_path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    # a stream killed mid-write ends on a half line; rows before it are real
                    return False, (f"INCOMPLETE: stream truncated after {n_rows} rows -- "
                                   "killed mid-write")
                n_rows += 1
                qid = str(r.get("query_id"))
                seen.setdefault(qid, set()).add(r.get("attempt_index"))
                for key in ("product_smiles_raw", "product_canonical", "smiles"):
                    v = r.get(key)
                    if isinstance(v, str) and v.strip():
                        with_product += 1
                        break
    except OSError as e:
        raise PanelError(f"cannot read {stream_path}: {e}")
    missing = want - set(seen)
    extra = set(seen) - want
    short = {q: len(a) for q, a in seen.items() if q in want and len(a) != k}
    tail = (f" [{with_product} of {n_rows} rows carry a product]")
    if with_product == 0:
        return False, (f"REFUSED: {n_rows} rows and NOT ONE carries a product field -- this is "
                       "the empty-product stream, not the scoreable one; a row count alone "
                       "passes both" + tail)
    if missing:
        return False, (f"INCOMPLETE: {len(missing)} of {len(want)} queries absent "
                       f"(e.g. {sorted(missing)[:3]})" + tail)
    if extra:
        return False, f"INCOMPLETE: {len(extra)} query_id(s) not in the input panel" + tail
    if short:
        ex = list(short.items())[:3]
        return False, f"INCOMPLETE: {len(short)} queries do not carry {k} attempts ({ex})" + tail
    return True, (f"complete: {len(want)} queries x {k} attempts, {n_rows} rows" + tail)


# ---- check: is a shard's OUTPUT complete -------------------------------------------------

def check(shard_in: str, shard_out: str, k: int) -> Tuple[bool, str]:
    """COMPLETE means: parses, every input query present, and every row carries k attempts.

    Returns (ok, reason). A missing file is not complete and not an error -- that is the ordinary
    not-yet-run state, and the caller distinguishes it from a short file by the reason string.
    """
    recs, _ = load_panel(shard_in)
    want = set(panel_ids(recs))
    if not os.path.exists(shard_out):
        # NOT STARTED and PARTIALLY DONE are both "not complete" and are NOT the same state.
        # With per-query flushing a killed shard leaves queries_partial.jsonl holding the
        # queries that finished, so a resume can ask for the OUTSTANDING ids instead of
        # redoing the shard. Reported as a count, never as completeness: this file is present
        # and short for the whole shard, so keying completeness on it would read 19 flushed
        # queries as a finished 32.
        done = _flushed_ids(os.path.join(os.path.dirname(shard_out), "queries_partial.jsonl"))
        inside = done & want
        if inside:
            return False, (f"absent: artifact not written, but {len(inside)} of {len(want)} "
                           f"queries were flushed -- resume the remaining "
                           f"{len(want - inside)}")
        return False, f"absent: not yet run ({len(want)} queries pending)"
    try:
        with open(shard_out) as fh:
            doc = json.load(fh)
    except json.JSONDecodeError as e:
        # The single terminal write means a killed process leaves TRUNCATED JSON, which is the
        # signature of exactly the failure this module exists for.
        return False, f"INCOMPLETE: output does not parse ({e.args[0][:60]}) -- killed mid-write"
    rows = doc.get("rows")
    if rows is None:
        return False, "INCOMPLETE: no 'rows' key; this is not an infer artifact"
    got = {str(r.get(JOIN_KEY)) for r in rows}
    missing = sorted(want - got)
    if missing:
        return False, (f"INCOMPLETE: {len(missing)} of {len(want)} queries absent from rows "
                       f"(first: {missing[:3]})")
    short = [str(r.get(JOIN_KEY)) for r in rows if len(r.get("attempts") or []) != k]
    if short:
        return False, (f"INCOMPLETE: {len(short)} row(s) do not carry exactly k={k} attempts "
                       f"(first: {short[:3]})")
    return True, f"complete: {len(got)} queries x {k} attempts"


# ---- concat ------------------------------------------------------------------------------

TRUNC_KEY = "truncated_by_our_token_budget"


def _panel_truncation(docs: List[dict], panel_n_queries: int) -> Tuple[Optional[dict], str]:
    """Recompute the truncation verdict at PANEL scope, by re-running the real rule.

    THE DEFECT THIS EXISTS FOR, and it is one sharding introduced. The regime is chosen by
    ``n_queries <= GATE_PANEL_MAX_QUERIES`` (16), and each shard of the 46-query panel carries
    8 -- so every shard is classified ``gate_panel`` with ZERO truncation tolerance and aborts
    with RAISE_MAX_NEW_TOKENS_AND_RERUN, while the run actually performed is corpus-scale with a
    1% threshold that 0.25% sits comfortably under.

    Query count was never the property that makes something a gate panel; being the small curated
    gate panel is. The count was a proxy for it, and splitting the panel broke the proxy -- the
    same shape as every other size-proxy defect in this codebase.

    The counting is NOT redone here. Each shard's own block was computed by the real code, with
    its subtle denominator rule (slots that called the backend, not slots scheduled), so this sums
    those published counts and re-runs the published verdict function with the panel's query
    count. One counting policy, one verdict policy, one scope corrected.
    """
    try:
        from sarsmith_model.cli import _truncation_verdict
    except ImportError as e:                                             # pragma: no cover
        return None, f"not_examinable: cannot import the verdict rule ({e}); refusing to restate it"

    blocks = [d.get(TRUNC_KEY) for d in docs]
    if any(b is None for b in blocks):
        n = sum(1 for b in blocks if b is None)
        return None, (f"not_examinable: {n} of {len(blocks)} shards carry no {TRUNC_KEY} block, "
                      "so a panel figure would be computed over an unstated subset")

    def tot(k: str) -> int:
        return sum(int(b.get(k) or 0) for b in blocks)

    plan_bad = tot("plans_truncated_and_unparseable")
    slots = tot("slots_spent_by_truncated_plans")
    # products_per_plan is constant across shards of one run, so the ratio recovers it exactly;
    # with no truncated plans it multiplies zero and the value cannot matter.
    ppp = (slots // plan_bad) if plan_bad else 0
    policies = {b.get("parse_policy") for b in blocks}
    if len(policies) > 1:
        return None, (f"not_examinable: shards disagree on parse_policy {sorted(policies)}; a "
                      "pooled truncation figure would span two parsing rules")
    return _truncation_verdict(
        tot("plans_truncated"), plan_bad, tot("products_truncated"),
        tot("products_truncated_and_unparseable"), ppp,
        tot("plans_total"), tot("attempts_that_called_the_backend"),
        n_queries=panel_n_queries,
        parse_policy=(policies.pop() if policies else "strict_tags"),
        n_scheduled=tot("attempts_scheduled") or None,
        has_planning_stage=bool(tot("plans_total"))), "recomputed at panel scope"


def concat(panel: str, shard_outs: List[str], out_path: str, k: int) -> dict:
    """Merge, then RE-DERIVE the union of query_ids against the panel and refuse on any gap."""
    recs, _ = load_panel(panel)
    want = panel_ids(recs)
    merged: List[dict] = []
    shard_docs: List[dict] = []
    per_shard: Dict[str, int] = {}
    base: Optional[dict] = None
    for p in shard_outs:
        if not os.path.exists(p):
            raise PanelError(f"shard output {p} is absent; concatenating without it would ship a "
                             "short artifact that parses")
        doc = json.load(open(p))
        rows = doc.get("rows")
        if rows is None:
            raise PanelError(f"{p} has no 'rows' key; not an infer artifact")
        per_shard[p] = len(rows)
        shard_docs.append(doc)
        merged.extend(rows)
        if base is None:
            base = {kk: vv for kk, vv in doc.items() if kk != "rows"}
        else:
            for kk in ("method_id", "mode", "resolved_max_new_tokens", "adapter_checkpoint_ids"):
                if doc.get(kk) != base.get(kk):
                    raise PanelError(
                        f"{p} disagrees with the first shard on {kk!r}: {doc.get(kk)!r} vs "
                        f"{base.get(kk)!r}. Shards that ran under different settings must never be "
                        "concatenated under one method id")

    got = [str(r.get(JOIN_KEY)) for r in merged]
    dupes = sorted({i for i in got if got.count(i) > 1})
    missing = sorted(set(want) - set(got))
    extra = sorted(set(got) - set(want))
    # STATED, always, whether or not it is bad news -- a count nobody printed is a count nobody
    # checked, and "46 in, 43 out" is the failure this whole module is built around.
    print(f"[concat] panel={len(want)} queries   merged={len(got)} rows   "
          f"missing={len(missing)} extra={len(extra)} duplicated={len(dupes)}", flush=True)
    for p, n in per_shard.items():
        print(f"[concat]   {os.path.basename(p)}: {n} rows", flush=True)
    if missing or extra or dupes:
        raise PanelError(
            f"the union of {JOIN_KEY}s does not equal the panel: {len(missing)} missing "
            f"{missing[:5]}, {len(extra)} unexpected {extra[:5]}, {len(dupes)} duplicated "
            f"{dupes[:5]}. Refusing to write a short or padded artifact")
    short = [r.get(JOIN_KEY) for r in merged if len(r.get("attempts") or []) != k]
    if short:
        raise PanelError(f"{len(short)} merged row(s) do not carry exactly k={k} attempts: "
                         f"{short[:5]}")

    doc = dict(base or {})
    doc["rows"] = merged
    # THE PER-SHARD VERDICTS ARE PRESERVED, NOT OVERWRITTEN. Each shard genuinely tripped a
    # zero-tolerance rule; a reader must be able to see that it did and why that rule did not
    # apply to the run as a whole. Replacing them silently would be the same move as changing a
    # budget after seeing a truncation figure.
    doc[TRUNC_KEY + "_per_shard"] = [
        {"shard": os.path.basename(pp), "n_queries": (d.get(TRUNC_KEY) or {}).get("n_queries"),
         "abort": (d.get(TRUNC_KEY) or {}).get("abort"),
         "regime": (d.get(TRUNC_KEY) or {}).get("regime")}
        for pp, d in zip(per_shard, shard_docs)]
    panel_block, why = _panel_truncation(shard_docs, len(want))
    if panel_block is None:
        doc[TRUNC_KEY] = {"abort": None, "verdict": why, "scope": "panel", "n_queries": len(want)}
        print(f"[concat] truncation: {why}", flush=True)
    else:
        panel_block["scope"] = "panel"
        panel_block["scope_note"] = (
            "Computed over all %d panel queries. Each shard carried %d and was therefore "
            "classified gate_panel with zero tolerance; the run performed is corpus-scale. The "
            "per-shard verdicts are preserved in %s_per_shard."
            % (len(want), (shard_docs[0].get(TRUNC_KEY) or {}).get("n_queries") or 0, TRUNC_KEY))
        doc[TRUNC_KEY] = panel_block
        print(f"[concat] truncation at panel scope: abort={panel_block.get('abort')} "
              f"rate={panel_block.get('product_truncation_rate')} "
              f"regime={str(panel_block.get('regime'))[:40]}", flush=True)
    doc["n_queries"] = len(got)
    doc["sharded_from"] = {"panel": panel, "shards": list(per_shard), "k": k,
                           "rows_per_shard": per_shard}
    with open(out_path, "w") as fh:
        json.dump(doc, fh, sort_keys=True)
    print(f"[concat] wrote {out_path}: {len(merged)} rows over {len(got)} queries", flush=True)
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="op", required=True)

    sp = sub.add_parser("split"); sp.add_argument("--panel", required=True)
    sp.add_argument("--out-dir", required=True); sp.add_argument("--n-shards", type=int, required=True)

    ck = sub.add_parser("check"); ck.add_argument("--shard-in", required=True)
    ck.add_argument("--shard-out", required=False, help="gate-path artifact infer_<TASK>.json")
    ck.add_argument("--stream", required=False,
                    help="scored-path per-attempt JSONL, which has NO completion marker at all")
    ck.add_argument("--k", type=int, required=True)

    cc = sub.add_parser("concat"); cc.add_argument("--panel", required=True)
    cc.add_argument("--shard-out", nargs="+", required=True)
    cc.add_argument("--out", required=True); cc.add_argument("--k", type=int, required=True)

    a = ap.parse_args(argv)
    try:
        if a.op == "split":
            split(a.panel, a.out_dir, a.n_shards)
        elif a.op == "check":
            # One of the two, never both and never neither: the gate path and the scored path
            # mean different things by "complete", and guessing which the caller meant is how
            # a finished shard reads as pending.
            if bool(a.shard_out) == bool(a.stream):
                raise PanelError("pass exactly one of --shard-out (gate path, a terminal "
                                 "infer_<TASK>.json) or --stream (scored path, a per-attempt "
                                 "JSONL with no marker). They are different completion "
                                 "conventions and they fail in opposite directions.")
            ok, reason = (check_stream(a.shard_in, a.stream, a.k) if a.stream
                          else check(a.shard_in, a.shard_out, a.k))
            print(f"[check] {'COMPLETE' if ok else 'NOT COMPLETE'}: {reason}", flush=True)
            # exit 0 ONLY for complete. The queue runner's skip must key on this, and a checker
            # that returns 0 when it could not decide would reproduce the bug one level up.
            return 0 if ok else 1
        else:
            concat(a.panel, a.shard_out, a.out, a.k)
    except PanelError as e:
        print(f"[REFUSED] {e}", file=sys.stderr, flush=True)
        return 4
    except OSError as e:
        # A FILE IT CANNOT READ IS 4, NEVER 0 and never the pending code either. The coordinator's
        # rule from verify_gen_artifact.py, applied here: a checker that cannot run must not
        # return a verdict, and "could not read" is not "not yet run".
        print(f"[REFUSED] cannot read a path this run depends on: {e}", file=sys.stderr,
              flush=True)
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
