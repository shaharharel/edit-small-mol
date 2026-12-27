#!/usr/bin/env python3
"""Re-run every figure that used a claim/edit lexicon, under BOTH versions, side by side.

WHY BOTH. v1 and v2 are two INSTRUMENTS and not two readings of one. v1 produced every published
emptiness and decidability figure before 2026-12-27; a hand inspection of 100 rejected training
targets then found 52 of them turned on verbs the corpus uses and v1 does not carry. Publishing only
v2 would quietly replace the record; publishing only v1 leaves figures standing that are not
quotable. So both ship, each labelled with the version that produced it.

TWO LEXICONS, DIFFERENT FIGURES -- naming them because conflating them overstates the fix:
    EDIT_VERB        -> emptiness (classes 4+5): the 55.7% / 58.3% / 52.1% family
    DECIDABLE_CLAIMS -> decidability: the 7.1% / 9.9% family, and the structural verdicts

HYPOTHESIS AND STRATEGY ARE NEVER POOLED. The hypothesis field states a BELIEF, not an operation, so
scoring it for an operation is wrong in KIND and no vocabulary fixes that. Pooling the two fields
would make the lexicon fix look larger than it is on the field where it does not apply.
"""
import argparse
import collections
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _fresh(mod_file, name, env):
    """Import a scorer with the lexicon env vars set, as a FRESH module.

    The version is read at import time, so the module must be re-imported per version rather than
    reconfigured -- a cached module would silently keep the first version's regex and report two
    identical columns, which reads as 'the fix changed nothing'.
    """
    for k, v in env.items():
        os.environ[k] = v
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, mod_file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def distinct_texts(rows):
    """Two populations keep the reasoning at DIFFERENT LEVELS and reading the wrong one returns a
    clean zero, not an error. Training rows carry `hypothesis`/`strategy` at row level; the E2Dev
    panel nests them under `reasoning`. Both are handled, and a population yielding nothing REFUSES
    upstream rather than reporting an empty corpus."""
    out = {"hypothesis": set(), "strategy": set()}
    for r in rows:
        src = r.get("reasoning") if isinstance(r.get("reasoning"), dict) else r
        for f in out:
            t = (src.get(f) or "").strip()
            if t:
                out[f].add(" ".join(t.lower().split()))
    return out


def load_population(path):
    """-> list of records, whatever the artifact's shape. A panel is a DICT keyed by query_id; a
    training panel is JSONL; a scored artifact may wrap rows under `rows`."""
    if path.endswith(".jsonl"):
        return [json.loads(l) for l in open(path) if l.strip()]
    obj = json.load(open(path))
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict) and "rows" in obj and isinstance(obj["rows"], list):
        return obj["rows"]
    if isinstance(obj, dict):
        return [dict(v, query_id=q) for q, v in obj.items() if isinstance(v, dict)]
    raise SystemExit(f"REFUSED: cannot read a population from {path!r}; keys were not recognised.")


def decidability(texts, ssc):
    """Share of DISTINCT texts carrying a structurally decidable claim, per field, never pooled."""
    res = {}
    for f, ts in texts.items():
        n = len(ts)
        hit = sum(1 for t in ts if ssc.claims_in(t)[0])
        res[f] = {"n_distinct": n, "carries_a_decidable_claim": hit,
                  "pct": round(100.0 * hit / n, 1) if n else None}
    return res


def emptiness(texts, rc):
    """Share of DISTINCT texts whose rationale states no operation (the classes 4+5 family).

    Reads EDIT_VERB through the same classify() the generation scoring uses, wrapped identically to
    the chain arm, so the source and model figures remain a matched comparison rather than two
    different treatments.
    """
    res = {}
    for f, ts in texts.items():
        c = collections.Counter()
        for t in ts:
            cls, _ = rc.classify("<hypothesis>%s</hypothesis>" % t, "", "")
            c[cls] += 1
        n = sum(c.values())
        empty = c["4_generic_or_unsupported_rationale"] + c["5_design_without_adequate_reasoning"]
        res[f] = {"n_distinct": n, "states_no_operation": empty,
                  "pct": round(100.0 * empty / n, 1) if n else None}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--training", required=True)
    ap.add_argument("--validation", required=True, help="the E2Dev reference reasoning")
    ap.add_argument("--monitor", action="append", default=[], metavar="LABEL=PATH")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    pops = {}
    pops["training"] = load_population(a.training)
    pops["validation"] = load_population(a.validation)
    for spec in a.monitor:
        lab, _, path = spec.partition("=")
        pops["monitor:" + lab] = load_population(path)

    texts = {k: distinct_texts(rows) for k, rows in pops.items()}
    for k, t in texts.items():
        if not t["hypothesis"] and not t["strategy"]:
            raise SystemExit(f"REFUSED: population {k!r} yielded no reasoning text. A population "
                             f"that parses nothing is indistinguishable from one whose reasoning is "
                             f"genuinely empty.")

    out = {"populations": {k: {"n_rows": len(r)} for k, r in pops.items()},
           "lexicons_are_two_instruments_not_two_readings": True,
           "fields_are_never_pooled": ("the hypothesis field states a BELIEF, not an operation, so "
                                       "scoring it for an operation is wrong in KIND and no "
                                       "vocabulary fixes that"),
           "decidability": {}, "emptiness": {}}

    for ver in ("v1", "v2"):
        ssc = _fresh("structural_strategy_check.py", f"ssc_{ver}",
                     {"CLAIM_LEXICON": ver, "REASONING_LEXICON": ver})
        rc = _fresh("reasoning_consistency.py", f"rc_{ver}",
                    {"REASONING_LEXICON": ver, "CLAIM_LEXICON": ver})
        for k, t in texts.items():
            out["decidability"].setdefault(k, {})[ver] = decidability(t, ssc)
            out["emptiness"].setdefault(k, {})[ver] = emptiness(t, rc)

    # Non-vacuity: if the two versions agree everywhere, the re-import is suspect rather than the
    # fix being a no-op -- the regex is read at import time, so a cached module gives two identical
    # columns. Checked rather than assumed.
    moved = any(out[m][k]["v1"][f]["pct"] != out[m][k]["v2"][f]["pct"]
                for m in ("decidability", "emptiness") for k in texts for f in ("hypothesis", "strategy"))
    out["some_figure_moved_between_versions"] = moved
    if not moved:
        raise SystemExit("REFUSED: v1 and v2 agree on every figure. The lexicon regex is read at "
                         "IMPORT time, so identical columns most likely mean the module was cached "
                         "rather than that the fix is a no-op. Check the re-import before "
                         "publishing this table.")

    json.dump(out, open(a.out, "w"), indent=2, sort_keys=True)

    w = sys.stdout.write
    w("\nLEXICON v1 vs v2 -- two INSTRUMENTS, published side by side. FIELDS NEVER POOLED.\n")
    for metric, label in (("decidability", "carries a structurally decidable claim (DECIDABLE_CLAIMS)"),
                          ("emptiness", "states NO operation, classes 4+5 (EDIT_VERB)")):
        w(f"\n  {label}\n")
        w(f"    {'population':22s} {'field':11s} {'n_dist':>7s} {'v1':>12s} {'v2':>12s} {'move':>8s}\n")
        for k in sorted(out[metric]):
            for f in ("hypothesis", "strategy"):
                p1 = out[metric][k]["v1"][f]
                p2 = out[metric][k]["v2"][f]
                if not p1["n_distinct"]:
                    continue
                d = (p2["pct"] - p1["pct"]) if (p1["pct"] is not None and p2["pct"] is not None) else None
                w(f"    {k:22s} {f:11s} {p1['n_distinct']:7d} {p1['pct']:11.1f}% {p2['pct']:11.1f}% "
                  f"{('%+.1f' % d) if d is not None else '--':>8s}\n")
    w(f"\n  wrote {a.out}\n")


if __name__ == "__main__":
    main()
