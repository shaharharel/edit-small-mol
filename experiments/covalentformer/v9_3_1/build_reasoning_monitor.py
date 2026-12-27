#!/usr/bin/env python3
"""Build a REPRESENTATIVE monitor for the reasoning-target arms (M3-R, M5-H).

THE PROBLEM, measured on the existing 240-row monitor rather than assumed:

    arm                          distinct combos / 240   duplication
    M1 / M2 / M3-M  (p,o)->prod         240 / 240            1.00x
    M3-R            (p,o)->H,S           39 / 240            6.15x
    M5-H            (p,o)->H             39 / 240            6.15x
    26 distinct hypotheses · max repeats 48 · one publication is 48 of 240 rows

It is STRUCTURAL, not a build defect: those arms' targets are reasoning only, and the panel carries
~4.3 products per prompt, so the PRODUCT is what makes the other arms' rows distinct. A monitor with
6.15x duplication is a degenerate instrument for exactly the two arms under investigation for
premature convergence.

WHAT THIS BUILDS, and the acceptance test is the count itself rather than a diagnostic run afterwards:
  - drawn ONLY from historical VALIDATION publications, audited through the historical-assignment
    preflight, which also refuses a publication ABSENT from the assignment (a third state)
  - the UNIT is the distinct (parent, objective, hypothesis, strategy) combination, never the row
  - a per-publication cap so no publication dominates; rows per paper reported min/median/max

THE EXISTING 240-ROW MONITOR IS NOT TOUCHED. A new monitor is a NEW INSTRUMENT: every historical
M3-R figure must stay comparable to itself, old values are never restated against this one, and the
two are reported side by side with their own denominators.

NOTE ON WHAT THIS CHANGES IN KIND, not only in diversity: the existing monitor's 24 publications are
ALL historical TRAIN (verified: 0 historical test, 0 historical validation). It was a held-out
SELECTION, not a held-out PARTITION. Drawing from historical VALIDATION makes the new monitor
held-out by partition -- which is a different and stronger property, and must be stated rather than
quietly inherited by figures measured on the old one.
"""
import argparse
import collections
import hashlib
import json
import os
import random
import sys

sys.path.insert(0, "src")
from sarsmith_eval.splits.historical_assignment import audit, load_historical  # noqa: E402

FIELDS = ("parent_smiles", "objective", "hypothesis", "strategy")
SCHEMA = FIELDS + ("paper_id", "pair_uid")


def combo(r):
    return tuple(str(r[f]) for f in FIELDS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--historical", default="data/covf_v93_panels_historical/SPLIT_ASSIGNMENT.json")
    ap.add_argument("--source", action="append", required=True)
    ap.add_argument("--target-combos", type=int, default=240)
    ap.add_argument("--max-per-publication", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    a = ap.parse_args()

    if os.path.exists(a.out):
        raise SystemExit("REFUSED: %s exists. A monitor is an INSTRUMENT; overwriting one silently "
                         "would make every figure measured against it incomparable to its own "
                         "history." % a.out)

    H = load_historical(a.historical)          # verified BY HASH
    A = H["assignment"]
    HV = {p for p, v in A.items() if v == "validation"}
    print("historical VALIDATION publications: %d  (assignment hash-verified)" % len(HV))

    # Pool the sources and dedupe on pair_uid: the same corpus row appears in several panels, and
    # counting it twice would inflate the base before any selection happens.
    pool, seen = [], set()
    for p in a.source:
        if not os.path.exists(p):
            print("   source ABSENT (reported, not skipped silently): %s" % p)
            continue
        n0 = len(pool)
        for line in open(p):
            if not line.strip():
                continue
            r = json.loads(line)
            miss = [f for f in SCHEMA if f not in r]
            if miss:
                raise SystemExit("REFUSED: %s lacks %s. Reading a row for a field it does not have "
                                 "returns None and would build a monitor whose targets are the "
                                 "string 'None'." % (p, miss))
            # KEY PRESENCE IS NOT THE SAME AS A VALUE. v1 of this monitor checked only that the
            # fields EXISTED and shipped 141 of 240 rows with strategy=None: the distinct-combination
            # test passed anyway, because the HYPOTHESIS varies. For an arm whose target is
            # (hypothesis, strategy) that is 59% of rows supervised toward a null target -- the
            # absence-rendering-as-a-value defect, in the TARGET rather than in the prompt.
            if any(not str(r.get(f) or "").strip()
                   or str(r.get(f)).strip() in ("None", "nan") for f in FIELDS):
                continue
            if r["paper_id"] not in HV:
                continue
            if r["pair_uid"] in seen:
                continue
            seen.add(r["pair_uid"])
            pool.append(r)
        print("   %-54s contributed %d new rows" % (os.path.basename(p)[:54], len(pool) - n0))

    if not pool:
        raise SystemExit("REFUSED: 0 rows on historical validation publications. An empty pool "
                         "builds an empty monitor, which would read as a clean instrument.")

    # Deduplicate to the UNIT: one row per distinct (parent, objective, hypothesis, strategy).
    by_combo = {}
    for r in pool:
        by_combo.setdefault(combo(r), r)
    units = list(by_combo.values())
    print("   pool %d rows -> %d DISTINCT (parent, objective, hypothesis, strategy) combinations"
          % (len(pool), len(units)))

    # Select with a per-publication cap, visiting publications round-robin so no publication
    # dominates by virtue of being large. Shuffled under a fixed seed.
    rng = random.Random(a.seed)
    bypub = collections.defaultdict(list)
    for r in units:
        bypub[r["paper_id"]].append(r)
    for v in bypub.values():
        rng.shuffle(v)
    order = sorted(bypub)
    rng.shuffle(order)
    picked, cursor = [], {p: 0 for p in order}
    while len(picked) < a.target_combos:
        progressed = False
        for p in order:
            if len(picked) >= a.target_combos:
                break
            i = cursor[p]
            if i < len(bypub[p]) and i < a.max_per_publication:
                picked.append(bypub[p][i])
                cursor[p] = i + 1
                progressed = True
        if not progressed:
            break

    # ---- ACCEPTANCE TEST: the distinct-combination count IS the test, not a later diagnostic.
    combos = {combo(r) for r in picked}
    dup = len(picked) / max(1, len(combos))
    pp = collections.Counter(r["paper_id"] for r in picked)
    counts = sorted(pp.values())
    aud = audit([r["paper_id"] for r in picked], H,
                row_counts=dict(pp))
    print()
    print("ACCEPTANCE TEST")
    print("   rows %d · distinct combinations %d · duplication %.2fx   (existing monitor: 6.15x)"
          % (len(picked), len(combos), dup))
    print("   distinct hypotheses %d (existing: 26) · max hypothesis repeats %d (existing: 48)"
          % (len({r["hypothesis"] for r in picked}),
             max(collections.Counter(r["hypothesis"] for r in picked).values())))
    print("   publications %d · rows per publication min %d median %d max %d"
          % (len(pp), counts[0], counts[len(counts) // 2], counts[-1]))
    print("   largest publication is %d of %d rows (%.1f%%)   (existing: 48 of 240 = 20.0%%)"
          % (counts[-1], len(picked), 100.0 * counts[-1] / len(picked)))
    print("   PREFLIGHT: %s" % aud["publications"])
    # Non-emptiness is an ACCEPTANCE TEST, not a filter whose effect goes unreported.
    for f in FIELDS:
        bad = sum(1 for r in picked
                  if not str(r.get(f) or "").strip() or str(r.get(f)).strip() in ("None", "nan"))
        print("   field %-14s empty/None rows: %d" % (f, bad))
        if bad:
            raise SystemExit("REFUSED: %d of %d rows have an empty %s. A monitor row whose TARGET is "
                             "null supervises nothing, and the distinct-combination test does not "
                             "catch it because the other fields still vary." % (bad, len(picked), f))
    if dup > 1.0:
        raise SystemExit("REFUSED: duplication %.2fx > 1.00. The unit is the distinct combination, "
                         "so a built monitor must have exactly one row per combination." % dup)
    if set(aud["publications"]) - {"validation"}:
        raise SystemExit("REFUSED: the selection reaches %s. A reasoning monitor drawn from anything "
                         "but historical VALIDATION is not held out."
                         % sorted(set(aud["publications"]) - {"validation"}))

    with open(a.out, "w") as fh:
        for r in picked:
            fh.write(json.dumps(r) + "\n")
    sha = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
    rep = {"out": a.out, "sha256": sha, "rows": len(picked), "distinct_combinations": len(combos),
           "duplication": round(dup, 4), "publications": len(pp),
           "rows_per_publication": {"min": counts[0], "median": counts[len(counts) // 2],
                                    "max": counts[-1]},
           "largest_publication_share": round(counts[-1] / len(picked), 4),
           "distinct_hypotheses": len({r["hypothesis"] for r in picked}),
           "unit": "distinct (parent, objective, hypothesis, strategy) combination",
           "drawn_from": "historical VALIDATION publications only",
           "historical_assignment_sha256": hashlib.sha256(open(a.historical, "rb").read()).hexdigest(),
           "preflight": aud["publications"], "seed": a.seed,
           "max_per_publication": a.max_per_publication,
           "existing_monitor_untouched": "data/covf_v93_panels/monitor_only_v3.jsonl",
           "comparability": ("A NEW MONITOR IS A NEW INSTRUMENT. Historical M3-R figures were measured "
                             "on the 240-row monitor and must NOT be restated against this one; the "
                             "two are reported side by side with their own denominators."),
           "changes_in_kind": ("The existing monitor's 24 publications are ALL historical TRAIN (0 "
                               "test, 0 validation): it was a held-out SELECTION, not a held-out "
                               "PARTITION. This monitor is held out BY PARTITION."),
           "owed": ("The frozen step-0 diagnostic MUST be recomputed on this monitor, or the "
                    "provenance check that has validated three relaunched arms stops working. That "
                    "needs a GPU forward pass and is NOT done here.")}
    json.dump(rep, open(a.report, "w"), indent=1)
    print()
    print("   wrote %s  sha256 %s" % (a.out, sha[:16]))
    print("   wrote %s" % a.report)
    print("   EXISTING 240-row monitor UNTOUCHED: data/covf_v93_panels/monitor_only_v3.jsonl")
    print("   OWED (needs a GPU, not done here): the frozen step-0 diagnostic on THIS monitor.")


if __name__ == "__main__":
    main()
