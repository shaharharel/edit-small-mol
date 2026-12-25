#!/usr/bin/env python3
"""Structural comparison of v9.3 vs v9.3.1 pair rows: fan-out, support, outcomes.

Answers whether v9.3's extra directed pairs are author-supported comparisons or
mechanical series expansion. Read-only.
"""
import json, glob, os, collections, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyse_zero_outcome_pairs import load_first_reading, pair_rows, ARM_B, R50

b, _ = load_first_reading(ARM_B)
r, _ = load_first_reading(R50)
BR, RR = pair_rows(b), pair_rows(r)
bk = {(x["paper"], x["before"], x["after"]) for x in BR}
rk = {(x["paper"], x["before"], x["after"]) for x in RR}
b_excl, shared = bk - rk, bk & rk


def pct(n, d):
    return f"{n}/{d} = {100*n/d:.1f}%" if d else "0/0"


print("=" * 72)
print("A. FIELD PROFILE, whole arm (pair rows)")
for field in ["intent_pair_link", "pair_evidence", "pair_basis", "relationship_type",
              "parent_basis", "direction_basis"]:
    cb = collections.Counter((x["pc"].get(field) or "<none>") for x in BR)
    cr = collections.Counter((x["pc"].get(field) or "<none>") for x in RR)
    print(f"\n{field}")
    for k in sorted(set(cb) | set(cr)):
        print(f"   {k:32s} v9.3 {cb[k]:5d} ({100*cb[k]/len(BR):5.1f}%)   "
              f"v9.3.1 {cr[k]:5d} ({100*cr[k]/len(RR):5.1f}%)")

print("\n" + "=" * 72)
print("B. THE 682 v9.3-EXCLUSIVE DIRECTED PAIRS vs the 915 SHARED")
first_row = {}
for x in BR:
    first_row.setdefault((x["paper"], x["before"], x["after"]), x)
for name, keys in [("v9.3-exclusive (682)", b_excl), ("shared (915)", shared)]:
    rows = [first_row[k] for k in keys]
    print(f"\n{name}: n={len(rows)}")
    print("   zero-outcome:", pct(sum(1 for x in rows if x["n_outcomes"] == 0), len(rows)))
    for field in ["intent_pair_link", "pair_evidence", "relationship_type", "parent_basis"]:
        c = collections.Counter((x["pc"].get(field) or "<none>") for x in rows)
        print(f"   {field:18s} " + ", ".join(f"{k}={100*v/len(rows):.0f}%"
                                             for k, v in c.most_common(4)))

print("\n" + "=" * 72)
print("C. FAN-OUT: distinct `after` per (episode, before)")
for name, rows in [("v9.3", BR), ("v9.3.1", RR)]:
    fan = collections.defaultdict(set)
    for x in rows:
        fan[(x["paper"], x["episode_id"], x["before"])].add(x["after"])
    sizes = sorted((len(v) for v in fan.values()), reverse=True)
    n_rows_in_big = sum(len(v) for v in fan.values() if len(v) >= 5)
    print(f"{name}: {len(fan)} distinct parents in episodes; max fan={sizes[0]}; "
          f"median={sizes[len(sizes)//2]}")
    print(f"   parents with fan>=5: {sum(1 for s in sizes if s>=5)}; "
          f"rows sitting under them: {pct(n_rows_in_big, len(rows))}")
    print(f"   parents with fan>=10: {sum(1 for s in sizes if s>=10)}; top fans: {sizes[:8]}")

print("\n   zero-outcome rows by their parent's fan size (v9.3):")
fanb = collections.defaultdict(set)
for x in BR:
    fanb[(x["paper"], x["episode_id"], x["before"])].add(x["after"])
buckets = collections.Counter()
zbuckets = collections.Counter()
for x in BR:
    f = len(fanb[(x["paper"], x["episode_id"], x["before"])])
    bkt = "1" if f == 1 else "2-4" if f < 5 else "5-9" if f < 10 else ">=10"
    buckets[bkt] += 1
    if x["n_outcomes"] == 0:
        zbuckets[bkt] += 1
for bkt in ["1", "2-4", "5-9", ">=10"]:
    print(f"      fan {bkt:5s}: {zbuckets[bkt]:4d} zero of {buckets[bkt]:5d} rows "
          f"= {100*zbuckets[bkt]/buckets[bkt]:5.1f}% zero-outcome")

print("\n" + "=" * 72)
print("D. OUTCOME DENSITY")
for name, rows in [("v9.3", BR), ("v9.3.1", RR)]:
    tot = sum(x["n_outcomes"] for x in rows)
    print(f"{name}: {tot} outcomes over {len(rows)} rows = {tot/len(rows):.2f}/row; "
          f"rows with >=1: {pct(sum(1 for x in rows if x['n_outcomes']), len(rows))}")

print("\n" + "=" * 72)
print("E. EPISODES")
for name, docs in [("v9.3", b), ("v9.3.1", r)]:
    eps = [ep for d in docs.values() for ep in (d.get("episodes") or [])]
    print(f"{name}: {len(eps)} episodes; with >=1 pair: "
          f"{sum(1 for e in eps if e.get('pair_changes'))}; "
          f"no_change_reason set: {sum(1 for e in eps if e.get('no_change_reason'))}")
