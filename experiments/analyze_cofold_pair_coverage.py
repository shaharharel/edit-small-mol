"""How many TRAINING PAIRS does a set of cofolded complexes actually give us?

A pair (mol_a, mol_b, target) is usable only when BOTH legs exist as complexes against the SAME
target. Coverage is therefore combinatorial within a target, not linear in complexes: the n-th
complex on a target can complete up to n-1 new pairs, so depth beats breadth by a wide margin.

Run:
    python experiments/analyze_cofold_pair_coverage.py [--manifest PATH] [--budget N]

Outputs current coverage, the coverage a queued run will add, and a greedy best-first curve of
"extra cofolds -> extra pairs" so a cofolding budget can be chosen against a pair target.

Caveats this script does NOT resolve, and which make the greedy curve an UPPER bound:
  * it assumes every candidate ligand has a resolvable 3D structure and cofolds successfully;
  * it ignores the sequence-length cap that silently drops long targets from a cofold queue
    (a 1,187 aa cap previously dropped EGFR at 1,210 aa);
  * ChEMBL potency pairs are the right universe for potency/IC50 work, NOT for covalent design.
"""
from __future__ import annotations

import argparse
import collections
import glob
import heapq
import os
import re

import pandas as pd

PAIRS_CSV = "data/overlapping_assays/extracted/shared_pairs_deduped.csv"
STORES = ["data/complexes", "data/v93_cofold_out", "data/boltz_results",
          "data/boltz_sec7_145", "data/boltz_rescue_78", "data/boltz_f4_results",
          "data/boltz_f4_extra_results", "data/covalid_mv_cofolds"]
KEY_RE = re.compile(r"^(CHEMBL\d+)__(CHEMBL\d+)$")
CHECKPOINTS = (250, 500, 1000, 2000, 3000, 5000, 7500, 10000, 15000, 20000)


def inventory(stores=STORES) -> set[tuple[str, str]]:
    """Every (ligand, target) complex on disk. Keyed on the directory holding *_model_0.cif."""
    out: set[tuple[str, str]] = set()
    for s in stores:
        if not os.path.isdir(s):
            continue
        for f in glob.iglob(os.path.join(s, "**", "*_model_0.cif"), recursive=True):
            m = KEY_RE.match(os.path.basename(os.path.dirname(f)))
            if m:
                out.add((m.group(1), m.group(2)))
    return out


def load_pairs(path=PAIRS_CSV, chunksize=400_000):
    cols = ["mol_a_id", "mol_b_id", "target_chembl_id"]
    for ch in pd.read_csv(path, usecols=cols, chunksize=chunksize):
        yield from zip(ch.mol_a_id, ch.mol_b_id, ch.target_chembl_id)


def coverage(pairs, have: set) -> int:
    return sum(1 for a, b, t in pairs if (a, t) in have and (b, t) in have)


def build_need(pairs, have: set):
    """(mol,target) -> pair indices it would help, and pair -> its missing legs."""
    need = collections.defaultdict(set)
    missing = {}
    for i, (a, b, t) in enumerate(pairs):
        ka, kb = (a, t), (b, t)
        miss = tuple(k for k, gone in ((ka, ka not in have), (kb, kb not in have)) if gone)
        if not miss:
            continue
        missing[i] = miss
        for k in miss:
            need[k].add(i)
    return need, missing


def greedy_curve(need, missing, have: set, budget: int):
    """Best-first: repeatedly cofold the complex completing the most pairs (lazy heap)."""
    done = set(have)
    heap = []
    for k, v in need.items():
        c = sum(1 for i in v if all(x in done or x == k for x in missing[i]))
        if c:
            heap.append((-c, k))
    heapq.heapify(heap)
    curve, picks, total = [], [], 0
    while heap and len(picks) < budget:
        negc, k = heapq.heappop(heap)
        cur = sum(1 for i in need[k] if all(x in done or x == k for x in missing[i]))
        if cur < -negc:                      # stale: reinsert at its true value
            if cur:
                heapq.heappush(heap, (-cur, k))
            continue
        if not cur:
            continue
        done.add(k)
        picks.append((k, cur))
        total += cur
        if len(picks) in CHECKPOINTS:
            curve.append((len(picks), total))
    return curve, picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", help="TSV with a 'key' column of queued LIGAND__TARGET")
    ap.add_argument("--budget", type=int, default=20000)
    a = ap.parse_args()

    have = inventory()
    print(f"complexes on disk: {len(have):,}")

    after = set(have)
    if a.manifest:
        mf = pd.read_csv(a.manifest, sep="\t")
        for k in mf["key"]:
            m = KEY_RE.match(str(k))
            if m:
                after.add((m.group(1), m.group(2)))
        print(f"complexes after the queued run: {len(after):,} (+{len(after) - len(have):,})")

    pairs = list(load_pairs())
    print(f"pair universe: {len(pairs):,}")
    now = coverage(pairs, have)
    print(f"pairs with BOTH legs now   : {now:,} ({100 * now / len(pairs):.2f}%)")
    if a.manifest:
        aft = coverage(pairs, after)
        gained = aft - now
        added = len(after) - len(have)
        print(f"pairs with BOTH legs after : {aft:,} ({100 * aft / len(pairs):.2f}%)")
        print(f"NET GAIN from the run      : {gained:,} pairs "
              f"({gained / added:.1f} per added complex)" if added else "")

    need, missing = build_need(pairs, after)
    one = sum(1 for v in missing.values() if len(v) == 1)
    print(f"\nuncovered pairs           : {len(missing):,}")
    print(f"  needing ONE more complex: {one:,}")
    print(f"  needing TWO             : {len(missing) - one:,}")
    print(f"candidate complexes       : {len(need):,}")

    curve, picks = greedy_curve(need, missing, after, a.budget)
    base = coverage(pairs, after) if a.manifest else now
    print("\n=== greedy best-first: extra cofolds -> extra pairs ===")
    print(f'{"cofolds":>10} {"extra pairs":>13} {"pairs/cofold":>13} {"total":>12}')
    for n, c in curve:
        print(f"{n:>10,} {c:>13,} {c / n:>13.1f} {base + c:>12,}")

    gain = collections.Counter()
    cof = collections.Counter()
    for (mol, t), c in picks[:1000]:
        gain[t] += c
        cof[t] += 1
    print(f"\ntop-1000 picks span {len(cof)} targets; most rewarding:")
    for t, g in gain.most_common(10):
        print(f"   {t}: {cof[t]:4d} cofolds -> {g:7,} pairs")


if __name__ == "__main__":
    main()
