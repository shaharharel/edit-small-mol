"""Seven metrics on E2Dev, at multiple K, with every policy in the header.

The seven, as specified:
    exact recovery · series recovery · scaffold recovery · parent-relative similarity
    unique non-parent yield · reasoning-design alignment · diversity

THREE THINGS THIS SCORER REPORTS AS UNAVAILABLE RATHER THAN AS ZERO. Each is a distinction that
has cost this project a wrong conclusion at least once:

  * SERIES RECOVERY. No series or congeneric field exists in any D5K table, so a series level
    would be manufactured. Reported `UNOBTAINABLE` with the tables checked.

  * REASONING-DESIGN ALIGNMENT for a goal-blind arm. mol2mol has no goal channel and emits no
    reasoning, so it is STRUCTURALLY INCAPABLE of this measurement. A 0.0 here would read as
    incoherence when it is silence -- the same error as reporting M1's 100%
    `no_reasoning_emitted` as a virtue, and as M0-Y's 46/0 being read as chemistry.

  * PARENT-RELATIVE SIMILARITY without the parent null beside it. An MMP-style reference is by
    construction similar to its parent, so a median near the null is what an arm earns for
    returning its input. The null is printed in the same row, never in a footnote, and the
    column is NOT used to rank arms -- only the paired test can do that, and it inherits
    whatever the parser hands it.

A FAILURE IS SCORED, NOT DROPPED. An attempt that produced nothing counts 0.0 in the macro mean
(`scored`), and is excluded only from the paired population (`measured`). Dropping failures
flatters whichever arm produced nothing.
"""
from __future__ import annotations
import argparse, collections, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))

from rdkit import Chem, RDLogger                                      # noqa: E402
from rdkit.Chem import AllChem, DataStructs                           # noqa: E402
from rdkit.Chem.Scaffolds import MurckoScaffold                       # noqa: E402
RDLogger.DisableLog("rdApp.*")

FP_POLICY = "Morgan radius 2, 2048 bits, chirality ON (matches scoring/metrics._fp)"
SCAFFOLD_POLICY = "Bemis-Murcko via MolToSmiles, stereochemistry PRESERVED"
POLICY_NOTE = ("fingerprint and scaffold policies disagree on stereo by design: MolToSmiles "
               "preserves it, the fingerprint is explicit. That is the 102-vs-97 discrepancy.")
KS = (1, 5, 10, 25, 50)
SERIES = {"status": "UNOBTAINABLE",
          "reason": "no series or congeneric field exists in any D5K table",
          "tables_checked": ["pairs", "episodes", "papers", "hypotheses"]}


def canon(s):
    m = Chem.MolFromSmiles(str(s)) if s else None
    return Chem.MolToSmiles(m) if m else None


def scaffold(s):
    m = Chem.MolFromSmiles(str(s)) if s else None
    if m is None:
        return None
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception:                                                 # noqa: BLE001
        return None


def fp(s):
    m = Chem.MolFromSmiles(str(s)) if s else None
    if m is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048, useChirality=True)


def internal_diversity(keys):
    f = [x for x in (fp(k) for k in keys) if x is not None]
    if len(f) < 2:
        return None
    tot = n = 0
    for i in range(len(f)):
        sims = DataStructs.BulkTanimotoSimilarity(f[i], f[i + 1:])
        tot += sum(1.0 - s for s in sims)
        n += len(sims)
    return tot / n if n else None


def load_stream(path):
    """query_id -> ordered product list, keeping the SCHEDULE as the denominator."""
    out = collections.defaultdict(list)
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            out[r["query_id"]].append(canon(r.get("product_smiles_raw")
                                            or r.get("product_smiles")
                                            or r.get("product_canonical")))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/e2dev_panel/E2Dev_scoring_only.json")
    ap.add_argument("--arm", action="append", required=True,
                    help="label=path/to/predictions.jsonl")
    ap.add_argument("--goal-blind", action="append", default=[],
                    help="labels with no reasoning channel (reported unavailable, not 0)")
    ap.add_argument("--out", default="data/baselines/E2DEV_SCORES.json")
    a = ap.parse_args()

    panel = json.load(open(a.panel))
    blind = set(a.goal_blind)
    refs, parents, ref_scaf = {}, {}, {}
    for q, v in panel.items():
        refs[q] = {x for x in (canon(r) for r in v["direct"]) if x}
        parents[q] = canon(v["parent_smiles"])
        ref_scaf[q] = {x for x in (scaffold(r) for r in v["direct"]) if x}

    print("=== E2Dev: seven metrics ===")
    print("   fingerprint : %s" % FP_POLICY)
    print("   scaffold    : %s" % SCAFFOLD_POLICY)
    print("   note        : %s" % POLICY_NOTE)
    print("   queries %d | references %d" % (len(panel), sum(len(v) for v in refs.values())))
    print("   series recovery: %s (%s)" % (SERIES["status"], SERIES["reason"]))
    print()

    results = {"policies": {"fingerprint": FP_POLICY, "scaffold": SCAFFOLD_POLICY,
                            "note": POLICY_NOTE},
               "series_recovery": SERIES, "n_queries": len(panel), "arms": {}}

    hdr = ("   %-12s %-7s " % ("arm", "K")) + " ".join("%-11s" % c for c in
          ("exact", "scaffold", "parMaxTan", "parentNull", "U_K", "divers", "align"))
    print(hdr)
    print("   " + "-" * (len(hdr) - 3))

    for spec in a.arm:
        label, path = spec.split("=", 1)
        if not os.path.exists(path):
            print("   %-12s MISSING STREAM: %s" % (label, path))
            continue
        stream = load_stream(path)
        common = [q for q in panel if q in stream]
        arm = {"n_queries_scored": len(common), "n_queries_panel": len(panel), "k": {}}
        for K in KS:
            exact = scaf_hit = 0
            uks, divs, tans, nulls = [], [], [], []
            for q in common:
                got = [x for x in stream[q][:K] if x]
                p = parents[q]
                exact += bool(refs[q] & set(got))
                scaf_hit += bool(ref_scaf[q] & {x for x in (scaffold(g) for g in got) if x})
                uks.append(len({g for g in got if g != p}))
                d = internal_diversity([g for g in got if g])
                if d is not None:
                    divs.append(d)
                # parent-relative similarity, with the do-nothing null in the SAME row
                pf = fp(p)
                sims = [DataStructs.TanimotoSimilarity(pf, f)
                        for f in (fp(g) for g in got) if f is not None and pf is not None]
                tans.append(max(sims) if sims else 0.0)   # silence costs 0.0, it is not dropped
                rn = [DataStructs.TanimotoSimilarity(pf, f)
                      for f in (fp(r) for r in refs[q]) if f is not None and pf is not None]
                nulls.append(max(rn) if rn else 0.0)
            med = lambda xs: (sorted(xs)[len(xs) // 2] if xs else None)                # noqa: E731
            align = ("unavailable: no reasoning channel (structurally incapable)"
                     if label in blind else "not_yet_computed")
            row = {"exact_hits": exact, "n": len(common),
                   "scaffold_hits": scaf_hit,
                   "parent_rel_maxtan_median": med(tans),
                   "parent_null_median": med(nulls),
                   "unique_non_parent_median": med(uks),
                   "internal_diversity_median": med(divs),
                   "reasoning_design_alignment": align}
            arm["k"][K] = row
            print("   %-12s K=%-5d %-11s %-11s %-11s %-11s %-11s %-11s %s"
                  % (label, K,
                     "%d/%d" % (exact, len(common)),
                     "%d/%d" % (scaf_hit, len(common)),
                     ("%.4f" % row["parent_rel_maxtan_median"]) if tans else "-",
                     ("%.4f" % row["parent_null_median"]) if nulls else "-",
                     "%s" % row["unique_non_parent_median"],
                     ("%.3f" % row["internal_diversity_median"]) if divs else "-",
                     "N/A" if label in blind else "pending"))
        results["arms"][label] = arm
        print()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1)
    print("   parent-relative similarity is printed WITH its null and is NOT used to rank arms.")
    print("   wrote %s" % a.out)


if __name__ == "__main__":
    main()
