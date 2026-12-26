"""Consolidated evaluation tables for E1Dev and E2Dev, kept SEPARATE by construction.

THE PANELS ARE NEVER MERGED. 46 queries and 381 queries are different denominators, and a
merged row would be a rate without a population. Each table prints its own n in the header and
there is no code path that combines them -- the separation is structural, not a convention.

EVERY CELL IS MARKED. MEASURED / INCOMPLETE / HYPOTHESIS, because a reader cannot otherwise tell
a number that was computed from one that is awaited or inferred. E2Dev's trained-arm rows are
INCOMPLETE rather than absent: 3 of 3 CPU baselines are complete, 0 of 3 trained arms have run,
and the panel is blocked on a GPU decision held by the user.

THREE QUANTITIES ARE STATED, NEVER FILLED IN:
  * series recovery -- UNOBTAINABLE on both panels. No series field exists in
    matched_core_dev_v1.jsonl or in any D5K table. Never a zero.
  * reasoning-design alignment -- structurally unavailable for goal-blind arms (mol2mol, rules)
    and for M1, which emits no reasoning channel at all. M1's 0% is SILENCE, NOT COHERENCE, and
    the counts print beside it so no virtue is read into the zero.
  * parent-relative similarity -- never printed without the parent null in the SAME cell, and
    never used to rank arms. An MMP-style reference resembles its parent by construction.

EVERY NUMBER CARRIES ITS PARSE POLICY. The trained arms are policy-invariant (they close their
tags); the frozen arms are not -- M0-HSY moves 1/46 -> 11/46 between contract and permissive.
A metric inherits its parser, so the policy travels in the same row as the number.
"""
from __future__ import annotations
import argparse, collections, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))
from rdkit import Chem, RDLogger                                      # noqa: E402
from rdkit.Chem import AllChem, DataStructs                           # noqa: E402
from rdkit.Chem.Scaffolds import MurckoScaffold                       # noqa: E402
RDLogger.DisableLog("rdApp.*")

KS = (1, 5, 10, 25, 50)
FP_POLICY = "Morgan r=2, 2048 bits, chirality ON"
SCAFFOLD_POLICY = "Bemis-Murcko via MolToSmiles, stereo PRESERVED"
UNOBTAINABLE = "UNOBTAINABLE (no series field in matched_core_dev_v1.jsonl or any D5K table)"
NO_REASONING = "unavailable: no reasoning channel (structurally incapable, not incoherent)"


def canon(s):
    m = Chem.MolFromSmiles(str(s)) if s else None
    return Chem.MolToSmiles(m) if m else None


def scaf(s):
    m = Chem.MolFromSmiles(str(s)) if s else None
    if m is None:
        return None
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception:                                                 # noqa: BLE001
        return None


def fp(s):
    m = Chem.MolFromSmiles(str(s)) if s else None
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048, useChirality=True) if m else None


def diversity(keys):
    f = [x for x in (fp(k) for k in keys) if x is not None]
    if len(f) < 2:
        return None
    tot = n = 0
    for i in range(len(f)):
        sims = DataStructs.BulkTanimotoSimilarity(f[i], f[i + 1:])
        tot += sum(1.0 - s for s in sims); n += len(sims)
    return tot / n if n else None


def load_stream(path):
    out = collections.defaultdict(list)
    with open(path) as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                out[r["query_id"]].append(canon(r.get("product_smiles_raw")
                                                or r.get("product_smiles")))
    return out


def e2dev_columns(panel, stream):
    """Every column the reviewer asked for, computed on the schedule as denominator."""
    # episode-level reference sets: union of products across queries sharing an episode
    by_ep = collections.defaultdict(set)
    for q, v in panel.items():
        for e in v.get("episode_uids") or []:
            by_ep[e] |= {x for x in (canon(r) for r in v["direct"]) if x}
    refs = {q: {x for x in (canon(r) for r in v["direct"]) if x} for q, v in panel.items()}
    ep_refs = {q: set().union(*[by_ep[e] for e in (v.get("episode_uids") or [])] or [set()])
               for q, v in panel.items()}
    rscaf = {q: {x for x in (scaf(r) for r in v["direct"]) if x} for q, v in panel.items()}
    parents = {q: canon(v["parent_smiles"]) for q, v in panel.items()}

    common = [q for q in panel if q in stream]
    out = {"n_queries_panel": len(panel), "n_queries_scored": len(common), "k": {}}
    # validity and duplication are budget-level, not K-level
    allp = [p for q in common for p in stream[q]]
    out["validity"] = sum(1 for p in allp if p) / len(allp) if allp else None
    dup = []
    for q in common:
        got = [p for p in stream[q] if p]
        dup.append(1 - len(set(got)) / len(got) if got else 0.0)
    out["duplication_rate_median"] = sorted(dup)[len(dup) // 2] if dup else None

    for K in KS:
        ex = ep = sc = 0
        rec, uk, dv, tan, null, pc = [], [], [], [], [], []
        for q in common:
            got = [p for p in stream[q][:K] if p]
            p0 = parents[q]
            ex += bool(refs[q] & set(got))
            ep += bool(ep_refs[q] & set(got))
            sc += bool(rscaf[q] & {x for x in (scaf(g) for g in got) if x})
            rec.append(len(refs[q] & set(got)) / len(refs[q]) if refs[q] else 0.0)
            uk.append(len({g for g in got if g != p0}))
            pc.append(sum(1 for g in got if g == p0) / len(got) if got else 0.0)
            d = diversity(got)
            if d is not None:
                dv.append(d)
            pf = fp(p0)
            sims = [DataStructs.TanimotoSimilarity(pf, f) for f in (fp(g) for g in got)
                    if f is not None and pf is not None]
            tan.append(max(sims) if sims else 0.0)      # silence costs 0.0; it is not dropped
            rn = [DataStructs.TanimotoSimilarity(pf, f) for f in (fp(r) for r in refs[q])
                  if f is not None and pf is not None]
            null.append(max(rn) if rn else 0.0)
        med = lambda xs: (sorted(xs)[len(xs) // 2] if xs else None)                 # noqa: E731
        mean = lambda xs: (sum(xs) / len(xs) if xs else None)                      # noqa: E731
        out["k"][K] = {"exact_hits": ex, "episode_hits": ep, "scaffold_hits": sc,
                       "n": len(common), "recall_mean": mean(rec),
                       "parent_rel_maxtan_median": med(tan), "parent_null_median": med(null),
                       "unique_non_parent_median": med(uk), "parent_copy_rate_mean": mean(pc),
                       "internal_diversity_median": med(dv),
                       "series_recovery": UNOBTAINABLE}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2-panel", default="data/e2dev_panel/E2Dev_scoring_only.json")
    ap.add_argument("--e2-arm", action="append", default=[], help="label=path")
    ap.add_argument("--e1-consolidated", default="data/baselines/E1_CONSOLIDATED.json")
    ap.add_argument("--out", default="data/baselines/CONSOLIDATED_EVAL_TABLES.json")
    a = ap.parse_args()

    doc = {"panels_are_separate": "46 and 381 are different denominators; no merged row exists",
           "fingerprint_policy": FP_POLICY, "scaffold_policy": SCAFFOLD_POLICY,
           "series_recovery": UNOBTAINABLE, "ks": list(KS), "panels": {}}

    # ---------------- E2Dev ----------------
    panel = json.load(open(a.e2_panel))
    e2 = {"n_queries": len(panel),
          "n_references": sum(len(v["direct"]) for v in panel.values()),
          "status": ("3 of 3 CPU baselines complete; 0 of 3 trained arms evaluated; "
                     "blocked on a GPU decision with the user"),
          "arms": {}, "trained_arms": {}}
    for spec in a.e2_arm:
        label, path = spec.split("=", 1)
        if not os.path.exists(path):
            e2["arms"][label] = {"cell_status": "INCOMPLETE", "reason": "stream absent"}
            continue
        col = e2dev_columns(panel, load_stream(path))
        col["cell_status"] = "MEASURED"
        col["parse_policy"] = "n/a: single-stream baseline, no tag contract"
        col["reasoning_design_alignment"] = NO_REASONING
        e2["arms"][label] = col
    for t in ("M1", "M2", "M3"):
        e2["trained_arms"][t] = {
            "cell_status": "INCOMPLETE",
            "reason": "not yet generated on E2Dev; requires a GPU host (all TERMINATED)",
            "note": "INCOMPLETE, not absent: the panel is built and the scorer is ready.",
        }
    doc["panels"]["E2Dev"] = e2

    # ---------------- E1Dev ----------------
    if os.path.exists(a.e1_consolidated):
        e1raw = json.load(open(a.e1_consolidated))
        e1 = {"n_queries": e1raw.get("n_common"), "status": "8 arms scored under BOTH policies",
              "arms": {}}
        for key, v in (e1raw.get("arms") or {}).items():
            arm, policy, level = (key.split("|") + ["", ""])[:3]
            rec = dict(v)
            rec["cell_status"] = "MEASURED"
            rec["parse_policy"] = policy
            rec["reference_level"] = level
            if arm in ("mol2mol", "rules", "drugassist", "M1"):
                rec["reasoning_design_alignment"] = NO_REASONING
                if arm == "M1":
                    rec["reasoning_design_alignment"] += (
                        " -- M1's 0% is SILENCE, not coherence: product-only task at 192 tokens")
            rec["series_recovery"] = UNOBTAINABLE
            e1["arms"][key] = rec
        e1["paired"] = e1raw.get("paired")
        e1["bootstrap"] = e1raw.get("bootstrap")
        e1["multiple_comparisons"] = e1raw.get("multiple_comparisons")
        doc["panels"]["E1Dev"] = e1
    else:
        doc["panels"]["E1Dev"] = {"cell_status": "INCOMPLETE",
                                  "reason": "E1_CONSOLIDATED.json absent"}

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(doc, open(a.out, "w"), indent=1)

    # ---------------- render ----------------
    for name in ("E1Dev", "E2Dev"):
        p = doc["panels"].get(name, {})
        print("=" * 100)
        print("PANEL %s   n_queries=%s   %s" % (name, p.get("n_queries"), p.get("status", "")))
        print("   fingerprint: %s | scaffold: %s" % (FP_POLICY, SCAFFOLD_POLICY))
        print("   series recovery: %s" % UNOBTAINABLE)
        print("=" * 100)
        if name == "E2Dev":
            print("   %-16s %-5s %-11s %-11s %-11s %-9s %-11s %-9s %-7s %-7s %s"
                  % ("arm", "K", "exact", "episode", "scaffold", "recall",
                     "parMaxTan/null", "U_K", "parcopy", "divers", "status"))
            for lab, col in p.get("arms", {}).items():
                if col.get("cell_status") != "MEASURED":
                    print("   %-16s %s" % (lab, col)); continue
                for K in KS:
                    r = col["k"][K]
                    print("   %-16s K=%-3d %-11s %-11s %-11s %-9s %-11s %-9s %-7s %-7s %s"
                          % (lab, K,
                             "%d/%d" % (r["exact_hits"], r["n"]),
                             "%d/%d" % (r["episode_hits"], r["n"]),
                             "%d/%d" % (r["scaffold_hits"], r["n"]),
                             "%.4f" % r["recall_mean"],
                             "%.3f/%.3f" % (r["parent_rel_maxtan_median"],
                                            r["parent_null_median"]),
                             "%s" % r["unique_non_parent_median"],
                             "%.3f" % r["parent_copy_rate_mean"],
                             ("%.3f" % r["internal_diversity_median"])
                             if r["internal_diversity_median"] is not None else "-",
                             col["cell_status"]))
                print("   %-16s validity %.3f | duplication(med) %s | align: %s"
                      % (lab, col["validity"], col["duplication_rate_median"],
                         "N/A (no reasoning channel)"))
                print()
            for t, v in p.get("trained_arms", {}).items():
                print("   %-16s %-5s %s -- %s" % (t, "all K", v["cell_status"], v["reason"]))
        else:
            print("   %-34s %-11s %-8s %-8s %-8s %-7s %s"
                  % ("arm|policy|level", "hit@50", "maxtan", "null", "u_k", "valid", "status"))
            for key, v in sorted(p.get("arms", {}).items()):
                if "hit" not in v:
                    continue
                print("   %-34s %-11s %-8s %-8s %-8s %-7s %s"
                      % (key, "%s/%s" % (v["hit"].get("50"), v.get("n_queries")),
                         ("%.4f" % v["maxtan_median"]) if v.get("maxtan_median") is not None else "-",
                         ("%.4f" % v["parent_null_median"]) if v.get("parent_null_median") is not None else "-",
                         v.get("u_k_median"), ("%.3f" % v["validity"]) if v.get("validity") is not None else "-",
                         v["cell_status"]))
        print()
    print("THE PANELS ARE NOT INTERCHANGEABLE: 46 and 381 are different denominators.")
    print("wrote %s" % a.out)


if __name__ == "__main__":
    main()
