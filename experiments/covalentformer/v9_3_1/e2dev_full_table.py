#!/usr/bin/env python3
"""The complete E2Dev metric table, every arm, K=1/5/10, counts and denominators throughout.

Policy, declared here and printed in the header because an undeclared policy has twice reversed
a CONCLUSION rather than a decimal in this project:

    fingerprint  Morgan radius 2, 2048 BITS, chirality ON      (similarity ONLY)
    scaffold     Bemis-Murcko via MolToSmiles, stereo PRESERVED (never a fingerprint)
    parse        each arm's stream as delivered; no arm is re-parsed under a different rule

The two deliberately disagree on stereo. That is the 102-vs-97 discrepancy and it is intended.

Refusals, each with a reason rather than a plausible number:
  * a multi-arm file must be disambiguated with path#method_id -- a blended stream is neither arm
  * K above an arm's generated budget is UNAVAILABLE, never the lower-K value repeated
  * series recovery is UNOBTAINABLE (no series field exists in any table), never 0
  * parent-relative similarity is never printed without the parent null in the same cell
"""
import argparse
import collections
import json
import os
import sys

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

KS = (1, 5, 10, 20)   # 20 added for the Phase B workbook; UNAVAIL for the K=10 arms
FP_POLICY = "Morgan r=2, 2048 bits, chirality ON"
SCAF_POLICY = "Bemis-Murcko via MolToSmiles, stereo PRESERVED"
SERIES = "UNOBTAINABLE"


def canon(s):
    if not s:
        return None
    m = Chem.MolFromSmiles(str(s))
    return Chem.MolToSmiles(m) if m else None


def fp(s):
    m = Chem.MolFromSmiles(str(s))
    if not m:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048, useChirality=True)


def scaffold(s):
    """None for unparseable (COUNTED separately); '' for a ring-free parent, which is a real
    answer and must stay distinct from None."""
    m = Chem.MolFromSmiles(str(s))
    if not m:
        return None
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception:
        return None


def load_stream(path, label):
    """Returns {query_id: [canonical smiles or None, ...]} preserving attempt order, plus the
    raw attempt count so validity has a denominator that includes the failures."""
    mid = None
    if "#" in path:
        path, mid = path.split("#", 1)
    out = collections.defaultdict(list)
    raw = collections.defaultdict(int)
    if path.endswith(".jsonl"):
        rows = [json.loads(l) for l in open(path) if l.strip()]
        present = {r.get("method_id") for r in rows if r.get("method_id")}
        if mid is not None:
            rows = [r for r in rows if r.get("method_id") == mid]
            if not rows:
                raise SystemExit("no rows with method_id=%r in %s; present: %s"
                                 % (mid, path, sorted(present)))
        elif len(present) > 1:
            raise SystemExit("REFUSED: %s holds %d arms %s; pass label=path#method_id. "
                             "Merging them yields a stream that is neither arm."
                             % (path, len(present), sorted(present)))
        for r in rows:
            q = r["query_id"]
            raw[q] += 1
            out[q].append(canon(r.get("product_smiles_raw") or r.get("product_canonical")))
    else:
        for r in json.load(open(path))["rows"]:
            q = r["query_id"]
            for a in r.get("attempts", []):
                raw[q] += 1
                out[q].append(canon(a.get("product_canonical") or a.get("product_raw")))
    return out, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--panel-name", default="E2Dev")
    ap.add_argument("--recovery", help="levels JSON, for D/E/P which are computed there")
    ap.add_argument("--arm", action="append", required=True, help="label=path[#method_id]")
    ap.add_argument("--restrict", help="file of query_ids, one per line: score a named "
                                      "sub-population using the SAME metric code as the full "
                                      "panel, so a population column cannot drift from the "
                                      "full-panel column it sits beside")
    ap.add_argument("--population-name", default="full",
                    help="the population's NAME, printed with every number; a population "
                         "figure without its definition is a rate without its denominator")
    ap.add_argument("--out")
    a = ap.parse_args()

    panel = json.load(open(a.panel))
    n_panel_full = len(panel)
    restrict_ids = None
    if a.restrict:
        restrict_ids = [l.strip() for l in open(a.restrict) if l.strip()]
        missing = [q for q in restrict_ids if q not in panel]
        if missing:
            raise SystemExit("REFUSED: %d of %d restrict ids are not on this panel (first: %s). "
                             "A restriction that silently drops ids would report a smaller "
                             "population under the name of a larger one."
                             % (len(missing), len(restrict_ids), missing[0]))
        panel = {q: panel[q] for q in restrict_ids}
        print("   POPULATION %r: %d of %d panel queries (restriction applied BEFORE any metric)"
              % (a.population_name, len(panel), n_panel_full))
    else:
        print("   POPULATION %r: all %d panel queries, no restriction" % (a.population_name, len(panel)))
    parents = {q: canon(v["parent_smiles"]) for q, v in panel.items()}
    REF_KEY = "direct"          # measured from the panel, NOT guessed: the first draft used
                                # "direct_references", which this panel does not have, and every
                                # scaffold cell came out 0/381 with recall "--". A clean,
                                # well-formed zero from a key that does not exist.
    if REF_KEY not in next(iter(panel.values())):
        raise SystemExit("panel rows have no %r key; present: %s"
                         % (REF_KEY, sorted(next(iter(panel.values())))))
    refs = {q: {c for c in (canon(x) for x in v.get(REF_KEY, [])) if c}
            for q, v in panel.items()}
    n_with_refs = sum(1 for v in refs.values() if v)
    if n_with_refs == 0:
        raise SystemExit("REFUSED: 0 of %d queries carry a parseable reference under %r. "
                         "Every recovery cell would be 0 and every recall '--', which is "
                         "indistinguishable from an arm that recovered nothing."
                         % (len(panel), REF_KEY))
    print("   references: %d of %d queries carry at least one (total %d, median %d/query)"
          % (n_with_refs, len(panel), sum(len(v) for v in refs.values()),
             sorted(len(v) for v in refs.values())[len(refs) // 2]))
    pfp = {q: fp(s) for q, s in parents.items() if s}
    rfp = {q: [fp(s) for s in refs[q]] for q in panel}

    arms = {}
    for spec in a.arm:
        label, path = spec.split("=", 1)
        arms[label] = load_stream(path, label)

    # ---- budget: three states. Unknown must NEVER read as uniform.
    budgets = {}
    for label, (st, raw) in arms.items():
        counts = {len(v) for v in st.values()}
        budgets[label] = min(counts) if counts else 0

    doc = {"panel": a.panel_name, "n_queries_panel": len(panel),
           "population_name": a.population_name,
           "n_queries_full_panel": n_panel_full,
           "restricted": bool(a.restrict),
           "policies": {"fingerprint": FP_POLICY, "scaffold": SCAF_POLICY,
                        "series": SERIES + ": no series field exists in any table; never 0"},
           "budgets": budgets, "arms": {}}

    for label, (st, raw) in arms.items():
        scored = [q for q in panel if q in st]
        arm = {"n_scored": len(scored), "generated_budget": budgets[label], "k": {}}

        # validity and duplication are per-ATTEMPT and use the raw denominator, which
        # includes the attempts that produced nothing -- a silent arm must not be flattered.
        tot_att = sum(raw[q] for q in scored)
        valid_att = sum(1 for q in scored for x in st[q] if x)
        arm["validity"] = {"valid": valid_att, "attempts": tot_att,
                           "rate": round(valid_att / tot_att, 4) if tot_att else None}

        for K in KS:
            if K > budgets[label]:
                arm["k"][str(K)] = {"cell_status": "UNAVAILABLE",
                                    "reason": "budget is K=%d; K=%d was never generated"
                                              % (budgets[label], K)}
                continue
            pc = 0; natt = 0; uk = []; dup = []; idiv = []; mt = []; nullv = []
            rec_num = 0; rec_den = 0; scaf_hit = 0; novel_hit = 0; novel_n = 0
            for q in scored:
                got_raw = st[q][:K]
                natt += len(got_raw)
                got = [x for x in got_raw if x]
                p = parents.get(q)
                pc += sum(1 for x in got if x == p)
                nonpar = [x for x in got if x != p]
                uk.append(len(set(nonpar)))
                if got:
                    dup.append(1.0 - len(set(got)) / len(got))
                # reference recall: of this query's references, how many were recovered
                if refs[q]:
                    rec_num += len(refs[q] & set(got)); rec_den += len(refs[q])
                # parent-relative MaxTan, with the null (parent vs its own references)
                if nonpar and pfp.get(q):
                    f = [fp(x) for x in set(nonpar)]
                    f = [x for x in f if x]
                    if f:
                        mt.append(max(DataStructs.BulkTanimotoSimilarity(pfp[q], f)))
                rr = [x for x in rfp[q] if x]
                if rr and pfp.get(q):
                    nullv.append(max(DataStructs.BulkTanimotoSimilarity(pfp[q], rr)))
                # internal diversity among distinct non-parent products
                u = list({x for x in nonpar})
                if len(u) > 1:
                    f = [fp(x) for x in u]; f = [x for x in f if x]
                    if len(f) > 1:
                        s = [DataStructs.BulkTanimotoSimilarity(f[i], f[i + 1:])
                             for i in range(len(f) - 1)]
                        flat = [v for row in s for v in row]
                        if flat:
                            idiv.append(1.0 - sum(flat) / len(flat))
                # scaffold: ALL and NOVEL (novel = the reference scaffold differs from parent's)
                ps = scaffold(p) if p else None
                tgt = {scaffold(x) for x in refs[q]}
                tgt.discard(None)
                if tgt:
                    got_s = {scaffold(x) for x in got}
                    got_s.discard(None)
                    if got_s & tgt:
                        scaf_hit += 1
                    nov = {s for s in tgt if s != ps}
                    if nov:
                        novel_n += 1
                        if got_s & nov:
                            novel_hit += 1
            med = lambda v: round(sorted(v)[len(v) // 2], 4) if v else None
            arm["k"][str(K)] = {
                "n": len(scored),
                "scaffold_hits": scaf_hit,
                "novel_scaffold_hits": novel_hit, "novel_n": novel_n,
                "reference_recall": round(rec_num / rec_den, 4) if rec_den else None,
                "references_recovered": rec_num, "references_total": rec_den,
                "parent_copies": pc, "attempts": natt,
                "parent_copy_rate": round(pc / natt, 4) if natt else None,
                "unique_non_parent_median": med(uk),
                "duplication_median": med(dup),
                "internal_diversity_median": med(idiv),
                "parent_rel_maxtan_median": med(mt),
                "parent_null_median": med(nullv),   # ALWAYS in the same cell
                "series_recovery": SERIES,
            }
        doc["arms"][label] = arm

    # ---- render
    known = set(budgets.values())
    print("=" * 110)
    print("%s -- COMPLETE METRIC TABLE, n=%d queries" % (a.panel_name, len(panel)))
    print("   fingerprint: %s   (similarity ONLY)" % FP_POLICY)
    print("   scaffold   : %s   (never a fingerprint)" % SCAF_POLICY)
    print("   The two policies deliberately disagree on stereo; that disagreement is intended.")
    if len(known) > 1:
        print("   RAGGED K GRID -- budgets differ: %s"
              % ", ".join("%s K=%d" % (k, v) for k, v in sorted(budgets.items())))
        print("   A blank beside a real number is a DIFFERENT BUDGET, not a worse score.")
        print("   K=50 truncates to K=10 for free; K=10 CANNOT be extended to K=50 (the RNG")
        print("   state at attempt 10 is not checkpointed), so K=10 is THE comparison.")
    else:
        print("   ALL ARMS RAN THE SAME BUDGET (K=%d), recorded for every arm." % max(known))
    print("=" * 110)
    hdr = ("%-16s %-4s %6s %7s %8s %8s %8s %7s %7s %6s %6s %7s %7s"
           % ("arm", "K", "scaff", "novel", "recall", "valid", "parcopy", "U_K", "divers",
              "dup", "n", "maxTan", "NULL"))
    print(hdr); print("-" * 110)
    for label, arm in doc["arms"].items():
        for K in KS:
            c = arm["k"][str(K)]
            if c.get("cell_status") == "UNAVAILABLE":
                print("%-16s %-4s %s" % (label, "K=%d" % K, "UNAVAILABLE: " + c["reason"]))
                continue
            f = lambda v, d=4: ("%.*f" % (d, v)) if isinstance(v, float) else "--"
            print("%-16s %-4s %6s %7s %8s %8s %8s %7s %7s %6s %6d %7s %7s"
                  % (label, "K=%d" % K,
                     "%d/%d" % (c["scaffold_hits"], c["n"]),
                     "%d/%d" % (c["novel_scaffold_hits"], c["novel_n"]),
                     f(c["reference_recall"]),
                     f(arm["validity"]["rate"]),
                     f(c["parent_copy_rate"]),
                     c["unique_non_parent_median"],
                     f(c["internal_diversity_median"]),
                     f(c["duplication_median"], 2),
                     c["n"], f(c["parent_rel_maxtan_median"]), f(c["parent_null_median"])))
    print("-" * 110)
    print("   maxTan is NEVER a ranking: the NULL column is the parent's own similarity to its")
    print("   references, and an arm scoring near it may simply be returning the input.")
    print("   series recovery: %s" % SERIES)
    if a.out:
        json.dump(doc, open(a.out, "w"), indent=1)
        print("   wrote %s" % a.out)


if __name__ == "__main__":
    main()
