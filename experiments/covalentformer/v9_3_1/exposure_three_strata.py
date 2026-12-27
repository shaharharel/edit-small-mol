#!/usr/bin/env python3
"""D/E/P recovery across THREE exposure strata, with exposure-filtered E and P REFUSED.

THE THREE STRATA, rules named because a reader must not take the strictest for the most correct:

    full       381 queries   every query, no exposure filter
    ref_level  360 queries   queries holding >=1 UNEXPOSED reference; a mixed query is INCLUDED
                             and scored only on its unexposed references. This is the correct
                             denominator for a reference-level metric, because exposure is a
                             property of the (parent, reference) PAIR and not of a query.
    strict     337 queries   queries where NO reference is exposed. Conservative: it discards 23
                             mixed queries wholesale, including their unexposed references.

`ref_level` supersedes a query-level rule that gave 337 as "unexposed"; that correction stands.
`strict` is published as a third column because it bounds the answer from the cautious side, NOT
because it is more correct. A metric defined over references takes the reference-level denominator.

WHY EXPOSURE-FILTERED E AND P ARE REFUSED -- measured, not assumed:

    level  references  carry an exposure label for THIS query's parent
    D            1379  1379  100.0%     -> exposure filtering is EXAMINABLE
    E            4213  1379   32.7%     -> 2834 refs are borrowed from sibling queries, and ALL
                                           2834 of those siblings have a DIFFERENT parent
    P               -      0    0.0%     -> P draws from the 91,073-row production corpus, a
                                           different reference population that was never joined
                                           against the MMP corpus

Exposure is a property of the PAIR. A label computed for (sibling_parent -> ref) cannot be reused
for (this_parent -> ref). So exposure-filtered E and P are `not_examinable` and ship as that word,
never as a number. UNFILTERED E and P still ship in full -- the refusal is of the exposure cross,
not of the level.

Claim level throughout: PUBLISHED-CORPUS OVERLAP. **Checkpoint membership is UNKNOWN** -- the prior
ships no pair list, so membership is not available at any confidence and is never reported.
"""
import argparse
import collections
import json
import random

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
NOT_EXAMINABLE = "not_examinable"


def canon(s):
    m = Chem.MolFromSmiles(str(s)) if s else None
    return Chem.MolToSmiles(m) if m else None


def load(path):
    sel = None
    if "#" in path:
        path, sel = path.rsplit("#", 1)
    out = collections.defaultdict(list)
    if path.endswith(".jsonl"):
        rows = [json.loads(l) for l in open(path) if l.strip()]
        ms = {r.get("method_id") for r in rows if r.get("method_id") is not None}
        if sel is None and len(ms) > 1:
            raise SystemExit("REFUSED: %s holds %d method_ids; pass path#method_id" % (path, len(ms)))
        if sel is not None:
            rows = [r for r in rows if r.get("method_id") == sel]
        for r in rows:
            out[r["query_id"]].append(r.get("product_smiles_raw") or r.get("product_canonical"))
    else:
        for r in json.load(open(path))["rows"]:
            for at in r.get("attempts", []):
                out[r["query_id"]].append(at.get("product_canonical") or at.get("product_raw"))
    return out


def clustered(paper_of, qs, diff, seeds=10000, seed=20261227):
    by = collections.defaultdict(list)
    for q in qs:
        by[paper_of.get(q, q)].append(diff[q])
    paps = sorted(by)
    if not paps:
        return None
    pt = sum(sum(by[p]) for p in paps) / sum(len(by[p]) for p in paps)
    rng = random.Random(seed)
    b = []
    for _ in range(seeds):
        pick = [by[paps[rng.randrange(len(paps))]] for _ in paps]
        t = sum(len(v) for v in pick)
        if t:
            b.append(sum(sum(v) for v in pick) / t)
    b.sort()
    return {"point": pt, "lo": b[int(.025 * len(b))], "hi": b[int(.975 * len(b))],
            "n_papers": len(paps), "n_queries": len(qs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--ref-split", required=True)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--ks", default="1,5,10")
    ap.add_argument("--pair", action="append", default=[])
    ap.add_argument("--small-mol-ids",
                    help="query_ids of the small-molecule population. This is an ORDINARY "
                         "population, NOT exposure-derived: it is scored against ALL its "
                         "references, and its D/E/P are ordinary metrics on those ids rather "
                         "than exposure-filtered ones. Mixing the two kinds of column without "
                         "saying so is the confusion this flag's label exists to prevent.")
    ap.add_argument("--out")
    a = ap.parse_args()
    ks = [int(x) for x in a.ks.split(",")]

    panel = json.load(open(a.panel))
    rs = json.load(open(a.ref_split))["per_query"]
    paper_of = {q: str(v.get("paper_id") or "") for q, v in panel.items()}
    parent = {q: canon(v["parent_smiles"]) for q, v in panel.items()}

    # D, and the per-reference exposure map
    refs_d, exp_d, unexp_d = {}, {}, {}
    for q, v in panel.items():
        refs_d[q] = {x for x in (canon(r) for r in v["direct"]) if x}
        e, u = set(), set()
        for r in rs[q]["references"]:
            (e if r["exposed"] else u).add(r["reference_canonical"])
        exp_d[q], unexp_d[q] = e, u

    # E, by the documented rule: union of DIRECT refs across queries sharing an episode_uid
    by_ep = collections.defaultdict(set)
    for q, v in panel.items():
        for ep in (v.get("episode_uids") or []):
            by_ep[ep] |= refs_d[q]
    refs_e = {}
    for q, v in panel.items():
        eps = v.get("episode_uids") or []
        refs_e[q] = set().union(*[by_ep[e] for e in eps]) if eps else set(refs_d[q])

    # label coverage, printed beside the refusal
    cov = {}
    for name, R in (("D", refs_d), ("E", refs_e)):
        tot = sum(len(R[q]) for q in panel)
        c = sum(1 for q in panel for r in R[q] if r in (exp_d[q] | unexp_d[q]))
        cov[name] = (c, tot)

    strata = {
        "full":      ({q: refs_d[q] for q in panel}, sorted(panel)),
        "ref_level": ({q: unexp_d[q] for q in panel}, sorted(q for q in panel if unexp_d[q])),
        "strict":    ({q: unexp_d[q] for q in panel}, sorted(q for q in panel if not exp_d[q])),
    }
    if a.small_mol_ids:
        ids = [l.strip() for l in open(a.small_mol_ids) if l.strip()]
        miss = [q for q in ids if q not in panel]
        if miss:
            raise SystemExit("REFUSED: %d of %d small-molecule ids are not on this panel "
                             "(first %s)" % (len(miss), len(ids), miss[0]))
        # ALL references, NOT the unexposed subset: this population is not exposure-derived.
        strata["small_mol"] = ({q: refs_d[q] for q in panel}, sorted(ids))

    print("=" * 104)
    print("D / E / P RECOVERY ACROSS THREE EXPOSURE STRATA  ·  checkpoint membership: UNKNOWN")
    print("   full      %3d queries  no exposure filter" % len(strata["full"][1]))
    print("   ref_level %3d queries  >=1 unexposed ref; MIXED queries INCLUDED, scored on their"
          % len(strata["ref_level"][1]))
    print("                          unexposed refs only -- the correct reference-level denominator")
    print("   strict    %3d queries  NO exposed ref anywhere; discards 23 mixed queries wholesale"
          % len(strata["strict"][1]))
    print("                          -- conservative, NOT more correct")
    print("   label coverage: D %d/%d (%.1f%%) · E %d/%d (%.1f%%)"
          % (cov["D"][0], cov["D"][1], 100.0 * cov["D"][0] / cov["D"][1],
             cov["E"][0], cov["E"][1], 100.0 * cov["E"][0] / cov["E"][1]))
    print("   -> exposure-filtered E and P are %s (see module docstring)" % NOT_EXAMINABLE.upper())
    print("=" * 104)

    doc = {"strata": {k: len(v[1]) for k, v in strata.items()},
           "label_coverage": {k: {"labelled": v[0], "total": v[1]} for k, v in cov.items()},
           "checkpoint_membership": "UNKNOWN -- the prior ships no pair list",
           "claim_level": "published_corpus_overlap",
           "exposure_filtered_E": NOT_EXAMINABLE, "exposure_filtered_P": NOT_EXAMINABLE,
           "levels": {}}

    arms = {}
    for spec in a.arm:
        lab, path = spec.split("=", 1)
        arms[lab] = load(path)

    # ---- D across the three strata
    hits = collections.defaultdict(dict)
    for K in ks:
        print("\n   D (direct), K=%d" % K)
        print("      %-16s %16s %16s %16s" % ("arm", "full(%d)" % len(strata["full"][1]),
              "ref_level(%d)" % len(strata["ref_level"][1]), "strict(%d)" % len(strata["strict"][1])))
        for lab, st in arms.items():
            cells = []
            for sname, (R, qs) in strata.items():
                h = {}
                for q in qs:
                    got = {c for c in (canon(x) for x in st.get(q, [])[:K]) if c}
                    got.discard(parent[q])
                    h[q] = 1 if (got & R[q]) else 0
                hits[(lab, sname, K)] = h
                cells.append("%d/%d (%.1f%%)" % (sum(h.values()), len(h),
                                                 100.0 * sum(h.values()) / len(h)))
            print("      %-16s %16s %16s %16s" % (lab, cells[0], cells[1], cells[2]))
            doc["levels"].setdefault("D", {}).setdefault("K%d" % K, {})[lab] = {
                s: {"hits": sum(hits[(lab, s, K)].values()), "n": len(hits[(lab, s, K)])}
                for s in strata}

    # ---- E and P, UNFILTERED only
    for K in ks:
        print("\n   E (episode) and P (paper), K=%d -- UNFILTERED; the exposure cross is %s"
              % (K, NOT_EXAMINABLE))
        for lab, st in arms.items():
            he = 0
            for q in panel:
                got = {c for c in (canon(x) for x in st.get(q, [])[:K]) if c}
                got.discard(parent[q])
                he += 1 if (got & refs_e[q]) else 0
            print("      %-16s E %d/%d (%.1f%%)   P %s"
                  % (lab, he, len(panel), 100.0 * he / len(panel), NOT_EXAMINABLE))
            doc["levels"].setdefault("E", {}).setdefault("K%d" % K, {})[lab] = {
                "hits": he, "n": len(panel)}
            doc["levels"].setdefault("P", {}).setdefault("K%d" % K, {})[lab] = NOT_EXAMINABLE

    # ---- paired contrasts on D, with contingency counts
    for pr in a.pair:
        A, B = pr.split(":", 1)
        print("\n   PAIRED %s - %s on D, publication-clustered" % (A, B))
        for K in ks:
            for sname in [x for x in ("full", "ref_level", "strict", "small_mol")
                          if x in strata]:
                ha, hb = hits[(A, sname, K)], hits[(B, sname, K)]
                qs = [q for q in ha if q in hb]
                d = {q: ha[q] - hb[q] for q in qs}
                ci = clustered(paper_of, qs, d)
                b10 = sum(1 for q in qs if ha[q] and not hb[q])
                b01 = sum(1 for q in qs if hb[q] and not ha[q])
                b11 = sum(1 for q in qs if ha[q] and hb[q])
                print("      K=%-3d %-10s %+.4f [%+.4f, %+.4f]  a-only %d · b-only %d · both %d · "
                      "neither %d  %s" % (K, sname, ci["point"], ci["lo"], ci["hi"], b10, b01, b11,
                      len(qs) - b10 - b01 - b11, "spans 0" if ci["lo"] <= 0 <= ci["hi"] else "EXCLUDES 0"))
                doc.setdefault("pairs", {}).setdefault(pr, {})["K%d_%s" % (K, sname)] = dict(
                    ci, a_only=b10, b_only=b01, both=b11)

    if a.out:
        json.dump(doc, open(a.out, "w"), indent=1)
        print("\n   wrote %s" % a.out)


if __name__ == "__main__":
    main()
