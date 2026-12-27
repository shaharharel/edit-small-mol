#!/usr/bin/env python3
"""Recovery on the UNEXPOSED split, beside the panel-wide figures, never instead of them.

WHY BOTH SHIP. Dropping the panel-wide numbers would hide the SIZE of the correction, which is
the same reason the permissive and attributable counts both shipped on the parser work. Every
cell carries its own denominator; a rate alone is never printed.

WHAT "EXPOSED" MEANS, and it is a reference-level property, not a query-level one:

    a REFERENCE is exposed   iff (parent -> reference) is an exact directed pair in the
                                 PUBLISHED MMP TRAINING CORPUS (He et al. 2022, Zenodo 6319821)
    a query is SCORED in a stratum iff the arm recovered >= 1 reference lying in that stratum
    the DENOMINATOR of a stratum is the queries holding >= 1 reference in it

This follows the reference-level stratum rule already used for scaffold and MMP strata: 185 of
381 E2Dev queries carry several references (max 54), so classifying a whole query by "any
reference exposed" would convert a MIXED query into an exposed one and shrink the unexposed
denominator. Under this rule a mixed query appears in BOTH strata, each scored only on its own
references, and composition is printed beside the counts.

EQUAL QUERY WEIGHTING: one indicator per query per stratum, so a publication carrying 54
references cannot outweigh 54 publications carrying one. Resample unit for every interval is the
PUBLICATION, since 381 queries sit on 124 papers at up to 19 each.

THREE LIMITS, IN THE CELLS RATHER THAN A HEADER:

  CLAIM LEVEL is PUBLISHED-CORPUS OVERLAP, never verified checkpoint membership. The mol2mol
  prior ships no pair list, only `origina_data_source: "ChEMBL 28"`.

  THE UNEXPOSED SUBSET IS A LOWER BOUND ON CONTAMINATION REMOVAL, NOT A CLEAN ROOM. Exposure is
  measured against the published corpus, not against the checkpoint, so an arm may be exposed
  through a source we cannot see. "Unexposed" means "not found in the corpus we can read".

  P (paper level) is NOT COMPUTED HERE. Its reference sets are built from the full two-cohort
  d5k corpus, which is not in this checkout; substituting another pairs table would silently
  redefine the level. Reported as not_examinable with the path named, never as a zero.
"""
import argparse
import collections
import json
import os
import random

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

CLAIM = "published_corpus_overlap -- NOT verified checkpoint membership"
LOWER_BOUND = ("unexposed = not found in the corpus we can READ; the checkpoint's own pair list "
               "does not exist, so this is a LOWER BOUND on contamination removal")


def canon(s):
    m = Chem.MolFromSmiles(s) if s else None
    return Chem.MolToSmiles(m) if m else None


def load_arm(path, panel_refs, k_max):
    """query -> {K: set(canonical products within the first K attempts)}; None if absent."""
    if not os.path.exists(path):
        return None
    att = collections.defaultdict(list)
    # Two artifact shapes mean the same thing and are NOT interchangeable to a reader: the gate
    # path writes one JSON object with rows[].attempts[], the scored path writes per-attempt
    # JSONL. Detected by content, never by filename -- a file named predictions.jsonl has
    # already been found carrying no products at all.
    # NOTE: the first character is "{" for BOTH shapes, since every JSONL line is an object.
    # Detect by whether the WHOLE file parses as one document, not by its first byte.
    doc = None
    try:
        doc = json.load(open(path))
    except json.JSONDecodeError:
        doc = None
    if isinstance(doc, dict) and "rows" in doc:
        for row in doc.get("rows", []):
            q = str(row.get("query_id"))
            for at in row.get("attempts", []):
                att[q].append(at)
    else:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                att[str(r.get("query_id"))].append(r)
    out = {}
    for q in panel_refs:
        rows = sorted(att.get(q, []), key=lambda z: z.get("attempt_index", 0))
        got = {}
        acc = set()
        for a in rows:
            i = a.get("attempt_index", 0)
            if i >= k_max:
                break
            p = a.get("product_smiles_raw") or a.get("product_canonical") or a.get("smiles")
            c = canon(p) if p else None
            if c:
                acc.add(c)
            got[i] = set(acc)
        out[q] = got
    return out


def recovered_at(armdata, q, k):
    """Products the arm produced within the first k attempts."""
    got = armdata.get(q) or {}
    best = set()
    for i, s in got.items():
        if i < k:
            best |= s
    return best


def boot_paired(qs, paper_of, a_ind, b_ind, n=10000, seed=20261227):
    """Paired difference with the PUBLICATION as resample unit."""
    rng = random.Random(seed)
    bypaper = collections.defaultdict(list)
    for q in qs:
        bypaper[paper_of[q]].append(q)
    papers = sorted(bypaper)
    if not papers:
        return None
    def stat(ps):
        num = den = 0
        for p in ps:
            for q in bypaper[p]:
                num += a_ind[q] - b_ind[q]
                den += 1
        return num / den if den else 0.0
    point = stat(papers)
    draws = []
    for _ in range(n):
        samp = [papers[rng.randrange(len(papers))] for _ in papers]
        draws.append(stat(samp))
    draws.sort()
    lo = draws[int(0.025 * len(draws))]
    hi = draws[int(0.975 * len(draws)) - 1]
    w = sum(1 for q in qs if a_ind[q] > b_ind[q])
    l = sum(1 for q in qs if a_ind[q] < b_ind[q])
    return {"point": point, "lo": lo, "hi": hi, "win": w, "loss": l,
            "tie": len(qs) - w - l, "n_queries": len(qs), "n_papers": len(papers)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--overlap", required=True, help="overlap_train.json from mol2mol_corpus_join")
    ap.add_argument("--arm", action="append", required=True, help="NAME=path[#method_id]")
    ap.add_argument("--ks", default="1,5,10")
    ap.add_argument("--pairs", action="append", default=[], help="A:B paired contrast on unexposed")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    ks = [int(x) for x in a.ks.split(",")]

    panel = json.load(open(a.panel))
    ov = json.load(open(a.overlap))
    cpairs = {(s, t) for s, t, _, _ in ov["present_pairs"]}

    # ---- reference sets per level, and the exposure partition on REFERENCES -----------
    parent_of, paper_of, refs_d = {}, {}, {}
    ep_members = collections.defaultdict(set)
    for q, v in panel.items():
        parent_of[q] = canon(v.get("parent_smiles"))
        paper_of[q] = str(v.get("paper_id") or "")
        refs_d[q] = {c for c in (canon(x) for x in v.get("direct") or []) if c}
        for e in (v.get("episode_uids") or []):
            if e:
                ep_members[str(e)].add(q)
    # E: union of direct references across queries sharing an episode, parent removed
    refs_e = {}
    for q, v in panel.items():
        eps = [str(e) for e in (v.get("episode_uids") or []) if e]
        acc = set(refs_d[q])
        for e in eps:
            for q2 in ep_members[e]:
                acc |= refs_d[q2]
        refs_e[q] = acc - ({parent_of[q]} if parent_of[q] else set())
    e_available = any((v.get("episode_uids") or []) for v in panel.values())

    levels = {"D": refs_d, "E": refs_e}
    arms = {}
    for spec in a.arm:
        name, path = spec.split("=", 1)
        mid = None
        if "#" in path:
            path, mid = path.split("#", 1)
        if mid:  # a multi-arm file must name its arm; a blended stream once shipped as one
            att = collections.defaultdict(list)
            tmp = path + ".__%s.jsonl" % mid
            with open(path) as fh, open(tmp, "w") as out:
                for line in fh:
                    if line.strip() and json.loads(line).get("method_id") == mid:
                        out.write(line)
            path = tmp
        arms[name] = load_arm(path, refs_d, max(ks))

    report = {"claim_level": CLAIM, "lower_bound_note": LOWER_BOUND,
              "n_queries": len(panel), "n_papers": len(set(paper_of.values())),
              "paper_level_P": "not_examinable: needs <inputs>/d5k/tables/<cohort>/pairs.parquet, "
                               "absent from this checkout; substituting another pairs table "
                               "would silently redefine the level",
              "series_level_S": "UNOBTAINABLE: no series field exists in the panel",
              "episode_level_available": e_available,
              "strata": {}, "paired": {}}

    print("=" * 94)
    print("RECOVERY ON THE UNEXPOSED SPLIT, beside the panel-wide figures")
    print("  claim level :", CLAIM)
    print("  lower bound :", LOWER_BOUND)
    print("  P           :", report["paper_level_P"][:70] + "...")
    print("  S           :", report["series_level_S"])
    print("=" * 94)

    for lvl, refs in levels.items():
        if lvl == "E" and not e_available:
            print(f"\n--- level {lvl}: not_examinable, panel carries no episode identity ---")
            report["strata"][lvl] = "not_examinable: no episode identity in panel"
            continue
        split = {}
        for q in panel:
            p = parent_of[q]
            exp = {r for r in refs[q] if p and (p, r) in cpairs}
            split[q] = {"exposed": exp, "unexposed": refs[q] - exp}
        for stratum in ("all", "unexposed", "exposed"):
            if stratum == "all":
                tgt = {q: refs[q] for q in panel}
            else:
                tgt = {q: split[q][stratum] for q in panel}
            den = [q for q in panel if tgt[q]]
            mixed = sum(1 for q in den if split[q]["exposed"] and split[q]["unexposed"])
            print(f"\n--- level {lvl} | stratum {stratum} | denominator {len(den)} queries "
                  f"({mixed} mixed) ---")
            head = "%-16s" % "arm" + "".join("  K=%-12s" % k for k in ks)
            print(head)
            for name, data in arms.items():
                if data is None:
                    print("%-16s  STREAM NOT FOUND" % name)
                    continue
                cells = []
                for k in ks:
                    h = sum(1 for q in den if recovered_at(data, q, k) & tgt[q])
                    cells.append("%3d/%-4d %4.1f%%" % (h, len(den),
                                                       100 * h / len(den) if den else 0))
                print("%-16s" % name + "".join("  " + c for c in cells))
                report["strata"].setdefault(lvl, {}).setdefault(stratum, {})[name] = {
                    "denominator": len(den),
                    "hits": {str(k): sum(1 for q in den if recovered_at(data, q, k) & tgt[q])
                             for k in ks}}

    # ---- paired, paper-clustered, on the UNEXPOSED split at the largest K --------------
    K = max(ks)
    for pr in a.pairs:
        A, B = pr.split(":")
        if arms.get(A) is None or arms.get(B) is None:
            print(f"\n[paired] {pr}: a stream is absent -- NOT comparable, not a zero")
            continue
        refs = refs_d
        den = []
        ai, bi = {}, {}
        for q in panel:
            p = parent_of[q]
            une = refs[q] - {r for r in refs[q] if p and (p, r) in cpairs}
            if not une:
                continue
            den.append(q)
            ai[q] = 1 if (recovered_at(arms[A], q, K) & une) else 0
            bi[q] = 1 if (recovered_at(arms[B], q, K) & une) else 0
        r = boot_paired(den, paper_of, ai, bi)
        if r:
            print(f"\n[paired, UNEXPOSED, level D, K={K}] {A} - {B}: "
                  f"{r['point']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]  "
                  f"W/L/T {r['win']}/{r['loss']}/{r['tie']}  "
                  f"n={r['n_queries']} queries over {r['n_papers']} papers  "
                  f"{'EXCLUDES 0' if (r['lo'] > 0 or r['hi'] < 0) else 'SPANS 0'}")
            report["paired"][pr] = r

    print("\nEXPLORATORY: no multiplicity correction across levels, strata and contrasts.")
    if a.out:
        json.dump(report, open(a.out, "w"), indent=1, sort_keys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
