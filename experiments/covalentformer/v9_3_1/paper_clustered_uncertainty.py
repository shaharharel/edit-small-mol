"""Paper-clustered paired uncertainty for the recovery metrics. Publication is the resample unit.

WHY CLUSTERED. E2Dev's 381 queries sit on 124 publications, median 2 per publication and up to 19,
so the queries are NOT independent: a query-level bootstrap would treat 19 queries from one paper
as 19 independent observations and report an interval that is too narrow. **The resample unit is
the publication**, which is also the unit the training split is defined on.

WHY PAIRED. Comparing two arms' marginal intervals answers a different question from whether one
beats the other on the same queries. Overlapping marginals do not imply no paired difference, and
this project has already published one ranking from marginal medians that a paired test reversed.
**The paired difference is resampled directly**, over publications.

WHAT IS NOT USED AS AN UNCERTAINTY ESTIMATE: trajectory wobble, marginal spread, or any
max-to-min swing. Those mix systematic drift with measurement noise. This is the only interval
here, and it is computed as its own quantity.

POPULATION. A paired comparison runs over the queries where BOTH arms were measured, and the
excluded counts are printed, because a p-value whose population is unstated is a test whose
population is unstated. An arm run at a smaller K contributes no comparison above its budget --
UNAVAILABLE, never a zero.
"""
from __future__ import annotations
import argparse, collections, json, os, random, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))
from rdkit import Chem, RDLogger                                      # noqa: E402
RDLogger.DisableLog("rdApp.*")

N_BOOT = 10000
SEED = 20261227
TARGET_LEVEL = ("UNOBTAINABLE: no target/assay/uniprot field exists on any of the 381 E2Dev "
                "queries (checked: target_chembl_id, target, assay_id, uniprot all 0 of 381), "
                "so same-target recovery cannot be computed. NEVER a zero.")


def canon(s):
    m = Chem.MolFromSmiles(str(s)) if s else None
    return Chem.MolToSmiles(m) if m else None


def load_stream(path):
    method_id = None
    if "#" in path:
        path, method_id = path.rsplit("#", 1)
    out = collections.defaultdict(list)
    if path.endswith(".json"):
        for row in json.load(open(path))["rows"]:
            for a in row["attempts"]:
                out[row["query_id"]].append(canon(a.get("product_canonical")
                                                  or a.get("product_raw")))
        return out
    rows = [json.loads(l) for l in open(path) if l.strip()]
    present = {r.get("method_id") for r in rows if r.get("method_id")}
    if method_id is not None:
        rows = [r for r in rows if r.get("method_id") == method_id]
        if not rows:
            raise SystemExit("no rows with method_id=%r; present %s" % (method_id, sorted(present)))
    elif len(present) > 1:
        raise SystemExit("REFUSED: %s holds %d arms %s; pass path#method_id"
                         % (path, len(present), sorted(present)))
    for r in rows:
        out[r["query_id"]].append(canon(r.get("product_smiles_raw") or r.get("product_smiles")))
    return out


def hits_per_query(panel, refs, stream, K, parent_of):
    """1/0 per query, parent copies excluded. None where the arm has no attempts for that query."""
    h = {}
    for q in panel:
        if q not in stream:
            h[q] = None
            continue
        got = {x for x in stream[q][:K] if x} - {parent_of[q]}
        h[q] = 1 if (refs[q] & got) else 0
    return h


def clustered_ci(values_by_paper, n_boot=N_BOOT, seed=SEED):
    """Bootstrap over PUBLICATIONS. values_by_paper: paper -> list of per-query values."""
    papers = list(values_by_paper)
    if not papers:
        return None
    rng = random.Random(seed)
    flat = [v for p in papers for v in values_by_paper[p]]
    point = sum(flat) / len(flat)
    boots = []
    for _ in range(n_boot):
        vs = []
        for _ in range(len(papers)):
            vs.extend(values_by_paper[papers[rng.randrange(len(papers))]])
        if vs:
            boots.append(sum(vs) / len(vs))
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[int(0.975 * len(boots))]
    return point, lo, hi, len(papers), len(flat)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--panel-name", required=True)
    ap.add_argument("--recovery", required=True, help="the *_PAPER_RECOVERY.json for ref sets")
    ap.add_argument("--inputs-dir", required=True)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sys.path.insert(0, os.path.dirname(__file__))
    from paper_level_recovery import build_paper_sets                 # noqa: E402

    panel = json.load(open(a.panel))
    papers_sets, _ = build_paper_sets(a.inputs_dir,
                                      "data/covf_v93_panels/QUARANTINE.json")
    parent_of = {q: canon(v.get("parent_smiles")) for q, v in panel.items()}
    paper_of = {q: str(v.get("paper_id") or "") for q, v in panel.items()}
    refs_d = {q: {x for x in (canon(r) for r in v["direct"]) if x} for q, v in panel.items()}
    refs_p = {q: (papers_sets.get(paper_of[q], set()) - {parent_of[q]}) for q in panel}

    print("=== %s: paper-clustered uncertainty, K=%d ===" % (a.panel_name, a.k))
    print("   resample unit: PUBLICATION (%d publications, %d queries, median %d q/pub)"
          % (len({paper_of[q] for q in panel}), len(panel),
             sorted(collections.Counter(paper_of.values()).values())[len(panel) // 2 if False else
                    len(collections.Counter(paper_of.values())) // 2]))
    print("   %d bootstrap resamples, seed %d" % (N_BOOT, SEED))
    print("   same-target recovery: %s" % TARGET_LEVEL)
    print()

    arms = {}
    for spec in a.arm:
        label, path = spec.split("=", 1)
        if not os.path.exists(path.rsplit("#", 1)[0]):
            print("   %-16s MISSING STREAM" % label); continue
        st = load_stream(path)
        budget = min(len(v) for v in st.values()) if st else 0
        if a.k > budget:
            print("   %-16s UNAVAILABLE at K=%d (budget K=%d, not sliced up)"
                  % (label, a.k, budget))
            arms[label] = {"cell_status": "UNAVAILABLE", "generated_budget": budget}
            continue
        arms[label] = {"stream": st, "budget": budget,
                       "D": hits_per_query(panel, refs_d, st, a.k, parent_of),
                       "P": hits_per_query(panel, refs_p, st, a.k, parent_of)}

    doc = {"panel": a.panel_name, "k": a.k, "n_boot": N_BOOT, "seed": SEED,
           "resample_unit": "publication",
           "same_target_level": TARGET_LEVEL,
           "uncertainty_basis": ("paper-clustered bootstrap computed as its own quantity; "
                                 "trajectory wobble and marginal spread are NOT used"),
           "marginal": {}, "paired": {}}

    print("   MARGINAL, clustered on publication")
    print("   %-16s %-7s %-26s %s" % ("arm", "level", "point [95% CI]", "papers/queries"))
    scored = [l for l, v in arms.items() if "stream" in v]
    for label in scored:
        for lv in ("D", "P"):
            by = collections.defaultdict(list)
            for q, h in arms[label][lv].items():
                if h is not None:
                    by[paper_of[q]].append(h)
            r = clustered_ci(by)
            if r:
                pt, lo, hi, npap, nq = r
                print("   %-16s %-7s %.4f [%.4f, %.4f]   %d/%d"
                      % (label, lv, pt, lo, hi, npap, nq))
                doc["marginal"].setdefault(label, {})[lv] = {
                    "point": pt, "ci95": [lo, hi], "n_papers": npap, "n_queries": nq}
    print()
    print("   PAIRED differences, clustered on publication (population stated)")
    print("   %-26s %-7s %-26s %s" % ("contrast", "level", "median diff [95% CI]", "n_paired"))
    rng = random.Random(SEED)
    for i, A in enumerate(scored):
        for B in scored[i + 1:]:
            for lv in ("D", "P"):
                by = collections.defaultdict(list)
                exA = exB = 0
                for q in panel:
                    ha, hb = arms[A][lv][q], arms[B][lv][q]
                    if ha is None:
                        exA += 1; continue
                    if hb is None:
                        exB += 1; continue
                    by[paper_of[q]].append(ha - hb)
                r = clustered_ci(by, seed=SEED + 1)
                if not r:
                    print("   %-26s %-7s NO POPULATION" % ("%s - %s" % (A, B), lv)); continue
                pt, lo, hi, npap, nq = r
                sig = "" if (lo <= 0 <= hi) else "  excludes 0"
                print("   %-26s %-7s %+.4f [%+.4f, %+.4f]   %d papers / %d queries%s"
                      % ("%s - %s" % (A, B), lv, pt, lo, hi, npap, nq, sig))
                doc["paired"]["%s|%s|%s" % (A, B, lv)] = {
                    "point": pt, "ci95": [lo, hi], "n_papers": npap, "n_paired": nq,
                    "excluded_a_no_attempts": exA, "excluded_b_no_attempts": exB}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(doc, open(a.out, "w"), indent=1)
    print()
    print("   An interval excluding 0 is EXPLORATORY here: no multiplicity correction is applied")
    print("   across levels and contrasts, and the arms were not pre-registered against each other.")
    print("   wrote %s" % a.out)


if __name__ == "__main__":
    main()

def clustered_ci_columns(papers, columns, n_boot=N_BOOT, seed=SEED):
    """Batched clustered_ci with shared publication draws and query-weighted estimands."""
    import numpy as np
    idx=dict.fromkeys(papers)
    idx={p:i for i,p in enumerate(idx)}
    if not idx or len(papers)!=len(columns):raise ValueError('Mismatched cluster rows')
    sums=np.zeros((len(idx),len(columns[0])+1))
    for paper,row in zip(papers,columns):
        sums[idx[paper]]+=list(row)+[1]
    rng=random.Random(seed)
    draws=np.array([[rng.randrange(len(idx)) for _ in idx] for _ in range(n_boot)])
    weights=np.stack([np.bincount(row,minlength=len(idx)) for row in draws])
    totals=weights@sums
    estimates=np.sort(totals[:,:-1]/totals[:,[-1]],axis=0)
    return list(zip(np.mean(columns,axis=0),estimates[int(.025*n_boot)],estimates[int(.975*n_boot)]))
