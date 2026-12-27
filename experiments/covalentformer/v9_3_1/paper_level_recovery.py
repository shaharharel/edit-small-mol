"""Four reference levels, reported SEPARATELY: D (direct), E (episode), S (series), P (paper).

P IS NOT COMPARABLE TO D OR E. The paper reference set is built from the FULL eligible
publication corpus, not from the subset selected into the evaluation panel, so it is a strictly
wider target and Hit@K rises mechanically. That is a property of the denominator, not of any
arm, and it is printed in the table rather than left for a reader to infer by comparing columns.

P IS NOT VERIFIED SERIES MEMBERSHIP. Same-paper co-occurrence says two compounds appear in one
publication; series membership says they are congeneric analogues of one programme. The second
is a stronger claim and remains UNOBTAINABLE -- no series field exists in any table. The two are
never merged and S is never rendered as a zero.

EXCLUSIONS, applied when BUILDING the paper reference set:
  * unresolved structures      structures_resolved != "1"
  * null edits                 null_edit != "0"
  * quarantined identities     23 pair_uids over 2 engines (claude 13, gpt 10).
                               NOTE: QUARANTINE.json keys this by ENGINE, so len() of that
                               dict is 2, not 23 -- reporting "2 pairs" would make the
                               exclusion look trivial. The pair_uids are counted, not the keys.
  * parent copies              removed per query at scoring time, since "the parent" is a
                               property of the query and not of the corpus row.

The flags in these tables are STRING "1"/"0". A `== True` test returns a clean zero with no
error; every comparison here is to the string.
"""
from __future__ import annotations
import argparse, collections, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))
import pandas as pd                                                   # noqa: E402
from rdkit import Chem, RDLogger                                      # noqa: E402
RDLogger.DisableLog("rdApp.*")

KS = (1, 5, 10, 20, 25, 50)   # 20 added for the Phase B workbook
COHORTS = ("CF-v93-Claude-2K", "CF-v93-GPT-3K")
SERIES_UNOBTAINABLE = "UNOBTAINABLE: no series field in any table; never a zero"


def canon(s):
    m = Chem.MolFromSmiles(str(s)) if s else None
    return Chem.MolToSmiles(m) if m else None


def build_paper_sets(inputs_dir: str, quarantine_path: str):
    """paper_id -> set of eligible product keys, from the FULL corpus."""
    quar = set()
    if os.path.exists(quarantine_path):
        q = json.load(open(quarantine_path)).get("quarantined_pair_uids", {})
        for v in q.values():                      # keyed by ENGINE; count the uids, not the keys
            quar |= {str(x) for x in v}
    frames = []
    for coh in COHORTS:
        p = os.path.join(inputs_dir, "d5k", "tables", coh, "pairs.parquet")
        if os.path.exists(p):
            frames.append(pd.read_parquet(p))
    A = pd.concat(frames, ignore_index=True)
    n_all = len(A)
    A = A[A["structures_resolved"] == "1"]
    A = A[A["null_edit"] == "0"]
    n_struct = len(A)
    A = A[~A["pair_uid"].astype(str).isin(quar)]
    n_after_quar = len(A)
    t = A["product_smiles"].astype(str).str.strip()
    A = A[A["product_smiles"].notna() & (t.str.len() > 0) & (t != "None")]
    papers = collections.defaultdict(set)
    for pid, prod in zip(A["paper_id"], A["product_smiles"]):
        c = canon(prod)
        if c:
            papers[str(pid)].add(c)
    stats = {"pairs_all": n_all, "after_resolved_and_not_null": n_struct,
             "after_quarantine": n_after_quar, "quarantined_pair_uids": len(quar),
             "papers_with_references": len(papers),
             "mean_refs_per_paper": (sum(len(v) for v in papers.values()) / len(papers))
             if papers else 0.0}
    return papers, stats


def load_panel_json(path):
    d = json.load(open(path))
    out = collections.defaultdict(list)
    for row in d["rows"]:
        for a in row["attempts"]:
            out[row["query_id"]].append(canon(a.get("product_canonical")
                                              or a.get("product_raw")
                                              or a.get("product_smiles_raw")))
    return out


def load_jsonl(path, method_id=None):
    """One file can hold SEVERAL arms. `data/baselines/e1dev_rules/predictions.jsonl` holds
    frequent_edit (2,300) AND random_edit (2,300) concatenated, 100 attempts per query, with
    attempt_index 0..49 repeated for each. Reading it without filtering blends two arms into
    one and `[:K]` then slices across the boundary -- a stream that is neither arm, reported
    under one arm's name. So a multi-arm file REQUIRES an explicit method_id and refuses
    without one, rather than silently merging."""
    rows = []
    with open(path) as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    present = {r.get("method_id") for r in rows if r.get("method_id")}
    if method_id is not None:
        rows = [r for r in rows if r.get("method_id") == method_id]
        if not rows:
            raise SystemExit("no rows with method_id=%r in %s; present: %s"
                             % (method_id, path, sorted(present)))
    elif len(present) > 1:
        raise SystemExit("REFUSED: %s holds %d arms %s; pass label=path#method_id to pick one. "
                         "Merging them yields a stream that is neither arm."
                         % (path, len(present), sorted(present)))
    out = collections.defaultdict(list)
    for r in rows:
        out[r["query_id"]].append(canon(r.get("product_smiles_raw") or r.get("product_smiles")))
    return out


def load_arm(path):
    """path may carry an explicit arm selector as path#method_id."""
    method_id = None
    if "#" in path:
        path, method_id = path.rsplit("#", 1)
    if path.endswith(".json"):
        return load_panel_json(path)
    return load_jsonl(path, method_id)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs-dir", required=True)
    ap.add_argument("--panel", required=True)
    ap.add_argument("--panel-name", required=True)
    ap.add_argument("--arm", action="append", required=True, help="label=path")
    ap.add_argument("--quarantine", default="data/covf_v93_panels/QUARANTINE.json")
    ap.add_argument("--restrict", help="file of query_ids: score a named sub-population with the "
                                      "SAME code as the full panel, so a panel column cannot "
                                      "drift from the full-panel column beside it")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    papers, pstats = build_paper_sets(a.inputs_dir, a.quarantine)
    _restrict = None
    if a.restrict:
        _restrict = [l.strip() for l in open(a.restrict) if l.strip()]
    print("=== paper reference sets, from the FULL eligible corpus ===")
    for k, v in pstats.items():
        print("   %-32s %s" % (k, v))
    print()

    panel = json.load(open(a.panel))
    if a.restrict:
        ids = [l.strip() for l in open(a.restrict) if l.strip()]
        missing = [q for q in ids if q not in panel]
        if missing:
            raise SystemExit("REFUSED: %d of %d restrict ids are not on this panel (first %s). A "
                             "restriction that silently drops ids would report a smaller population "
                             "under the name of a larger one." % (len(missing), len(ids), missing[0]))
        panel = {q: panel[q] for q in ids}
        print("   RESTRICTED to %d of the panel's queries (applied BEFORE any metric)" % len(panel))
    refs_d, refs_e, paper_of, parent_of = {}, {}, {}, {}
    by_ep = collections.defaultdict(set)
    for q, v in panel.items():
        refs_d[q] = {x for x in (canon(r) for r in v["direct"]) if x}
        paper_of[q] = str(v.get("paper_id") or "")
        parent_of[q] = canon(v.get("parent_smiles"))
        for e in (v.get("episode_uids") or []):
            by_ep[e] |= refs_d[q]
    for q, v in panel.items():
        eps = v.get("episode_uids") or []
        refs_e[q] = set().union(*[by_ep[e] for e in eps]) if eps else set(refs_d[q])

    # eligible paper references per query, parent removed
    per_q = {q: (papers.get(paper_of[q], set()) - {parent_of[q]}) for q in panel}
    sizes = sorted(len(v) for v in per_q.values())
    print("   eligible PAPER references per query (parent removed):")
    print("      median %d | p90 %d | max %d | queries with 0: %d of %d"
          % (sizes[len(sizes) // 2], sizes[int(.9 * len(sizes))], sizes[-1],
             sum(1 for s in sizes if s == 0), len(sizes)))
    print("   direct references per query: median %d"
          % sorted(len(v) for v in refs_d.values())[len(refs_d) // 2])
    print()

    doc = {"panel": a.panel_name, "n_queries": len(panel),
           "paper_set_stats": pstats, "series_level": SERIES_UNOBTAINABLE,
           "P_is_not_comparable_to_D_or_E":
               "P is built from the FULL eligible corpus, a strictly wider target than the "
               "panel's own references; Hit@K rises mechanically. Not a property of any arm.",
           "P_is_not_series": "same-paper co-occurrence is not verified series membership",
           "arms": {}}

    print("   %-14s %-6s %-10s %-10s %-12s %-10s %s"
          % ("arm", "K", "D direct", "E episode", "S series", "P paper", "P-only beyond D,E"))
    for spec in a.arm:
        label, path = spec.split("=", 1)
        if not os.path.exists(path.rsplit("#", 1)[0]):
            print("   %-14s MISSING STREAM %s" % (label, path))
            doc["arms"][label] = {"cell_status": "INCOMPLETE", "reason": "stream absent"}
            continue
        stream = load_arm(path)
        common = [q for q in panel if q in stream]
        # A K larger than the attempts actually generated is NOT a measurement: slicing [:50] of
        # a 10-attempt stream returns the same 10 molecules, so the K=25 and K=50 cells would
        # repeat K=10 while implying a 50-attempt budget that was never run. Report those as
        # UNAVAILABLE with the generated budget named, rather than as a number.
        budget = min(len(v) for v in stream.values()) if stream else 0
        arm = {"n_scored": len(common), "cell_status": "MEASURED", "k": {},
               "generated_budget": budget}
        for K in KS:
            if K > budget:
                arm["k"][K] = {"cell_status": "UNAVAILABLE",
                               "reason": "budget is K=%d; K=%d was never generated" % (budget, K)}
                print("   %-14s K=%-4d %s"
                      % (label, K, "UNAVAILABLE: budget is K=%d, not sliced up" % budget))
                continue
            hd = he = hp = ponly = 0
            for q in common:
                got = {x for x in stream[q][:K] if x} - {parent_of[q]}   # parent copies excluded
                d = bool(refs_d[q] & got)
                e = bool(refs_e[q] & got)
                p = bool(per_q[q] & got)
                hd += d; he += e; hp += p
                ponly += p and not (d or e)
            arm["k"][K] = {"D": hd, "E": he, "P": hp, "P_only_beyond_D_E": ponly,
                           "n": len(common), "S": SERIES_UNOBTAINABLE}
            print("   %-14s K=%-4d %-10s %-10s %-12s %-10s %d"
                  % (label, K, "%d/%d" % (hd, len(common)), "%d/%d" % (he, len(common)),
                     "UNOBTAIN.", "%d/%d" % (hp, len(common)), ponly))
        doc["arms"][label] = arm
        print()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(doc, open(a.out, "w"), indent=1)
    print("   S is UNOBTAINABLE and is never rendered as 0.")
    print("   P uses a WIDER reference set than D/E and is not comparable to them.")
    print("   wrote %s" % a.out)


if __name__ == "__main__":
    main()
