"""Report the do-nothing (parent) baseline beside every Hit@K and MaxTan figure.

A zero without this column cannot distinguish "the task is hard" from "the model is not
doing the task". Approved retroactively for every baseline on 2026-12-26; this rescores
STORED streams and regenerates nothing, so no arm's budget or parser is touched.

The refusals below exist because the failure mode here is silent: a reference join that
matches nothing produces a clean zero that reads as a result.
"""
import argparse, collections, json, os, statistics as st, sys


def load_rows(path):
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--scoring-only", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--method", default=None, help="method_id filter for a multi-arm stream")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    from sarsmith_eval.scoring.metrics import AttemptStream, unique_non_parent
    from sarsmith_eval.scoring.maxtan import max_tan_at_k, parent_baseline_maxtan
    from sarsmith_eval.baselines import e1dev as e

    rows = load_rows(a.predictions)
    if a.method:
        rows = [r for r in rows if r.get("method_id") == a.method]
    if not rows:
        sys.exit("REFUSED: no rows after the method filter %r. A filter that matches nothing "
                 "returns a clean zero that reads as a result." % a.method)

    scor = json.load(open(a.scoring_only))
    panel = json.load(open(a.queries))
    parent = {e.query_id(r): r["inputs"]["parent_smiles"] for r in panel}

    by = collections.defaultdict(list)
    for r in sorted(rows, key=lambda r: (r.get("query_id") or "", r.get("attempt_index") or 0)):
        by[r["query_id"]].append(r.get("product_smiles_raw") or "")

    n_refs = sum(len(scor[q]["direct"]) for q in by if q in scor)
    if n_refs == 0:
        sys.exit("REFUSED: the reference side is empty for every query, so Hit@K is 0 by "
                 "construction and says nothing about the method.")

    hits = 0
    vals, pvals, beat, nq = [], [], 0, 0
    for q, att in by.items():
        if q not in scor:
            continue
        stm = AttemptStream(query_id=q, parent_smiles=parent[q], attempts=att)
        res = max_tan_at_k(stm, scor[q]["direct"], a.k)
        pb = parent_baseline_maxtan(stm, scor[q]["direct"])
        nq += 1
        if res.exact_identity:
            hits += 1
        if res.value is not None:
            vals.append(res.value)
            if pb is not None:
                pvals.append(pb)
                if res.value > pb:
                    beat += 1

    lbl = a.label or a.method or os.path.basename(os.path.dirname(a.predictions))
    print("%-26s n_queries %2d | refs %d" % (lbl, nq, n_refs))
    print("   Hit@%-3d            %d / %d" % (a.k, hits, nq))
    if vals:
        print("   MaxTan@%-3d         median %.3f | mean %.3f | max %.3f"
              % (a.k, st.median(vals), sum(vals) / len(vals), max(vals)))
    if pvals:
        print("   PARENT (do nothing) median %.3f | mean %.3f"
              % (st.median(pvals), sum(pvals) / len(pvals)))
        print("   beats the parent    %d / %d queries%s"
              % (beat, len(pvals), "   <-- BELOW THE NULL" if beat * 2 < len(pvals) else ""))
    print()


if __name__ == "__main__":
    main()
