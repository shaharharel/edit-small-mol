"""Scaffold Hit@K, documented exactly, and split into the four strata that make it readable.

THE IMPLEMENTATION, STATED IN FULL -- the policy is part of the result:

    scaffold(x)  = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(MolFromSmiles(x)))
                   Bemis-Murcko. STEREOCHEMISTRY IS PRESERVED, because MolToSmiles writes it.
                   A molecule that does not parse yields None and is COUNTED as unparseable,
                   never silently skipped. A ring-free molecule yields the EMPTY string, which
                   is a real Murcko answer and is kept distinct from None.
    fingerprint  = Morgan r=2, 2048 bits, chirality ON   (only for similarity, never for scaffolds)
    Scaffold Hit@K(q) = scaffold(generated[:K]) intersects scaffold(references(q)), nonempty.

**The two policies deliberately disagree on stereo**: MolToSmiles preserves it while the
fingerprint is explicit about it. That mismatch produced the 102-vs-97 scaffold discrepancy and
is recorded rather than reconciled. This matters here more than anywhere: an undeclared
fingerprint once REVERSED a stratified conclusion rather than moving a decimal.

THE FOUR STRATA, and why the third exists:

  1 retaining   references that KEEP the parent's scaffold
  2 changing    references that CHANGE it
  3 TRIVIAL-PASS  queries where the PARENT's own scaffold already satisfies recovery.
                  **This is the scaffold analogue of the parent null.** On these queries an arm
                  scores by returning anything built on the input scaffold -- including the input.
                  Without this stratum the column flatters conservative arms, exactly as a MaxTan
                  median flatters an arm that hands back its parent.
  4 novel       recovery of a reference scaffold that is NOT the parent's -- the only stratum
                  where a hit cannot be earned by conservatism.

Strata with fewer than MIN_QUERIES queries print counts and `too_thin_to_compare`, never a rate.
"""
from __future__ import annotations
import argparse, collections, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))
from rdkit import Chem, RDLogger                                      # noqa: E402
from rdkit.Chem.Scaffolds import MurckoScaffold                       # noqa: E402
RDLogger.DisableLog("rdApp.*")

KS = (1, 5, 10, 25, 50)
MIN_QUERIES = 6
FP_POLICY = "Morgan r=2, 2048 bits, chirality ON (similarity only, never scaffolds)"
SCAFFOLD_POLICY = ("Bemis-Murcko via MolToSmiles(GetScaffoldForMol(...)); "
                   "stereochemistry PRESERVED; ring-free -> EMPTY STRING, unparseable -> None")


def canon(s):
    m = Chem.MolFromSmiles(str(s)) if s else None
    return Chem.MolToSmiles(m) if m else None


def scaffold(s):
    """None means UNPARSEABLE. '' means ring-free, which is a real Murcko answer."""
    m = Chem.MolFromSmiles(str(s)) if s else None
    if m is None:
        return None
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception:                                                 # noqa: BLE001
        return None


def load_stream(path):
    """`path` may carry an explicit arm selector as path#method_id. A JSONL holding more than
    one method_id is REFUSED rather than merged: e1dev_rules/predictions.jsonl holds
    frequent_edit and random_edit concatenated (100 attempts/query), and merging them reports
    a stream that is neither arm under one arm's name."""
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
            raise SystemExit("no rows with method_id=%r in %s; present %s"
                             % (method_id, path, sorted(present)))
    elif len(present) > 1:
        raise SystemExit("REFUSED: %s holds %d arms %s; pass path#method_id."
                         % (path, len(present), sorted(present)))
    for r in rows:
        out[r["query_id"]].append(canon(r.get("product_smiles_raw") or r.get("product_smiles")))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--panel-name", required=True)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--inputs", default="",
                    help="parent source when the panel lacks parent_smiles (E1Dev keeps "
                         "parents in its INPUTS file, E2Dev carries them in scoring). "
                         "Required rather than defaulted: guessing the parent is how a "
                         "scaffold stratum silently becomes a different stratum.")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    panel = json.load(open(a.panel))
    if a.inputs:
        pin = {r["join_keys"]["query_id"]: r["inputs"].get("parent_smiles")
               for r in json.load(open(a.inputs))}
        missing = [q for q in panel if q not in pin]
        if missing:
            raise SystemExit("inputs file covers %d of %d panel queries; refusing rather than "
                             "scoring a stratum with guessed parents (missing e.g. %s)"
                             % (len(panel) - len(missing), len(panel), missing[:3]))
        for q in panel:
            panel[q] = dict(panel[q]); panel[q]["parent_smiles"] = pin[q]
    absent = [q for q in panel if not panel[q].get("parent_smiles")]
    if absent:
        raise SystemExit("no parent_smiles for %d queries; pass --inputs. A scaffold stratum "
                         "without the parent is not the stratum it claims to be." % len(absent))
    pscaf, rscaf, unparseable = {}, {}, collections.Counter()
    for q, v in panel.items():
        ps = scaffold(v["parent_smiles"])
        pscaf[q] = ps
        if ps is None:
            unparseable["parent"] += 1
        s = set()
        for r in v["direct"]:
            x = scaffold(r)
            if x is None:
                unparseable["reference"] += 1
            else:
                s.add(x)
        rscaf[q] = s

    # strata membership
    trivial = [q for q in panel if pscaf[q] is not None and pscaf[q] in rscaf[q]]
    retaining = trivial                      # a reference keeping the parent scaffold IS the pass case
    changing = [q for q in panel if pscaf[q] is not None and rscaf[q] and pscaf[q] not in rscaf[q]]
    novel_targets = {q: (rscaf[q] - {pscaf[q]}) for q in panel}
    novel = [q for q in panel if novel_targets[q]]

    print("=== %s: Scaffold Hit@K strata ===" % a.panel_name)
    print("   fingerprint : %s" % FP_POLICY)
    print("   scaffold    : %s" % SCAFFOLD_POLICY)
    print("   NOTE: the two policies disagree on stereo BY DESIGN (the 102-vs-97 discrepancy)")
    print("   unparseable: parents %d, references %d (counted, not skipped)"
          % (unparseable["parent"], unparseable["reference"]))
    print()
    print("   strata, n_queries of %d:" % len(panel))
    print("      retaining / TRIVIAL-PASS (parent scaffold already satisfies)  %d" % len(trivial))
    print("      changing  (no reference keeps the parent scaffold)            %d" % len(changing))
    print("      novel     (>=1 reference scaffold that is NOT the parent's)   %d" % len(novel))
    print("      ring-free parents (Murcko empty string, kept distinct from None): %d"
          % sum(1 for q in panel if pscaf[q] == ""))
    print()

    doc = {"panel": a.panel_name, "n_queries": len(panel),
           "fingerprint_policy": FP_POLICY, "scaffold_policy": SCAFFOLD_POLICY,
           "policy_mismatch_note": "MolToSmiles preserves stereo; the fingerprint is explicit",
           "unparseable": dict(unparseable),
           "strata_sizes": {"trivial_pass_retaining": len(trivial), "changing": len(changing),
                            "novel": len(novel)},
           "trivial_pass_meaning": ("the scaffold analogue of the parent null: on these queries "
                                    "an arm scores by returning anything on the input scaffold, "
                                    "the input included"),
           "arms": {}}

    hdr = "   %-16s %-6s %-14s %-14s %-14s %s" % ("arm", "K", "ALL", "trivial-pass",
                                                  "changing", "NOVEL (earned)")
    print(hdr); print("   " + "-" * (len(hdr) - 3))
    for spec in a.arm:
        label, path = spec.split("=", 1)
        if not os.path.exists(path.rsplit("#", 1)[0]):
            print("   %-16s MISSING STREAM" % label)
            doc["arms"][label] = {"cell_status": "INCOMPLETE", "reason": "stream absent"}
            continue
        stream = load_stream(path)
        common = [q for q in panel if q in stream]
        # See paper_level_recovery: a K above the generated budget repeats the budget's own
        # molecules and must not be printed as a measurement.
        budget = min(len(v) for v in stream.values()) if stream else 0
        arm = {"cell_status": "MEASURED", "n_scored": len(common), "k": {},
               "generated_budget": budget}
        for K in KS:
            if K > budget:
                arm["k"][K] = {"cell_status": "UNAVAILABLE",
                               "reason": "budget is K=%d; K=%d was never generated" % (budget, K)}
                print("   %-16s K=%-4d %s"
                      % (label, K, "UNAVAILABLE: budget is K=%d, not sliced up" % budget))
                continue
            def hits(qs, target):
                h = 0
                for q in qs:
                    if q not in stream:
                        continue
                    gs = {x for x in (scaffold(g) for g in stream[q][:K]) if x is not None}
                    if target(q) & gs:
                        h += 1
                return h
            n_in = lambda qs: sum(1 for q in qs if q in stream)                # noqa: E731
            all_h = hits(common, lambda q: rscaf[q])
            tr_h = hits(trivial, lambda q: rscaf[q])
            ch_h = hits(changing, lambda q: rscaf[q])
            nv_h = hits(novel, lambda q: novel_targets[q])
            def cell(h, qs):
                n = n_in(qs)
                return ("%d/%d" % (h, n)) if n >= MIN_QUERIES else ("%d/%d THIN" % (h, n))
            arm["k"][K] = {"all": [all_h, len(common)],
                           "trivial_pass": [tr_h, n_in(trivial)],
                           "changing": [ch_h, n_in(changing)],
                           "novel": [nv_h, n_in(novel)]}
            print("   %-16s K=%-4d %-14s %-14s %-14s %s"
                  % (label, K, "%d/%d" % (all_h, len(common)), cell(tr_h, trivial),
                     cell(ch_h, changing), cell(nv_h, novel)))
        doc["arms"][label] = arm
        print()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(doc, open(a.out, "w"), indent=1)
    print("   TRIVIAL-PASS is the scaffold analogue of the parent null: a hit there can be")
    print("   earned by returning the input. NOVEL is the only stratum where it cannot.")
    print("   wrote %s" % a.out)


if __name__ == "__main__":
    main()
