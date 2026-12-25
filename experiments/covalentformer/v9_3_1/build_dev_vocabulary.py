"""Build the rule-baseline transform vocabulary from the PROVISIONAL development partition.

WHY PROVISIONAL. Final train/validation/test membership is deliberately not frozen until the
current extraction campaign completes, so this vocabulary carries a provenance record naming the
partition it came from and must be rebuilt when membership freezes. A vocabulary built from the
wrong partition is indistinguishable from a correct one once the file is on disk, which is why the
provenance travels inside the JSON rather than in a README.

WHAT IS EXCLUDED, AND WHY EXCLUSION HAPPENS BEFORE MINING. Reserved papers are dropped by the miner
itself, not filtered from the result: a reserved programme must never contribute a transform, and
post-hoc filtering leaves its transforms in any cached intermediate. The pilot programme is
excluded because a baseline that has mined a transform from the very paper it is asked to recover
is being handed the answer -- which would make the weakest baseline in the table look like the
strongest, for the wrong reason.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))

#: SUPERSEDED 2026-12-24 -- DO NOT USE THIS SET AS THE EXCLUSION.
#:
#: This single-document filter was MEASURED INSUFFICIENT. Excluding only doc_124539 leaves
#: 79 FGFR4 pairs available for mining across three sister papers -- doc_124682 (16 pairs),
#: doc_127217 (45) and doc_128958 (18) -- each of which names FGFR4 in its own endpoint text.
#: Document filter: 1 paper / 29 pairs. Connected component: 4 papers / 108 pairs.
#:
#: Any vocabulary built with the single-document filter is compromised and must be rebuilt.
#: Use `covalentformer_eval.baselines.exclusions.fgfr4_exclusion(reference)` instead, which
#: resolves the whole programme by target naming rather than by document id.
RESERVED_PAPERS_SUPERSEDED = {
    "doc_124539",  # FGFR4 / compound 7 -- the proposed first covalent programme
}



def _held_out_papers(reference) -> set:
    """The held-out programme's FULL paper set, resolved by target naming, not by document id.

    The single-document filter this script originally used was measured insufficient: it left
    79 FGFR4 pairs across three sister papers available for mining. Resolving the programme is
    the only safe version, so this refuses to fall back to a hardcoded set -- a vocabulary that
    silently mined the held-out programme is worse than no vocabulary.
    """
    from covalentformer_eval.baselines.exclusions import fgfr4_exclusion

    ex = fgfr4_exclusion(reference)
    papers = set(getattr(ex, "papers", ()) or ())
    if not papers:
        raise SystemExit(
            "refusing to build: fgfr4_exclusion resolved no papers. A vocabulary built without "
            "the held-out programme excluded would leak it into every rule baseline."
        )
    if "doc_124539" not in papers:
        raise SystemExit(
            f"refusing to build: resolved exclusion {sorted(papers)} does not contain doc_124539, "
            "the pilot document itself."
        )
    return papers


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/baselines/vocab_dev.json")
    ap.add_argument("--min-papers", type=int, default=1,
                    help="Minimum DISTINCT supporting papers for a transform to enter the vocabulary.")
    ap.add_argument("--from-jsonl", default=None,
                    help="mine from a matched-core JSONL (parent_smiles/product/paper_id) "
                         "instead of the reference pairs table. REQUIRED for a benchmark "
                         "vocabulary: the controls must see exactly the rows the arms train "
                         "on, and the reference pairs table is a different, much larger "
                         "population whose counts would all still reconcile.")
    ap.add_argument("--split-assignment", default=None,
                    help="SPLIT_ASSIGNMENT.json. With --only-split, every paper NOT explicitly "
                         "assigned to that split is excluded from mining.")
    ap.add_argument("--only-split", default=None,
                    help="build from this split alone, e.g. 'train'. Required for any benchmark "
                         "vocabulary: a rule control mined over the evaluation papers has seen "
                         "their transforms, and its Hit@k is then a measure of that exposure.")
    a = ap.parse_args()
    if bool(a.only_split) != bool(a.split_assignment):
        raise SystemExit("--only-split and --split-assignment must be given together: a split "
                         "name with no table silently restricts nothing.")

    from covalentformer_eval.adapters.v93_reference import V93Reference
    from covalentformer_eval.baselines import mine_transforms

    ref = V93Reference()
    pairs = ref.pairs
    cols = set(pairs.columns)

    def pick(*names):
        for n in names:
            if n in cols:
                return n
        return None

    c_par = pick("before_smiles", "parent_smiles", "mol_before", "smiles_before")
    c_pro = pick("after_smiles", "product_smiles", "mol_after", "smiles_after")
    c_pid = pick("paper_id", "doc_id")
    if not (c_par and c_pro and c_pid):
        raise SystemExit(f"missing columns; have {sorted(cols)[:40]}")

    # use_* flags mark the curated views. Mining from structural-usable rows keeps the vocabulary to
    # pairs whose structures were judged sound, rather than every row that merely parsed.
    sub = pairs
    if "use_structural" in cols:
        flag = sub["use_structural"].astype(str).str.lower().isin(("1", "true", "yes"))
        sub = sub[flag]

    rows = ({"parent_smiles": r[c_par], "product_smiles": r[c_pro], "paper_id": r[c_pid]}
            for _, r in sub[[c_par, c_pro, c_pid]].dropna().iterrows())
    source_note = "V93Reference().pairs (reference pairs table, structural view)"

    if a.from_jsonl:
        import hashlib

        raw = open(a.from_jsonl, "rb").read()
        src_sha = hashlib.sha256(raw).hexdigest()
        jrows = [json.loads(ln) for ln in raw.decode().splitlines() if ln.strip()]
        parts = sorted({str(r.get("partition")) for r in jrows})
        jpapers = sorted({str(r.get("paper_id")) for r in jrows})
        rows = [{"parent_smiles": r["parent_smiles"], "product_smiles": r["product"],
                 "paper_id": r["paper_id"]}
                for r in jrows if r.get("parent_smiles") and r.get("product")]
        source_note = ("%s (%d rows, sha256 %s, partitions %s, %d papers)"
                       % (a.from_jsonl, len(jrows), src_sha[:16], parts, len(jpapers)))
        # The partition label travels INSIDE the vocabulary json. This source was nearly wrong
        # twice -- a superseded panel, and the reference pairs table instead of the matched-core
        # slice -- and both times every count would still have reconciled. An artifact that can
        # be mis-sourced invisibly has to name its source where it cannot be separated from it.
        _src_tag = "_src_%s_%s" % (os.path.basename(a.from_jsonl).replace(".jsonl", ""),
                                   src_sha[:16])
        print("mining from " + source_note, flush=True)
        # `sub` was the reference table; the paper universe for any split restriction is now
        # this file's, not that one's.
        present_override = set(jpapers)
    else:
        present_override = None
        _src_tag = ""

    excluded = set(_held_out_papers(ref))
    split_note = "no split restriction: mined over every paper in the structural view"
    if a.only_split:
        assign = json.load(open(a.split_assignment))["assignment"]
        present = (present_override if present_override is not None
                   else {str(r) for r in sub[c_pid].dropna().unique()})
        # EXCLUDE WHAT IS NOT EXPLICITLY THE CHOSEN SPLIT, rather than excluding the splits we
        # happen to know about. A paper missing from the assignment table is not evidence that
        # it is training data, and treating "unlabelled" as "safe to mine" is the same
        # absence-as-determination that scores a broken join as zero.
        keep = {p for p in present if assign.get(p) == a.only_split}
        excluded |= (present - keep)
        split_note = ("restricted to split=%r from %s: %d of %d papers in the structural view "
                      "are explicitly that split; the other %d are excluded, including any the "
                      "table does not mention" % (a.only_split, a.split_assignment, len(keep),
                                                  len(present), len(present) - len(keep)))
        print(split_note, flush=True)

    vocab = mine_transforms.mine(
        rows,
        partition=("TRAIN_ONLY_%s_seed_from_assignment_structural_fgfr4component_excluded"
                   % a.only_split + _src_tag) if a.only_split else
                  "PROVISIONAL_dev_2026-12-24_gpt3k_structural",
        excluded_papers=excluded,
        excluded_components=["fgfr4_pilot_doc_124539"],
        min_papers=a.min_papers,
    )
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    vocab.to_json(a.out)

    p = vocab.provenance
    report = {
        "out": a.out,
        "transforms": len(vocab),
        "fingerprint": p.fingerprint(),
        "pairs_considered": p.n_pairs_considered,
        "papers": p.n_papers,
        "rejected": {
            "unparseable": p.n_pairs_unparseable,
            "identity_transform": p.n_pairs_identity_transform,
            "addition_at_matched_atom": p.n_pairs_addition_at_matched_atom,
            "no_single_region": p.n_pairs_no_single_region,
            "fragment_too_large": p.n_pairs_fragment_too_large,
        },
        "excluded_papers_held_out": sorted(_held_out_papers(ref)),
        "n_excluded_total": len(excluded),
        "split_restriction": split_note,
        "source_table": source_note,
        "only_split": a.only_split,
        "exclusion_method": "connected_component_via_exclusions.fgfr4_exclusion"
                            + ("; plus every paper not explicitly in the chosen split"
                               if a.only_split else ""),
    }
    report_path = a.out.replace(".json", "") + ".report.json"
    with open(report_path, "w") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
    report["report_path"] = report_path
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
