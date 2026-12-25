"""Build a REDUCED rule-baseline transform vocabulary, fast enough to answer the yield question.

WHY A REDUCED VOCABULARY EXISTS AT ALL. The full build over the 79,502 structural pairs is not
slow, it is infeasible: the MCS costs a measured 9.4 s/pair on this corpus, which is 8.6 days in one
process. ``build_dev_vocabulary.py`` was started and had consumed 90 minutes of CPU without
finishing when this was written, and it would not have finished. The applicability question it was
blocking -- whether 12-15 no-match outcomes per 20 attempts are a vocabulary-coverage fact or an
implementation fault -- does not need the whole corpus to answer. It needs a vocabulary built by
the same code from the same partition, large enough that a healthy method would find matches.

WHAT 'REDUCED' COSTS, STATED SO IT CANNOT BE FORGOTTEN. A vocabulary mined from a sample of pairs
has strictly fewer transforms than one mined from all of them, so the applicability it measures is
a LOWER BOUND on the full vocabulary's. That direction is the safe one for the question being
asked: if applicability is healthy on the reduced vocabulary it is healthier on the full one, and
an implementation fault that shows up here shows up there. It is NOT safe for any claim about the
baselines' scored performance, and the provenance partition name says so, in the file, where a
later reader will trip over it.

EXCLUSION. Held-out membership comes from ``baselines.exclusions``, which excludes the FGFR4
programme's whole connected component rather than one document id. See that module for why a
document id is not enough.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/baselines/vocab_dev_reduced.json")
    ap.add_argument("--n-pairs", type=int, default=6000,
                    help="Pairs sampled from the development partition. 0 means all of them, "
                         "which at 9.4 s/pair is 8.6 days single-process.")
    ap.add_argument("--n-jobs", type=int, default=13)
    ap.add_argument("--mcs-timeout", type=int, default=8)
    ap.add_argument("--min-papers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261224)
    a = ap.parse_args()

    from covalentformer_eval.adapters.v93_reference import V93Reference, as_bool
    from covalentformer_eval.baselines import exclusions as ex
    from covalentformer_eval.baselines import mine_transforms

    ref = V93Reference()
    pairs = ref.pairs

    excl = ex.fgfr4_exclusion(ref)
    print("exclusion:", json.dumps(excl.counts))

    sub = pairs
    if "use_structural" in sub.columns:
        sub = sub[as_bool(sub["use_structural"])]
    n_structural = len(sub)

    # Dropped by PAIR UID as well as by paper: a pair can sit in the held-out component through its
    # molecules while its own paper is not excluded. Dropping only by paper would leave exactly
    # those pairs in, which is the hole the document filter had.
    keep = ~(sub["pair_uid"].astype(str).isin(excl.pair_uids)
             | sub["paper_id"].astype(str).isin(excl.papers))
    sub = sub[keep]
    n_after_exclusion = len(sub)

    sub = sub.dropna(subset=["parent_smiles", "product_smiles"])
    n_with_structures = len(sub)

    if a.n_pairs and a.n_pairs < len(sub):
        sub = sub.sample(a.n_pairs, random_state=a.seed)

    rows = [{"parent_smiles": r.parent_smiles, "product_smiles": r.product_smiles,
             "paper_id": str(r.paper_id)}
            for r in sub[["parent_smiles", "product_smiles", "paper_id"]].itertuples(index=False)]

    # The prefix states whether the build SAMPLED or took the whole development partition. It was
    # unconditionally "REDUCED_", which mislabels a complete build: `--n-pairs 0` mines every
    # eligible pair, and a reader who discounts a complete vocabulary as reduced throws away a
    # valid number. The artifact built on 2026-12-24 (fingerprint 1cdbfe4bed5aca67, 9,268
    # transforms) carries the old `REDUCED_dev_allpairs_...` label and IS complete -- "allpairs"
    # in that string is the authoritative part.
    scope = "FULL" if not a.n_pairs else "REDUCED"
    partition = (f"{scope}_dev_{a.n_pairs or 'all'}pairs_seed{a.seed}_"
                 "gpt3k_structural_fgfr4component_excluded")
    t0 = time.time()
    vocab = mine_transforms.mine(
        rows,
        partition=partition,
        excluded_papers=set(excl.papers),
        excluded_components=["fgfr4_programme_connected_component"],
        min_papers=a.min_papers,
        n_jobs=a.n_jobs,
        mcs_timeout_s=a.mcs_timeout,
    )
    elapsed = time.time() - t0

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    vocab.to_json(a.out)

    p = vocab.provenance
    report = {
        "out": a.out,
        "transforms": len(vocab),
        "fingerprint": p.fingerprint(),
        "partition": p.partition,
        "is_frozen": p.is_frozen,
        "elapsed_s": round(elapsed, 1),
        "s_per_pair": round(elapsed / max(1, len(rows)), 3),
        "funnel": {
            "pairs_total": int(len(pairs)),
            "use_structural": n_structural,
            "after_component_exclusion": n_after_exclusion,
            "with_structures": n_with_structures,
            "sampled": len(rows),
        },
        "pairs_considered": p.n_pairs_considered,
        "papers": p.n_papers,
        "rejected": {
            "unparseable": p.n_pairs_unparseable,
            "identity_transform": p.n_pairs_identity_transform,
            "addition_at_matched_atom": p.n_pairs_addition_at_matched_atom,
            "no_single_region": p.n_pairs_no_single_region,
            "mcs_timeout": p.n_pairs_mcs_timeout,
            "fragment_too_large": p.n_pairs_fragment_too_large,
        },
        "exclusion": excl.as_dict(),
        "caveat": (("REDUCED vocabulary. Applicability measured against it is a LOWER BOUND on the "
                    "full vocabulary's. Not valid for any claim about scored baseline performance."
                    if a.n_pairs else
                    "FULL development partition: every eligible pair was mined, so applicability is "
                    "not a lower bound. Still PROVISIONAL -- provenance.is_frozen is False, so not "
                    "valid for any claim about scored baseline performance.")),
    }
    with open(a.out.replace(".json", ".report.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
