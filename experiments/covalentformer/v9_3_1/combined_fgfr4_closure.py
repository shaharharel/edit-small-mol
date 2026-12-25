#!/usr/bin/env python
"""FGFR4 exclusion closure over the COMBINED corpus (production reference + Claude cohort).

WHY: the closure was measured on the GPT-side production reference alone -- 4 papers, 99
molecules, 108 of 91,073 pairs, fixpoint in one round. The Claude cohort adds 66,395 pair_changes
over its own papers, and a molecule of the held-out programme reached through a Claude-arm pair is
just as much a leak as one reached through a GPT-arm pair. An exclusion applied to one arm and not
the other does not exclude anything.

SCOPE AND PINNING. The Claude tables are owned by the d5k-ingest workstream and were still being
written; this script reads the PINNED SNAPSHOT at data/v93_d5k/claude_snapshot and verifies its
recorded sha256 before using it. A number from a moving table is not a measurement, so a hash
mismatch is a hard stop rather than a warning.

Usage:
    PYTHONPATH=src python experiments/covalentformer/v9_3_1/combined_fgfr4_closure.py \
        --out data/baselines/FGFR4_CLOSURE_COMBINED.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SNAPSHOT = os.path.join(REPO, "data", "v93_d5k", "claude_snapshot")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       cwd=REPO).strip()
    except Exception:
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/baselines/FGFR4_CLOSURE_COMBINED.json")
    ap.add_argument("--snapshot", default=SNAPSHOT)
    a = ap.parse_args()

    import pandas as pd
    from covalentformer_eval.adapters.v93_reference import V93Reference
    from covalentformer_eval.baselines import exclusions as ex

    # ---- verify the snapshot before reading a single row from it.
    meta_path = os.path.join(a.snapshot, "SNAPSHOT.json")
    if not os.path.exists(meta_path):
        print(f"BLOCKED: no SNAPSHOT.json at {a.snapshot}; refusing to read unpinned tables")
        return 2
    meta = json.load(open(meta_path))
    for name, rec in meta["files"].items():
        p = os.path.join(a.snapshot, name)
        got = _sha256(p)
        if got != rec["sha256"]:
            print(f"BLOCKED: {name} sha256 {got[:16]} != pinned {rec['sha256'][:16]}. The tables "
                  "moved under the snapshot; re-take it rather than measuring a moving target.")
            return 2
    print(f"snapshot verified, taken {meta['taken']}")

    ref = V93Reference()
    gpt_pairs, gpt_out = ref.pairs, ref.outcomes
    cl_pairs = pd.read_csv(os.path.join(a.snapshot, "pairs.csv"), low_memory=False)
    cl_out = pd.read_csv(os.path.join(a.snapshot, "outcomes.csv"), low_memory=False)
    print(f"production reference : {len(gpt_pairs):>7,} pairs / "
          f"{gpt_pairs['paper_id'].astype(str).nunique():,} papers")
    print(f"claude snapshot      : {len(cl_pairs):>7,} pairs / "
          f"{cl_pairs['paper_id'].astype(str).nunique():,} papers")

    # ---- the three closures. Each is run to FIXPOINT by build_exclusion itself.
    results = {}
    _mols = {}
    for label, pairs, outcomes in (
            ("production_only", gpt_pairs, gpt_out),
            ("claude_only", cl_pairs, cl_out),
            ("combined", pd.concat([gpt_pairs, cl_pairs], ignore_index=True, sort=False),
             pd.concat([gpt_out, cl_out], ignore_index=True, sort=False)),
    ):
        e = ex.build_exclusion(
            pairs, outcomes,
            seed_papers=ex.FGFR4_PILOT["documents"],
            target_names=ex.FGFR4_PILOT["target_names"],
            compound_ids=ex.FGFR4_PILOT["compound_ids"],
        )
        d = e.as_dict()
        d["corpus_pairs"] = int(len(pairs))
        d["corpus_papers"] = int(pairs["paper_id"].astype(str).nunique())
        results[label] = d
        _mols[label] = sorted(e.molecules)
        print(f"\n[{label}]")
        n_pairs = d.get("n_pair_uids") or 0
        print(f"  papers excluded   : {len(d.get('papers') or [])}")
        print(f"  molecules excluded: {d.get('n_molecules')}")
        print(f"  scaffolds         : {d.get('n_scaffolds')}")
        print(f"  pairs excluded    : {n_pairs} of {len(pairs):,} "
              f"({100.0 * n_pairs / max(len(pairs), 1):.3f}%)")

    # ---- the question that motivated this: does the Claude arm WIDEN the component?
    p_only = set(results["production_only"].get("papers") or [])
    comb = set(results["combined"].get("papers") or [])
    m_only = set(_mols["production_only"])
    m_comb = set(_mols["combined"])
    new_papers, new_mols = sorted(comb - p_only), sorted(m_comb - m_only)
    print("\n=== DOES THE CLAUDE ARM WIDEN THE HELD-OUT COMPONENT? ===")
    print(f"  papers    : {len(p_only)} -> {len(comb)}   (+{len(new_papers)})")
    print(f"  molecules : {len(m_only)} -> {len(m_comb)}   (+{len(new_mols)})")
    if new_papers:
        print(f"  NEW PAPERS: {new_papers[:20]}")
    if new_mols:
        print(f"  {len(new_mols)} new molecules, e.g. {new_mols[:3]}")
    if not new_papers and not new_mols:
        print("  NO WIDENING. The Claude arm reaches no publication or molecule the production "
              "arm did not already reach, so the existing exclusion list is already sufficient "
              "for the combined corpus.")

    payload = {
        "generated": __import__("datetime").datetime.now().astimezone().isoformat(),
        "git_rev": _git_rev(),
        "snapshot": meta,
        "closures": results,
        "widening": {
            "new_papers": new_papers,
            "n_new_molecules": len(new_mols),
            "new_molecules_sample": new_mols[:50],
            "papers_before": len(p_only), "papers_after": len(comb),
            "molecules_before": len(m_only), "molecules_after": len(m_comb),
        },
        "caveat": (
            "Scoped to the pinned Claude snapshot; d5k-ingest owns those tables and was still "
            "writing them. Re-run against the final tables before any freeze."),
    }
    os.makedirs(os.path.dirname(os.path.join(REPO, a.out)) or ".", exist_ok=True)
    with open(os.path.join(REPO, a.out), "w") as fh:
        json.dump(payload, fh, indent=2, default=str)
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
