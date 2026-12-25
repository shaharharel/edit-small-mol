"""Scoring-path provenance, shared by every end-to-end runner.

WHY THIS IS ONE FUNCTION AND NOT A BLOCK IN EACH RUNNER

The measurement was written inside the LM runner first. The rules runner then shipped a stream
scored at a later commit with **no** identity block at all, so the archive carried a stream whose
comparability could not be established -- not because anyone decided it was fine, but because the
code that establishes it lived in a different file. A provenance measurement duplicated per runner
is a provenance measurement that exists for whichever runner was touched most recently.

WHAT IT MEASURES, AND THE DISTINCTION IT PRESERVES

A stream scored after the commit of record is not automatically incomparable: what matters is
whether the code that produced the numbers moved, not the commit label. So this diffs the scoring
path and records the result -- including, when it is non-empty, which files moved. It deliberately
does NOT narrow the compared path list to make a diff disappear; a check weakened to obtain a pass
has stopped being a check.

It also records whether the moved code is REACHABLE from this stream. `scoring/cascade.py` is
imported by cli.py but reached only through T5, which is gated on a `mol1` block. A baseline
stream carries none, so a cascade-only diff cannot have touched its numbers. That is recorded as
the evidence which establishes it (the absent gate, the absent table), never as a reassurance.
"""
from __future__ import annotations

import os
import subprocess
from typing import Dict, List, Optional

#: The files whose contents decide a scored number. Kept explicit so that widening or narrowing
#: it is a visible edit rather than a side effect of moving code between modules.
SCORING_PATH = (
    "src/covalentformer_eval/cli.py",
    "src/covalentformer_eval/io",
    "src/covalentformer_eval/report",
    "src/covalentformer_eval/scoring",
    "src/covalentformer_eval/generation",
    "src/covalentformer_eval/references",
    "src/covalentformer_eval/molkey.py",
)


def scoring_path_identity(repo: str, commit_of_record: str, scored_at: str,
                          manifest: Optional[dict] = None) -> Dict[str, object]:
    """Measure the scoring path against `commit_of_record`; never assert it."""
    try:
        diff = subprocess.run(
            ["git", "diff", "--stat", "%s..HEAD" % commit_of_record, "--"] + list(SCORING_PATH),
            cwd=repo, capture_output=True, text=True).stdout.strip()
    except Exception as exc:                                             # noqa: BLE001
        diff = "COULD NOT MEASURE: %s" % exc

    moved: List[str] = [ln.split("|")[0].strip() for ln in (diff or "").splitlines() if "|" in ln]
    mol1 = (manifest or {}).get("mol1")
    unreachable = None
    if moved and all(f.endswith("cascade.py") for f in moved):
        unreachable = {
            "cascade_reachable_for_this_stream": bool(mol1),
            "why": ("scoring/cascade.py is reached only via T5, which cli.py gates on a `mol1` "
                    "block (`if mol1 in (None, [], {}): return [], [], []`). This manifest "
                    "carries mol1=%r and produces no T5 table, so no cascade code runs for this "
                    "stream." % (mol1,)),
        }

    identical = diff == ""
    if identical:
        meaning = ("Scored by a byte-identical scoring path, so the figures are comparable with "
                   "the streams scored at the commit of record despite any difference in commit "
                   "label.")
    elif unreachable is not None and not mol1:
        meaning = ("The compared scoring path moved ONLY in %s, which this stream never executes "
                   "(no mol1 block, so T5 and the cascade are unreachable). Comparability holds "
                   "but rests on that reachability evidence, which is weaker than a "
                   "byte-identical path." % ", ".join(moved))
    else:
        meaning = ("THE SCORING PATH MOVED in code this stream may execute (%s). These figures "
                   "are NOT directly comparable with the streams scored at the commit of record."
                   % (", ".join(moved) or "see git_diff_stat"))

    return {"commit_of_record": commit_of_record, "scored_at": scored_at,
            "paths_compared": list(SCORING_PATH), "git_diff_stat": diff or "",
            "files_that_moved": moved, "executed_path_unaffected": unreachable,
            "identical": identical, "what_this_means": meaning}


def generator_record(repo: str, script_path: str) -> Dict[str, object]:
    """Identify the script that produced a stream, and whether the repository still has it.

    WHY THIS IS MANDATORY AND NOT A SWEEP

    `run_end_to_end_rules.py` produced `e2e_rules` -- the evidence of record for frequent_edit 8
    and random_edit 4 -- and was never tracked by git. A sweep for "untracked generators named in
    shipped manifests" returns ZERO, because no manifest named it: the population excludes the
    defect by construction, and the pass is vacuous. The archive verifies its own contents and
    says nothing about whether the thing that made them still exists.

    So the link is a REQUIRED field written by the producer, which cannot be absent without a
    check noticing, rather than a scan over whatever happens to be mentioned.

    `tracked` is measured with `git ls-files --error-unmatch` at generation time, because it
    cannot be measured later from inside an extracted archive, and a field that can only be
    checked where the problem does not occur is not a check.
    """
    rel = os.path.relpath(os.path.abspath(script_path), repo)
    tracked = None
    try:
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel],
                                 cwd=repo, capture_output=True, text=True).returncode == 0
    except Exception:                                                    # noqa: BLE001
        tracked = None
    digest = None
    try:
        import hashlib
        with open(os.path.join(repo, rel), "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()
    except Exception:                                                    # noqa: BLE001
        digest = None
    return {
        "path": rel,
        "tracked_in_git_at_generation_time": tracked,
        "sha256": digest,
        "why_recorded": ("Links this artifact to the code that produced it. Recorded by the "
                         "producer because an archive cannot measure trackedness from inside "
                         "itself, and a generator no manifest names is invisible to any sweep."),
    }
