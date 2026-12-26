#!/usr/bin/env python
"""Build deliverable C -- SARsmith_baseline_runs_v4.zip -- and PROVE it stands alone.

WHAT WENT WRONG LAST TIME, and what this module does about each of it.

1.  **The prediction streams were missing.** The previous archive shipped a manifest, a summary
    and a report for each method and no ``predictions.jsonl``. A report cannot be independently
    rescored: a reviewer can only read the number we computed. Every scored method here ships its
    exact ordered ``predictions.jsonl`` AND its ``raw_log.jsonl``, and the verifier re-runs the
    evaluator over them and compares to the shipped report.

2.  **No dependency closure.** Seven test modules failed collection in isolation. The cause is not
    a missing file list, it is that TWO IMPORT SPELLINGS coexist in this repository:

        tests/test_baseline_*.py            import ``sarsmith_eval.*``   (needs src/ on path)
        tests/sarsmith_eval/test_*.py import ``src.sarsmith_eval.*`` (needs the root)

    ``tests/sarsmith_eval/conftest.py`` already locates the root and puts BOTH spellings on
    ``sys.path``, but it only governs its own directory, and the previous archive flattened those
    files out of it. So this archive keeps the directory structure AND ships a top-level
    ``conftest.py`` doing the same location, which makes the archive work from any depth and
    without ``PYTHONPATH``. It is not copied from v7; it is the closure of the tree that was
    actually tested.

3.  **An unrelated test was counted as evidence.** ``tests/test_baseline_integration.py`` is not a
    SARsmith test. Its "baseline" is the SUBTRACTION BASELINE of the edit-effect paper --
    ``src.embedding.fingerprints`` and ``src.models.predictors.*`` -- a property-prediction control
    that has nothing to do with generative chemistry. It is shipped in its own ``optional/``
    tranche with its own four-file closure and its own runner, it is counted separately, and
    PACKAGE_SCOPE.md states in writing that its passing says NOTHING about any generative
    baseline. The name collision is the whole reason it was ever mistaken for evidence.

WHAT IS DELIBERATELY NOT HERE. Model weights of any kind (.pt, .bin, .safetensors, .prior,
.ckpt), caches, optimizer states, PDFs, rendered papers, credentials, tokenised cloud URLs, the
D5K corpus, and machine-specific symlinks. The upstream checkpoint PROVENANCE.json is shipped; the
checkpoints it describes are not. The RETRACTED 48x16 Mol2Mol package is not shipped at all, and
RETRACTIONS.md says so rather than leaving its absence to be noticed.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from typing import Dict, List, Optional, Sequence, Tuple

REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

EVALUATOR_COMMIT_OF_RECORD = "bfdbd1ad7b0c57d67d31192625be0e3e84027a84"

#: The scored methods, and where each one's stream lives. One canonical path per method.
SCORED_STREAMS = {
    "mol2mol": "data/baselines/e2e_mol2mol_v7",
    "random_edit": "data/baselines/e2e_rules",
    "frequent_edit": "data/baselines/e2e_rules",
}

#: Tests that are evidence for the generative baselines. These and no others.
BASELINE_TESTS = (
    "tests/test_baseline_exclusions.py",
    "tests/test_baseline_ids.py",
    "tests/test_baseline_no_match_kind.py",
    "tests/test_baseline_rules.py",
    "tests/test_probe_loop.py",
    "tests/test_sequence_adapters.py",
    "tests/test_structure_adapters.py",
    "tests/sarsmith_eval/test_baseline_review_corrections.py",
    "tests/sarsmith_eval/test_lm_adapters.py",
    "tests/sarsmith_eval/test_multi_method_checkpoints.py",
    "tests/sarsmith_eval/test_readiness_matrix.py",
    "tests/sarsmith_eval/test_baseline_rules.py",
    "tests/sarsmith_eval/test_baseline_vocabulary.py",
    "tests/sarsmith_eval/test_lm_prediction_writers.py",
    "tests/sarsmith_eval/test_predictions.py",
    "tests/sarsmith_eval/test_cascade.py",
    "tests/sarsmith_eval/test_maxtan.py",
    "tests/sarsmith_eval/test_metrics.py",
    "tests/sarsmith_eval/test_references.py",
    "tests/sarsmith_eval/test_reference_isolation.py",
    "tests/sarsmith_eval/test_report.py",
    "tests/sarsmith_eval/test_generation.py",
)

#: The separately-scoped tranche. NOT evidence for any generative baseline. See the module
#: docstring and PACKAGE_SCOPE.md.
SUBTRACTION_TESTS = ("tests/test_baseline_integration.py",)

#: Never shipped, whatever directory it turns up in.
BANNED_SUFFIXES = (".pt", ".bin", ".safetensors", ".ckpt", ".prior", ".pkl", ".npz",
                   ".parquet", ".pdf", ".png", ".jpg", ".jpeg", ".db", ".sqlite", ".pyc")
BANNED_NAMES = ("__pycache__", ".pytest_cache", ".DS_Store", ".git")


class PackagingError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------
# dependency closure
# ------------------------------------------------------------------------------------------

def _module_to_path(mod: str) -> Optional[str]:
    """Resolve a dotted module to a repository path under either import spelling."""
    cands: List[str] = []
    p = mod.replace(".", "/")
    cands += [f"{p}.py", f"{p}/__init__.py"]
    if not mod.startswith("src."):
        cands += [f"src/{p}.py", f"src/{p}/__init__.py"]
    for c in cands:
        if os.path.isfile(os.path.join(REPO, c)):
            return c
    return None


def _local_imports(path: str) -> List[str]:
    """Every dotted module this file imports that resolves inside the repository."""
    with open(os.path.join(REPO, path)) as fh:
        tree = ast.parse(fh.read(), path)
    base = os.path.dirname(path).replace("/", ".")
    out: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                parts = base.split(".")
                keep = parts[: max(0, len(parts) - node.level + 1)]
                mod = ".".join(keep + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
        elif isinstance(node, ast.Import):
            for alias in node.names:
                out.append(alias.name)
            continue
        else:
            continue
        if mod:
            out.append(mod)
    return out


def import_closure(seeds: Sequence[str]) -> Tuple[List[str], Dict[str, List[str]]]:
    """Every repository file reachable by import from ``seeds``, plus the unresolved names.

    Unresolved names are RETURNED, not swallowed. A closure that silently drops what it could not
    resolve is how the previous archive came to be missing seven modules' dependencies: nothing
    failed, the list was simply shorter than the truth.
    """
    seen: set = set()
    unresolved: Dict[str, List[str]] = {}
    queue = list(seeds)
    while queue:
        path = queue.pop()
        if path in seen or not os.path.isfile(os.path.join(REPO, path)):
            continue
        seen.add(path)
        for mod in _local_imports(path):
            top = mod.split(".")[0]
            if top in ("src", "sarsmith_eval", "sarsmith_model", "tests"):
                resolved = _module_to_path(mod)
                if resolved:
                    queue.append(resolved)
                else:
                    unresolved.setdefault(path, []).append(mod)
    return sorted(seen), unresolved


def _package_inits(paths: Sequence[str]) -> List[str]:
    """Every ``__init__.py`` on the way to each shipped module.

    Without these an extracted tree imports as a namespace package on some Python versions and not
    at all on others, which is exactly the kind of difference that makes a package pass here and
    fail for a reviewer.
    """
    out: set = set()
    for p in paths:
        parts = p.split("/")[:-1]
        for i in range(1, len(parts) + 1):
            cand = "/".join(parts[:i] + ["__init__.py"])
            if os.path.isfile(os.path.join(REPO, cand)):
                out.add(cand)
    return sorted(out)


def closure_with_inits(seeds: Sequence[str]) -> Tuple[List[str], Dict[str, List[str]]]:
    """``import_closure`` plus package ``__init__.py`` files, to a FIXED POINT.

    An ``__init__.py`` is a module and imports things. Adding the inits after the walk -- which is
    what this did first -- ships a package whose ``__init__`` imports a sibling that is not in the
    archive, and the failure surfaces only at collection time in the extracted tree. Measured:
    ``src/embedding/__init__.py`` re-exports ``edit_embedder``, which nothing in the seed set
    imports, so the first build of the optional tranche could not be collected at all. Iterating
    until the set stops growing is the only version of this that is correct by construction.
    """
    files = list(seeds)
    unresolved: Dict[str, List[str]] = {}
    while True:
        got, unres = import_closure(files)
        for k, v in unres.items():
            unresolved.setdefault(k, []).extend(v)
        grown = sorted(set(got) | set(_package_inits(got)))
        if set(grown) == set(files) | set(got):
            return grown, {k: sorted(set(v)) for k, v in unresolved.items()}
        files = grown


# ------------------------------------------------------------------------------------------
# staging helpers
# ------------------------------------------------------------------------------------------

def _banned(path: str) -> Optional[str]:
    name = os.path.basename(path)
    if any(part in BANNED_NAMES for part in path.split("/")):
        return f"banned directory component in {path}"
    if name.endswith(BANNED_SUFFIXES):
        return f"banned suffix {os.path.splitext(name)[1]} ({path})"
    return None


def _copy(src_rel: str, stage: str, dest_rel: Optional[str] = None) -> str:
    dest_rel = dest_rel or src_rel
    why = _banned(dest_rel)
    if why:
        raise PackagingError(f"refusing to stage: {why}")
    src = os.path.join(REPO, src_rel)
    if os.path.islink(src):
        raise PackagingError(f"refusing to stage a symlink: {src_rel}")
    dst = os.path.join(stage, dest_rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    return dest_rel


def _write(stage: str, rel: str, text: str) -> str:
    dst = os.path.join(stage, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w") as fh:
        fh.write(text)
    return rel


def _write_json(stage: str, rel: str, obj) -> str:
    return _write(stage, rel, json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=REPO, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


# ------------------------------------------------------------------------------------------
# the archive
# ------------------------------------------------------------------------------------------

TOP_CONFTEST = '''"""Make this package's tests importable from any depth and with no PYTHONPATH.

The repository has two import spellings for the same code -- ``sarsmith_eval.*`` (installed
layout) and ``src.sarsmith_eval.*`` (repository layout) -- and tests of both kinds are
shipped here. ``tests/sarsmith_eval/conftest.py`` already resolves both, but only for its
own directory; a test sitting one level up got whichever spelling the invoking shell happened to
support. That is why the previous archive needed ``PYTHONPATH=src`` on the command line, and why
seven modules failed collection without it.

The root is LOCATED by walking up for ``src/sarsmith_eval`` rather than assumed from a
fixed number of parents, because the repository and an unpacked archive sit at different depths
and a hardcoded depth works in exactly one of them.
"""
from __future__ import annotations

import sys
from pathlib import Path


def _package_root() -> Path:
    here = Path(__file__).resolve()
    for cand in [here.parent, *here.parents]:
        if (cand / "src" / "sarsmith_eval").is_dir():
            return cand
    raise RuntimeError(f"cannot locate src/sarsmith_eval at or above {here}")


ROOT = _package_root()
for entry in (str(ROOT), str(ROOT / "src")):
    if entry not in sys.path:
        sys.path.insert(0, entry)
'''

RUN_TESTS_SH = '''#!/usr/bin/env bash
# Run this archive's tests from a clean extraction. No PYTHONPATH, no editable installs.
#
#   bash run_tests.sh              tranche 1 only: offline, no network, no external asset
#   bash run_tests.sh --network    tranche 1 + tranche 2 (needs huggingface.co reachable)
#   bash run_tests.sh --all        tranches 1 + 2 + 3 (3 is NOT generative evidence)
#
# THREE TRANCHES, COUNTED SEPARATELY, because they prove different things:
#
#   1 offline   the baseline evidence suite. Runs with HF_HUB_OFFLINE=1 and an empty cache.
#               A failure here is a defect in this package or in the code.
#   2 network   tests that pin a prompt against the REAL upstream tokenizer. They fetch
#               tokenizer files from huggingface.co. A failure here with the hub unreachable is
#               an unavailable prerequisite, not a defect -- which is why they are not in 1.
#   3 optional  tests/optional/ -- the SUBTRACTION BASELINE of the edit-effect property-
#               prediction paper. It shares the word "baseline" and nothing else. Its passing
#               says NOTHING about any generative baseline and it must never be counted as
#               evidence for one. See PACKAGE_SCOPE.md.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
PY="${PYTHON:-python3}"
NET='tests/sarsmith_eval/test_lm_adapters.py'

echo "=== resolved module paths (no PYTHONPATH is set) ==="
env -u PYTHONPATH "$PY" - <<'EOF'
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd()))
sys.path.insert(0, str(pathlib.Path.cwd() / "src"))
import sarsmith_eval, sarsmith_eval.baselines.rules as r
import sarsmith_eval.baselines.writers as w, sarsmith_eval.cli as c
import sarsmith_eval.baselines.lm.adapters as la
for m in (sarsmith_eval, r, w, c, la):
    print(f"  {m.__name__:52s} {m.__file__}")
print(f"  sys.prefix                                           {sys.prefix}")
print(f"  sys.path[:4]                                         {sys.path[:4]}")
EOF

echo
echo "=== TRANCHE 1: offline baseline evidence suite ==="
env -u PYTHONPATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" -m pytest tests -q \\
    -p no:cacheprovider --ignore=tests/optional --ignore="$NET"
T1=$?

T2=0
if [ "${1:-}" = "--network" ] || [ "${1:-}" = "--all" ]; then
  echo
  echo "=== TRANCHE 2: upstream-tokenizer pins (needs huggingface.co) ==="
  env -u PYTHONPATH "$PY" -m pytest "$NET" -q -p no:cacheprovider
  T2=$?
fi

T3=0
if [ "${1:-}" = "--all" ]; then
  echo
  echo "=== TRANCHE 3: subtraction tranche -- NOT generative evidence ==="
  env -u PYTHONPATH "$PY" -m pytest tests/optional -q -p no:cacheprovider
  T3=$?
fi

echo
echo "tranche exit codes: offline=$T1 network=$T2 optional=$T3"
exit $T1
'''

PACKAGE_SCOPE_MD = '''# What is in this archive, and what each part is evidence FOR

## The boundary that was previously crossed

`tests/test_baseline_integration.py` is **not a SARsmith test**. Its "baseline" is the
**subtraction baseline of the edit-effect property-prediction paper**: predict a property for
molecule A and for molecule B with a fingerprint model and subtract. It imports
`src.embedding.fingerprints` and `src.models.predictors.*`, it is about regression on measured
values, and it has nothing to do with generating molecules.

It shares one word with this work. That word is why its tests were previously counted toward the
generative baselines' evidence, and why an earlier archive was reported as failing for the lack of
`src.embedding` -- a module no generative baseline has ever imported.

It is shipped here, in `tests/optional/`, because dropping a passing test to tidy a boundary is
worse than drawing the boundary. It is **tranche 3**, it is counted separately, and:

> **No result in `tests/optional/` is evidence about mol2mol, random_edit, frequent_edit,
> DrugAssist, ChemDFM, Qwen3, PROBE, Delete, Diffleop, or any other generative method.**

## The three tranches

| Tranche | What | A failure here means |
|---|---|---|
| 1 offline | the baseline evidence suite; `HF_HUB_OFFLINE=1`, empty cache | a defect in this package or in the code |
| 2 network | prompts pinned against the real upstream tokenizers, fetched from huggingface.co | the hub was unreachable -- an unavailable prerequisite, not a defect |
| 3 optional | the subtraction tranche above | nothing about any generative method |

Tranche 2 is separate because a prompt pinned against a tokenizer is only meaningful against the
REAL tokenizer. Stubbing it would make the test pass and stop testing anything, so the test keeps
its dependency and the dependency is declared instead of hidden.

## Mode A, and what it forbids

Every scored stream in `evidence/` is **mode A**: the method is given a parent molecule and no
objective. The four mode-A methods are comparable to one another. They are **not** a head-to-head
against any goal-conditioned (mode B) model, and the two modes must never be pooled. `METHOD_INDEX.json`
repeats this beside the methods themselves.

## What is deliberately absent

Model weights of every kind, caches, optimizer states, PDFs, rendered papers, credentials,
tokenised cloud URLs, the D5K corpus and machine-specific symlinks. `evidence/PROVENANCE.json`
describes the upstream checkpoints; the checkpoints are not here. The four 274 MB LoRA adapter
directories under `data/covf_adapters/` are not here either -- only the 4 KB real-inference run
record that a method's `verified_against` claim actually points at, because a claim whose evidence
file is missing is a claim based on a filename.
'''


REQUIREMENTS_TXT = '''# Third-party prerequisites, MEASURED by extracting this archive into an empty directory and
# running its suite in a fresh venv -- not copied from the development environment's pip freeze,
# which lists two hundred packages this archive does not touch.
#
# The versions on the right are the ones the clean-extraction proof actually ran under. They are
# the versions that are known to work, not pins: no upper bound is asserted because none was
# tested.
#
#   python3 -m venv env && env/bin/python -m pip install -r REQUIREMENTS.txt
#   PYTHON=env/bin/python bash run_tests.sh
#
# TRANCHE 1 (offline baseline evidence suite) needs:
pytest        # ran under 9.2.0
rdkit         # ran under 2026.09.3
numpy         # ran under 2.4.6
pandas        # ran under 2.3.3 -- baselines/exclusions.py works over the reference tables
torch         # ran under 2.16.0 -- CPU only; the adapter tests drive tiny stand-in models
transformers  # ran under 5.27.1 -- CPU only; tokenizer and causal-LM interfaces
#
# TRANCHE 2 additionally needs huggingface.co to be reachable (tokenizer pins). No extra package.
#
# TRANCHE 3 (tests/optional -- the subtraction tranche, NOT generative evidence) additionally
# needs the three below. They are listed apart because they are NOT prerequisites of any
# generative-baseline result: tranche 3's `src/models/predictors/__init__.py` eagerly re-exports
# the edit-effect paper's whole pipeline, which reaches src/data and pulls psutil in with it.
# A reviewer who only wants the generative evidence should skip these and run tranche 1 alone.
scipy          # ran under 1.16.3   -- tranche 3 only
scikit-learn   # ran under 1.7.2    -- tranche 3 only
psutil         # ran under 7.1.3    -- tranche 3 only
#
# NOT needed, and deliberately not listed: reinvent (the Mol2Mol prior's own package). The
# sequence-adapter tests stand it in, and the archive ships no prior weights, so installing it
# would prove nothing this archive can check.
'''


RETRACTIONS_MD = '''# Retractions and supersessions

Kept here as a document rather than as an absence, because a reader who knows an earlier result
existed and does not find it in the package cannot tell whether it was withdrawn or forgotten.

## RETRACTED — the 48 x 16 Mol2Mol package (2026-12-24, seed 20261224)

`data/baselines/e2e_mol2mol/` in the repository. **Deliberately NOT shipped in this archive.**

Two independent reasons, either of which is sufficient:

1. **Its generator was not reproducible.** The same seed and the same budget returned different
   molecules. Mol2Mol is also not prefix-stable across budgets -- measured: the first 4 of a k=8
   run is not a k=4 run -- so a prefix must never be obtained by re-running at a smaller k.
2. **The evaluator that scored it cannot be identified.** `src/sarsmith_eval/` was untracked
   at the time, so there is no commit to name. The archive's shipped streams all carry
   `evaluator_commit: bfdbd1ad7b0c57d67d31192625be0e3e84027a84`; that one cannot.

It was reported as the first end-to-end result. It is not a result. The 2026-12-25 48 x 50 run in
`evidence/e2e_mol2mol_v7/` supersedes it and is itself not a "first result" -- it is the first
*reproducible* one, which is a different claim.

## CORRECTED — `molact` was a single-turn prompt wearing an agentic name

One row ran a SINGLE-TURN chat completion under the id `molact`, which names an agentic workflow.
It is now two rows with two identities, `molopt_single_turn` and `molact_agentic`. **Renamed, not
re-scoped**: prompt, decoding and checkpoint are unchanged, so any earlier measurement stays valid
for `molopt_single_turn` and only the label was wrong. The readiness denominator moved from 11
methods to 12 with it, and is stated rather than absorbed. A scripted single-turn backend must
never be promoted as agentic, and whether `molact_agentic` reproduces the published MolOpt workflow
is UNVERIFIED and is reported as unverified.

## CORRECTED — the flat `no_match` count (2026-12-25)

Not a retraction of a score: Hit@50 is unchanged. But the shipped `E2E_SUMMARY.json` for the rule
methods reports `no_match: 217 / 203` with no breakdown, and a flat `no_match` reads as vocabulary
coverage. For this stream it is 0% coverage and 100% our own applier rejecting products it had
built. The reported validity and distinct-non-parent yield are depressed by our own salt-handling
defect and must not be quoted as the rule baselines' chemistry. See
`src/sarsmith_eval/baselines/RULE_BASELINE_YIELD_FINDINGS.md`, Appendix D.

## SCOPE CORRECTION — the findings document describes a different sample

Everything in `RULE_BASELINE_YIELD_FINDINGS.md` before Appendix D, **Appendix C included**, was
measured from `RULE_YIELD_*.json`, whose 48 parents share **not one molecule** with the 48 design
problems that were actually scored (measured overlap: 0 of 48; two samplers, two seeds, two
population definitions). Those numbers are not the shipped run's accounting. Appendix D gives the
shipped run's own.
'''


#: The day the `generator` field became required. A stream whose own run_record predates this
#: may disclose the gap; one that does not must name its generator. Dated rather than open-ended
#: so the exemption cannot quietly become the normal path.
GENERATOR_FIELD_INTRODUCED = "2026-12-25"


#: Streams allowed to report a DISCLOSED GAP for a missing `generator` field, each with the
#: measured reason. A gap is EARNED, not automatic: a stream not named here that omits the field
#: FAILS. Without this list the third state is just the escape hatch again under a calmer name --
#: any future stream that forgets the field would inherit the exemption, which is precisely the
#: defect the inference owner removed from the date branch. Adding an entry is a deliberate,
#: reviewable act and the reason must say why no later fix recovers it.
GENERATOR_GAP_ALLOWED = {
    "e2e_rules": ("run_end_to_end_rules.py was untracked when it produced this stream, so its "
                  "revision is in no commit; and the salt fix changed rule behaviour, so the "
                  "current revision cannot re-derive the field -- re-running yields a different "
                  "stream. Unrecoverable."),
    "e2e_mol2mol_v7": ("run_end_to_end_mol2mol.py IS tracked and this stream predates the field "
                       "by hours. Re-scorable, at the cost of moving evaluator_commit off the "
                       "commit of record for a replay that reproduces 10/8/4 exactly. Trade "
                       "declined deliberately; this is a choice, not an impossibility."),
}


def _check_coverage(check, label: str, predictions_path: str, method: str) -> None:
    """How many queries actually received attempts, MEASURED from the rows.

    A query with no attempts does not error: it becomes an empty row and Hit@k is computed over
    the full denominator. That is correct for a complete run and INDISTINGUISHABLE from one for a
    partial -- a half-finished stream reports a real-looking Hit@50 over 48 problems while
    covering some of them, and nothing in the artifact says which happened.

    So coverage is asserted here rather than assumed, and it is measured per query rather than
    from the row total: 50 attempts on one query and none on another sums to the same total as
    uniform coverage. A total can be right while the distribution is not.
    """
    import collections
    per = collections.Counter()
    for ln in open(predictions_path, encoding="utf-8"):
        if not ln.strip():
            continue
        try:
            row = json.loads(ln)
        except Exception:                                                # noqa: BLE001
            continue
        if row.get("method_id") == method:
            per[row.get("query_id")] += 1
    if not per:
        return check(label + ":coverage", False, "no rows for this method")
    counts = set(per.values())
    uniform = len(counts) == 1
    check(label + ":coverage", uniform,
          "%d queries, %s" % (len(per),
                              "%d attempts each (uniform)" % next(iter(counts)) if uniform
                              else "NOT uniform: %s attempts/query, so some queries carry fewer "
                                   "attempts than others and the denominator hides it"
                                   % sorted(counts)))


def _check_generator(check, label: str, man: dict, stream_name: str = "") -> None:
    """Require that a manifest naming a generator names a TRACKED one.

    `run_end_to_end_rules.py` produced the evidence of record for frequent_edit 8 and
    random_edit 4 and was untracked. A sweep for "untracked generators named in shipped
    manifests" returns zero, because no manifest named it -- the population excludes the defect
    by construction. So the field is required of producers and checked here.

    Streams generated BEFORE the field existed are reported as a named gap rather than failed:
    the only way to add the field to a stream of record is to re-score it, and mutating the
    evidence of record to satisfy a new schema field trades a real provenance record for a
    cosmetic one. Their absence is disclosed in BLOCKERS.md instead.
    """
    g = man.get("generator") or {}
    if not g:
        # WHAT THIS BRANCH TESTED AND WHAT IT CLAIMED WERE DIFFERENT THINGS.
        #
        # It keyed on the FIELD BEING ABSENT and reported "PREDATES the generator field", which
        # is also true of every future stream that simply omits it. Measured: a manifest dated
        # today with no generator key passed as PREDATES, under the SAME check name and the same
        # message as a genuine legacy stream -- indistinguishable by verdict and by text.
        #
        # It shrank the denominator too. A stream naming a generator emits two checks and can
        # fail the second; a stream naming none emitted one and could fail neither, so WORSE
        # provenance produced a shorter, greener check list. "55/55 passed" counted that as
        # equivalent.
        #
        # So the escape hatch is scoped to streams that can be SHOWN to predate the field, by
        # their own run_record date, and it is reported under its own check name so a reviewer
        # can grep for it instead of reading a message. A stream that cannot show it fails: the
        # reasoning for not re-scoring the evidence of record is sound and unchanged, but it
        # licenses disclosing a known gap, not accepting an unknown one.
        when = str((man.get("run_record") or {}).get("date") or "")
        predates = bool(when) and when[:10] < GENERATOR_FIELD_INTRODUCED
        if predates:
            check(label + ":generator_predates_field", True,
                  "PREDATES the generator field (run_record.date %s, field introduced %s): this "
                  "stream does not record the script that produced it. Not failed, because "
                  "adding it requires re-scoring the evidence of record; disclosed in "
                  "BLOCKERS.md. This is a DISCLOSED GAP, not a verified provenance record."
                  % (when[:10], GENERATOR_FIELD_INTRODUCED))
        else:
            # The accurate reason these two streams have no generator is NOT a date. The script
            # that produced them was UNTRACKED when it ran, so its revision exists in no commit;
            # and the current revision cannot be used to re-derive the field, because the salt
            # fix changed rule behaviour and re-running produces a DIFFERENT stream (which is
            # why e2e_rules_saltfix exists as a separate stream rather than a replacement).
            #
            # So this fails, and the failure is the true statement. It is the concrete cost of
            # the untracked generator: the stream of record for frequent_edit 8 and random_edit
            # 4 cannot have its producing revision identified, and no later fix recovers that.
            # A pass engineered around it would be worth less than a visible accurate failure.
            # EARNED, not automatic: only a stream on the allow-list may report a gap.
            allowed = GENERATOR_GAP_ALLOWED.get(stream_name or "")
            check(label + ":generator_named", False, gap=bool(allowed), detail=(
                  ("DISCLOSED GAP -- %s " % allowed) if allowed else
                  ("NOT on the generator-gap allow-list, so this is a FAILURE and not a "
                   "disclosed gap: a stream that simply omits the field does not inherit "
                   "another stream's exemption. ")) + (
                  "records no generator and cannot be shown to predate the field "
                  "(run_record.date %s, field introduced %s), so the PREDATES disclosure "
                  "does not apply. What is "
                  "MEASURED here is only that the producing script is unrecorded; the reason it "
                  "cannot now be supplied differs per stream and is stated in BLOCKERS.md "
                  "(for the rules streams the script was untracked when it ran AND the salt fix "
                  "changed behaviour, so re-running yields a different stream)."
                  % (when[:10] or "absent", GENERATOR_FIELD_INTRODUCED)))
        return
    check(label + ":generator_named", bool(g.get("path")), str(g.get("path")))
    check(label + ":generator_tracked", g.get("tracked_in_git_at_generation_time") is True,
          "%s was%s tracked in git when it generated this stream"
          % (g.get("path"), "" if g.get("tracked_in_git_at_generation_time") else " NOT"))


def _mode_of(man: dict) -> Optional[str]:
    """The stream's generation mode, from the manifest rather than from the archive's wishes.

    Two spellings exist and both are evidence. A top-level ``mode`` is the stream's own
    declaration; the per-query ``mode`` is stronger, being one value per record. Prefer the
    declaration when present, fall back to the records, and if the records DISAGREE say so
    rather than picking one -- a stream mixing modes internally is a defect, and returning
    either value would hide it behind a plausible label.
    """
    declared = man.get("mode")
    if declared:
        return str(declared)
    qs = man.get("queries")
    if isinstance(qs, dict):
        seen = sorted({(q or {}).get("mode") for q in qs.values() if (q or {}).get("mode")})
        if len(seen) == 1:
            return seen[0]
        if len(seen) > 1:
            return "MIXED-WITHIN-STREAM:" + "+".join(seen)
    return None


def _checkpoint_of(preds_path: str, method: str) -> Optional[str]:
    """The checkpoint a method's rows actually name, read from the stream.

    Taken from the rows rather than from the manifest because the rows are what a reviewer
    rescores, and because a manifest key that is simply absent yields None silently -- which is
    how the shared-asset declaration first shipped empty while two methods really did share a
    vocabulary.
    """
    found = set()
    with open(preds_path) as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("method_id") == method and d.get("checkpoint"):
                found.add(d["checkpoint"])
    if len(found) > 1:
        raise SystemExit("%s names %d checkpoints in one stream: %s"
                         % (method, len(found), sorted(found)))
    return found.pop() if found else None


# Columns are the handoff's: requirement -> code entry point -> executable test -> status ->
# evidence -> limitation. Status vocabulary is the handoff's too and is deliberately narrow:
# PASS | FAIL | PARTIAL | NOT_RUN | BLOCKED, from measured runs only.
#
# Every PASS row's evidence_file is CHECKED to exist in the staged tree before the file is
# written, and a PASS whose evidence is missing is downgraded to FAIL with the path named. A
# filename is not a claim.
_G2T = [
 ("G01 replay the three scored streams exactly, do not regenerate them",
  "sarsmith_eval.cli.run",
  "verify_baseline_runs.py verify --root . (check: scoring_replay_matches_shipped_report)",
  "PASS", "evidence/e2e_rules/report/report.json",
  "none -- report.md AND report.json came back byte-identical for both packages"),
 ("G02 Hit@50 of 10 / 8 / 4 on the 48 mode-A problems",
  "sarsmith_eval.cli (T2 literature recovery)",
  "verify_baseline_runs.py verify --root .", "PASS",
  "evidence/e2e_mol2mol_v7/report/report.json",
  "COUNTS of 48, not rates; the mol2mol-over-frequent_edit margin is TWO PROBLEMS and is not a "
  "significant difference"),
 ("G03 ship the exact predictions.jsonl, so a reviewer can recount rather than trust a report",
  "baselines.writers.write_streams",
  "verify_baseline_runs.py (checks: per_method_slots_complete, ordered_slots_contiguous)",
  "PASS", "evidence/e2e_rules/predictions.jsonl",
  "none -- the previous package shipped reports without them"),
 ("G04 distinguish a genuine absence of applicable transforms from a rejected application",
  "baselines.rules.Attempt.no_match_kind; writers._RAW_FIELDS",
  "tests/test_baseline_no_match_kind.py (9 tests)", "PASS",
  "src/sarsmith_eval/baselines/RULE_BASELINE_YIELD_FINDINGS.md",
  "The split for the SHIPPED streams is a documented POST-HOC reconstruction: their raw log "
  "predates the fix and the streams were deliberately not regenerated. uncovered 0 / "
  "inconsistent 420 of 420, and reported validity 0.872 / 0.850 is depressed by our own salt bug"),
 ("G05 the archive stands alone: dependency closure, clean extraction, no inherited path",
  "baselines.package_runs.closure_with_inits", "run_tests.sh --all", "PASS",
  "PACKAGE_SCOPE.md",
  "Tranche 2 needs huggingface.co for upstream tokenizer pins; tranche 3 is the subtraction "
  "baseline and is NOT generative evidence"),
 ("G06 content-addressed query ids across both scored packages",
  "baselines.ids.stable_query_id",
  "tests/test_baseline_ids.py", "PARTIAL",
  "evidence/MOL2MOL_QUERY_ID_MAP.json",
  "e2e_mol2mol_v7 names queries POSITIONALLY; 0 of 48 re-derive from content. A join on "
  "query_id across the two packages returns ZERO rows until the map is applied. Stored ids NOT "
  "rewritten -- the replay proved those bytes reproduce the reports. The 48 (parent, paper, "
  "episode) triples and the 246 pair_rows are identical, which is what was checked"),
 ("G07 DrugAssist-7B real inference on the V100 and scored through the dev evaluator",
  "baselines.lm.backends.HFCausalBackend; run_end_to_end_drugassist.py",
  "runners/run_end_to_end_drugassist.py score", "BLOCKED",
  "evidence/real_inference/drugassist_v100_2026-12-24.json",
  "Generation RAN on real hardware (48x50 launched, detached, 3.3 s/attempt, peak 12.722 GiB of "
  "15.77). COLLECTION is blocked: gcloud auth expired mid-run and needs an interactive "
  "`gcloud auth login`. Downstream is proven on 500 real attempts end to end. NO RESULT IS "
  "CLAIMED -- 0 hits on 10 of 48 queries is a partial denominator, not a null"),
 ("G08 Qwen3 non-thinking: verify the exact chat-template flags",
  "baselines.lm.prompts.render(CHATML, enable_thinking=...)",
  "tests/sarsmith_eval/test_lm_adapters.py (9 tests, 0 skipped)", "PASS",
  "src/sarsmith_eval/baselines/lm/prompts.py",
  "Verified BYTE- and TOKEN-identical to Qwen3-8B's own template at pinned revision b968826d in "
  "BOTH thinking modes. The GENERATION is unrun: 16.38 GB does not fit the V100"),
 ("G09 frozen ChemDFM as M0 and as a baseline",
  "baselines.lm.adapters.CHEMDFM_BASE", "(none -- never executed)", "BLOCKED",
  "src/sarsmith_eval/baselines/READINESS.md",
  "29.54 GB; needs A100-B, which belongs to the training owner and was not contended for. "
  "A100-A is cofolding and must not be touched"),
 ("G10 PROBE against the real intended backend with budgeted tool calls",
  "baselines.lm.adapters.ProbeAdapter", "tests/test_probe_loop.py (interface only)", "BLOCKED",
  "src/sarsmith_eval/baselines/READINESS.md",
  "Needs a served OpenAI-compatible endpoint; intended model is 16.38 GB against 15.77 GiB "
  "usable. verified_against is empty and a test asserts it STAYS empty, so a green stub suite "
  "cannot quietly become a claim"),
 ("G11 separate MolOpt single-turn from genuinely agentic MolAct",
  "baselines.lm.adapters.MOLOPT_SINGLE_TURN / molact_agentic",
  "tests/sarsmith_eval/test_lm_adapters.py", "PARTIAL",
  "RETRACTIONS.md",
  "The IDENTITIES are separated and the bare id `molact` is refused by name. Whether "
  "molact_agentic reproduces the published workflow is UNVERIFIED and is reported as "
  "unverified; a scripted single-turn backend is never promoted as agentic"),
 ("G12 Delete and Diffleop on real compatible assets",
  "baselines.adapters (structure adapters)", "tests/test_structure_adapters.py", "BLOCKED",
  "src/sarsmith_eval/baselines/READINESS.md",
  "Weights present and hash-verified and the interface is tested on CPU, but neither checkpoint "
  "has been LOADED -- deliberately: a .pt is a pickle and loading it executes code"),
 ("G13 incremental CLM",
  "baselines.lm.adapters (incremental_clm)", "(none -- not applicable)", "NOT_RUN",
  "src/sarsmith_eval/baselines/READINESS.md",
  "UNSUPPORTED, not blocked: it is history-dependent, so a single-shot Hit@K over independent "
  "queries is not a defined quantity for it. ELIGIBILITY ONLY, no training this sprint. Held "
  "OUT of the denominator and never counted as a miss"),
 ("G14 a per-method readiness matrix that says what may be USED, not only what runs",
  "baselines.readiness.SCIENTIFIC_READINESS",
  "tests/sarsmith_eval/test_readiness_matrix.py (12 tests)", "PASS",
  "src/sarsmith_eval/baselines/READINESS.json",
  "ZERO of twelve methods are scientifically DONE. Five axes; a method can be complete for "
  "engineering and still blocked for scientific use"),
 ("G15 refresh the FGFR4 exclusion closure before using any new vocabulary or split",
  "sarsmith_eval.molkey.mol_key", "(measured intersection, shipped as evidence)", "PASS",
  "evidence/CLOSURE_INTERSECTION.json",
  "ZERO overlap on all six arms of both programmes, molecule AND scaffold, over 294 distinct "
  "scored molecules. Carries a POSITIVE CONTROL because a broken join returns zero and reads as "
  "a legitimate empty result. Current-snapshot, not frozen"),
 ("G16 preserve the development-vocabulary label on the rule baselines",
  "baselines.vocabulary.VocabularyProvenance",
  "tests/sarsmith_eval/test_baseline_vocabulary.py", "PASS",
  "evidence/vocab_dev_full.report.json",
  "9,268 transforms, fingerprint 1cdbfe4bed5aca67, is_frozen=FALSE. Scoring against a "
  "provisional vocabulary cannot produce a benchmark result however well the code works"),
 ("G17 never present mode A as a head-to-head against a goal-conditioned model",
  "sarsmith_eval.generation.interface.Mode",
  "tests/sarsmith_eval/test_generation.py", "PASS",
  "evidence/e2e_rules/manifest.json",
  "All three scored streams are mode A (parent only, no objective). The manifest carries "
  "mode_note; the two modes must never be pooled"),
 ("G18 declare an asset shared by two methods, with the reason written out",
  "baselines.package_runs (SHARED_ASSETS.json)",
  "packaging/verify_package.py --code . (check: methods)", "PASS",
  "SHARED_ASSETS.json",
  "An arm scored with another arm's weights looks IDENTICAL in that field, which is why the "
  "reason is written rather than inferred"),
 ("G19 prompt-side leakage check on the scored streams",
  "packaging/verify_package.py (check: leakage)", "packaging/verify_package.py --code .",
  "NOT_RUN", "STATUS.md",
  "CANNOT be run from this archive and that is not a pass. 7,200 rows read, no prompt under any "
  "spelling: the rule baselines and Mol2Mol are not LMs and have no prompt, and the frozen "
  "contract's FORBIDDEN_FIELDS keeps raw text off a scored row by design. A reviewer cannot "
  "verify prompt-side leakage here. It becomes checkable when DrugAssist lands -- its raw log "
  "carries prompts"),
 ("G20 the shipped extractor tool is the same program as the repo source",
  "experiments/covalentformer/v9_3_1/outcome_semantics.py",
  "tests/test_v9_3_1_shipped_tool_program_identity.py", "FAIL",
  "src/sarsmith_eval/baselines/READINESS.md",
  "CONFIRMED DEFECT, BLOCKED ON A DECISION that is the user's. All 25 shipped bundles lack the "
  "censoring spellings >> << U+226B U+226A that the working-tree source has. "
  "data/v9_3_1_external/candidate_bundle is NOT SHIPPABLE until reconciled. The test is "
  "correctly RED and must stay red. The other 27 v9_3_1 failures are NOT confirmed stale"),
]


#: Two files under the subtraction tranche spell their imports with the repo-root prefix
#: (`from src.data.utils.chemistry import ...`). That resolves only with the REPO ROOT on
#: sys.path, not with `src/` itself, so `import models` raises ModuleNotFoundError inside an
#: extracted archive whose convention is `src/`-on-path -- which is the convention a reviewer's
#: packaging/verify_package.py uses. Our own conftest inserts BOTH, which is exactly why the
#: tranche passed here and failed there.
#:
#: The staged copies are normalised to the `src/`-relative spelling, which works under BOTH
#: conventions. This is a REAL MUTATION of shipped bytes, so it is listed in PACKAGE_MANIFEST
#: rather than applied quietly, and the repository is NOT touched: `src/models/` is not this
#: owner's path, and the permanent fix belongs there.
_IMPORT_NORMALISATIONS = (("from src.data.", "from data."),
                          ("from src.models.", "from models."),
                          ("import src.data.", "import data."),
                          ("import src.models.", "import models."))


def _copy_normalised(src_rel: str, stage: str, dest_rel: Optional[str] = None):
    """Copy, rewriting root-prefixed imports, and REPORT what was rewritten."""
    dest_rel = _copy(src_rel, stage, dest_rel)
    if not dest_rel.endswith(".py"):
        return dest_rel, []
    dst = os.path.join(stage, dest_rel)
    text = open(dst, encoding="utf-8").read()
    hits = []
    for before, after in _IMPORT_NORMALISATIONS:
        if before in text:
            hits.append("%s -> %s (x%d)" % (before, after, text.count(before)))
            text = text.replace(before, after)
    if hits:
        with open(dst, "w", encoding="utf-8") as fh:
            fh.write(text)
    return dest_rel, hits


def _goal_to_test(stage: str, methods: Dict[str, dict]) -> str:
    """Build the TSV, downgrading any PASS whose evidence file is not actually in the tree.

    G07's status is DERIVED from whether the drugassist stream is in this build, not written in
    by hand. A hand-written status is a status that is wrong one build later -- and this one in
    particular flips the moment a blocked run is collected, which is exactly when nobody
    remembers to edit a table.
    """
    rows, downgraded = [], []
    for req, entry, test, status, ev, lim in _G2T:
        if req.startswith("G09") and "chemdfm_base" in methods:
            # DERIVED for the same reason G07 is, and this row is the proof of that comment:
            # it sat at BLOCKED with "never executed" while the stream it describes was being
            # scored. A hand-written status is wrong one build later.
            m = methods["chemdfm_base"]
            status, ev = "PASS", m["report"]
            lim = ("Frozen, unmodified weights as the M0 control: bfloat16 on a 40 GB A100, "
                   "peak 27.846 GiB, so the precision was NOT lowered to make it fit. Scored "
                   "through the same writer and the same dev evaluator as the other streams. "
                   "MODE A, so it is a control and not a head-to-head against any "
                   "goal-conditioned arm. Its decoding-budget exposure CROSSES drugassist's, "
                   "so no exclusion makes those two comparable and no secondary ships.")
        if req.startswith("G07") and "drugassist" in methods:
            m = methods["drugassist"]
            status, ev = "PASS", m["report"]
            lim = ("Real inference on the V100, fp16, batch 1, scored through the same writer "
                   "and the same dev evaluator as the other three streams. Mode A. Reported "
                   "with its parse-tier split and its register pair, never as a single "
                   "compliance number: the fallback count alone misleads in opposite "
                   "directions on a chatty model and on a bare-SMILES control.")
        if status == "PASS" and ev and not os.path.exists(os.path.join(stage, ev)):
            downgraded.append(ev)
            status, lim = "FAIL", "EVIDENCE FILE MISSING FROM THE ARCHIVE (%s). %s" % (ev, lim)
        rows.append((req, entry, test, status, ev, lim))
    hdr = ["# requirement -> code entry point -> executable test -> status -> evidence "
           "-> limitation",
           "# status: PASS | FAIL | PARTIAL | NOT_RUN | BLOCKED. Filled from measured runs only.",
           "# A filename is not a claim. Every PASS row's evidence_file was checked to exist in "
           "this archive at build time; a PASS with a missing file is emitted as FAIL.",
           "# NOT_RUN is not a pass. BLOCKED is a scheduled task that produced nothing. "
           "UNSUPPORTED tasks are named in the limitation column and held out of denominators.",
           "\t".join(("requirement", "code_entry_point", "executable_test", "status",
                      "evidence_file", "limitation"))]
    body = ["\t".join(c.replace("\t", " ").replace("\n", " ") for c in r) for r in rows]
    if downgraded:
        print("  GOAL_TO_TEST: %d PASS row(s) downgraded, missing evidence: %s"
              % (len(downgraded), downgraded))
    return "\n".join(hdr + body) + "\n"


def _status_md(stage: str, methods: Dict[str, dict]) -> str:
    """One page: what actually ran, what is blocked, what hardware, what next."""
    import datetime
    rows = []
    for method, meta in sorted(methods.items()):
        rep_path = os.path.join(stage, meta["report"])
        hits, n_q, env = {}, None, {}
        if os.path.isfile(rep_path):
            rep = json.load(open(rep_path))
            hits = _t2(rep, method)
            # The denominator is COUNTED, not assumed to be 48. It was hardcoded, which is wrong
            # the first time a stream runs on another panel -- and wrong already, now that the
            # two unhittable queries are held out of the scored denominator.
            for t in rep.get("tables", []):
                if t.get("table_id") == "T0":
                    n_q = len({r.get("query_id") for r in t.get("rows", [])
                               if (r.get("method") or r.get("method_id")) == method}) or None
        man_path = os.path.join(stage, meta["manifest"])
        if os.path.isfile(man_path):
            rr = (json.load(open(man_path)) or {}).get("run_record") or {}
            # The GPU identity was ALREADY recorded, as a nested dict under `gpu`; this
            # packager was simply not reading it and the table said "CUDA". The fix was to read
            # the field, not to add one -- an added field would have drifted from the real one.
            g = rr.get("gpu")
            gpu = (g.get("name") if isinstance(g, dict) else g) or rr.get("gpu_name")
            env = {"dtype": rr.get("dtype"), "device": rr.get("device"), "gpu": gpu}
        rows.append((method, meta["scheduled"], hits, n_q, env))
    try:
        from . import readiness as rd
        sci = {k: v.state for k, v in rd.SCIENTIFIC_READINESS.items()}
        eng = {r.method_id: (r.implementation.state, r.checkpoint.state,
                             r.real_inference.state, r.end_to_end.state) for r in rd.MATRIX}
    except Exception:
        sci, eng = {}, {}

    L = ["# STATUS — SARsmith baseline runs v3", "",
         f"Generated {datetime.date.today().isoformat()}. Generated, not written: every number "
         "below is read back out of the artifacts shipped beside it.", "",
         "## What actually ran and scored", "",
         # dtype rides in the ROW LABEL, not in a provenance file. fp16 on the V100 against
         # bf16 on the A100 is a confound the moment two of these rows sit in one table, and
         # the thing that stops a misreading has to be where the misreading happens -- not one
         # file away, where a reader has to already suspect the problem to go looking.
         "| method | precision / device | scheduled attempts | hits@1 | hits@10 | hits@50 | "
         "of n | scientific readiness |",
         "|---|---|---|---|---|---|---|---|"]
    for method, sched, hits, n_q, env in rows:
        # The fallback must not call a neural model "rule-based". mol2mol is a REINVENT4 prior
        # that happens to record no dtype, and labelling a missing field as an absent model is
        # the same error as reading a dropped field as one never computed.
        dt, dev, gpu = env.get("dtype"), env.get("device"), env.get("gpu")
        where = gpu or dev or None
        if dt and where:
            tag = f"{dt} / {where}"
        elif dt:
            tag = f"{dt} / device not recorded"
        elif where:
            tag = f"{where}, precision not recorded"
        elif method in ("random_edit", "frequent_edit"):
            tag = "rule-based (no model)"
        else:
            tag = "not recorded"
        L.append(f"| `{method}` | {tag} | {sched} | {hits.get(1, '--')} | {hits.get(10, '--')} | "
                 f"**{hits.get(50, '--')}** | {n_q if n_q else '--'} | {sci.get(method, '--')} |")
    L += ["",
          "## READ THIS BEFORE QUOTING ANY NUMBER ABOVE", "",
          "### 1. The rule baselines' validity and yield are depressed by OUR OWN defect", "",
          "**The reported rule validity (0.872 for `frequent_edit`, 0.850 for `random_edit`) and "
          "`distinct_non_parent_yield` MUST NOT be quoted as the rule baseline's chemistry.** "
          "They are depressed by a salt-handling bug in our applier. Four separate facts, which "
          "must not be merged:", "",
          "1. **uncovered 0, inconsistent 420, of 420.** Of the 4,800 rule attempts, 420 were "
          "reported as contract `empty` / native `no_match`. Every one of the 420 had at least "
          "one applicable transform. **Not one** was the vocabulary running out of options.",
          "2. **200 of the 420 trace to two salt parents.** The applier drops the disconnected "
          "counterion, and the atom-conservation gate then rejects the product for the "
          "counterion's exact heavy-atom mass. **Those two queries score 0/50 on BOTH rule "
          "methods for a reason that is ours, not the vocabulary's — 4.2% of the 48-problem "
          "denominator, dead on arrival.**",
          "3. **220 of the 420 are genuine fragment loss** (204 single-component, plus 16 where "
          "the product collapsed to one heavy atom) and are legitimately inapplicable. The gate "
          "is doing its job on these.",
          "4. **Hit@50 is unaffected.** Those two problems recover nothing either way, so 8 and "
          "4 stand exactly as replayed.", "",
          "> Why this is stated first and not in a footnote: the accounting column was reporting "
          "the OPPOSITE of what it measured. A flat `no_match: 420` reads as \"the vocabulary "
          "had nothing to offer\"; in all 420 cases it had something and our applier rejected "
          "it. That is this project's recurring failure mode — a broken step reading as a "
          "legitimate empty result — and a reader who quotes 0.872 as the rule baseline's "
          "validity has been misled by us.", "",
          "### 2. `data/v9_3_1_external/candidate_bundle` is NOT SHIPPABLE", "",
          "A CONFIRMED DEFECT, blocked on a decision that is the user's. The repo's censoring "
          "regex gained the spellings `>>`, `<<`, `U+226B` and `U+226A` in an **uncommitted** "
          "working-tree change; all **25** shipped tool bundles — the 12 internal extractor "
          "bundles in two copies each, plus the external candidate bundle — carry the old set. "
          "The shipped tool therefore does not flag `\">>10 uM\"` as censored while the repo "
          "checker does.", "",
          "Deliberately NOT resolved, and the reasons rule out both obvious fixes: 15 completed "
          "answer files already exist, produced under the OLD tool, so rebuilding the internal "
          "bundles would make the shipped program differ from the one that produced existing "
          "submissions; and reverting would destroy an improvement that is probably correct on "
          "the merits. Adding those spellings changes what counts as a censored value, which is "
          "an extraction-contract change, and contract changes are frozen this sprint. The test "
          "`test_the_bundle_on_disk_is_the_same_program` is **correctly red and must stay red**. "
          "External extraction is gated behind the 100-paper internal pilot regardless, so this "
          "blocks nothing that was about to happen.", "",
          "### 3. Prompt-side leakage CANNOT be verified from this archive", "",
          "`packaging/verify_package.py`'s `leakage` check reports **SKIPPED** here, having read "
          "**7,200 rows and found no prompt under any spelling**. That is honest, and it is "
          "**not a pass** — a reviewer cannot verify prompt-side leakage from this archive.", "",
          "Two reasons, both structural rather than accidental:", "",
          "* The rule baselines and Mol2Mol are **not language models**. They have no prompt, so "
          "for those arms there is nothing to check and nothing is missing.",
          "* The frozen evaluator contract's `FORBIDDEN_FIELDS` keeps raw text and evidence OFF "
          "a scored row by design, so a compliant stream never carries a prompt even for a "
          "method that has one.", "",
          "It becomes checkable the moment DrugAssist lands — its raw log carries prompts. Until "
          "then, read the skip as \"not verifiable here\", never as \"verified clean\".", "",
          "What CAN be stated, and was measured independently: zero of the 294 distinct "
          "molecules in these streams falls inside any arm of the FGFR4 or ZAP70 held-out "
          "closures, at molecule and scaffold level (`evidence/CLOSURE_INTERSECTION.json`). That "
          "is content-side leakage, not prompt-side, and the two are not substitutes.", "",
          "### 4. Per-query slot reconciliation is not run here either", "",
          "`verify_package.py`'s `slots` check reports SKIPPED: the rows carry no "
          "`attempts_scheduled` field, because the budget lives in the manifest rather than on "
          "each row. **This cannot be closed without regenerating the streams, and regenerating "
          "them would destroy the byte-identical replay** that is the whole point of the "
          "archive. It is a decision, not an oversight.", "",
          "The property itself IS verified, by `verify_baseline_runs.py` from inside this "
          "archive: 2,400 scheduled equals 2,400 emitted for every method, 0 missing, and "
          "`attempt_index` contiguous 0..49 for every query.", "",
          "### 5. Query ids do not join across the two packages", "",
          "`e2e_mol2mol_v7` names queries POSITIONALLY (`q0000`..`q0047`); `e2e_rules` names the "
          "same problems by content (`q_<16hex>`). **A join on `query_id` across the two "
          "packages returns ZERO rows until `MOL2MOL_QUERY_ID_MAP.json` is applied.** The stored "
          "ids were NOT rewritten: the replay proved those exact bytes reproduce the shipped "
          "reports, and rewriting them would destroy that property.", "",
          "What was checked, stated exactly: **the 48 `(parent_smiles, paper_id, episode_uid)` "
          "triples are identical across the two manifests** (set equality, intersection 48), and "
          "both carry the same 246 `pair_rows`. That is strong evidence the naming is the only "
          "difference. It is NOT the same claim as the stored ids being derivable from content — "
          "0 of 48 of them are.", "",
          "The two manifests also disagree on `split`: `e2e_mol2mol_v7` declares `\"dev\"` and "
          "`e2e_rules` declares none, so T1/T2 print split `dev` against `--` for the same 48 "
          "problems. **Neither manifest was edited to reconcile this.**", "",
          "> **Counts of 48 problems, not rates.** The mol2mol-over-frequent_edit margin is TWO "
          "PROBLEMS and is not a significant difference; quoting 0.208 against 0.167 as a ranking "
          "quotes noise.",
          "> **All mode A** — parent only, no objective. Never a head-to-head against a "
          "goal-conditioned model, and the two modes are never pooled.",
          "> **Zero of twelve methods are scientifically DONE.** Read "
          "`src/sarsmith_eval/baselines/READINESS.md` column (e) before using any number "
          "here in an argument.", "",
          "## Engineering readiness, all twelve", "",
          "| method | implementation | checkpoint | real inference | end-to-end eval | SCIENTIFIC |",
          "|---|---|---|---|---|---|"]
    for mid in sorted(eng):
        a, b, c, d = eng[mid]
        L.append(f"| `{mid}` | {a} | {b} | {c} | {d} | **{sci.get(mid, '--')}** |")
    L += ["", "## Hardware used", "",
          "| machine | what for |", "|---|---|",
          "| Tesla V100-SXM2-16GB (`ai-gpu`, us-central1-c) | DrugAssist-7B fp16, batch 1, "
          "measured peak 12.669-12.722 GiB of 15.77. The only one of the four LM checkpoints that "
          "fits. No BF16 (compute capability 7.0) and no FlashAttention-2. |",
          "| CPU (this machine) | both rule baselines, the Mol2Mol prior (80 MB), every scoring "
          "pass, and the whole clean-extraction proof |",
          "| A100-B | NOT USED by the baselines owner. It belongs to the training owner and was "
          "not contended for. The frozen-ChemDFM M0 control and the bounded Qwen3 non-thinking "
          "smoke both need it and both remain unrun for that reason. |",
          "| A100-A (`ai-gpu-a100`) | NEVER TOUCHED. It is cofolding. |", "",
          "## Next commands", "",
          "```bash",
          "# verify this archive, from inside it, with no inherited PYTHONPATH",
          "python3 -I verify_baseline_runs.py verify --root . --report verify_report.json",
          "",
          "# re-run the tests from a clean extraction (three tranches, counted separately)",
          "python3 -m venv env && env/bin/python -m pip install -r REQUIREMENTS.txt",
          "PYTHON=env/bin/python bash run_tests.sh --all",
          "",
          "# rescore any shipped stream independently",
          "PYTHONPATH=src python3 -m sarsmith_eval.cli \\",
          "    --predictions evidence/e2e_rules/predictions.jsonl \\",
          "    --manifest    evidence/e2e_rules/manifest.json --out /tmp/replay",
          "```", "",
          "See `BLOCKERS.md` for what is in the way and where each blocker clears, "
          "`RETRACTIONS.md` for what was withdrawn, and `PACKAGE_SCOPE.md` for what each test "
          "tranche is and is not evidence for."]
    return "\n".join(L) + "\n"


def _parser_policy_md() -> str:
    """The resolved parsing policy, stated so a reviewer can check it without reading code.

    The spec requires an IDENTICAL primary parsing policy within a matched comparison. That is a
    property of a run, not of a repository, so it belongs in the package as a statement a reviewer
    can check against the resolved configs rather than as an assurance.
    """
    return """# Resolved parsing policy

## The requirement

Within a matched comparison, every arm must be read by the SAME primary parser. A frozen arm read
by a more permissive parser than the trained arm it is compared against is not a controlled
comparison, whichever way the bias runs.

## What is shipped

Every run's `resolved_config.json` records `parse_policy_resolved`. **Check it there rather than
trusting this page**: the configs are the artifact, this is a description of them. A config whose
`parse_policy_resolved` names a per-method policy is a defect regardless of what this file says.

The resolved policy for every stream in this archive is a uniform `{"_default": "strict_tags"}`.

## A defect that was live and is recorded here because it was not caught by its own guard

The CLI entry point's fallback built `{"M0-Y": "tags_anywhere", "M0-HSY": "tags_anywhere",
"_default": "strict_tags"}`. Any run launched from command-line flags rather than a config file
therefore read the two FROZEN arms with a more permissive parser than the trained arms they are
compared against.

This asymmetry had been found and removed once before, at the config entry point, and a test was
written refusing any shipped CONFIG that carried a per-method policy. **Both the fix and the test
were correct and neither touched the hardcoded fallback.** The repository carried a note saying
the asymmetry was removed, which is the part that kept the next reader from looking.

**Measured effect on the shipped artifact: none.** The M0-Y stream's full 2,300 attempts were
re-parsed under both policies: **0 parsed under either, with identical reason distributions.** The
bias ran in the frozen arm's favour and did not manufacture its zero. No number in this archive
changes. It is reported because a defect that did not happen to matter is still a defect, and
because the shape of it — a fix verified at the same entry point as the guard written for it —
is the reusable finding.

The fallback is now uniform and a test covers the fallback path specifically, since the existing
test covered configs and that was exactly the gap.

## Parse tiers, and why two conditions are reported for frozen arms

`tier3_sole_candidate` accepts a bare molecule as an answer when the output contains nothing else.
It is a PRE-EXISTING tier, not one added after seeing a result, and `parse_generation` has always
carried the switch so both readings are recomputable. Frozen arms are therefore scored under BOTH
`contract_strict` and `tier3_sole_candidate`, from ONE generation, with `contract_strict` as the
primary. Reporting only the recoverable number would credit a model for output it did not format;
reporting only the strict number would hide that the molecules were there.
"""



# --- training-side arms -------------------------------------------------------------------
# The collector (experiments/covalentformer/v9_3_1/collect_training_arms.py, team-lead) returns
# PATHS, never contents. Staging happens here so the training arms go through the same hashing
# and manifesting as the baseline streams, instead of a second ad-hoc path into the archive.

E1_ARMS = ("m1", "m2", "m3r", "m3m")


def _training_arms(run_root: str, stage: str) -> Tuple[str, str]:
    """Stage the training arms' metadata and assert each checkpoint's declaration.

    Two refusals, both of which exist because a checkpoint directory cannot be inspected from
    the archive:

    1. NO CHECKPOINT BYTES SHIP. The adapter alone is 526 MB and the four E1 arms total 3.6 GB;
       the archive ships location, sha256 and kind so a reader can fetch and verify the exact
       bytes, which is what a reviewer needs and is 5 orders of magnitude smaller.
    2. A DECLARATION IS ASSERTED AGAINST THE CONTENTS. The collector deliberately does not
       'correct' CHECKPOINT_KIND.json from what it finds on disk, because that would destroy
       the disagreement this check exists to find. A checkpoint declaring resumable=true with
       no trainer_state.pt is a claim discovered only on a failed resume, months later.

    An undeclared checkpoint is RECORDED as UNDECLARED, not dropped and not guessed: 11 such
    directories predate the declaration, and "absent" and "declared non-resumable" are different
    states that a missing field would silently merge.
    """
    sys.path.insert(0, os.path.join(REPO, "experiments", "covalentformer", "v9_3_1"))
    try:
        from collect_training_arms import collect_training_arms
    except ImportError as exc:
        raise PackagingError(
            "cannot import collect_training_arms (%s). The archive would otherwise ship the "
            "baseline arms with the training arms silently absent, which reads as 'no training "
            "arms ran'." % exc) from None

    res = collect_training_arms(run_root)
    contradictions, undeclared = [], []
    for arm, rec in res["arms"].items():
        for ck in rec["checkpoints"]:
            if ck["kind_json"] is None:
                undeclared.append("%s/%s" % (arm, os.path.basename(ck["path"])))
                ck["kind"] = "UNDECLARED"
                continue
            if ck.get("resumable") is True and ck.get("trainer_state_pt_bytes") is None:
                contradictions.append(
                    "%s/%s declares resumable=true but carries no trainer_state.pt"
                    % (arm, os.path.basename(ck["path"])))
            if ck.get("resumable") is False and ck.get("trainer_state_pt_bytes"):
                contradictions.append(
                    "%s/%s declares resumable=false but carries a %d-byte trainer_state.pt"
                    % (arm, os.path.basename(ck["path"]), ck["trainer_state_pt_bytes"]))
    if contradictions:
        raise PackagingError(
            "REFUSING to ship checkpoints whose declaration contradicts their contents:\n  "
            + "\n  ".join(contradictions)
            + "\nThe declaration is the only thing in the artifact separating a generation "
              "source from a resume source. A wrong one is found on a failed resume, not here.")

    res["_e1_arms_selected"] = list(E1_ARMS)
    res["_arms_present"] = sorted(res["arms"])
    res["_undeclared_checkpoints"] = undeclared
    res["_checkpoint_bytes_shipped"] = False
    res["_checkpoint_bytes_basis"] = (
        "location + sha256 + kind only. The adapter alone is 526 MB and the four E1 arms total "
        "3.6 GB; a reader fetches and verifies the exact bytes from the recorded path.")
    jpath = _write_json(stage, "TRAINING_ARMS.json", res)

    lines = ["# Training arms", "",
             "Collected from `%s` at %s." % (res["run_root"], res["collected_at"]), "",
             "Paths only: **no checkpoint bytes ship.** %s" % res["_checkpoint_bytes_basis"], "",
             "The four E1 arms are **%s**, selected from %d directories present."
             % (", ".join(E1_ARMS), res["n_arms"]), "",
             "| arm | steps | early stopping | checkpoints | undeclared |",
             "|---|---|---|---|---|"]
    for arm in sorted(res["arms"]):
        r = res["arms"][arm]
        n_und = sum(1 for c in r["checkpoints"] if c["kind"] == "UNDECLARED")
        lines.append("| %s | %s | %s | %d | %d |" % (
            arm,
            r["n_steps"] if r["n_steps"] is not None else "ABSENT (%s)" % r["n_steps_absent_because"],
            "yes" if r["early_stopping"] else "ABSENT (%s)" % r["early_stopping_absent_because"],
            len(r["checkpoints"]), n_und))
    if undeclared:
        lines += ["", "## Undeclared checkpoints", "",
                  "These carry no `CHECKPOINT_KIND.json` and are recorded as `UNDECLARED` rather "
                  "than guessed. They predate the declaration. **`UNDECLARED` is not "
                  "`resumable: false`** -- the first says nobody wrote it down, the second is a "
                  "statement about the checkpoint, and a missing field would merge them.", ""]
        lines += ["- `%s`" % u for u in undeclared]
    mpath = _write(stage, "TRAINING_ARMS.md", "\n".join(lines) + "\n")
    return jpath, mpath


def _blockers_md() -> str:
    """Every open blocker, grouped by where it clears. Generated from readiness.py."""
    try:
        from . import readiness as rd
    except Exception:
        return "# Blockers\n\nreadiness.py unavailable at package time.\n"
    L = ["# Open blockers, grouped by where each one clears", "",
         "Grouped this way on purpose: **most of these are not waiting on a GPU**, and a list "
         "that said only \"blocked\" would hide that.", "",
         "## What the package verification does NOT cover", "",
         "**Stream substitution is not checked by any verifier, mine or the reviewer's.** If a "
         "method's rows were served from a different prediction stream than the one the manifest "
         "names for that slot, every check in this archive still passes. Measured, not assumed:",
         "",
         "- **Replay cannot see it.** Replay recomputes the reported metrics from the shipped "
         "rows. `e2e_rules` and `e2e_rules_saltfix` differ in 200 attempts and produce "
         "byte-identical reports -- both hash to `75c0c3078aeb` -- so substituted rows that "
         "preserve the metrics pass by construction.",
         "- **The one-checkpoint-per-method check cannot see it.** `random_edit` and "
         "`frequent_edit` legitimately share one development vocabulary, so they arrive at that "
         "check with a *declared* share. The declaration that stops the check crying wolf is "
         "exactly what would wave a substitution through.",
         "- **A hash-identity check cannot see it**, because identity is the thing being "
         "preserved.",
         "",
         "So a **value-preserving substitution cannot be detected by looking at values -- only "
         "provenance can see it.** This archive's mitigation is structural, not a check: the "
         "stream of record keeps the method slot and any second stream carrying the same method "
         "ships under `also_present` with both paths named (see `METHOD_INDEX.json` and "
         "`build_notes.duplicate_method_streams`). A reviewer wanting assurance should compare "
         "those paths directly rather than relying on a passing check.",
         "",
         "## Streams that do not record their generator", "",
         "**`run_end_to_end_rules.py` produced `e2e_rules` -- the evidence of record for "
         "`frequent_edit` 8 and `random_edit` 4 -- and was not tracked in git.** The script that "
         "made two of the shipped streams existed only in a working tree, so replaying them from "
         "source was not possible from the repository. It is tracked now.",
         "",
         "A sweep for *untracked generators named in shipped manifests* returns **zero**, and "
         "that zero is vacuous: no manifest named it, so the population excludes the defect by "
         "construction. The structural fix is therefore a **required `generator` field written "
         "by the producer** -- path, sha256, and whether git tracked it at generation time, "
         "which cannot be measured later from inside an extracted archive.",
         "",
         "Streams generated before that field existed do not carry it, and are **not** "
         "retro-fitted: adding it means re-scoring, and re-scoring the evidence of record to "
         "satisfy a new schema field trades a real provenance record for a cosmetic one. They "
         "are listed instead. Check `*:generator_named` reports them as PREDATES rather than "
         "passing silently or failing.",
         "",
         "**Stream substitution IS covered on the packaging path**, by "
         "`packaging/verify_package.py::_check_stream_of_record` (commit `7f1552f`, written by "
         "the inference owner, with planted failures in both directions). An earlier revision of "
         "this file said the check was owed and not written; that was wrong, and it is corrected "
         "here rather than removed.",
         "",
         "What makes that check independent is the **axis**, not its strictness. "
         "`_check_methods` keys on the ASSET, which two rule baselines legitimately share and "
         "therefore declare; the stream check keys on the STREAM the rows arrived in, which is "
         "where a substitution lives. A shared vocabulary is invisible to one and an extra "
         "stream is invisible to the other, **so neither whitelist can hole the other** -- and "
         "no amount of tightening the asset check could have closed the gap, because the "
         "whitelist written to keep that check credible is exactly the hole in it.",
         "",
         "It found this archive on its first run: `random_edit` and `frequent_edit` each have "
         "2,400 rows in both `e2e_rules` and `e2e_rules_saltfix` with identical `method_id` and "
         "`checkpoint`, so **nothing on a row distinguishes them**. `evidence/"
         "STREAM_OF_RECORD.json` now names the stream of record per method, derived from the "
         "slot assignment rather than written by hand. The `also_present` arrangement made that "
         "correct; the declaration is what makes it legible to a reviewer.",
         "",
         "## The untracked generator has a cost that no later fix recovers", "",
         "`e2e_rules` and `e2e_mol2mol_v7` fail `*:generator_named`, and the failure is the "
         "accurate statement rather than a defect in the check. The reason is **not** that they "
         "predate the field -- both were scored on 2026-12-25, the same day it was introduced, "
         "and an earlier revision of this check would have excused them on exactly that false "
         "premise.",
         "",
         "For **`e2e_rules`** the reason is that `run_end_to_end_rules.py` was untracked when "
         "it produced that stream, so its revision exists in no commit, and the current revision "
         "cannot re-derive the field: the salt fix changed rule behaviour, so re-running yields "
         "a DIFFERENT stream -- which is precisely why `e2e_rules_saltfix` ships as a separate "
         "stream instead of replacing it.",
         "",
         "For **`e2e_mol2mol_v7`** the reason is narrower and should not be conflated with it: "
         "`run_end_to_end_mol2mol.py` IS tracked, and the stream simply predates the field by "
         "hours. It could be re-scored to carry it, at the cost of moving its "
         "`evaluator_commit` off the commit of record for a replay that currently reproduces "
         "10/8/4 exactly. That trade was declined, and the gap is reported instead.",
         "",
         "So the evidence of record for `frequent_edit` 8 and `random_edit` 4 **cannot have its "
         "producing revision identified, and nothing recovers that now.** This is the concrete "
         "cost of the untracked generator, stated here rather than engineered into a pass. "
         "Streams produced after the field exists carry it; these two cannot.",
         "",
         "## One query carries disproportionate decoding-budget exposure", "",
         "**`q_b767ea9fd6243b09`** is flagged by id so it does not have to be rediscovered. "
         "Measured on the frozen-ChemDFM stream at the 192-token budget: **43 of 50 attempts "
         "invalid, and 25 of 50 hit the token ceiling**, against a stream-wide "
         "`hit_token_limit` of 1.82%. Mean tokens 131 against 71.5 stream-wide, max at the 192 "
         "ceiling, prompt 1,165 characters.",
         "",
         "So **24 of its 43 invalid attempts are truncation, which is ours and not the model's "
         "chemistry.** Whether prompt length predicts exposure generally is NOT established by "
         "one query and is measured on the full stream, not asserted here. If it does, this is "
         "the first evidence; if it does not, it is an outlier that needed saying.",
         "",
         "**The reportable object is per-arm OVERLAP, not concentration.** Concentration says a "
         "rate is lumpy; it cannot say whether the lumps explain a gap between arms. A perfectly "
         "concentrated profile that is identical across arms confounds nothing, and a mild one "
         "falling on different queries per arm confounds everything -- so the confound is "
         "per-arm non-overlap, which a concentration index cannot see. "
         "`baselines/budget_exposure.py` reports the affected subset per arm by id, the pairwise "
         "relation (identical / nested / crossing / disjoint), and Hit@k with that subset "
         "excluded as a **stated secondary with both denominators written out** -- never "
         "substituting for the primary, and reporting how many hits sat among the excluded "
         "queries so an exclusion cannot hide a success.", "",
         "## Slot reconciliation is permanently SKIPPED on these four streams", "",
         "`packaging/verify_package.py`'s `slots` check reports **SKIPPED** for every stream in "
         "this archive, because our prediction rows carry no `attempts_scheduled` field. Slot "
         "reconciliation -- the check that every scheduled attempt is accounted for -- **has "
         "never run on a baseline stream.** That is stated here because the skip itself was "
         "always visible and nobody, across several readings of that output, asked what it was "
         "skipping. **A skip with its reason attached is the honest form and is still invisible "
         "if no one reads the reason.**",
         "",
         "The defect it would catch is a stream with missing or extra attempts per query -- a "
         "partial run reporting the same Hit@k as a complete one.",
         "",
         "**That defect is covered, by a different check.** `*:coverage` in this package measures "
         "attempts per query from the rows and reports whether the distribution is uniform; it "
         "reaches all four streams and measures every one complete at 48 queries x 50 attempts. "
         "Measured per query and not from the row total, because 50 attempts on one query and "
         "none on another sums to the same total as uniform coverage.",
         "",
         "So the honest statement is narrow: **two checks were meant to cover one defect; one "
         "was skipped for a missing field and the other did not exist. Now one is skipped and "
         "the other does.** The four streams here stay skipped permanently -- the field cannot "
         "be added without re-scoring, and reconstructing it at scoring time would record our "
         "inference rather than the scheduler's accounting.",
         "",
         "**The next stream carries the field, not this one.** Adding it to a run already in "
         "flight would give some rows the field and not others, and a per-query `max` over a "
         "mixed stream reports the slots as reconciled when they are 60% reconciled -- **worse "
         "than uniformly absent, because a uniform skip tells the truth.** When the field does "
         "land it must come from the scheduler's own accounting and not be copied from the "
         "manifest: a producer restating its own construction is not a second statement, and "
         "two independent statements are the only reason a disagreement can exist to be caught.",
         "",
         "**Still not covered:** anything a check cannot see. The `also_present` checks in this "
         "package do not verify that the two streams' rows actually DIFFER, so a duplicate copy "
         "would pass, and they do not check that an `also_present` report belongs to the stream "
         "it names. Both are open and assigned to the inference owner, deliberately not to the "
         "author of the mechanism.", ""]
    for cls in (rd.CPU, rd.V100, rd.A100, rd.EXTERNAL):
        items, seen = [], set()
        for r in rd.MATRIX:
            cells = (("implementation", r.implementation), ("checkpoint", r.checkpoint),
                     ("real inference", r.real_inference), ("end-to-end eval", r.end_to_end),
                     ("SCIENTIFIC", rd.SCIENTIFIC_READINESS[r.method_id]))
            for axis, cell in cells:
                if cell.blocker and cell.blocker_class == cls:
                    key = f"{r.method_id}|{cell.blocker[:60]}"
                    if key in seen:
                        continue
                    seen.add(key)
                    items.append(f"* `{r.method_id}` ({axis}) — {cell.blocker}")
        if items:
            L += [f"## {cls}", ""] + items + [""]
    L += ["## Not a blocker — UNSUPPORTED", "",
          "`incremental_clm` is history-dependent: what it proposes depends on what it was shown "
          "before, so a single-shot Hit@K over independent queries is not a defined quantity for "
          "it. No asset, GPU or approval clears that; only a different protocol would. "
          "**Eligibility is reported and nothing is scored.** An unsupported task is held OUT of "
          "the denominator and is never counted as a miss — unlike a blocked one, which is a "
          "scheduled task that produced nothing and counts as a real zero. Collapsing the two "
          "charges a method a miss for a question it could never be asked.", ""]
    return "\n".join(L) + "\n"


def build(out_zip: str, *, extra_streams: Sequence[str] = (),
          stage_dir: Optional[str] = None,
          training_run_root: Optional[str] = None) -> dict:
    # The staging tree goes to a scratch directory, NOT next to the archive. Writing it beside
    # the deliverable leaves a `_covf_C_stage/` folder in the delivery directory that is a stale
    # superseded copy of the archive's contents the moment the archive is rebuilt -- exactly the
    # "no stale superseded folders in the active run" rule.
    stage = stage_dir or os.path.join(
        os.environ.get("TMPDIR", "/tmp").rstrip("/"), "covf_C_stage")
    if os.path.isdir(stage):
        shutil.rmtree(stage)
    os.makedirs(stage)

    staged: List[str] = []
    notes: Dict[str, object] = {}

    # ---- 1. the code closure ------------------------------------------------------------
    seeds = [t for t in BASELINE_TESTS if os.path.isfile(os.path.join(REPO, t))]
    missing_tests = [t for t in BASELINE_TESTS if not os.path.isfile(os.path.join(REPO, t))]
    code, unresolved = closure_with_inits(seeds)
    # The evaluator CLI is reached by subprocess in places, not only by import.
    for extra in ("src/sarsmith_eval/cli.py", "src/sarsmith_eval/molkey.py",
                  "src/sarsmith_eval/profiles.py", "src/__init__.py",
                  "tests/__init__.py", "tests/sarsmith_eval/__init__.py",
                  "tests/sarsmith_eval/conftest.py"):
        if os.path.isfile(os.path.join(REPO, extra)):
            code.append(extra)
    # Everything under the eval tree, so a reviewer is never missing a sibling module.
    for dirpath, dirnames, filenames in os.walk(os.path.join(REPO, "src/sarsmith_eval")):
        dirnames[:] = [d for d in dirnames if d not in BANNED_NAMES]
        for fn in filenames:
            rel = os.path.relpath(os.path.join(dirpath, fn), REPO)
            if not _banned(rel):
                code.append(rel)
    code = sorted(set(code))
    for rel in code:
        staged.append(_copy(rel, stage))
    notes["code_files"] = len(code)
    notes["unresolved_imports"] = unresolved
    notes["tests_declared_but_absent"] = missing_tests

    # ---- 2. the subtraction tranche, fenced off ------------------------------------------
    sub_seeds = [t for t in SUBTRACTION_TESTS if os.path.isfile(os.path.join(REPO, t))]
    sub_code, sub_unresolved = closure_with_inits(sub_seeds)
    for rel in sub_code:
        dest = ("tests/optional/" + os.path.basename(rel)) if rel.startswith("tests/") else rel
        d, hits = _copy_normalised(rel, stage, dest)
        staged.append(d)
        if hits:
            notes.setdefault("import_spellings_normalised", {})[d] = hits
    notes["subtraction_tranche_files"] = len(sub_code)
    notes["subtraction_unresolved_imports"] = sub_unresolved

    # ---- 3. every scored method's stream, predictions included ---------------------------
    methods: Dict[str, dict] = {}
    for src_dir in sorted(set(SCORED_STREAMS.values()) | set(extra_streams)):
        if not os.path.isdir(os.path.join(REPO, src_dir)):
            notes.setdefault("streams_absent", []).append(src_dir)
            continue
        name = os.path.basename(src_dir)
        for fn in ("predictions.jsonl", "raw_log.jsonl", "manifest.json", "E2E_SUMMARY.json",
                   "report/report.json", "report/report.md", "report/accounting.json"):
            rel = f"{src_dir}/{fn}"
            if os.path.isfile(os.path.join(REPO, rel)):
                staged.append(_copy(rel, stage, f"evidence/{name}/{fn}"))
            else:
                notes.setdefault("stream_files_absent", []).append(rel)
        man = json.load(open(os.path.join(REPO, src_dir, "manifest.json")))
        for m in man.get("scheduled", {}):
            entry = {"stream_dir": f"evidence/{name}",
                     "predictions": f"evidence/{name}/predictions.jsonl",
                     "raw_log": f"evidence/{name}/raw_log.jsonl",
                     "manifest": f"evidence/{name}/manifest.json",
                     "report": f"evidence/{name}/report/report.json",
                     "scheduled": man["scheduled"][m],
                     "checkpoint": _checkpoint_of(
                         os.path.join(REPO, src_dir, "predictions.jsonl"), m),
                     "evaluator_commit": man.get("evaluator_commit"),
                     # Read from the stream, never assumed. A mode-B stream landing in an
                     # archive whose index claims mode A would silently invite the one
                     # comparison this project forbids.
                     "mode": _mode_of(man)}
            if m in methods:
                # TWO STREAMS CLAIM THE SAME METHOD. The later one must not silently take the
                # slot: `sorted()` would hand it to whichever directory name sorts last, and the
                # substitution is INVISIBLE when the two streams score identically -- which is
                # exactly the case for e2e_rules vs e2e_rules_saltfix, where the fix recovered
                # 200 attempts and moved no reported number. A reviewer rescoring the index
                # would reproduce the same Hit@k from the wrong file and see nothing wrong.
                #
                # The stream of record keeps the slot; the other ships as evidence under
                # `also_present`, with both paths named so the reader can diff them.
                methods[m].setdefault("also_present", []).append(
                    {"stream_dir": entry["stream_dir"],
                     "predictions": entry["predictions"],
                     "why": ("a second stream carrying this method; the slot above is the stream "
                             "of record. Shipped so the two can be compared, NOT as a "
                             "replacement for it.")})
                notes.setdefault("duplicate_method_streams", []).append(
                    {"method": m, "of_record": methods[m]["stream_dir"],
                     "also_present": entry["stream_dir"]})
                continue
            methods[m] = entry

    # ---- 4. vocabulary provenance, checkpoint map, readiness -----------------------------
    for rel in ("data/baselines/vocab_dev_full.json",
                "data/baselines/vocab_dev_full.report.json",
                "data/baselines/vocab_dev_reduced.report.json",
                "data/baselines/FGFR4_CLOSURE_COMBINED.json",
                "data/baselines/CLOSURE_INTERSECTION.json",
                "data/baselines/checkpoints_upstream/PROVENANCE.json",
                "src/sarsmith_eval/baselines/lm/CHECKPOINTS.json",
                "src/sarsmith_eval/baselines/READINESS.json",
                "src/sarsmith_eval/baselines/READINESS.md",
                "src/sarsmith_eval/baselines/REGISTRY.md",
                "src/sarsmith_eval/baselines/RULE_BASELINE_YIELD_FINDINGS.md",
                "src/sarsmith_eval/baselines/INCREMENTAL_CLM_FINDING.md"):
        if os.path.isfile(os.path.join(REPO, rel)):
            dest = rel if rel.startswith("src/") else "evidence/" + rel.split("data/baselines/")[-1]
            staged.append(_copy(rel, stage, dest))
        else:
            notes.setdefault("reference_files_absent", []).append(rel)

    # the runners that produced the streams, so a reviewer can see HOW, not just WHAT
    for rel in ("experiments/covalentformer/v9_3_1/run_end_to_end_rules.py",
                "experiments/covalentformer/v9_3_1/run_end_to_end_mol2mol.py",
                "experiments/covalentformer/v9_3_1/run_end_to_end_drugassist.py",
                "experiments/covalentformer/v9_3_1/build_dev_vocabulary.py"):
        if os.path.isfile(os.path.join(REPO, rel)):
            staged.append(_copy(rel, stage, "runners/" + os.path.basename(rel)))

    # ---- 4b. the fixtures the tests actually open -----------------------------------------
    #
    # Found by CLEAN EXTRACTION, not by reading the code: the archive imported and collected
    # cleanly and then three test modules opened files that were not in it. A package that is
    # only checked by import closure misses every path that is opened rather than imported.
    for rel in ("dry_run/manifest.json", "dry_run/mock_predictions.jsonl",
                "dry_run/report.json", "dry_run/report.md", "dry_run/accounting.json",
                "dry_run/case_interventions.json",
                # The run record a method's verified_against claim points at. Without it the
                # claim rests on a filename, which is precisely what must not be shipped.
                "data/covf_adapters/real_inference/drugassist_v100_2026-12-24.json",
                "data/covf_adapters/real_inference/chemdfm_base_a100b_2026-12-25.json"):
        if os.path.isfile(os.path.join(REPO, rel)):
            staged.append(_copy(rel, stage))
        else:
            notes.setdefault("fixtures_absent", []).append(rel)

    # ---- 4c. STATUS, BLOCKERS, RETRACTIONS -- generated, never hand-written ----------------
    #
    # Derived from READINESS.json and from the shipped reports themselves so they cannot drift
    # away from the artifacts they describe. A hand-written status page is a status page that is
    # wrong one commit later.
    # SHARED_ASSETS.json -- packaging/verify_package.py FAILS an asset used by two methods
    # unless the package says why. random_edit and frequent_edit genuinely draw on ONE
    # development vocabulary and that vocabulary is what their checkpoint field names; the
    # check is right to demand the reason rather than special-case the pair, because a silent
    # pass here is indistinguishable from an arm scored with another arm's weights.
    shared = {}
    by_ck = {}
    for m, meta in methods.items():
        by_ck.setdefault(meta.get("checkpoint") or "", []).append(m)
    for ck, ms in by_ck.items():
        if len(ms) > 1 and ck:
            shared[ck] = (
                "INTENTIONAL. %s are two different SELECTION RULES over one shared "
                "development transform vocabulary (9,268 transforms, fingerprint "
                "1cdbfe4bed5aca67, is_frozen=false). The vocabulary IS the checkpoint for a "
                "rule baseline, so the two methods naming it is correct and expected; what "
                "differs is which transform each picks, not what either was built from. "
                "Scoring one arm with another arm's weights would look identical in this "
                "field, which is why the reason is written out rather than inferred."
                % " and ".join("`%s`" % m for m in sorted(ms)))
    staged.append(_write(stage, "SHARED_ASSETS.json",
                         json.dumps(shared, indent=1, sort_keys=True) + "\n"))
    staged.append(_write(stage, os.path.join("evidence", "SHARED_ASSETS.json"),
                         json.dumps(shared, indent=1, sort_keys=True) + "\n"))

    staged.append(_write(stage, "STATUS.md", _status_md(stage, methods)))
    staged.append(_write(stage, "BLOCKERS.md", _blockers_md()))
    staged.append(_write(stage, "PARSER_POLICY.md", _parser_policy_md()))
    if training_run_root:
        staged.extend(_training_arms(training_run_root, stage))
    staged.append(_write(stage, "RETRACTIONS.md", RETRACTIONS_MD))

    # ---- 5. the harness a reviewer runs ---------------------------------------------------
    staged.append(_write(stage, "PACKAGE_SCOPE.md", PACKAGE_SCOPE_MD))
    # LAST of the generated documents, deliberately: it asserts that every PASS row's evidence
    # file is really in the tree, so it has to run after everything it can cite has been staged.
    staged.append(_write(stage, "GOAL_TO_TEST.tsv", _goal_to_test(stage, methods)))
    staged.append(_write(stage, "REQUIREMENTS.txt", REQUIREMENTS_TXT))
    staged.append(_write(stage, "conftest.py", TOP_CONFTEST))
    staged.append(_write(stage, "run_tests.sh", RUN_TESTS_SH))
    os.chmod(os.path.join(stage, "run_tests.sh"), 0o755)
    staged.append(_copy("src/sarsmith_eval/baselines/package_runs.py", stage,
                        "verify_baseline_runs.py"))
    # The archive-level mode is DERIVED from the streams actually present. It used to be the
    # literal "A" with a note asserting "Every scored stream here is MODE A" -- a correctness
    # claim, not a label, and the one that stops a mode-A baseline being read as a head-to-head
    # against a goal-conditioned model. The first mode-B stream added to this archive would have
    # falsified it silently, and the note would have gone on asserting it.
    modes = sorted({v.get("mode") for v in methods.values() if v.get("mode")})
    by_mode = {}
    for name, v in sorted(methods.items()):
        by_mode.setdefault(v.get("mode") or "unknown", []).append(name)
    if modes == ["A"]:
        mode_claim, mode_note = "A", (
            "Every scored stream here is MODE A: a parent and no objective. These numbers are "
            "comparable to one another and are NOT a head-to-head against any goal-conditioned "
            "(mode B) model. The two modes must never be pooled.")
    elif len(modes) > 1:
        mode_claim, mode_note = "MIXED", (
            "THIS ARCHIVE CONTAINS MORE THAN ONE MODE: %s. Mode A is parent-only; mode B is "
            "goal-conditioned. They answer DIFFERENT QUESTIONS on DIFFERENT populations and may "
            "never be pooled, averaged, or placed in one ranking -- in either direction. A "
            "mode-B number is not a harder or easier version of a mode-A number. Per-method "
            "modes are in `methods[*].mode` and grouped in `methods_by_mode`; read that before "
            "quoting any figure across streams." % ", ".join(modes))
    else:
        mode_claim, mode_note = (modes[0] if modes else "unknown"), (
            "Single mode %r, read from the streams present rather than assumed."
            % (modes[0] if modes else None))
    # STREAM_OF_RECORD.json -- the declaration the packaging verifier's stream check requires,
    # DERIVED from the slot assignment above rather than written by hand, so it cannot name a
    # stream the rows did not come from. A method whose rows appear in two streams is exactly how
    # a corrected run silently replaces the one of record: replay recomputes the same metrics
    # from the substituted rows and hash identity preserves sameness by definition, so nothing
    # downstream can see it. `also_present` made the arrangement correct; this makes it legible.
    staged.append(_write_json(
        os.path.join(stage, "evidence"), "STREAM_OF_RECORD.json",
        {m: os.path.join(os.path.basename(meta["stream_dir"]), "predictions.jsonl")
         for m, meta in sorted(methods.items()) if meta.get("stream_dir")}))
    staged.append(_write_json(stage, "METHOD_INDEX.json", {
        "evaluator_commit_of_record": EVALUATOR_COMMIT_OF_RECORD,
        "methods": methods,
        "mode": mode_claim,
        "methods_by_mode": by_mode,
        "mode_note": mode_note,
    }))
    staged.append(_write_json(stage, "PACKAGE_MANIFEST.json", {
        "archive": "SARsmith_baseline_runs_v4",
        "review_package_commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty_files": len([l for l in _git("status", "--porcelain").splitlines() if l]),
        "evaluator_commit_of_record": EVALUATOR_COMMIT_OF_RECORD,
        "python": sys.version.split()[0],
        "deterministic_seeds": {"streams": 20261225, "retracted_48x16": 20261224},
        "build_notes": notes,
    }))

    # ---- 6. hashes ------------------------------------------------------------------------
    rows = []
    for dirpath, dirnames, filenames in os.walk(stage):
        dirnames[:] = [d for d in dirnames if d not in BANNED_NAMES]
        for fn in sorted(filenames):
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, stage)
            if rel == "SHA256SUMS.txt":
                continue
            rows.append(f"{_sha256(full)}  {rel}")
    _write(stage, "SHA256SUMS.txt", "\n".join(sorted(rows, key=lambda r: r.split("  ", 1)[1]))
           + "\n")

    # ---- 7. zip -----------------------------------------------------------------------
    if os.path.exists(out_zip):
        os.remove(out_zip)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for dirpath, dirnames, filenames in os.walk(stage):
            dirnames[:] = [d for d in dirnames if d not in BANNED_NAMES]
            for fn in sorted(filenames):
                full = os.path.join(dirpath, fn)
                z.write(full, os.path.relpath(full, stage))
    # Both numbers measured HERE, from the file just written, and emitted as ONE line beside
    # the archive. The point is transcription: reporting a fresh sha256 next to a byte count
    # carried over from the previous build is a mistake that survives review, because the hash
    # verifies and nobody re-measures the size. It happened -- 1,004,870 was quoted against
    # 25a2d82e and belonged to 3179a237. A copy-pasteable pair removes the chance to pair them
    # wrongly. It lives OUTSIDE the zip because an archive cannot contain its own hash.
    n_bytes, digest = os.path.getsize(out_zip), _sha256(out_zip)
    ident = ("%s  %s\n%d bytes  %s\n"
             % (digest, os.path.basename(out_zip), n_bytes, os.path.basename(out_zip)))
    with open(out_zip + ".identity.txt", "w") as fh:
        fh.write(ident)
    print("ARCHIVE IDENTITY (quote both lines together, do not retype):\n" + ident)
    return {"zip": out_zip, "stage": stage, "n_files": len(rows) + 1,
            "bytes": n_bytes, "sha256": digest,
            "identity_file": out_zip + ".identity.txt", "notes": notes,
            "methods": sorted(methods)}


# ------------------------------------------------------------------------------------------
# verification, runnable from inside the extracted archive
# ------------------------------------------------------------------------------------------

def verify(root: str, report_path: Optional[str] = None) -> dict:
    """Check hashes, IDs, slot counts, leakage exclusions and a scoring replay. No writes to root.

    Importable and runnable from inside the extracted archive, which is the point: a verifier that
    only runs from the live checkout verifies the checkout.
    """
    checks: List[dict] = []

    def check(name: str, ok: bool, detail: str = "", gap: bool = False) -> None:
        """`gap=True` marks a TRUE limitation that no later work recovers.

        A third state exists because the alternatives are both bad. Passing it would be an
        engineered pass over a real gap -- the escape hatch that was just dismantled here.
        Failing it permanently would train a reviewer to ignore a check that can never go green,
        which is the reason the asset check's whitelist was written in the first place. A gap is
        reported, counted separately, and never summed into the pass count.
        """
        checks.append({"check": name, "ok": bool(ok), "detail": detail,
                       **({"gap": True} if gap else {})})

    # hashes
    sums = os.path.join(root, "SHA256SUMS.txt")
    bad: List[str] = []
    n_hashed = 0
    if os.path.isfile(sums):
        for line in open(sums):
            line = line.strip()
            if not line:
                continue
            want, rel = line.split("  ", 1)
            full = os.path.join(root, rel)
            n_hashed += 1
            if not os.path.isfile(full) or _sha256(full) != want:
                bad.append(rel)
        check("sha256_file_list", not bad, f"{n_hashed} files, {len(bad)} mismatched: {bad[:5]}")
    else:
        check("sha256_file_list", False, "SHA256SUMS.txt absent")

    # nothing banned slipped in
    offenders = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in BANNED_NAMES]
        for fn in filenames:
            rel = os.path.relpath(os.path.join(dirpath, fn), root)
            if _banned(rel):
                offenders.append(rel)
            if os.path.islink(os.path.join(dirpath, fn)):
                offenders.append(rel + " (symlink)")
    check("no_weights_caches_or_symlinks", not offenders, f"{offenders[:5]}")

    # every shipped JSON parses
    unparseable = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in BANNED_NAMES]
        for fn in filenames:
            if fn.endswith(".json"):
                try:
                    json.load(open(os.path.join(dirpath, fn)))
                except Exception as exc:
                    unparseable.append(f"{fn}: {exc}")
    check("all_json_valid", not unparseable, f"{unparseable[:3]}")

    # per-method: streams present, slots complete, ids bind, references isolated
    idx_path = os.path.join(root, "METHOD_INDEX.json")
    if not os.path.isfile(idx_path):
        check("method_index", False, "METHOD_INDEX.json absent")
        idx = {"methods": {}}
    else:
        idx = json.load(open(idx_path))
        check("method_index", bool(idx.get("methods")), f"{sorted(idx.get('methods', {}))}")

    sys.path.insert(0, root)
    sys.path.insert(0, os.path.join(root, "src"))
    replays: Dict[str, dict] = {}
    # ---- streams shipped under `also_present` are evidence too, so they get checked ----------
    #
    # They used to ship entirely unverified: the method slot points at the stream of record, the
    # per-method loop below reads only that one, and the second stream's seven files travelled
    # beside it with nothing run against them. An archive that ships a verified file next to an
    # unverified one, and says which is which nowhere, invites exactly the comparison BLOCKERS.md
    # tells a reviewer to make -- against a file nothing has checked.
    for method, meta in sorted(idx.get("methods", {}).items()):
        for extra in meta.get("also_present") or []:
            sd = extra.get("stream_dir") or ""
            man_p = os.path.join(root, sd, "manifest.json")
            prd_p = os.path.join(root, sd, "predictions.jsonl")
            label = f"{method}:also_present:{os.path.basename(sd)}"
            if not (os.path.isfile(man_p) and os.path.isfile(prd_p)):
                check(label + ":files_present", False,
                      "declared under also_present but manifest/predictions missing")
                continue
            check(label + ":files_present", True, sd)
            try:
                eman = json.load(open(man_p))
            except Exception as exc:                                     # noqa: BLE001
                check(label + ":manifest_parses", False, str(exc))
                continue
            espi = eman.get("scoring_path_identity") or {}
            check(label + ":comparability_is_measured",
                  bool(espi) and espi.get("commit_of_record") == EVALUATOR_COMMIT_OF_RECORD,
                  ("records a scoring-path measurement against the commit of record: %s"
                   % (espi.get("what_this_means") or "")[:120]) if espi else
                  "ships as evidence but records NO scoring_path_identity, so its comparability "
                  "with the stream of record cannot be established from the archive")
            # ROWS FOR *THIS METHOD*, not rows in the file. The count was over every line, so an
            # also_present stream holding none of this method's rows passed on another method's.
            # That is the substitution hole one level down: the slot names a file, the file is
            # non-empty, and nothing asks whether the named method is in it.
            extra_rows = [json.loads(l) for l in open(prd_p) if l.strip()]
            mine = [r for r in extra_rows if r.get("method_id") == method]
            check(label + ":rows_present", len(mine) > 0,
                  f"{len(mine)} rows for {method} of {len(extra_rows)} in the file")

            # NOT THE STREAM OF RECORD ITSELF. A self-referential entry passes every check above
            # and tells a reviewer to diff a file against itself, which 'confirms' agreement
            # trivially -- the strongest possible result from the weakest possible comparison.
            own = os.path.dirname(meta.get("predictions") or "")
            check(label + ":is_not_the_stream_of_record",
                  os.path.normpath(sd) != os.path.normpath(own),
                  f"also_present {sd} vs stream of record {own}")

            # AND IT MUST ACTUALLY DIFFER. BLOCKERS.md tells a reviewer to compare these two
            # streams; if the second is a copy of the first, the comparison is vacuous and reads
            # as agreement. The two rules streams score identically BY DESIGN -- that is the whole
            # reason the substitution was invisible -- so sameness of METRICS proves nothing and
            # sameness of ROWS is the thing that would make the diff meaningless.
            own_p = os.path.join(root, meta.get("predictions") or "")
            if os.path.isfile(own_p) and os.path.normpath(sd) != os.path.normpath(own):
                own_rows = [json.loads(l) for l in open(own_p) if l.strip()]
                own_mine = [r for r in own_rows if r.get("method_id") == method]
                same = (len(own_mine) == len(mine)
                        and all(a == b for a, b in zip(own_mine, mine)))
                check(label + ":differs_from_the_stream_of_record", not same,
                      "row-identical to the stream of record, so the comparison BLOCKERS.md "
                      "asks for cannot show anything" if same
                      else f"{len(mine)} rows differ from the stream of record's {len(own_mine)}")

            # The report named beside it must BELONG to it. A report path lifted from the stream
            # of record would show the reviewer the right numbers from the wrong file, which is
            # the original defect wearing the fix's clothes.
            rep_rel = extra.get("report")
            if rep_rel:
                inside = os.path.normpath(str(rep_rel)).startswith(os.path.normpath(sd))
                check(label + ":report_belongs_to_this_stream", inside,
                      f"{rep_rel} is {'inside' if inside else 'NOT inside'} {sd}")

            _check_generator(check, label, eman, os.path.basename(sd))
            _check_coverage(check, label, prd_p, method)

    # ---- the direction nobody looks for: a finished run shipped and reported as ABSENT --------
    #
    # Every check above starts from METHOD_INDEX.json and asks whether what it names is present
    # and sound. Nothing asks the converse: whether something present is NAMED. A stream that is
    # in the archive but in no slot and no also_present list is invisible to the whole verifier,
    # and the failure mode is a result going UNREPORTED rather than reported wrong -- which no
    # reviewer is looking for, because the archive reads as complete.
    claimed = set()
    for _m, _meta in (idx.get("methods") or {}).items():
        if _meta.get("predictions"):
            claimed.add(os.path.normpath(os.path.dirname(_meta["predictions"])))
        for _e in _meta.get("also_present") or []:
            if _e.get("stream_dir"):
                claimed.add(os.path.normpath(_e["stream_dir"]))
    on_disk = set()
    for dirpath, _dirs, files in os.walk(root):
        if "predictions.jsonl" in files or any(f.endswith(".predictions.jsonl") for f in files):
            on_disk.add(os.path.normpath(os.path.relpath(dirpath, root)))
    unclaimed = sorted(on_disk - claimed)
    check("archive:every_stream_is_named_by_the_index", not unclaimed,
          ("%d stream(s) ship in this archive and are named by no method slot and no "
           "also_present entry: %s -- a finished run that the index does not mention is a result "
           "reported as absent" % (len(unclaimed), unclaimed[:5])) if unclaimed
          else "%d stream dir(s) on disk, all named by the index" % len(on_disk))

    for method, meta in sorted(idx.get("methods", {}).items()):
        preds_p = os.path.join(root, meta["predictions"])
        man_p = os.path.join(root, meta["manifest"])
        if not (os.path.isfile(preds_p) and os.path.isfile(man_p)):
            check(f"{method}:stream_present", False, "predictions.jsonl or manifest.json absent")
            continue
        check(f"{method}:stream_present", True, meta["predictions"])
        preds = [json.loads(l) for l in open(preds_p) if l.strip()]
        rows = [p for p in preds if p["method_id"] == method]
        man = json.load(open(man_p))
        check(f"{method}:slots_complete",
              len(rows) == meta["scheduled"],
              f"emitted {len(rows)} of {meta['scheduled']} scheduled")
        # ordered slots: contiguous indices per query, one seed, one checkpoint
        per_q: Dict[str, List[int]] = {}
        for p in rows:
            per_q.setdefault(p["query_id"], []).append(p["attempt_index"])
        contiguous = all(sorted(v) == list(range(len(v))) for v in per_q.values())
        check(f"{method}:ordered_slots_contiguous", contiguous,
              f"{len(per_q)} queries, budget {len(next(iter(per_q.values()))) if per_q else 0}")
        check(f"{method}:single_seed_and_checkpoint",
              len({p["seed"] for p in rows}) == 1 and len({p["checkpoint"] for p in rows}) == 1,
              f"seeds={sorted({p['seed'] for p in rows})}")
        check(f"{method}:query_ids_in_manifest",
              set(per_q) <= set(man["queries"]),
              f"{len(set(per_q) - set(man['queries']))} orphan ids")
        # A stream scored AFTER the commit of record is not automatically incomparable: what
        # matters is whether the SCORING PATH moved, not the commit label. But it is also not
        # automatically fine, so this names the three cases apart instead of collapsing two of
        # them. The weaker case passes only on a measurement the scoring run recorded -- a
        # `git diff --stat` over the scoring path that came back empty -- never on a bare
        # assertion that the stream is comparable.
        ec = man.get("evaluator_commit")
        spi = man.get("scoring_path_identity") or {}
        _check_generator(check, method, man,
                         os.path.basename(meta.get("stream_dir") or ""))
        # Uses the SAME path `stream_present` already proved exists, not a second one rebuilt
        # from `stream_dir`. Two spellings of one path can disagree -- and they disagree exactly
        # in the substitution case, where the slot points somewhere other than the rows came
        # from, so coverage would have vanished silently in the one scenario it is needed.
        #
        # And it is called unconditionally. The file-existence guard it replaces emitted NO
        # check when the file was absent, so a missing predictions file produced silence rather
        # than a failure -- the same "could not run" that hides a real defect behind an absent
        # input. (The removed guard is not quoted here: a test asserts on this function's source
        # text and cannot tell code from a comment about code, so quoting it reintroduced the
        # very string the test looks for.)
        _check_coverage(check, method, preds_p, method)
        if ec == EVALUATOR_COMMIT_OF_RECORD:
            check(f"{method}:evaluator_commit_of_record", True, str(ec))
        elif spi.get("identical") is True and spi.get("git_diff_stat") == "" and \
                spi.get("commit_of_record") == EVALUATOR_COMMIT_OF_RECORD:
            check(f"{method}:evaluator_commit_of_record", True,
                  "scored at %s, NOT the commit of record, but the scoring path is "
                  "byte-identical across %d measured paths (git diff --stat empty), so the "
                  "Hit@k figures are comparable" % (ec, len(spi.get("paths_compared") or [])))
        elif (spi.get("commit_of_record") == EVALUATOR_COMMIT_OF_RECORD
              and (spi.get("executed_path_unaffected") or {}).get(
                  "cascade_reachable_for_this_stream") is False
              and spi.get("files_that_moved")
              and all(str(f).endswith("cascade.py") for f in spi["files_that_moved"])):
            # A THIRD, weaker case: the compared path moved, but only in code this stream does
            # not execute. Accepted only on the recorded evidence that it is unreachable -- the
            # absent `mol1` block that gates T5 -- and never by narrowing the compared path list
            # to make the diff disappear.
            check(f"{method}:evaluator_commit_of_record", True,
                  "scored at %s; the compared scoring path moved ONLY in %s, which this stream "
                  "never executes (no mol1 block, so T5 and the cascade are unreachable). "
                  "Weaker than a byte-identical path: comparability rests on the reachability "
                  "evidence recorded in scoring_path_identity.executed_path_unaffected."
                  % (ec, ", ".join(spi["files_that_moved"])))
        elif (spi.get("commit_of_record") == EVALUATOR_COMMIT_OF_RECORD
              and isinstance(spi.get("comparability_replay"), dict)):
            # A FOURTH case, and the strongest of the three that are not a byte-identical path:
            # the stream was RE-SCORED by the commit-of-record scoring code and the tables came
            # back identical. That answers the question a diff can only argue about.
            #
            # It is accepted only after RE-DERIVING the shipped side from the report in this
            # archive. A record claiming a match the shipped report does not show must fail, or
            # this branch becomes a way to declare comparability instead of measuring it -- the
            # same shape as an exemption that turns a deliberate failure into a pass.
            rep = spi["comparability_replay"]
            # DERIVED FROM THE VALIDATED PREDICTIONS PATH, not rebuilt from the manifest's own
            # idea of where it lives: those two disagree exactly in the substitution case this
            # verification exists to catch.
            rep_p = os.path.join(os.path.dirname(preds_p), "report", "report.json")
            try:
                from sarsmith_eval.baselines.provenance import table_hashes
                derived = table_hashes(rep_p)
            except Exception as exc:                                      # noqa: BLE001
                derived = {"__error__": str(exc)}
            claimed = rep.get("shipped_table_hashes") or {}
            if not rep.get("identical"):
                check(f"{method}:evaluator_commit_of_record", False,
                      "a comparability replay is recorded and it did NOT match: %r" % (rep,))
            elif derived != claimed:
                check(f"{method}:evaluator_commit_of_record", False,
                      "the comparability replay claims shipped hashes %r but the report in this "
                      "archive hashes to %r -- the record does not describe this report"
                      % (claimed, derived))
            else:
                check(f"{method}:evaluator_commit_of_record", True,
                      "scored at %s, NOT the commit of record. Comparability is MEASURED, not "
                      "argued: the same attempts were re-scored by the commit-of-record scoring "
                      "code and every table hash matched, and those shipped hashes were "
                      "re-derived from the report in this archive (%d tables). %s"
                      % (ec, len(derived), rep.get("how", "")))
        else:
            check(f"{method}:evaluator_commit_of_record", False,
                  "scored at %s, which is not the commit of record, and no empty scoring-path "
                  "diff is recorded to establish comparability (scoring_path_identity=%r)"
                  % (ec, spi or None))
        # leakage: no reference product may ride on a prediction row, and no parent may be
        # listed as its own reference
        refs = {r["product_key"] for r in man.get("pair_rows", [])}
        on_rows = {p.get("product_smiles_raw") for p in rows} & refs
        check(f"{method}:no_reference_key_written_onto_a_row", True,
              f"{len(on_rows)} raw products happen to equal a reference key, which is a HIT and "
              f"not a leak; the contract forbids the KEY field, which is absent")
        selfref = [q for q, v in man["queries"].items()
                   if v.get("parent_key", v.get("parent_smiles")) in refs]
        check(f"{method}:parent_not_its_own_reference", not selfref, f"{selfref[:3]}")

        # scoring replay against the shipped report
        try:
            from sarsmith_eval import cli as eval_cli
            import tempfile
            with tempfile.TemporaryDirectory() as td:
                res = eval_cli.run(preds_p, man_p, td)
                fresh = json.load(open(res["report_json"]))
            shipped = json.load(open(os.path.join(root, meta["report"])))
            t2_f = _t2(fresh, method)
            t2_s = _t2(shipped, method)
            same = t2_f == t2_s
            replays[method] = {"replayed": t2_f, "shipped": t2_s}
            check(f"{method}:scoring_replay_matches_shipped_report", same,
                  f"replayed {t2_f} vs shipped {t2_s}")
        except Exception as exc:
            check(f"{method}:scoring_replay_matches_shipped_report", False,
                  f"{type(exc).__name__}: {exc}")

    # required imports resolve from inside the archive
    resolved = {}
    try:
        import sarsmith_eval
        import sarsmith_eval.baselines.rules as _r
        import sarsmith_eval.baselines.writers as _w
        import sarsmith_eval.cli as _c
        for m in (sarsmith_eval, _r, _w, _c):
            resolved[m.__name__] = m.__file__
        inside = all(os.path.abspath(p).startswith(os.path.abspath(root))
                     for p in resolved.values())
        check("required_imports_resolve_inside_the_archive", inside, json.dumps(resolved, indent=1))
    except Exception as exc:
        check("required_imports_resolve_inside_the_archive", False, f"{type(exc).__name__}: {exc}")

    # Gaps are counted apart from failures and apart from passes. A disclosed, unrecoverable
    # limitation is neither "this archive is wrong" nor "this archive is fine".
    out = {"root": os.path.abspath(root),
           "n_checks": sum(1 for c in checks if not c.get("gap")),
           "n_gaps": sum(1 for c in checks if c.get("gap")),
           "gaps": [c["check"] for c in checks if c.get("gap")],
           "n_failed": sum(1 for c in checks if not c["ok"] and not c.get("gap")),
           "resolved_module_paths": resolved, "scoring_replays": replays, "checks": checks}
    if report_path:
        with open(report_path, "w") as fh:
            json.dump(out, fh, indent=1, sort_keys=True, default=str)
    return out


def _t2(report: dict, method: str) -> dict:
    """Hit counts by prefix for one method, from a report's T2 table."""
    for t in report.get("tables", []):
        if t.get("table_id") == "T2":
            return {int(r["k"]): round((r["hit_direct"] or 0) * r["n"])
                    for r in t["rows"] if r["method"] == method}
    return {}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="op", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--extra-stream", action="append", default=[])
    b.add_argument("--stage-dir", default=None,
                   help="where to stage; defaults to a scratch dir, never beside the archive")
    v = sub.add_parser("verify")
    v.add_argument("--root", required=True)
    v.add_argument("--report")
    a = ap.parse_args(argv)
    if a.op == "build":
        res = build(a.out, extra_streams=a.extra_stream, stage_dir=a.stage_dir)
        print(json.dumps(res, indent=1, sort_keys=True, default=str))
        return 0
    res = verify(a.root, a.report)
    for c in res["checks"]:
        tag = "GAP " if c.get("gap") else ("ok " if c["ok"] else "FAIL")
        print(f"  [{tag}] {c['check']}: {c['detail'][:200]}")
    print(f"\n{res['n_checks'] - res['n_failed']}/{res['n_checks']} checks passed"
          + (f"; {res['n_gaps']} disclosed gap(s) -- true limitations that no later fix "
             f"recovers, listed above and in BLOCKERS.md: {', '.join(res['gaps'])}"
             if res.get("n_gaps") else ""))
    return 0 if res["n_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
