"""Make this suite independent of where and how pytest was invoked.

Two machine-specific assumptions were baked into the suite instead of into absolute paths, which
is why a grep for absolute home-directory paths finds nothing and the problem is still real:

1. **Import path.** Most modules import ``src.covalentformer_eval.*`` (repository layout) while
   the audit modules import ``covalentformer_eval.*`` (installed layout). Collection therefore
   only succeeded with ``PYTHONPATH=src`` set by hand on the command line -- an invocation detail
   living in somebody's shell history rather than in the repository.

2. **Working directory.** ``test_cli`` launches ``python -m src.covalentformer_eval.cli`` with
   ``cwd=os.getcwd()``, and the independent v2 test file reads its inputs from ``dry_run/``
   relative to the current directory. Both silently depend on pytest having been started from the
   package root, and both fail with a confusing error anywhere else.

The package root is LOCATED, never assumed: walking up for ``src/covalentformer_eval`` works from
the repository and from an unpacked review package, which sit at different depths. A hardcoded
``parents[2]`` works in exactly one of the two layouts and fails at import in the other, before
any message can explain why.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest


def _package_root() -> Path:
    here = Path(__file__).resolve()
    for cand in here.parents:
        if (cand / "src" / "covalentformer_eval").is_dir():
            return cand
    raise RuntimeError(
        f"cannot locate src/covalentformer_eval above {here}. Run the suite from the repository "
        "or from an unpacked review package.")


ROOT = _package_root()

# Both spellings resolve, whichever layout a module was written against.
for entry in (str(ROOT), str(ROOT / "src")):
    if entry not in sys.path:
        sys.path.insert(0, entry)


@pytest.fixture(scope="session", autouse=True)
def _run_from_package_root():
    """Run the whole suite from the package root, wherever pytest was started.

    Session-scoped and autouse because the dependency is not per-test: a subprocess launched with
    ``cwd=os.getcwd()`` and a fixture reading ``dry_run/`` both read the process-wide directory.
    Restored afterwards so a wider test run is not left somewhere it did not ask to be.
    """
    prev = os.getcwd()
    os.chdir(ROOT)
    try:
        yield ROOT
    finally:
        os.chdir(prev)


@pytest.fixture(scope="session")
def package_root() -> Path:
    """The located package root, for tests that need to build a path rather than a cwd."""
    return ROOT


@pytest.fixture(scope="session")
def dry_run_dir(package_root: Path) -> Path:
    """The committed dry-run artefacts, as an absolute path.

    Regenerate with::

        python experiments/covalentformer/v9_3_1/eval_dry_run.py --out dry_run
    """
    d = package_root / "dry_run"
    if not (d / "manifest.json").exists():
        pytest.skip(f"dry-run inputs absent at {d}; regenerate with eval_dry_run.py --out dry_run")
    return d
