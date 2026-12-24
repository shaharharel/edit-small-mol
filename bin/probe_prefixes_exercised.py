"""Are the declared prefix grids EXERCISED, or only gated? Ask the report, not the source.

This is the diagnostic that found the v7 defect, kept in the package as the regression's red
state. It is deliberately not a unit test: it declares a nested grid on the SHIPPED dry-run
fixture, runs the real CLI end to end, and asks the resulting report how many distinct K it
actually computed at. Reading ``cli.py`` and inferring would not have been evidence; a grid that
is checked and then discarded looks correct in the source, because the check is real.

WHAT THIS SCRIPT PRINTS ON THE v6 TREE (measured 2026-12-24, exit status 1):

    T2  declared k_values : [1, 3, 5]
        title             : Historical literature recovery at k=5
        DISTINCT K COMPUTED: []

    T5  declared k_values : [1, 3, 5]
        DISTINCT K COMPUTED: []             <- MANIFEST.md v6 §13 recorded this one honestly

Read the two T2 lines together, because apart they mislead. v6 *did* compute one recovery result
and its title says so correctly: ``at k=5``. The distinct-K count is empty because that result
carried no per-row ``@K`` label at all -- this script counts K off the rows, which is the thing
that has to exist for three results to be distinguishable. An earlier version of this probe read
the K off ``notes.budget`` instead and printed ``[5]``, and that number is the more flattering of
the two: it says the budget was recorded, not that the grid was reported at.

Either way the finding is the same one: of 1, 3 and 5, exactly one was computed.

BE PRECISE ABOUT WHICH FAILURE THIS IS. Nothing was mislabelled. The one T2 that existed was
correctly titled at the K it used, and there was no @K in T5 to be wrong. The missing results
were ABSENT, not incorrect. "The evaluator reported a wrong number" and "the evaluator never
computed two of the three numbers that were asked for" are different failures with different
consequences, and only the second was ever true here.

The mechanism, for the record: ``cli.py`` built ``lit_prefixes`` from the manifest's
``k_values``, handed it to ``_check_task_profile``, and handed it to nothing else. Scoring took a
single scalar ``budget``. So the budget gate proved the schedule was *declared* correctly and
nothing proved recovery was *computed* at each K.

Run it from an unpacked package or the repository::

    python bin/probe_prefixes_exercised.py

Exit status is 0 when every declared prefix was computed and 1 when any was only declared, so it
can stand in a check as well as be read.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path


def _package_root() -> Path:
    """Located, never assumed: the repository and an unpacked package sit at different depths."""
    here = Path(__file__).resolve()
    for cand in here.parents:
        if (cand / "src" / "covalentformer_eval").is_dir():
            return cand
    raise SystemExit(
        f"cannot locate src/covalentformer_eval above {here}. Run this from the repository or "
        "from an unpacked review package.")


ROOT = _package_root()
for entry in (str(ROOT), str(ROOT / "src")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from src.covalentformer_eval.cli import run  # noqa: E402

#: Nested, and every value at or below the shipped fixture's own budget of 5, so the grid is legal
#: under the fixture profile and the probe measures reporting rather than tripping a budget gate.
GRID = [1, 3, 5]


def _tables(out_dir: str):
    rep = json.load(open(os.path.join(out_dir, "report.json")))
    return rep["tables"] if isinstance(rep, dict) and "tables" in rep else rep


def _t5_prefix_rows(t5) -> list:
    for sub in t5.get("subpanels") or []:
        if "prefix" in sub["table_id"].lower():
            return sub["rows"]
    return [r for r in t5["rows"] if r.get("k") is not None]


def main() -> int:
    dry = ROOT / "dry_run"
    if not (dry / "manifest.json").exists():
        raise SystemExit(f"dry-run inputs absent at {dry}; regenerate with eval_dry_run.py")

    man = json.load(open(dry / "manifest.json"))
    man["k_values"] = list(GRID)                       # T1/T2 literature grid
    mol1 = dict(man.get("mol1") or {})
    mol1["scheduled_attempts"] = max(GRID)
    mol1["k_values"] = list(GRID)
    man["mol1"] = mol1                                 # T5 ZAP70 grid

    tmp = tempfile.mkdtemp(prefix="prefix_probe_")
    mp = os.path.join(tmp, "manifest.json")
    json.dump(man, open(mp, "w"))
    # The poses the mol1 block names are resolved relative to the MANIFEST, so the copy has to
    # sit beside the originals rather than in the temp directory.
    mp_beside = str(dry / "_probe_manifest.json")
    json.dump(man, open(mp_beside, "w"))
    try:
        run(str(dry / "mock_predictions.jsonl"), mp_beside, os.path.join(tmp, "out"))
        tables = _tables(os.path.join(tmp, "out"))
    finally:
        os.path.exists(mp_beside) and os.remove(mp_beside)

    by_id = {t["table_id"]: t for t in tables}
    problems = []

    t2 = by_id["T2"]
    t2_ks = sorted({r["k"] for r in t2["rows"] if r.get("k") is not None})
    print(f"T2  declared k_values : {GRID}")
    print(f"    title             : {t2['title']}")
    print(f"    DISTINCT K COMPUTED: {t2_ks}")
    if t2_ks != GRID:
        problems.append(f"T2 computed at {t2_ks}, not {GRID}")

    t5 = by_id.get("T5")
    if t5 is None:
        problems.append("T5 was not rendered at all")
    else:
        rows = _t5_prefix_rows(t5)
        t5_ks = sorted({r["k"] for r in rows if r.get("k") is not None})
        print(f"\nT5  declared k_values : {GRID}")
        print(f"    DISTINCT K COMPUTED: {t5_ks}")
        for r in sorted(rows, key=lambda r: (str(r.get("method")), r["k"])):
            print(f"      {r.get('method')} @{r['k']:>2}  "
                  f"n_attempts={r['n_attempts']}  qualified={r['n_qualified']}  "
                  f"failed={r['n_failed']}  unscored={r['n_unscored']}  "
                  f"short_of_k={r['n_delivered_short_of_k']}")
            # The distinction slicing destroys first, re-checked here on live output rather than
            # trusted from the unit tests.
            if r["n_qualified"] + r["n_failed"] + r["n_unscored"] != r["n_attempts"]:
                problems.append(
                    f"T5 {r.get('method')}@{r['k']}: qualified+failed+unscored != n_attempts")
        if t5_ks != GRID:
            problems.append(f"T5 computed at {t5_ks}, not {GRID}")

    print()
    if problems:
        print("DECLARED BUT NOT EXERCISED:")
        for p in problems:
            print(f"  - {p}")
        print("\nA prefix that is gated and never computed produces no result at all. That is an "
              "ABSENT number, not a wrong one -- but it is a number somebody asked for.")
        return 1
    print("every declared prefix was COMPUTED, not merely gated "
          "(on the v6 tree this printed [] for both and exited 1)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
