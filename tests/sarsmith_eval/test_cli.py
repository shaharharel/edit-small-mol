"""The CLI computes every reported number from the prediction files."""
import json, os, subprocess, sys, tempfile
import pytest
from src.covalentformer_eval.cli import CliError, run
from src.covalentformer_eval.io.predictions import parse_row, write_predictions
from src.covalentformer_eval.molkey import mol_key

PARENT = "c1ccc(CC(=O)N)cc1"
REF = "c1cc(F)c(CC(=O)N)cc1"
WRONG = "c1ccc(CC(=O)NC)cc1"
K = lambda s: mol_key(s).key   # noqa: E731

def _write(d, rows, man):
    p = os.path.join(d, "p.jsonl"); write_predictions(p, rows)
    m = os.path.join(d, "m.json"); json.dump(man, open(m, "w"))
    return p, m

def _rows(spec, method="m", q="q1", budget_status="ok"):
    return [parse_row(dict(query_id=q, method_id=method, seed=1, attempt_index=i,
                           checkpoint="ck", condition_id="primary", status=st,
                           product_smiles_raw=s))
            for i, (s, st) in enumerate(spec)]

BASE_MAN = {
    "budget": 3, "source": "fixture", "primary_condition": "primary",
    "scheduled": {"m": 3},
    "queries": {"q1": {"parent_smiles": PARENT, "paper_id": "pA", "mode": "B", "split": "test"}},
    "pair_rows": [{"paper_id": "pA", "episode_uid": "e1",
                   "parent_key": K(PARENT), "product_key": K(REF)}],
}

def test_source_must_be_declared():
    with tempfile.TemporaryDirectory() as d:
        man = dict(BASE_MAN); man.pop("source")
        p, m = _write(d, _rows([(REF, "ok")]), man)
        with pytest.raises(CliError, match="source"):
            run(p, m, os.path.join(d, "o"))

def test_budget_must_be_declared():
    with tempfile.TemporaryDirectory() as d:
        man = dict(BASE_MAN); man.pop("budget")
        p, m = _write(d, _rows([(REF, "ok")]), man)
        with pytest.raises(CliError, match="budget"):
            run(p, m, os.path.join(d, "o"))

def _score(d, spec, man=None):
    p, m = _write(d, _rows(spec), man or BASE_MAN)
    r = run(p, m, os.path.join(d, "o"))
    rep = json.load(open(r["report_json"]))
    t0 = [t for t in rep["tables"] if t["table_id"] == "T0"][0]
    return r, t0["rows"][0]

def test_hits_are_computed_not_hardcoded():
    """The predecessor hardcoded every hit column to None."""
    with tempfile.TemporaryDirectory() as d:
        _, row = _score(d, [(REF, "ok")])
        assert row["hit_D"] == 1 and row["recall_D"] == 1.0

def test_a_miss_is_zero_not_none():
    with tempfile.TemporaryDirectory() as d:
        _, row = _score(d, [(WRONG, "ok")])
        assert row["hit_D"] == 0

def test_echoing_the_parent_scores_zero():
    with tempfile.TemporaryDirectory() as d:
        _, row = _score(d, [(PARENT, "ok"), (PARENT, "ok"), (PARENT, "ok")])
        assert row["hit_D"] == 0 and row["non_parent_yield"] == 0.0

def test_declared_invalid_attempt_cannot_score():
    with tempfile.TemporaryDirectory() as d:
        _, row = _score(d, [(REF, "invalid")])
        assert row["hit_D"] == 0, "a row the method itself marked invalid must not win"

def test_validity_uses_the_scheduled_budget():
    """One usable attempt of 3 scheduled is 0.333, not 1.0."""
    with tempfile.TemporaryDirectory() as d:
        _, row = _score(d, [(REF, "ok")])
        assert row["validity"] == pytest.approx(1 / 3)

def test_missing_attempts_are_reported_not_absorbed():
    with tempfile.TemporaryDirectory() as d:
        p, m = _write(d, _rows([(REF, "ok")]), BASE_MAN)
        r = run(p, m, os.path.join(d, "o"))
        assert r["all_accounted_for"] is False
        acct = json.load(open(os.path.join(d, "o", "accounting.json")))
        assert "m" in acct["reconciliation"]["groups_with_missing_attempts"]

def test_unavailable_reference_level_is_na_not_zero():
    with tempfile.TemporaryDirectory() as d:
        _, row = _score(d, [(REF, "ok")])
        assert row["hit_S"] is None, "no series membership supplied -> unavailable, not a miss"

def test_episode_level_is_populated():
    with tempfile.TemporaryDirectory() as d:
        _, row = _score(d, [(REF, "ok")])
        assert row["hit_E"] == 1, "E must be built; it was absent from ReferenceSets entirely"

def test_fixture_source_is_stamped_on_the_report():
    with tempfile.TemporaryDirectory() as d:
        p, m = _write(d, _rows([(REF, "ok")]), BASE_MAN)
        r = run(p, m, os.path.join(d, "o"))
        assert r["source"] == "fixture"
        assert "FIXTURE" in open(r["report_md"]).read().upper()

def test_duplicate_attempt_ids_are_refused():
    with tempfile.TemporaryDirectory() as d:
        rows = _rows([(REF, "ok")]) * 2
        p, m = _write(d, rows, BASE_MAN)
        with pytest.raises(Exception):
            run(p, m, os.path.join(d, "o"))

def test_runs_as_a_module_without_source_edits():
    with tempfile.TemporaryDirectory() as d:
        p, m = _write(d, _rows([(REF, "ok")]), BASE_MAN)
        out = subprocess.run(
            [sys.executable, "-m", "src.covalentformer_eval.cli",
             "--predictions", p, "--manifest", m, "--out", os.path.join(d, "o")],
            capture_output=True, text=True, cwd=os.getcwd())
        assert out.returncode == 0, out.stderr
        assert "FIXTURE" in out.stdout.upper()
