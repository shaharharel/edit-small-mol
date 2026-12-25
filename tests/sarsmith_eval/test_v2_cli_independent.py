"""Independent v2 tests. Run from unpacked ZIP root with python -m pytest -q /path/to/this_file.py
Retain the v2 dry_run inputs. If migrating manifests, translate the schedule explicitly.
"""
from pathlib import Path
import json
import pytest
from src.covalentformer_eval.cli import run

@pytest.fixture
def inputs():
    d = Path("dry_run")
    return json.loads((d/"manifest.json").read_text()), [json.loads(x) for x in (d/"mock_predictions.jsonl").read_text().splitlines()]

def report(tmp_path, m, p):
    a,b = tmp_path/"manifest.json",tmp_path/"p.jsonl"
    a.write_text(json.dumps(m))
    b.write_text("".join(json.dumps(r)+"\n" for r in p))
    run(str(b),str(a),str(tmp_path))
    return [t["rows"] for t in json.loads((tmp_path/"report.json").read_text())["tables"]]

def test_missing_entire_query(tmp_path,inputs):
    m,p=inputs
    p=[r for r in p if (r["method_id"],r["query_id"])!=("m_partial","q2")]
    tables=report(tmp_path,m,p)
    row=next(r for r in tables[2] if r["method"]=="m_partial")
    assert (row["n"],row["hit_direct"])==(2,0.5)

def test_unique_propagates(tmp_path,inputs):
    tables=report(tmp_path,*inputs)
    scores=[r["uniqueness"] for r in tables[0] if r["method"]=="m_full"]
    assert next(r for r in tables[1] if r["method"]=="m_full")["uniqueness"]==pytest.approx(sum(scores)/len(scores))

def test_conditions_separate(tmp_path,inputs):
    m,p=inputs
    extra=[dict(r,condition_id="swap",method_id="m_full") for r in p if r["method_id"]=="m_echo"]
    m["scheduled"]["m_full"]+=len(extra)
    rows=report(tmp_path,m,p+extra)[2]
    primary=[r["hit_direct"] for r in rows if r["method"]=="m_full" and r.get("condition","primary")=="primary"]
    assert primary==[1.0]

def test_mode_and_split_separate(tmp_path,inputs):
    m,p=inputs
    m["queries"]["q2"].update(mode="A",split="dev")
    rows=report(tmp_path,m,p)[2]
    assert {(r["mode"],r["split"]) for r in rows}=={("A","dev"),("B","test")}

def test_secondary_paper_does_not_expand_direct(tmp_path,inputs):
    m,p=inputs
    m["pair_rows"].append(dict(m["pair_rows"][0],paper_id="other",episode_uid="other_e",product_key="CCO"))
    rows=report(tmp_path,m,p)[0]
    assert next(r for r in rows if r["query_id"]=="q1" and r["method"]=="m_full")["recall_D"]==1.0

def test_manifest_cannot_override_case_evidence(tmp_path,inputs):
    m,p=inputs
    m["case_scores"][0]["score_pp"]=97.0
    try:
        tables=report(tmp_path,m,p)
    except ValueError:
        return
    assert all(r.get("redirection_pp")!=97.0 for t in tables for r in t)

def test_no_mixed_checkpoint_stream(tmp_path,inputs):
    m,p=inputs
    p[0]["checkpoint"]="other"
    with pytest.raises(ValueError):
        report(tmp_path,m,p)
