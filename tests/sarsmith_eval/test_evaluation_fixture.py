"""The standalone example must work with no local campaign, model or judge state."""
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile


def test_evaluation_example(tmp_path):
    root=Path(__file__).resolve().parents[2]
    fixture=root/"examples/evaluation"
    out=tmp_path/"report"
    env=dict(os.environ,HOME=str(tmp_path),SARSMITH_EVAL_PYTHON=sys.executable,
             HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",MPLCONFIGDIR=str(tmp_path/"matplotlib"))
    cmd=[str(root/"bin/sarsmith"),"evaluate","--predictions",
         str(fixture/"direct.jsonl"),str(fixture/"reasoning.jsonl"),
         "--references",str(fixture/"references.jsonl"),
         "--training",str(fixture/"train.smi"),"--k","1,2,4",
         "--cross-paper","--output",str(out)]
    subprocess.run(cmd,cwd=tmp_path,env=env,check=True,timeout=120)
    assert zipfile.is_zipfile(out/"Evaluation.xlsx")
    assert (out/"recovery.pdf").read_bytes().startswith(b"%PDF")
    # The direct "other" example is intentionally aniline versus ethanol.
    # An empty MCS cannot be passed to RDKit's explicit atom mapping.
    assert "Alignment unavailable" in (out/"examples.html").read_text()
    assert len(json.loads((out/"cross_publication.json").read_bytes()))==4
    def load(name):
        return [json.loads(x) for x in (out/(name+".jsonl")).read_text().splitlines()]
    assert len(load("attempts"))==36
    assert len(load("queries"))==27
    assert len(load("plans"))==18
    direct=[r for r in load("queries") if r["model"]=="direct"]
    assert [sum(r["hit_D"] for r in direct if r["K"]==k) for k in (1,2,4)]==[1,2,3]
    assert all("R1_complete" not in r for r in direct)
    assert all(r["R2_pair_similarity"] is None for r in load("queries") if r["model"]!="direct")
