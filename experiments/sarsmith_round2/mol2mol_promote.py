"""Promote only completed A100 pilots. BIU slots are reserved conservatively."""
import hashlib,json,subprocess,sys,shlex,time
from pathlib import Path
from rdkit import Chem

root=Path(sys.argv[1]).resolve()
host="harelsh2@slurm-login.lnx.biu.ac.il"
remote="/private/chechik-lab/harelsh2/wave_1231/mol2mol-ft-v1"
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def check(arm):
    path=root/("qa-"+arm)
    output=json.loads((path/"done.json").read_text())
    spec=output["spec"]
    assert spec["stage"]=="qa" and spec["arm"]==arm and output["queries"]==5
    for key,file in [("data","frozen/datasets.json"),("inputs","frozen/queries.json"),("runner","mol2mol_ft.py"),("prior","priors/mol2mol_mmp.prior")]:
        assert digest(root/"deployment"/file)==spec[key]
    curve=json.loads((path/"curve.json").read_text())
    assert [x["step"] for x in curve]==[0,12,24] and curve[-1]["peak"]>0
    assert curve[-1]["validation"]<curve[0]["validation"]
    updates=[json.loads(s) for s in (path/"updates.jsonl").read_text().splitlines()]
    assert len(updates)==24 and all(0<u["grad"]<float("inf") for u in updates)
    queries=sorted(json.loads((root/"frozen/queries.json").read_text()),key=lambda x:len(x["parent_smiles"]))
    n=0
    for i in [0,60,128,210,255]:
        q=queries[i]
        pred=json.loads((path/"predictions"/(q["query_id"]+".json")).read_text())
        assert pred["input"]==q and pred["checkpoint"]==output["checkpoint"]
        assert [a["attempt_index"] for a in pred["attempts"]]==list(range(20))
        for a in pred["attempts"]:
            assert a["query_id"]==q["query_id"] and a["status"]!="error"
            sm=a["product_smiles_raw"]
            n+=int(bool(sm) and Chem.MolFromSmiles(sm) is not None)
    assert n>0
    return dict(output,valid=n,attempts=100,curve=curve)
def call(*args):
    return subprocess.check_output(args,text=True,timeout=100).strip()
def promote(arm):
    rec=root/("job-"+arm+".txt")
    if rec.exists():return
    result=check(arm)
    proof=root/("verified-"+arm+".json")
    proof.write_text(json.dumps(result,indent=2))
    call("scp","-q",str(proof),host+":"+remote+"/")
    script=f"""set -eu
cd {remote}
exec 8>dispatch.lock
flock -n 8
if test -s job-{arm}.txt; then cat job-{arm}.txt;exit 0;fi
q=$(squeue -hr -u "$USER" -o '%i %j %R')
if echo "$q" | grep -q ' m2-{arm} ';then exit 0;fi
if [ "$(echo "$q"|grep -vc 'JobHeld')" -ge 8 ];then exit 0;fi
test "$(df -BG --output=avail .|tail -1|tr -dc 0-9)" -gt 32
id=$(sbatch --parsable --job-name=m2-{arm} --output=m2-{arm}-%j.log mol2mol_ft.sbatch {arm})
echo "$id" |tee job-{arm}.txt"""
    job=call("ssh","-oBatchMode=yes",host,script)
    if job and job.split(';')[0].isdigit():
        rec.write_text(job)
        print(arm,"submitted",job)
if __name__=="__main__":
    for arm in ("12K","Extended"):
        if (root/("qa-"+arm)/"done.json").exists():
            try:promote(arm)
            except Exception:
                import traceback
                traceback.print_exc()
