"""Single-owner Mac bridge for validation. Never submit or alter training."""

import subprocess, json, fcntl, time, traceback, hashlib, datetime as dt
from pathlib import Path
from wave_watch import biu, BASE
import pandas as pd

HOST = "harelsh2@slurm-login.lnx.biu.ac.il"
ROOT = "/private/chechik-lab/harelsh2/wave_1231"
V = ROOT + "/valid20-1651"
ROOT += "/strict-v1"
DEST = BASE / "validation20v2"
ARMS = "A2 A3 A6 A1 B1 B2 B3 B4 A4 A5".split()


def prediction_dir(a):
    return DEST/'length-v5'/a

def driver(a):
    return Path(__file__).with_name('validation20.py')

def remote_driver(a):
    return V+'/validation20.py'

def output(a):
    return 'length-v5'

def bridge(a):
    zone = "a" if a == "A4" else "b"
    host = "ai-gpu-a100" + ("" if zone == "a" else "-b")
    root = (
        ("/mnt/aigpu/be" if zone == "a" else "/home/shaharh_quris_ai")
        + "/wave_1231/strict-v1/production/"
        + a
    )
    d = DEST / "transfer" / a
    d.mkdir(parents=True, exist_ok=True)
    for f in ["complete.json", "best.pt"]:
        subprocess.run(
            [
                "gcloud",
                "compute",
                "scp",
                "--tunnel-through-iap",
                "--zone=us-central1-" + zone,
                host + ":" + root + "/" + f,
                str(d / f),
            ],
            timeout=1200,
            check=True,
        )
    expected = json.loads((d / "complete.json").read_text())["checkpoint"]
    assert hashlib.sha256((d / "best.pt").read_bytes()).hexdigest() == expected
    biu(f"mkdir -p {V}/transfer/{a}")
    subprocess.run(
        ["rsync", "-a", str(d) + "/", HOST + ":" + V + "/transfer/" + a + "/"],
        check=True,
        timeout=1200,
    )
    biu(f"cd {ROOT};test ! -e production/{a} && mv -T {V}/transfer/{a} production/{a}")


def approved_gate(a):
    from gate_queue import validate, sha

    d = DEST / "gates" / a
    if not (d / "verified").is_file():
        return False
    meta = json.loads((d / "complete.json").read_text())
    proof = d / "pilot/a100.json"
    if sha(proof) != (d / "verified").read_text() or not validate(
        json.loads(proof.read_text()), a, meta
    ):
        return False
    remote = biu(
        f"cd {ROOT} && sha256sum {output(a)}/{a}/a100.json {remote_driver(a)} && cat production/{a}/complete.json"
    ).splitlines()
    return (
        remote[0].split()[0] == sha(proof)
        and remote[1].split()[0] == sha(driver(a))
        and json.loads(remote[2]) == meta
    )


def tick():
    live = pd.read_csv(BASE / "status.csv").set_index("arm")
    q = biu("set -e; squeue -rh -u harelsh2 -o '%i|%j|%T|%R'")
    occupied = [l for l in q.splitlines() if "JobHeldUser" not in l]
    free = 8 - len(occupied)
    print(dt.datetime.now(), free, "available", flush=True)
    claims = biu(
        f'cd {V};for i in claim-*/id; do test -s "$i" || continue; echo "$i $(cat $i)"; done'
    )
    jobs = {
        l.split("/")[0][6:]: l.split()[-1]
        for l in claims.splitlines()
        if l.startswith("claim-")
    }
    assert all(a in ARMS and j.isdigit() for a, j in jobs.items())
    states = (
        biu("sacct -nX -P -j " + ",".join(jobs.values()) + " -o JobID,State,ExitCode")
        if jobs
        else ""
    )
    retry = {}
    for a, j in jobs.items():
        if any(l.startswith(j + "|") or "|v20-" + a + "|" in l for l in occupied):
            continue
        record = [l.split("|") for l in states.splitlines() if l.startswith(j + "|")]
        if len(record) != 1:
            continue
        _, state, code = record[0][:3]
        if state in ("TIMEOUT", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL") or (
            state == "FAILED" and code == "75:0"
        ):
            retry[a] = j
    known = biu(f'cd {ROOT};for f in production/*/complete.json;do echo "$f"; done')
    for a in ARMS:
        if (DEST/"gates"/a/"gcp-owner").exists():continue
        if a in ("A4","A5","B1","B2","B3","B4") and not (DEST / "gates" / a / "final").exists():
            continue
        held = False
        if live.loc[a, "state"] != "complete" or (
            a in jobs and a not in retry and not held
        ):
            continue
        if not (DEST / "gates" / a / "verified").exists():
            continue
        if f"production/{a}/complete.json" not in known:
            if a in ("A4", "A5"):
                bridge(a)
            else:
                continue
        if free <= 0:
            continue
        if not approved_gate(a):
            continue
        guard = f"mkdir claim-{a}"
        if a in retry:
            j = retry[a]
            guard = f"""
test "$(cat claim-{a}/id)" = {j}
test ! -s {ROOT}/{output(a)}/{a}/qualification.json
test $(find claim-{a} -name 'retry-*' |wc -l) -lt 2
mkdir claim-{a}/retry-{j}
cp claim-{a}/id claim-{a}/retry-{j}/previous"""
        cmd = f"""set -eu
cd {V}
test -s {ROOT}/production/{a}/complete.json
test -s {ROOT}/production/{a}/best.pt
test $(df -BG --output=avail .|tail -1|tr -dc 0-9) -ge 12
list=$(squeue -rhu harelsh2 -o '%i %j %R')
test "$(echo "$list"|grep -vc JobHeldUser)" -lt 8
if echo "$list"|grep -q 'v20-{a} ';then exit 72;fi
{guard}
sbatch --parsable -J v20-{a} --open-mode=append -o {V}/%x-%j.log strict_full.sbatch {remote_driver(a)} {a} >claim-{a}/next
mv claim-{a}/next claim-{a}/id
cat claim-{a}/id"""
        try:
            jobs[a] = biu(cmd).strip()
        except subprocess.SubprocessError:
            traceback.print_exc()
            break
        print("submitted", a, jobs[a], flush=True)
        free -= 1
    accounting = biu(
        "sacct -nX -P -j "
        + ",".join(jobs.values())
        + " -o JobID,State,ExitCode,Elapsed,NodeList"
    ) if jobs else ""
    (DEST / "slurm.log").write_text(q + accounting)
    if biu(f"test ! -d {ROOT}/length-v5 || echo present").strip():
        subprocess.run(["rsync","-art","--exclude=*.tmp","--exclude=*.lock",
            HOST+":"+ROOT+"/length-v5/",str(DEST/"length-v5")+"/"],check=True,timeout=240)
    rows = []
    for a in ARMS:
        d = prediction_dir(a)
        paths = [
            p
            for p in d.glob("*.json")
            if not p.name.startswith("launch-")
            and p.stem not in ("panel", "qualification", "a100")
        ]
        job = jobs.get(a)
        status = next(
            (l for l in (q + accounting).splitlines() if l.startswith(str(job) + "|")),
            None,
        )
        rows.append(
            dict(
                arm=a,
                job=job,
                status=status,
                files=len(paths),
                panel=(d / "panel.json").read_text()
                if (d / "panel.json").exists()
                else None,
            )
        )
        if job and (
            not status
            or any(
                k in status
                for k in [
                    "FAILED",
                    "TIMEOUT",
                    "CANCELLED",
                    "OUT_OF_MEMORY",
                    "NODE_FAIL",
                    "PREEMPTED",
                ]
            )
        ):
            print("CHECK", a, status, flush=True)
            incident = DEST / f"alert-{job}"
            if not incident.exists():
                try:
                    import sys

                    sys.path.insert(
                        0,
                        str(Path(__file__).resolve().parents[1] / "sarsmith_takeover"),
                    )
                    from experiments.sarsmith_takeover.hourly import notify

                    notify(f"Validation {a} job {job} requires review. {status}")
                    incident.write_text(str(status))
                except Exception:
                    traceback.print_exc()
    pd.DataFrame(rows).to_csv(DEST / "dispatch.csv", index=False)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    lock = (DEST / "owner.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    while True:
        try:
            with (DEST/"slots.lock").open("a") as slots:
                fcntl.flock(slots,fcntl.LOCK_EX)
                tick()
        except Exception:
            traceback.print_exc()
        time.sleep(180)
