"""Persist arm ownership; stage completed weights and return verified pilot queries to BIU."""

import json, time, subprocess, fcntl, traceback, hashlib, os
from pathlib import Path
import pandas as pd
from wave_watch import BASE, biu, gcp
from v20_dispatch import HOST, ROOT, V, DEST, driver, prediction_dir

G = DEST / "gates"
R = Path(__file__).resolve().parent


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def scp(h, args):
    subprocess.run(
        [
            "gcloud",
            "compute",
            "scp",
            "--tunnel-through-iap",
            "--zone=us-central1-" + h,
            *map(str, args),
        ],
        check=True,
        timeout=1200,
    )


def validate(m, a, meta):
    b = m["launch"]
    c = m["checks"]
    return (
        m["arm"] == a
        and b["checkpoint"] == meta["checkpoint"]
        and b["driver"] == sha(driver(a))
        and b["gpu"] in meta["identity"]["release"]["reviewed_devices"]
        and len(set(b["ids"])) == 8
        and set(b["ids"]) == set(m["hashes"])
        and c["slots"] == 160
        and c["passed"] is True
        and c["strict_valid"] > 0
        and all(n > 0 and c["truncated"][k] / n <= 0.01 for k, n in c["calls"].items())
        and bool(c["calls"])
    )


def stage(a, h):
    d = G / a
    d.mkdir(exist_ok=True, parents=True)
    host = "ai-gpu-a100" + ("-b" if h == "b" else "")
    root = ("/mnt/aigpu/be" if h == "a" else "/mnt/covfout/sarsmith") + "/wave_1231"
    selected_root=("/mnt/aigpu/be" if h=="a" else "/home/shaharh_quris_ai")+"/wave_1231/strict-v1"
    local_training = a in ("A4","A5") and not (d/"continued").exists()
    remote = root + "/pilot20-strict/" + a
    out = remote + "/length-v5/" + a
    if not (d / "staged").exists():
        paths = [R / x for x in ("a100_gate.sh", "a100_gate.py", "validation20.py")]
        if not local_training:
            if not (d / "best.pt").exists():
                subprocess.run(
                    [
                        "rsync",
                        "-at",
                        *[
                            HOST + ":" + ROOT + "/production/" + a + "/" + x
                            for x in ("complete.json", "best.pt")
                        ],
                        str(d) + "/",
                    ],
                    check=True,
                    timeout=1200,
                )
            assert (
                sha(d / "best.pt")
                == json.loads((d / "complete.json").read_text())["checkpoint"]
            )
            paths.extend([d / "best.pt", d / "complete.json"])
        else:
            scp(
                h,
                [
                    host + ":" + selected_root + "/production/" + a + "/complete.json",
                    d / "complete.json",
                ],
            )
        gcp(
            h,
            f"set -e;mkdir -p {remote}/production; test $(df -BG --output=avail {remote}|tail -1|tr -dc 0-9) -ge 4;ln -sfn /mnt/covfout/sarsmith/wave_1231/input {remote}/input;ln -sfn "
            + (selected_root + "/production/" + a if local_training else remote)
            + f" {remote}/production/{a}",
        )
        import tempfile, tarfile

        with tempfile.TemporaryFile() as data:
            with tarfile.open(fileobj=data, mode="w") as bundle:
                for path in paths:
                    bundle.add(path, arcname=path.name)
            data.seek(0)
            subprocess.run(
                [
                    "gcloud",
                    "compute",
                    "ssh",
                    host,
                    "--zone=us-central1-" + h,
                    "--tunnel-through-iap",
                    "--command",
                    f"cd {remote} && tar xf -",
                ],
                stdin=data,
                check=True,
                timeout=1200,
            )
        gcp(
            h,
            f"cd {remote} && printf '%s\\n' "
            + " ".join("'" + sha(p) + "  " + p.name + "'" for p in paths)
            + "|sha256sum -c -",
        )
        (d / "staged").write_text(h)
    state = gcp(
        h,
        f"""cd {remote} || exit 1
if test -s {out}/a100.json;then echo done
elif test -s exit;then cat exit
elif test -s pid && kill -0 $(cat pid) 2>/dev/null;then echo running
elif test -s {root}/production/{"A4" if h == "a" else "A5"}/complete.json;then echo ready
else echo busy;fi""",
    ).strip()
    print(time.ctime(), a, h, state, flush=True)
    if state == "ready":
        gcp(
            h,
            f"cd {remote} || exit 1; nohup bash -c 'bash a100_gate.sh {remote} {a};echo $? >exit' </dev/null >>gate.log 2>&1 & echo $!",
        )
    elif state.isdigit():
        (d / "failed").write_text(state)
    elif state == "done":
        dest = d / "pilot"
        dest.mkdir(exist_ok=True)
        scp(h, [host + ":" + out + "/*.json", str(dest) + "/"])
        m = json.loads((dest / "a100.json").read_text())
        assert validate(m, a, json.loads((d / "complete.json").read_text()))
        for q, v in m["hashes"].items():
            assert sha(dest / (q + ".json")) == v
        tmp = V + "/checked-" + a
        biu("mkdir -p " + tmp)
        subprocess.run(
            ["rsync", "-at", str(dest) + "/", HOST + ":" + tmp + "/"],
            check=True,
            timeout=300,
        )
        biu(
            f"set -e;cd {tmp};printf '%s\\n' "
            + " ".join("'" + v + "  " + q + ".json'" for q, v in m["hashes"].items())
            + f"|sha256sum -c -;test ! -e {ROOT}/length-v5/{a} && mv -T {tmp} {ROOT}/length-v5/{a} || cmp a100.json {ROOT}/length-v5/{a}/a100.json"
        )
        (d / "verified").write_text(sha(dest / "a100.json"))


def collect_biu(a, d):
    # v20_dispatch mirrors each query and the qualification receipt atomically.
    folder = prediction_dir(a)
    proof = folder / "a100.json"
    if not proof.exists():
        return
    m = json.loads(proof.read_text())
    job = (d / "biu-job").read_text().strip()
    assert job.isdigit() and str(m["launch"]["job"]) == job
    assert validate(m, a, json.loads((d / "complete.json").read_text()))
    assert all(sha(folder / (q + ".json")) == v for q, v in m["hashes"].items())
    pilot = d / "pilot"
    pilot.mkdir(exist_ok=True)
    (pilot / "a100.json").write_bytes(proof.read_bytes())
    (d / "verified").write_text(sha(proof))
    print("validated BIU A100", a, job, flush=True)


def reclaim_pending(a, d):
    marker = d / "biu-job"
    job = marker.read_text().strip()
    assert job.isdigit()
    result = biu(f"""set -e
test "$(cat {V}/pilot-{a}/id)" = "{job}"
if test "$(squeue -hu harelsh2 -o '%i %j %T' | grep '^{job} ' || true)" = "{job} gate-{a} PENDING"; then
    scancel --state=PENDING {job}
    sleep 1
fi
sacct -nX -P -j {job} -o JobID,JobName,State,NodeList
test ! -e {ROOT}/length-v5/{a} && echo clear || true""").splitlines()
    if len(result) != 2 or result[-1] != "clear":
        return False
    fields = result[0].split("|")
    if fields[:2] != [job, "gate-" + a] or not fields[2].startswith("CANCELLED"):
        return False
    marker.rename(d / "biu-cancelled")
    return True


def tick():
    status = pd.read_csv(BASE / "status.csv").set_index("arm")
    for a in ("A1","A2","A3","A6"):
        d=G/a
        if (d/"gcp-owner").exists():continue
        if (d/"biu-job").exists() and not (d/"verified").exists():
            try:collect_biu(a,d)
            except Exception:traceback.print_exc()
    for h, arms in [("a", ["A4", "B2", "B1", "B3"]), ("b", ["A5", "B4"])]:
        for a in arms:
            d = G / a
            if (
                (d / "verified").exists()
                or (d / "failed").exists()
                or status.loc[a, "state"] != "complete"
            ):
                continue
            if a in ("A4","A5","B1","B2","B3","B4") and not (d / "final").exists():
                continue
            if (d / "biu-job").exists():
                try:
                    collect_biu(a, d)
                    if (d / "verified").exists() or status.loc["A4" if h == "a" else "A5", "state"] != "complete":
                        continue
                    if not reclaim_pending(a, d):
                        continue
                except Exception:
                    traceback.print_exc()
                    continue
            if status.loc["A4" if h == "a" else "A5", "state"] != "complete" and (
                a != "B2" or (d / "staged").exists()
            ):
                continue
            try:
                stage(a, h)
            except Exception:
                traceback.print_exc()
            break


if __name__ == "__main__":
    G.mkdir(parents=True, exist_ok=True)
    lock = (G / "gate.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    while True:
        try:
            tick()
        except Exception:
            traceback.print_exc()
        time.sleep(90)
