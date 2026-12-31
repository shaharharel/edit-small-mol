"""Persist arm ownership; stage completed weights and return verified pilot queries to BIU."""

import json, time, subprocess, fcntl, traceback, hashlib, os
from pathlib import Path
import pandas as pd
from wave_watch import BASE, biu, gcp
from v20_dispatch import HOST, ROOT, V, DEST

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
        and b["driver"] == sha(R / "validation20.py")
        and "A100" in b["gpu"]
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
    remote = root + "/pilot20/" + a
    out = remote + "/validation20v2/" + a
    if not (d / "staged").exists():
        paths = [R / x for x in ("a100_gate.sh", "a100_gate.py", "validation20.py")]
        if a not in ("A4", "A5"):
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
                    host + ":" + root + "/production/" + a + "/complete.json",
                    d / "complete.json",
                ],
            )
        gcp(
            h,
            f"set -e;mkdir -p {remote}/production; test $(df -BG --output=avail {remote}|tail -1|tr -dc 0-9) -ge 4;ln -sfn /mnt/covfout/sarsmith/wave_1231/input {remote}/input;ln -sfn "
            + (root + "/production/" + a if a in ("A4", "A5") else remote)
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
            + f"|sha256sum -c -;test ! -e {ROOT}/validation20v2/{a} && mv -T {tmp} {ROOT}/validation20v2/{a} || cmp a100.json {ROOT}/validation20v2/{a}/a100.json"
        )
        (d / "verified").write_text(sha(dest / "a100.json"))


def tick():
    status = pd.read_csv(BASE / "status.csv").set_index("arm")
    for h, arms in [("a", ["B2", "A4", "B1", "B3"]), ("b", ["A6", "A5", "A1", "B4"])]:
        for a in arms:
            d = G / a
            if (
                (d / "verified").exists()
                or (d / "failed").exists()
                or status.loc[a, "state"] != "complete"
            ):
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
