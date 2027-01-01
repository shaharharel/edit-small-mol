"""Wave-one only. One local monitor with lightweight Slurm and GCP probes."""

import sys, time, json, math, datetime as dt, concurrent.futures, subprocess, os, fcntl, statistics, traceback
from pathlib import Path
import pandas as pd
from wave_recovery import recover

BASE = Path.home() / "Documents/SARsmith/round2/wave1"
REV = "f18858bbb9"
JOB = "41969575"
RESUMED = dict(B3="41971464", B4="41971465")
IDS = "A1 A2 A3 A6 B1 B2 B3 B4".split()


def shell(args, timeout=65):
    return subprocess.run(
        args, check=True, capture_output=True, text=True, timeout=timeout
    ).stdout


def gcp(h, cmd):
    return shell(
        [
            "gcloud",
            "compute",
            "ssh",
            "ai-gpu-a100" + ("-b" if h == "b" else ""),
            "--zone=us-central1-" + h,
            "--tunnel-through-iap",
            "--command",
            cmd,
        ]
    )


def biu(cmd):
    return shell(
        [
            "ssh",
            "-oBatchMode=yes",
            "-oConnectTimeout=10",
            "harelsh2@slurm-login.lnx.biu.ac.il",
            cmd,
        ]
    )


def cmd(m, folder):
    return f"""echo __arm__{m}; dir={folder}; if test -f "$dir/events.jsonl"; then stat -c 'stamp %Y' "$dir/events.jsonl";test ! -s "$dir/complete.json" || echo finished_arm; stat -c "file %s %n" "$dir"/*.pt 2>/dev/null || true;tail -n 150 "$dir/events.jsonl"; fi; """


def probe(h):
    if h == "biu":
        ids = IDS
        out = biu(
            f'cd /private/chechik-lab/harelsh2/wave_1231;df -BG --output=avail .|tail -1;squeue -rh -j {JOB} -o "%i %T %S %R" ;sacct -nX -j {JOB} -P -o JobID,State,ExitCode;'
            + "squeue -rhu harelsh2 -o '%i %T %S %R'; sacct -nX -j "+",".join(RESUMED.values())+" -P -o JobID,State,ExitCode;"
            + "".join(cmd(m, ("strict-v1/" if m in RESUMED else "")+"production/" + m) for m in ids)
        )
    else:
        ids = ["A4" if h == "a" else "A5"]
        out = gcp(
            h,
            f'cd /mnt/covfout/sarsmith/wave_1231/{REV} && dir=$(cat output_path) && df -BG --output=avail "$dir"|tail -1; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; ps -p $(cat worker.pid) -o etimes= || echo worker_missing;'
            + cmd(ids[0], "$(cat output_path)"),
        )
    info, *logs = out.split("__arm__")
    assert len(logs) == len(ids)
    (BASE / (h + ".probe")).write_text(out)
    storage = info.splitlines()[0].strip()
    summary = []
    for name, part in zip(ids, logs):
        assert part.splitlines()[0] == name
        entries = [
            json.loads(s)
            for s in part.splitlines()
            if s.startswith("{") and s.endswith("}")
        ]
        history = BASE / (name + ".metrics.jsonl")
        past = (
            [json.loads(line) for line in history.read_text().splitlines()]
            if history.exists()
            else []
        )
        keys = {(e["event"], e["wall"]) for e in past}
        with history.open("a") as f:
            for event in entries:
                if (event["event"], event["wall"]) not in keys:
                    e = {k: v for k, v in event.items() if k != "supervision"}
                    print(json.dumps(e), file=f)
                    past.append(e)
        entries = past

        def saved(filename):
            return any(
                l.startswith("file ")
                and l.endswith("/" + filename)
                and int(l.split()[1]) > 0
                for l in part.splitlines()
            )

        phases = lambda e: [x for x in entries if x["event"] == e]
        u = phases("train")
        x = u[-1] if u else {}
        val = phases("evaluation")
        v = val[-1]["common"] if val else {}
        ck = phases("checkpoint")
        status = "starting"
        slot = None
        if h == "biu":
            slot = RESUMED.get(name, JOB + "_" + str(ids.index(name)))
            status = next(
                (
                    s[len(slot) + 1 :]
                    for s in info.splitlines()
                    if s.startswith(slot + " ")
                ),
                next(
                    (s for s in info.splitlines() if s.startswith(slot + "|")),
                    "unknown",
                ),
            )
        elif "worker_missing" in info.splitlines() or len(info.splitlines()) < 3:
            status = "worker exited"
        elif entries:
            status = "running"
        if "finished_arm" in part:
            status = "complete"
        if status == "running" and entries[-1]["event"] == "startup":
            status = "step-zero evaluation"
        if (
            status.lower().startswith("running")
            and u
            and time.time() - u[-1]["wall"] > (3600 if x["epoch"] % 1 == 0 else 900)
        ):
            status = "check evaluation or stall"
        if u and not (
            math.isfinite(x["grad_norm"])
            and x["grad_norm"] > 0
            and all(math.isfinite(v) for v in x["content"].values())
        ):
            status = "invalid update"
        age = round(time.time() - x["wall"]) if u else None
        extra = {}
        if val and u:
            steps = pd.read_csv(BASE.parent / "review/sampling.csv")
            family = name if name == "A1" else "A2" if name in ("A2", "A3") else "A4"
            ends = steps[steps.name == family].steps.cumsum().tolist()
            horizon = (
                phases("startup")[-1]["identity"]["horizon"]
                if phases("startup")
                else ends[-1]
            )
            if horizon == ends[-1]:
                due = {10, 30, 60, *range(100, horizon + 1, 100), *ends}
                speed = statistics.median(y["seconds"] for y in u[-50:])
                common = statistics.median(
                    y["common"]["seconds"] + y["diagnostic"]["seconds"] for y in val
                )
                ext = phases("extended")
                extsec = (
                    statistics.median(
                        y["objective"]["seconds"] + y["absent"]["seconds"] for y in ext
                    )
                    if ext
                    else common * 9690 / 1124
                )
                left = (
                    (horizon - x["step"]) * speed
                    + sum(i > val[-1]["step"] for i in due) * common
                    + max(0, 5 - len(ext)) * extsec
                )
                extra.update(
                    max_steps=horizon,
                    remaining_compute_hours=round(left / 3600, 2),
                    best_query_y=min(y["common"]["query_y"] for y in val),
                    peak_GiB=round(x["peak"] / 2**30, 2),
                )
            if v.get("alignment") is not None and v.get("constant") is not None:
                extra.update(alignment_minus_constant=v["alignment"] - v["constant"])
                if isinstance(v.get("variance"), (float, int)):
                    extra["variance_warning"] = v["variance"] <= 1e-8
        summary.append(
            dict(
                **extra,
                arm=name,
                host=h,
                job=slot,
                state=status,
                step=x.get("step"),
                epoch=x.get("epoch"),
                Y=x.get("content", {}).get("Y"),
                grad=x.get("grad_norm"),
                lr=x.get("lr"),
                exposure=x.get("exposure"),
                val_step=val[-1]["step"] if val else None,
                val_Y=v.get("query_y"),
                alignment=v.get("alignment"),
                constant=v.get("constant"),
                variance=v.get("variance"),
                latest=ck[-1]["step"] if ck else None,
                latest_present=saved("latest.pt"),
                best_present=saved("best.pt"),
                age=age,
                disk=storage,
                gpu=info.splitlines()[1] if h != "biu" else None,
                seconds=statistics.median(y["seconds"] for y in u[-20:]) if u else None,
            )
        )
    return summary


def checked(h):
    def attempt():
        if h != "biu" and "--once" not in sys.argv:
            try:
                recover(h, BASE, REV, shell, gcp)
            except Exception:
                traceback.print_exc()

    if (BASE / (h + ".recovery")).exists() and json.loads(
        (BASE / (h + ".recovery")).read_text()
    ).get("pending"):
        attempt()
    for _ in range(2):
        try:
            return probe(h)
        except Exception:
            traceback.print_exc()
            time.sleep(5)
    attempt()
    return [
        dict(host=h, arm=m, state="unreachable")
        for m in (IDS if h == "biu" else ["A4" if h == "a" else "A5"])
    ]


def once():
    now = dt.datetime.now()
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        rows = sum(pool.map(checked, ["a", "b", "biu"]), [])
    with (BASE / "history.jsonl").open("a") as f:
        print(json.dumps(dict(time=now.isoformat(), rows=rows)), file=f)
    df = pd.DataFrame(rows)
    df.to_csv(BASE / "status.tmp", index=False)
    os.replace(BASE / "status.tmp", BASE / "status.csv")
    try:
        from wave_report import report

        report(BASE, rows, now)
    except Exception:
        traceback.print_exc()
    brief = " | ".join(
        str(r["arm"]) + " " + str(r.get("step") or r["state"]) for r in rows
    )
    print(now, brief, flush=True)
    if "--once" in sys.argv:
        return
    errors = [
        r["arm"]
        for r in rows
        if r.get("variance_warning")
        or (r.get("latest") and not r.get("latest_present"))
        or any(
            k in r["state"].lower()
            for k in [
                "unreachable",
                "fail",
                "cancel",
                "exit",
                "unknown",
                "stall",
                "invalid",
                "timeout",
                "memory",
            ]
        )
    ]
    receipt = BASE / "notification"
    if (
        not receipt.exists()
        or (time.time() - receipt.stat().st_mtime >= 3600)
        or (errors and receipt.read_text() != str(errors))
    ):
        from hourly import notify

        notify(brief)
        receipt.write_text(str(errors))
        df.to_csv(BASE / now.strftime("status-%Y%m%d-%H%M.csv"), index=False)


if __name__ == "__main__":
    lock = (BASE / "watch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    while True:
        try:
            once()
        except Exception:
            traceback.print_exc()
        if "--once" in sys.argv:
            break
        time.sleep(300)
