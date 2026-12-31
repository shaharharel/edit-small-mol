"""Read-only developer monitor. Never call the old production dispatcher."""

import json, datetime, time, subprocess, concurrent.futures, sys, os, tarfile, io, html
from pathlib import Path

root = Path.home() / "Documents/SARsmith/round2"


def poll(h):
    dst = root / "evidence" / h
    dst.mkdir(parents=True, exist_ok=True)
    cmd = """cd /mnt/covfout/sarsmith/round2 && (nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; df -B1 --output=avail . /dev/shm|tail -2; date +%s) >health && tar czf - health hashes */launcher.log */*/{run.jsonl,stderr,pid,scratch} $(find . -name preserve.log -o -name exit -o -name mask.json -o -name evidence.json -o -name mode -o -path '*/outputs/*/*.json' -o -path '*/seen/*/*.json' -o -name 'diagnostic.*')"""
    for attempt in range(3):
        try:
            raw = subprocess.check_output(
                [
                    "gcloud",
                    "compute",
                    "ssh",
                    "ai-gpu-a100" + ("-b" if h == "b" else ""),
                    "--zone=us-central1-" + h,
                    "--tunnel-through-iap",
                    "--command",
                    cmd,
                ],
                timeout=90,
            )
            with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
                for m in tf:
                    if not m.isfile() or not (dst / m.name).resolve().is_relative_to(
                        dst
                    ):
                        continue
                    path = dst / m.name
                    path.parent.mkdir(exist_ok=True, parents=True)
                    tmp = path.with_suffix(".partial")
                    tmp.write_bytes(tf.extractfile(m).read())
                    os.utime(tmp, (m.mtime, m.mtime))
                    tmp.replace(path)
            break
        except Exception as exc:
            if attempt == 2:
                return h + " probe failed " + str(exc)[:80], True
            time.sleep(10)
    gpu, disk, ram, stamp = (dst / "health").read_text().splitlines()
    status = []
    finished = {}
    failed = False
    for log in sorted(dst.glob("*/*/run.jsonl")):
        rows = [json.loads(x) for x in log.read_text().splitlines() if x.endswith("}")]
        if (log.parent / "interruption.txt").exists() and not (
            log.parent / "exit"
        ).exists():
            continue
        exitfile = log.parent / "exit"
        last = max([r["step"] for r in rows if r.get("phase") == "update"] + [0])
        result = exitfile.read_text().strip() if exitfile.exists() else "active"
        if (
            result == "active"
            and int(stamp)
            - max(log.stat().st_mtime, (log.parent / "stderr").stat().st_mtime)
            > 900
        ):
            result = "stale"
        if result not in ["0", "active"] and log.parent.parent.name != "7ff914d":
            failed = True
        if log.parent.parent.name in ("59e9080", "7ff914d"):
            continue
        mode = log.parents[1] / "mode"
        label = mode.read_text().strip() if mode.exists() else "fixed"
        if result == "0" and rows and rows[-1].get("done"):
            finished.setdefault(label, set()).add(log.parent.name)
        else:
            if result == "0":
                result = "incomplete"
                failed = True
            done = sum(1 for x in rows if "generated" in x)
            progress = (
                f"{done}/4 queries"
                if label in ("heldout", "concise", "tags")
                else f"{last}/{30 if label == 'cycle30' else 10} updates"
            )
            status.append(f"{log.parent.name} {label} {progress} {result}")
    reloads = 0
    diagnostics = {}
    for f in sorted(dst.glob("*/*/diagnostic.jsonl"), key=lambda f: f.stat().st_mtime):
        diagnostics[f.parent.name] = f
    for f in diagnostics.values():
        exitfile = f.with_suffix(".exit")
        state = exitfile.read_text().strip() if exitfile.exists() else "active"
        if state not in ("active", "0"):
            failed = True
        if state == "0":
            reloads += 1
        else:
            status.append(f.parent.name + " reload " + state)
    status.append(
        "done "
        + " ".join(f"{k}={len(v)}" for k, v in sorted(finished.items()))
        + f" reload={reloads}"
    )

    return (
        f"{h.upper()} {gpu} disk {int(disk) / 2**30:.1f}G shm {int(ram) / 2**30:.1f}G "
        + ", ".join(status),
        failed or int(disk) < 2**30,
    )


def check():
    now = datetime.datetime.now()
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        results = list(pool.map(poll, "ab"))
    from report import report

    try:
        from validation_score import run

        run(root)
        report(root)
    except Exception:
        import traceback

        traceback.print_exc()
        results.append(("CPU report generation failed", True))
    lines = [r[0] for r in results]
    brief = "\n".join(lines)
    print(now, brief, flush=True)
    (root / "status.html").write_text(
        "<meta charset=utf-8><meta http-equiv=refresh content=120><h1>SARsmith · development only</h1>"
        + str(now)
        + "<pre>"
        + html.escape(brief)
        + "</pre>"
    )
    with (root / "registry.jsonl").open("a") as f:
        print(json.dumps([now.isoformat(), results]), file=f)
    due = root / "last-report"
    if (
        not due.exists()
        or time.time() - due.stat().st_mtime >= 3480
        or (any(r[1] for r in results) and due.read_text() != brief)
    ):
        from hourly import notify

        notify(brief)
        due.write_text(brief)


if __name__ == "__main__":
    while True:
        started = time.monotonic()
        try:
            check()
        except Exception:
            import traceback

            traceback.print_exc()
        if "--once" in sys.argv:
            break
        time.sleep(max(30, 590 - (time.monotonic() - started)))
