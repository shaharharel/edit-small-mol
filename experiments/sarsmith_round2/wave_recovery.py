"""Only resume the two observed production workers after confirmed spot preemption."""

from datetime import datetime
import json, time, shlex


def preempted(vm, ops):
    if vm["status"] != "TERMINATED":
        return False
    start = datetime.fromisoformat(vm["lastStartTimestamp"])
    stop = datetime.fromisoformat(vm["lastStopTimestamp"])
    return any(
        o.get("operationType") == "compute.instances.preempted"
        and o.get("status") == "DONE"
        and o.get("targetLink") == vm["selfLink"]
        and str(o.get("targetId")) == str(vm["id"])
        and start < datetime.fromisoformat(o["endTime"])
        and abs((datetime.fromisoformat(o["endTime"]) - stop).total_seconds()) < 300
        for o in ops
    )


def recover(h, base, rev, shell, gcp):
    host = {"a": "ai-gpu-a100", "b": "ai-gpu-a100-b"}[h]
    z = "--zone=us-central1-" + h
    state = base / (h + ".recovery")
    prev = json.loads(state.read_text()) if state.exists() else {}

    def save():
        tmp = state.with_suffix(".tmp")
        tmp.write_text(json.dumps(prev))
        tmp.replace(state)

    if not (base / (h + ".probe")).exists():
        return
    info = (base / (h + ".probe")).read_text()
    if "finished_arm" in info or '"event": "train"' not in info:
        return
    vm = json.loads(
        shell(["gcloud", "compute", "instances", "describe", host, z, "--format=json"])
    )
    if vm["status"] == "TERMINATED":
        ops = json.loads(
            shell(
                [
                    "gcloud",
                    "compute",
                    "operations",
                    "list",
                    "--filter=operationType=compute.instances.preempted AND targetLink:"
                    + host,
                    "--sort-by=~endTime",
                    "--limit=10",
                    "--format=json",
                ]
            )
        )
        if not preempted(vm, ops):
            return
        stamp = vm["lastStopTimestamp"]
        if prev.get("stop") != stamp:
            prev = dict(stop=stamp, tries=0)
        if prev["tries"] >= 3:
            return
        prev.update(tries=prev["tries"] + 1, pending=True, at=time.time())
        save()
        shell(["gcloud", "compute", "instances", "start", host, z], timeout=180)
        return
    if (
        not prev.get("pending")
        or vm["status"] != "RUNNING"
        or time.time() - prev["at"] > 1200
    ):
        return
    arm = "A4" if h == "a" else "A5"
    root = "/mnt/aigpu/be" if h == "a" else "/mnt/covfout/sarsmith"
    launch = "bash local_strict.sh; echo $? > recovery.exit"
    cmd = f"""set -eu
mountpoint -q /mnt/covfout
cd /mnt/covfout/sarsmith/wave_1231/{rev}
dir=$(cat output_path)
test "$dir" = {root}/wave_1231/production/{arm} || test "$dir" = {"/mnt/aigpu/be" if h=="a" else "/home/shaharh_quris_ai"}/wave_1231/strict-v1/production/{arm}
test ! -f "$dir/complete.json"
test -s "$dir/latest.pt"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$(df -B1 --output=avail "$dir"|tail -1)" -ge 10737418240
nohup bash -c {shlex.quote(launch)} </dev/null > recovery-{int(prev["at"])}.log 2>&1 &
echo $!
"""
    prev.update(pid=int(gcp(h, cmd).strip()), pending=False)
    save()
