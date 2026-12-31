from wave_recovery import preempted, recover
import json

VM = dict(
    status="TERMINATED",
    id="42",
    selfLink="host",
    lastStartTimestamp="2026-12-30T03:05:00Z",
    lastStopTimestamp="2026-12-31T03:05:00Z",
)
OP = dict(
    operationType="compute.instances.preempted",
    targetId="42",
    targetLink="host",
    status="DONE",
    endTime=VM["lastStopTimestamp"],
)


def test_recovery_guards():
    assert preempted(VM, [OP])
    for key, v in [
        ("targetId", "43"),
        ("status", "RUNNING"),
        ("operationType", "compute.instances.stop"),
        ("targetLink", "other"),
        ("endTime", VM["lastStartTimestamp"]),
    ]:
        assert not preempted(VM, [{**OP, key: v}])
    assert not preempted(dict(VM, status="RUNNING"), [OP])


def test_bounded_and_single_resume(tmp_path):
    calls = []

    def shell(args, **kw):
        if "describe" in args:
            return json.dumps(vm)
        if "operations" in args:
            return json.dumps([OP])
        calls.append(args)

    def ssh(h, cmd):
        assert "latest.pt" in cmd and "complete.json" in cmd and "A4" in cmd
        calls.append(cmd)
        return "123"

    vm = VM.copy()

    def run():
        recover("a", tmp_path, "rev", shell, ssh)

    (tmp_path / "a.probe").write_text('{"event": "train"}')
    for _ in range(5):
        run()
    assert len(calls) == 3
    vm.update(status="RUNNING")
    run()
    run()
    assert len(calls) == 4
