"""Fail closed before production GPU allocation by the model."""

from pathlib import Path
from importlib.metadata import version
import json, shutil
from sarsmith_model.round2_training import digest


def check_runtime(model, out, release, training, device, versions=version):
    actual = json.loads(Path(__file__).with_name("runtime.json").read_text())
    if release["weights"] != actual["weights"]:
        raise PermissionError("unreviewed or incomplete backbone")
    if device not in release.get("reviewed_devices", []) or any(
        ban in device.upper() for ban in ("H100", "H200", "B200")
    ):
        raise PermissionError("unreviewed accelerator")
    for name, pin in actual["packages"].items():
        observed = versions(name)
        if name == "torch" and observed == "2.9.1+cu128" and pin == "2.9.1":
            continue
        if observed != pin:
            raise PermissionError("unreviewed runtime " + name)
    path = Path(out)
    path.mkdir(parents=True, exist_ok=True)
    if (
        path.resolve().is_relative_to(Path("/dev/shm"))
        or shutil.disk_usage(path).free < (10 if training else 1) * 2**30
    ):
        raise OSError("persistent storage reserve")
    base = Path(model)
    for name, h in actual["weights"].items():
        if digest(base / name) != h:
            raise ValueError("backbone identity " + name)
