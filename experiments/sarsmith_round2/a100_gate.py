"""Only the eight validation pilot queries. Use the identical BIU driver and checkpoint."""

from pathlib import Path
import sys, json, time, torch, hashlib
import validation20 as driver


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(base, name, model):
    assert torch.cuda.get_device_properties(0).total_memory >= 38 * 2**30
    # The driver checks the exact release allowlist before model construction.
    if name.startswith("B") and (base / "strict-v1").is_dir():
        base = base / "strict-v1"
    original = driver.panel
    driver.panel = lambda rows: original(rows)[:8]
    start = time.time()
    code = driver.run(base, name, model)
    if code:
        return code
    folder = base / "length-v5" / name
    launch = json.loads(max(folder.glob("launch-*.json")).read_text())
    checks = json.loads((folder / "panel.json").read_text())
    assert checks["passed"] and checks["slots"] == 160 and len(set(launch["ids"])) == 8
    files = {q: sha(folder / (q + ".json")) for q in launch["ids"]}
    driver.atomic(
        folder / "a100.json",
        dict(
            arm=name,
            launch=launch,
            checks=checks,
            hashes=files,
            seconds=time.time() - start,
        ),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), sys.argv[2], sys.argv[3]))
