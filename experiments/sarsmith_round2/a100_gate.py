"""Only the eight validation pilot queries. Use the identical BIU driver and checkpoint."""

from pathlib import Path
import sys, json, time, torch, hashlib
import validation20 as driver


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(base, name, model):
    assert "A100" in torch.cuda.get_device_name()
    original = driver.panel
    driver.panel = lambda rows: original(rows)[:8]
    start = time.time()
    code = driver.run(base, name, model)
    if code:
        return code
    folder = base / "validation20v2" / name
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
