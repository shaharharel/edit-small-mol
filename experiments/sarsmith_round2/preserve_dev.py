"""Persist only verified 30-update adapters outside volatile GPU host RAM."""

import json, os, shutil, sys, time
from pathlib import Path
from hashlib import sha256


def sha(path):
    with path.open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
        return h.hexdigest()


def persist(folder):
    entries = [
        json.loads(s)
        for s in (folder / "run.jsonl").read_text().splitlines()
        if s.endswith("}")
    ]
    r = next((x for x in entries if "checkpoint" in x), None)
    if not r:
        return False
    src = Path(r["checkpoint"]).resolve()
    if (
        not src.is_relative_to("/dev/shm")
        or src.name != "development_adapter.pt"
        or src.parent.name.split(".")[:2] != ["sar2", folder.name]
    ):
        raise ValueError("unrecognized rehearsal path")
    target = folder / "development_adapter.pt"
    if not target.exists():
        if shutil.disk_usage(folder).free < r["size"] + 2 * 2**30:
            raise OSError("reserve")
        temp = target.with_suffix(".partial." + str(os.getpid()))
        with src.open("rb") as i, temp.open("xb") as o:
            shutil.copyfileobj(i, o, 2**20)
            o.flush()
            os.fsync(o.fileno())
        if sha(temp) != r["sha256"]:
            raise ValueError("copy differs")
        os.link(temp, target)
        temp.unlink()
    if sha(target) != r["sha256"]:
        raise ValueError("conflicting copy")
    print(folder.name, r["sha256"], target.resolve(), flush=True)
    return True


if __name__ == "__main__":
    if Path("mode").read_text().strip() != "cycle30":
        raise ValueError("wrong run")
    pending = set(sys.argv[1:])
    assert pending and pending <= {"C1", "A4", "C2", "B2", "B1", "D1"}
    for _ in range(120):
        for n in sorted(pending):
            if (Path(n) / "run.jsonl").exists() and persist(Path(n)):
                pending.remove(n)
        if not pending:
            break
        time.sleep(20)
    if pending:
        raise TimeoutError(pending)
