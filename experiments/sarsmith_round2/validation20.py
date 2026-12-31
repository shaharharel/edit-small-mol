"""Wave-one qualification only. Reuse the immutable release, decoding and token replay."""

import sys, json, os, fcntl, time, signal
from pathlib import Path
import torch
from experiments.sarsmith_round2.infer import (
    resolve,
    queries,
    verify_saved,
    digest,
    build_arm,
    MODULES,
    hf_call,
    own,
    LIMITS,
)
from experiments.sarsmith_round2.runtime import check_runtime

ARMS = "A1 A2 A3 A4 A5 A6 B1 B2 B3 B4".split()


def panel(rows):
    ordered = sorted(rows, key=lambda x: (len(x["X"]), x["query_id"]))
    assert len(ordered) == 308
    first = [ordered[i] for i in (153, 307, 0, 263, 43, 219, 87, 175)]
    return first + [r for r in rows if r not in first]


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False))
    os.replace(tmp, path)


def audit(docs, a):
    from rdkit import Chem
    import collections

    calls = collections.Counter()
    cut = collections.Counter()
    strict = valid = 0
    for d in docs:
        for c in d["calls"].values():
            calls[c["task"]] += 1
            cut[c["task"]] += int(c["hit_token_limit"])
        for r in d["attempts"]:
            strict += int(r["status"] == "ok")
            y = r.get("product_smiles_raw")
            valid += int(bool(y and Chem.MolFromSmiles(y)))
    tasks = {"H", "S", "Y"} if a.hier else {"Y"} if a.name == "A1" else {"HSY"}
    return dict(
        calls=calls,
        truncated=cut,
        strict=strict,
        strict_valid=valid,
        slots=20 * len(docs),
        passed=bool(
            valid
            and tasks == set(calls)
            and all(cut[t] / calls[t] <= 0.01 for t in tasks)
        ),
    )


def reuse(previous, call):
    lookup = {
        (c["task"], c["seed"]): c
        for c in previous.get("calls", {}).values()
        if not c["hit_token_limit"]
    }

    def draw(v, t, c, s):
        old = lookup.get((t, s))
        if old is None or old["context"] != c:
            return call(v, t, c, s)
        assert previous["inputs"] == v
        return {
            k: old[k]
            for k in (
                "ids",
                "prompt",
                "raw_text",
                "n_new_tokens",
                "n_prompt_tokens",
                "hit_token_limit",
                "runtime",
            )
        }

    return draw


def run(base, name, modelpath):
    LIMITS.update(Y=768, HSY=1024)
    assert name in ARMS
    root = base / "input"
    src = base / "production" / name
    out = base / "validation20v2"
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    done = json.loads((src / "complete.json").read_text())
    a, release = resolve(root, name, "production")
    assert not release.get("test_authorized")
    for line in (root / "dataset/SHA256SUMS").read_text().splitlines():
        h, path = line.split()
        if path == "validation.parquet":
            assert digest(root / "dataset" / path) == h
            break
    else:
        raise ValueError("validation hash missing")
    rows = panel(queries(root, "qualification"))
    fingerprint = digest(src / "best.pt")
    assert fingerprint == done["checkpoint"]
    state = torch.load(src / "best.pt", map_location="cpu", weights_only=True)
    assert (
        state["identity"] == done["identity"]
        and state["identity"]["release"] == release
    )
    assert (
        state["identity"]["arm"] == vars(a)
        and state["identity"]["mode"] == "production"
    )
    assert state["best"] == done["best"]
    gpu = torch.cuda.get_device_name()
    check_runtime(modelpath, folder, release, False, gpu)
    record = dict(
        checkpoint=fingerprint,
        step=state["step"],
        NLL=state["best"],
        gpu=gpu,
        job=os.getenv("SLURM_JOB_ID"),
        driver=digest(Path(__file__)),
        limits=LIMITS,
        release=release["revision"],
        ids=[r["query_id"] for r in rows],
    )
    atomic(folder / ("launch-" + str(time.time_ns()) + ".json"), record)
    model, tok, _ = build_arm(
        modelpath,
        ["shared"] + (["taskH", "taskS", "taskY"] if a.specialized else []),
        a.rank,
        a.rank * 2,
        0.05,
        MODULES,
        checkpointing=False,
        verbose=False,
    )
    params = {k: p for k, p in model.named_parameters() if "lora_" in k}
    assert set(params) == {k for k in state["params"] if not k.startswith("head.")}
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(state["params"][k])
    del state
    call = hf_call(model, tok, a)
    stop = []
    signal.signal(signal.SIGUSR1, lambda *_: stop.append(True))
    docs = []
    for i, row in enumerate(rows):
        if stop:
            return 75
        start = time.monotonic()
        path = folder / (row["query_id"] + ".json")
        old = base / "validation20" / name / path.name
        previous = json.loads(old.read_text()) if old.exists() else {}
        if previous:
            assert previous["checkpoint"] == fingerprint and previous["model"] == name
            assert previous["decode"] == dict(
                version="wave1-v4",
                limits={"H": 256, "S": 256, "Y": 192, "HSY": 384},
                top_p=0.95,
                temperature=0.8,
                top_k=0,
                seed=__import__("sarsmith_model.round2", fromlist=["SEED"]).SEED,
            )
        d = (
            json.loads(path.read_text())
            if path.exists()
            else own(out, a, row, fingerprint, reuse(previous, call), 20)
        )
        verify_saved(d, a, row, fingerprint, tok, 20)
        docs.append(d)
        print(
            json.dumps(
                dict(
                    arm=name,
                    queries=i + 1,
                    id=d["query_id"],
                    seconds=time.monotonic() - start,
                    tokens=sum(c["n_new_tokens"] for c in d["calls"].values()),
                    peak=torch.cuda.max_memory_allocated(),
                )
            ),
            flush=True,
        )
        if i + 1 in (8, 308):
            result = audit(docs, a)
            atomic(folder / ("panel.json" if i == 7 else "qualification.json"), result)
            print(result, flush=True)
            if not result["passed"]:
                return 42
    return 0


if __name__ == "__main__":
    sys.exit(run(Path(sys.argv[1]), sys.argv[2], sys.argv[3]))
