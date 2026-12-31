"""GCP only, after the trainer exits. Isolated validation benchmark, never a scoring source."""

from pathlib import Path
import sys, torch, json, os, time
from validation20 import (
    panel,
    audit,
    queries,
    digest,
    build_arm,
    MODULES,
    hf_call,
    verify_saved,
    resolve,
    check_runtime,
)
from branch_batch import branch, backend
from sarsmith_model.round2_decode import trajectory


def main(folder, modelpath):
    assert folder.name in ("A4", "A5")
    root = Path("../input")
    arm, release = resolve(root, folder.name, "production")
    d = folder / "timing_v1"
    d.mkdir(exist_ok=True)
    check_runtime(modelpath, d, release, False, torch.cuda.get_device_name())
    sel = json.loads((folder / "complete.json").read_text())
    ck = digest(folder / "best.pt")
    assert ck == sel["checkpoint"]
    s = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    assert s["identity"] == sel["identity"] and s["identity"]["arm"] == vars(arm)
    model, tok, _ = build_arm(
        modelpath,
        ["shared"],
        arm.rank,
        arm.rank * 2,
        0.05,
        MODULES,
        checkpointing=False,
        verbose=False,
    )
    params = {k: p for k, p in model.named_parameters() if "lora_" in k}
    assert set(params) == set(s["params"])
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(s["params"][k])
    del s
    rows = panel(queries(root, "qualification"))[:2]
    for width in (1, 4, 8):
        file = d / f"batch{width}.json"
        if file.exists():
            continue
        stats = []
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        try:
            if width == 1:
                call = hf_call(model, tok, arm)
                docs = [trajectory(arm, r, ck, call, 20) for r in rows]
            else:
                docs = branch(arm, rows, ck, backend(model, tok, arm, stats), width)
        except torch.cuda.OutOfMemoryError:
            print("OOM", width, flush=True)
            break
        sec = time.monotonic() - start
        for doc, r in zip(docs, rows):
            verify_saved(doc, arm, r, ck, tok, 20)
        tokens = sum(c["n_new_tokens"] for doc in docs for c in doc["calls"].values())
        summary = dict(
            arm=arm.name,
            seconds=sec,
            width=width,
            peak=torch.cuda.max_memory_allocated(),
            tokens=tokens,
            tokens_s=tokens / sec,
            queries_h=3600 * len(rows) / sec,
            **audit(docs, arm),
        )
        if width > 1:
            gold = json.loads((d / "batch1.json").read_text())["docs"]
            summary["same_slot_text"] = sum(
                x.get("raw_text") == y.get("raw_text")
                for a, b in zip(gold, docs)
                for x, y in zip(a["attempts"], b["attempts"])
            )
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(summary=summary, docs=docs, timing=stats)))
        tmp.replace(file)
        print(summary, flush=True)
    (d / "finished").touch()


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
