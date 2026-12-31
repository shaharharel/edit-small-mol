"""Audit dev-only outputs using the same token checks as qualification."""

import json, sys, os
from pathlib import Path
import torch
from transformers import AutoTokenizer
from experiments.sarsmith_round2.infer import verify_saved
from sarsmith_model.round2 import Arm


def audit(root, tok):
    def load(name):
        return torch.load(root / name, map_location="cpu", weights_only=True)

    panel = load("panel.pt")
    rows = {panel["rows"][i]["query_id"]: panel["rows"][i] for i in panel["validation"]}
    rows.update({r["query_id"]: r for r in load("heldout.pt")})
    for log in sorted((root / "evidence").glob("*/*/*/run.jsonl")):
        folder = log.parent
        if not (folder / "outputs").exists() or not (folder / "exit").exists():
            continue
        stage = (folder.parent / "mode").read_text().strip()
        if stage not in (
            "replay",
            "cycle30",
            "heldout",
            "concise",
            "tags",
            "reciprocal",
        ):
            continue
        records = [json.loads(s) for s in log.read_text().splitlines()]
        key = (
            records[0]["source"]
            if stage in ("heldout", "concise", "tags")
            else next(r["sha256"] for r in records if "sha256" in r)
        )
        n = folder.name
        a = Arm(n, dict(C1="A4", C2="A4", D1="B1").get(n, ""))
        attempts = calls = 0
        for p in sorted(folder.glob("outputs/*/*.json")):
            d = json.loads(p.read_text())
            q = p.stem
            k = (
                2
                if stage in ("heldout", "concise", "tags")
                else 10
                if q == panel["rows"][panel["validation"][0]]["query_id"]
                else 1
            )
            verify_saved(
                d,
                a,
                rows[q],
                key,
                tok,
                k,
                "validation-tags-v3"
                if stage == "tags"
                else "validation-concise-v2"
                if stage == "concise"
                else "extended-dev1",
            )
            attempts += k
            calls += len(d["calls"])
        assert attempts == (8 if stage in ("heldout", "concise", "tags") else 12)
        print(stage, n, attempts, calls, key, flush=True)


if __name__ == "__main__":
    audit(
        Path(sys.argv[1]),
        AutoTokenizer.from_pretrained(
            os.environ["SARSMITH_CHEMDFM_TOKENIZER"], local_files_only=True
        ),
    )
