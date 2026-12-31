"""First-wave training gate only. Generation qualification is separate."""

import json, math, sys, os
from pathlib import Path
from sarsmith_model.backbone import load_tokenizer
from experiments.sarsmith_round2.infer import verify_saved
from sarsmith_model.round2 import Arm
from sarsmith_model.round2_training import digest
import pandas as pd


def gate(o):
    w = o / "wave1"
    assert (
        "failed" not in (w / "regression.log").read_text()
        and "1884 passed" in (w / "regression.log").read_text()
    )
    assert set(
        x.split()[1]
        for x in (w / "cpu.log").read_text().splitlines()
        if x.startswith("TRAINER_OK")
    ) == set("A1 A2 A3 A4 A5 A6 B1 B2 B3 B4".split())
    for s in ("train", "validation"):
        d = pd.read_csv(w / (s + "_lengths.csv"))
        assert d.iloc[:, 1:].max().max() <= 2048 and len(d) == (
            78652 if s == "train" else 9876
        )
    tok = load_tokenizer(os.environ["SARSMITH_CHEMDFM_TOKENIZER"])
    v = pd.read_parquet(o / "dataset/validation.parquet")
    ref = None
    for host, m in zip("ab", ["A4", "A5"]):
        base = o / "evidence" / host / "e5bead9d29" / m
        records = list(map(json.loads, (base / "run.jsonl").read_text().splitlines()))
        assert (base / "exit").read_text().strip() == "0" and records[-1].get("done")
        u = [x for x in records if x.get("phase") == "update"]
        assert len(u) == 10 and all(
            math.isfinite(x["grad_norm"]) and x["grad_norm"] > 0 for x in u
        )
        assert ref is None or ref == [x["ids"] for x in u]
        ref = [x["ids"] for x in u]
        valid = [x for x in records if x.get("phase") == "validation"]
        assert valid[-1]["loss"]["Y"] < valid[0]["loss"]["Y"]
        h = next(x["sha256"] for x in records if "sha256" in x)
        counts = []
        for p in (base / "outputs" / m).glob("*.json"):
            doc = json.loads(p.read_text())
            source = (
                v[(v.prompt_group_M2 == p.stem) | (v["query"] == p.stem)]
                .iloc[0]
                .to_dict()
            )
            source["query_id"] = p.stem
            verify_saved(doc, Arm(m), source, h, tok, len(doc["attempts"]))
            counts.append(len(doc["attempts"]))
            print(
                m,
                p.stem,
                len(doc["attempts"]),
                sum(x["hit_token_limit"] for x in doc["calls"].values()),
                len(doc["calls"]),
                sum(a["status"] == "ok" for a in doc["attempts"]),
            )
        assert sorted(counts) == [1, 1, 10]
        print(m, valid[0]["loss"], valid[-1]["loss"])
    print("TRAINING GATES PASSED")


if __name__ == "__main__":
    gate(Path(sys.argv[1]))
