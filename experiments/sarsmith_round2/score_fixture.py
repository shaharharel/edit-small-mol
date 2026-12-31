"""Replay one recorded, held-out completion per arm through the existing scorer.
Never treat this as benchmark or use to tune the generation policy."""

import json, sys
from pathlib import Path
import pandas as pd
from sarsmith_model.round2 import Arm, IDS
from sarsmith_model.round2_decode import trajectory
from official import score
from exposure12k import refs12


def run(root):
    v = next(
        r
        for r in json.loads((root / "fixture.json").read_text())[16:32]
        if r["pattern"] == "GHS"
    )
    refs = refs12("validation")
    q = v["prompt_group_M2"]
    assert v["partition"] == "validation" and q in refs
    output = []
    seen = set()
    for f in sorted(
        (root / "evidence").glob("*/*/*/run.jsonl"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    ):
        if (
            f.parents[1].name in ("59e9080", "7ff914d")
            or (f.parents[1] / "mode").exists()
        ):
            continue
        if (
            f.parent.name in seen
            or not (f.parent / "exit").exists()
            or (f.parent / "exit").read_text().strip() != "0"
        ):
            continue
        logs = [json.loads(s) for s in f.read_text().splitlines()]
        if not logs[-1].get("done"):
            continue
        name = f.parent.name
        arm = Arm(name, {"C1": "A4", "C2": "A4", "D1": "B1"}.get(name, ""))
        records = [z for z in logs if z.get("pair") == v["pair_uid"]]
        if not records:
            continue

        def replay(row, t, c, seed):
            a = next(r for r in records if r["task"] == t)
            assert all(
                value in a["prompt"] for value in [row["X"], row["G"], *c.values()]
            )
            return dict(
                prompt=a["prompt"],
                raw_text=a["raw"],
                hit_token_limit=not a["eos"],
                runtime=a["seconds"],
                n_new_tokens=a["tokens"],
            )

        doc = trajectory(
            arm,
            dict(X=v["X"], G=v["G"], query_id=q),
            "fixture-only-" + f.parents[1].name,
            replay,
            1,
        )
        result = next(score(name, q, doc, refs[q], extended=True))
        seen.add(name)
        output.append(
            {
                k: result[k]
                for k in [
                    "model",
                    "query",
                    "paper",
                    "strict_schema",
                    "isolated_tag_valid_v1",
                    "valid_tag_lost_by_parser_v1",
                    "valid",
                    "parent",
                    "unique_nonparent",
                    "calls",
                    "truncated_calls",
                    "total_generated_tokens",
                ]
            }
        )
        output[-1].update(revision=f.parents[1].name, source=str(f))
    if output:
        pd.DataFrame(output).to_csv(root / "fixture_scoring.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
