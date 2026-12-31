"""Prespecified diagnostic comparisons on four development prompts, no selection."""

from pathlib import Path
import json, sys
import pandas as pd


def compare(root):
    raw = pd.read_csv(root / "cycle_outcomes.csv")
    data = []
    for stage in ["heldout", "concise", "tags"]:
        seen = set()
        for p in sorted(raw.loc[raw.stage == stage, "path"].unique()):
            p = Path(p)
            doc = json.loads(p.read_text())
            expected = dict(
                heldout="extended-dev1",
                concise="validation-concise-v2",
                tags="validation-tags-v3",
            )[stage]
            assert doc["decode"]["version"] == expected
            assert len(doc["attempts"]) == 2
            for a in doc["attempts"]:
                k = (
                    doc["model"],
                    doc["checkpoint"],
                    doc["query_id"],
                    doc["inputs"]["X"],
                    doc["inputs"]["G"],
                    a["attempt_index"],
                    a["seed"],
                    json.dumps(
                        {k: v for k, v in doc["decode"].items() if k != "version"},
                        sort_keys=True,
                    ),
                )
                assert k not in seen
                seen.add(k)
                out = raw[(raw.stage == stage) & (raw.uid == a["attempt_id"])].iloc[0]
                data.append(
                    dict(
                        stage=stage,
                        model=doc["model"],
                        query=doc["query_id"],
                        position=a["attempt_index"],
                        uid=a["attempt_id"],
                        seed=str(a["seed"]),
                        truncated=a["hit_token_limit"],
                        strict=a["status"] == "ok",
                        valid=out.valid,
                        changed=out.changed,
                        tokens=a["n_new_tokens"],
                        seconds=a["runtime"],
                    )
                )
        if stage == "heldout":
            assert len(seen) == 48
            reference = seen
        else:
            assert seen == reference
    df = pd.DataFrame(data)
    assert df.uid.nunique() == 144
    assert df["query"].nunique() == 4
    df.to_csv(root / "matched_prompts.csv", index=False)
    table = df.groupby(["stage", "model"]).agg(
        slots=("uid", "size"),
        limits=("truncated", "sum"),
        strict=("strict", "sum"),
        valid=("valid", "sum"),
        changed=("changed", "sum"),
        tokens=("tokens", "sum"),
        seconds=("seconds", "sum"),
    )
    table.to_csv(root / "matched_summary.csv")
    print(table.groupby(level=0).sum())


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
