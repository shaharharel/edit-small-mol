"""Call-level failure localization. No text repair or change to scoring."""

import re
import pandas as pd
from pathlib import Path


def localize(task, text):
    # Last opening tag is evidence about location, never proof of a completed field.
    tags = list(re.finditer(r"<(/?)(hypothesis|strategy|product)>", text))
    if not tags:
        return "unlocated"
    tag = tags[-1]
    return ("after " if tag[1] else "inside ") + tag[2]


def summarize(root):
    calls = pd.read_json(root / "Generation calls.jsonl", lines=True)
    scopes = []
    for r in calls.itertuples():
        p = Path(r.source)
        rev = p.parents[3]
        stage = (rev / "mode").read_text().strip()
        scopes.append(
            dict(
                arm=r.arm,
                revision=rev.name,
                stage=stage,
                task=r.call.split("-")[0],
                query=r.query,
                call=r.call,
                strict=bool(r.strict),
                truncated=bool(r.truncated),
                limit_location=localize(r.call, r.raw) if r.truncated else None,
                placeholder=bool(
                    re.search(r"<(product|strategy|hypothesis)>\s*\.{3}\s*</\1>", r.raw)
                ),
                seconds=r.seconds,
                tokens=r.output_tokens,
            )
        )
    df = pd.DataFrame(scopes)
    summary = (
        df.groupby(["arm", "revision", "stage", "task"])
        .agg(
            calls=("call", "size"),
            queries=("query", "nunique"),
            strict=("strict", "sum"),
            literal_ellipsis=("placeholder", "sum"),
            truncated=("truncated", "sum"),
            rate=("truncated", "mean"),
            median=("tokens", "median"),
            p95=("tokens", lambda x: x.quantile(0.95)),
            maximum=("tokens", "max"),
            runtime=("seconds", "sum"),
        )
        .reset_index()
    )
    summary.to_csv(root / "call_audit.csv", index=False)
    return summary, df[df.truncated | df.placeholder]
