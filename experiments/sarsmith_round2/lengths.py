"""Exact, segmented tokenizer lengths before committing to 2,048 tokens."""

from pathlib import Path
from sarsmith_model.round2 import prompt, FIELDS
from sarsmith_model.backbone import load_tokenizer
import pandas as pd, sys, functools

o = Path(sys.argv[1])
tok = load_tokenizer(
    str(
        next(
            Path.home().glob(
                ".cache/huggingface/hub/models--OpenDFM--ChemDFM-v2.0-14B/snapshots/b3b1d21*"
            )
        )
    )
)


@functools.lru_cache(None)
def size(s):
    return len(tok.encode(s, add_special_tokens=False))


def length(r, req, ctx):
    return (
        size(prompt(tok, r, req, ctx))
        + 1
        + sum(
            size("<" + FIELDS[k] + ">") + size(r[k]) + size("</" + FIELDS[k] + ">")
            for k in req
        )
    )


for split in ["validation", "train"]:
    t = pd.read_parquet(o / "dataset" / (split + ".parquet"))
    t = t[t.eligible | t.core] if split == "validation" else t[t.eligible]
    rows = []
    for r in t.to_dict("records"):
        obs = "".join(k for k in "HSY" if r[k])
        rows.append(
            [
                r["pair_uid"],
                length(r, "Y", {}),
                length(r, obs, {}),
                max(
                    length(r, k, {j: r[j] for j in obs[:i]}) for i, k in enumerate(obs)
                ),
            ]
        )
    frame = pd.DataFrame(
        rows, columns=["pair_uid", "direct", "continuous", "hierarchical"]
    )
    print(
        split,
        frame.iloc[:, 1:].describe(percentiles=[0.95, 0.99]),
        (frame.iloc[:, 1:] > 2048).sum(),
        flush=True,
    )
    frame.to_csv(o / (split + "_lengths.csv"), index=False)
