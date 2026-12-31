from pathlib import Path
import numpy as np, pandas as pd, json, sys
from sarsmith_model.round2 import *

o = Path(sys.argv[1])
t, v = [
    pd.read_parquet(o / "dataset" / (s + ".parquet")) for s in ("train", "validation")
]


def sample(t):
    t = t[t.eligible].sort_values("pair_uid")
    t = t[t.X.str.len().between(25, 90) & t.Y.str.len().between(25, 100)]
    t = t.drop_duplicates(["pattern", "paper_id"])
    return t.groupby("pattern").head(2).to_dict("records")


rows = (
    sample(t)
    + sample(v)
    + t[t.core & t.eligible].drop_duplicates("paper_id").head(16).to_dict("records")
)
for enc in ["descriptor", "graph"]:
    root = o / enc
    if not (root / "ready.json").exists():
        continue
    a = np.load(root / "cache.npy", mmap_mode="r")
    s = np.load(root / "scale.npz")
    idx = {
        k: i for i, k in enumerate(json.loads((root / "key.json").read_text())["keys"])
    }
    for r in rows:
        r[enc] = (
            ((a[idx[r["canonY"]]] - a[idx[r["canonX"]]] - s["mu"]) / s["sd"])
            .astype("f")
            .tolist()
        )
print(len(rows))
assert len(rows) == 48
(o / "fixture.json").write_text(json.dumps(rows, allow_nan=False))
p = pd.read_json(o / "pairs.jsonl", lines=True)
neg = {}
for mode in ["C1", "C2"]:
    u = p[(p["mode"] == mode) & ~p.heldout & (p.reason == "accepted")].drop_duplicates(
        "anchor"
    )
    rmap = t.set_index("pair_uid", drop=False).to_dict("index")
    neg[mode] = [dict(rmap[z.anchor], wrong=z.wrong) for z in u.itertuples()][:6]
(o / "negative.json").write_text(json.dumps(neg, allow_nan=False))
