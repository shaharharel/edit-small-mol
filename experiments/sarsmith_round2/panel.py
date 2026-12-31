"""Transfer only actual sampled train microbatches and validation-only fixtures."""

import pandas as pd, json, sys, torch
from pathlib import Path
from sarsmith_model.round2 import Arm, epoch, SEED, code
from sarsmith_model.round2_training import Cache
from sarsmith_model.compatibility import text_features

o = Path(sys.argv[1])
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 10
assert steps in (10, 30)
path = o / ("panel.pt" if steps == 10 else "panel30.pt")
t, v = [
    pd.read_parquet(o / "dataset" / (s + ".parquet")) for s in ["train", "validation"]
]
rows = t[t.eligible].to_dict("records")
small = {}
panels = {}
for name in ("A1", "A2", "A4"):
    panel = epoch(rows, Arm(name), 0)[: 16 * steps]
    panels[name] = [(r["pair_uid"], m) for r, m in panel]
    small.update({r["pair_uid"]: r for r, m in panel})
core = v[v.core & v.eligible].drop_duplicates("query")
longest = v[v.core].sort_values("X", key=lambda x: x.str.len(), ascending=False).iloc[0]
validation = pd.concat(
    [
        core.sample(4, random_state=SEED),
        v[v.eligible & (v.G == "")].head(1),
        longest.to_frame().T,
    ]
).drop_duplicates("query")
assert len(validation) == 6
for r in validation.to_dict("records"):
    r["query_id"] = r["prompt_group_M2"] or r["query"]
    small[r["pair_uid"]] = r
neg = {}
for name in ("C1", "C2"):
    neg[name] = {}
    for line in (o / "v3/pairs.jsonl").open():
        ex = json.loads(line)
        if ex["mode"] == name and ex["reason"] == "accepted" and not ex["heldout"]:
            neg[name].setdefault(ex["anchor"], ex["wrong"])
for enc in ("descriptor", "graph"):
    c = Cache(o, enc)
    for r in small.values():
        delta = c(r)
        r[enc] = None if delta is None else delta.tolist()
torch.save(
    dict(
        rows=small, order=panels, validation=validation.pair_uid.tolist(), negative=neg
    ),
    path,
)
torch.load(path, map_location="cpu", weights_only=True)
