"""Empirical within-group target variance, calculated only within a split."""

from pathlib import Path
from sarsmith_model.round2_training import Cache
from sarsmith_model.round2 import norm
import numpy as np, pandas as pd

o = Path.home() / "Documents/SARsmith/round2"
out = []
for enc in ("descriptor", "graph"):
    c = Cache(o, enc)
    for split in ("train", "validation"):
        d = pd.read_parquet(o / "dataset" / (split + ".parquet"))
        d = d[d.eligible & (d.core if split == "validation" else True)].copy()
        for strict in (False, True):
            g = d[(d.H != "") & (d.S != "")].copy() if strict else d.copy()
            cols = ["canonX", "G"] + (["H", "S"] if strict else [])
            group = g.groupby(cols, sort=False, dropna=False)
            x = g.canonX.map(c.lookup).to_numpy()
            y = g.canonY.map(c.lookup).to_numpy()
            ids = group.ngroup().to_numpy()
            n = np.bincount(ids)
            total = within = 0.0
            for j in range(0, c.dim, 32):
                sl = slice(j, j + 32)
                z = (c.a[y, sl] - c.a[x, sl] - c.mu[sl]) / c.sd[sl]
                total += z.var(axis=0).sum() * len(z)
                center = np.stack(
                    [np.bincount(ids, weights=v) / n for v in z.T], axis=1
                )
                within += np.square(z - center[ids]).sum()
            out.append(
                dict(
                    encoder=enc,
                    split=split,
                    context="+".join(cols),
                    records=len(g),
                    groups=len(n),
                    multiple=int((group.canonY.nunique() > 1).sum()),
                    empirical_within_fraction=within / total,
                )
            )
            print(out[-1], flush=True)
pd.DataFrame(out).to_csv(o / "wave1/conditional_variance.csv", index=False)
