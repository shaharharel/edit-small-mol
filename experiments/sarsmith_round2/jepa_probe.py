"""Training-only fit, fixed core validation, never read held-out test."""

from pathlib import Path
import json, numpy as np, pandas as pd, torch
from sklearn.feature_extraction.text import HashingVectorizer
from sarsmith_model.round2_training import Cache
from sarsmith_model.round2 import alignment
from rdkit import Chem
from features import desc

o = Path.home() / "Documents/SARsmith/round2"
w = o / "wave1"
t, v = [
    pd.read_parquet(o / "dataset" / f"{s}.parquet") for s in ("train", "validation")
]
t = t[t.eligible]
v = v[v.core & v.eligible]
assert len(t) == 78652 and len(v) == 938 and not set(t.paper_id) & set(v.paper_id)
stats = []
dims = []
ambiguity = []
for split, d in [("train", t), ("validation", v)]:
    for keys in (["canonX", "G"], ["canonX", "G", "H", "S"]):
        q = d if len(keys) == 2 else d[(d.H != "") & (d.S != "")]
        g = q.groupby(keys, dropna=False).canonY.agg(["size", "nunique"])
        ambiguity.append(
            dict(
                split=split,
                condition="+".join(keys),
                groups=len(g),
                rows=len(q),
                multiple=int((g["nunique"] > 1).sum()),
                rows_multiple=int(g.loc[g["nunique"] > 1, "size"].sum()),
            )
        )
pd.DataFrame(ambiguity).to_csv(w / "ambiguity.csv", index=False)
d = pd.concat([t, v], ignore_index=True)
n = len(t)
text = (
    HashingVectorizer(n_features=128, dtype=np.float32, ngram_range=(1, 2))
    .transform(d.G + " " + d.H + " " + d.S)
    .toarray()
)
for kind in ("descriptor", "graph"):
    c = Cache(o, kind)
    x = d.canonX.map(c.lookup).to_numpy()
    y = d.canonY.map(c.lookup).to_numpy()
    assert np.isfinite(x).all() and np.isfinite(y).all()
    if kind == "descriptor":
        for k in list(c.lookup)[::1000]:
            assert np.allclose(desc(Chem.MolFromSmiles(k)), c.a[c.lookup[k]], atol=1e-5)
        names = json.loads((o / kind / "key.json").read_text())["dimensions"]
        features = c.a[x].astype("float32")
    else:
        proj = np.random.default_rng(42).normal(size=(c.dim, 96)).astype(
            "float32"
        ) / np.sqrt(96.0)
        features = np.concatenate([c.a[i] @ proj for i in np.array_split(x, 80)])
    mu = np.zeros(c.dim)
    ss = mu.copy()
    for i in range(0, n, 512):
        sl = slice(i, min(i + 512, n))
        a = (c.a[y[sl]] - c.a[x[sl]]).astype(float)
        mu += a.sum(0)
        ss += (a * a).sum(0)
    mu /= n
    sd = np.sqrt(np.maximum(0, ss / n - mu**2))
    sd[sd < 1e-6] = 1
    assert np.allclose(mu, c.mu) and np.allclose(sd, c.sd)

    def target(sl):
        return ((c.a[y[sl]] - c.a[x[sl]] - mu) / sd).astype("float32")

    actual = target(slice(n, None))
    for mode in ("mean", "parent", "parent+GHS"):
        pred = np.zeros_like(actual)
        if mode != "mean":
            z = features if mode == "parent" else np.c_[features, text]
            z = ((z - z[:n].mean(0)) / np.maximum(z[:n].std(0), 1e-5)).astype("float32")
            rhs = np.zeros((z.shape[1], c.dim))
            for i in range(0, n, 1024):
                sl = slice(i, min(i + 1024, n))
                rhs += z[sl].T @ target(sl)
            pred = z[n:] @ np.linalg.solve(
                z[:n].T @ z[:n] + 100 * np.eye(z.shape[1]), rhs
            )
        mse = ((actual - pred) ** 2).mean(0)
        var = actual.var(0)
        loss = float(alignment(torch.tensor(pred), torch.tensor(actual), kind))
        denom = np.linalg.norm(actual, axis=1) * np.linalg.norm(pred, axis=1)
        ok = denom > 1e-8
        stats.append(
            dict(
                kind=kind,
                mode=mode,
                n=len(actual),
                loss=loss,
                variance=pred.var(0).mean(),
                target_var=var.mean(),
                pred_norm=np.linalg.norm(pred, axis=1).mean(),
                target_norm=np.linalg.norm(actual, axis=1).mean(),
                cosine=((actual * pred).sum(1)[ok] / denom[ok]).mean()
                if ok.any()
                else None,
                cosine_n=int(ok.sum()),
                R2=1 - mse.sum() / var.sum(),
            )
        )
        if kind == "descriptor":
            for k, name in enumerate(names):
                dims.append(
                    dict(
                        mode=mode,
                        name=name,
                        R2=1 - mse[k] / var[k] if var[k] > 1e-8 else None,
                    )
                )
        print(stats[-1], flush=True)
    pd.DataFrame(dims).to_csv(w / "descriptor_R2.csv", index=False)
    pd.DataFrame(stats).to_csv(w / "jepa_predictability.csv", index=False)
