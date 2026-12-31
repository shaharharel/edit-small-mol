"""Reciprocal incompatibilities with exactly balanced text and delta marginals.
Diagnostics only. Does not replace any saved critic or use external data."""

from pathlib import Path
import itertools, sys, json, torch, pandas as pd
from sklearn.metrics import roc_auc_score
from pairs import count
from sarsmith_model.round2 import SEED, code
from sarsmith_model.round2_training import Cache
from sarsmith_model.compatibility import Critic, text_features
from torch.nn import functional as F

torch.set_num_threads(2)


def main(root, enc):
    cache = Cache(root, enc)
    rows = pd.read_parquet(root / "dataset/train.parquet")
    lookup = rows[rows.eligible].set_index("pair_uid").to_dict("index")
    source = pd.read_json(root / "v3/pairs.jsonl", lines=True)
    verified = set()
    for r in source[source.reason == "accepted"].itertuples():
        if r.mode == "C1":
            verified.add((r.anchor, r.feature))
        elif r.mode == "C2":
            verified.add((r.donor, r.absent))
    pair_rows = []
    for (a, f), (b, g) in itertools.combinations(sorted(verified), 2):
        x, y = lookup[a], lookup[b]
        if f == g or x["paper_id"] == y["paper_id"]:
            continue
        held = code(x["paper_id"]) % 5 == 0
        if held != (code(y["paper_id"]) % 5 == 0):
            continue
        # An introduced group in each molecule must be entirely absent from
        # both molecules of the other transition. No site or efficacy inference.
        if any(
            count(u["canonX"], k) != 0 or count(u["canonY"], k) <= 0
            for u, k in [(x, f), (y, g)]
        ):
            continue
        if any(
            count(u[k], motif)
            for u, motif in [(x, g), (y, f)]
            for k in ("canonX", "canonY")
        ):
            continue
        pair_rows.append(
            dict(
                a=a,
                b=b,
                left=f,
                right=g,
                heldout=held,
                paper_a=x["paper_id"],
                paper_b=y["paper_id"],
            )
        )

    def batch(held):
        text = []
        d = []
        labels = []
        for row in pair_rows:
            if row["heldout"] != held:
                continue
            a, b = [lookup[row[k]] for k in ("a", "b")]
            ta, tb = text_features(a), text_features(b)
            da, db = cache(a), cache(b)
            if torch.equal(da, db):
                continue
            text.extend([ta, ta, tb, tb])
            d.extend([da, db, db, da])
            labels.extend([1.0, 0.0, 1.0, 0.0])
        if not text:
            raise ValueError("no two-way examples")
        return torch.stack(text), torch.stack(d), torch.tensor(labels)

    x, d, y = batch(False)
    u, v, w = batch(True)
    torch.manual_seed(SEED)
    c = Critic(cache.dim)
    opt = torch.optim.AdamW(c.parameters(), lr=0.003)
    for _ in range(100):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(c(x, d), y)
        loss.backward()
        opt.step()
    c.eval().requires_grad_(False)
    report = {}
    for k in [False, True]:
        group = [a for a in pair_rows if a["heldout"] == k]
        report["development" if k else "training"] = dict(
            pairs=len(group),
            papers=len({r[j] for r in group for j in ["paper_a", "paper_b"]}),
            transitions=len({r[j] for r in group for j in ["a", "b"]}),
        )
    for label, text, delta in [
        ("full", u, v),
        ("text_only", u, 0 * v),
        ("delta_only", 0 * u, v),
        ("permuted", u, v[torch.randperm(len(v))]),
    ]:
        pr = c(text, delta).sigmoid()
        report[label] = dict(
            auc=roc_auc_score(w, pr),
            brier=float((pr - w).square().mean()),
            d_sensitive=float((pr[::2] > pr[1::2]).float().mean()),
            text_sensitive=float(
                (pr[::2] > pr[1::2].reshape(-1, 2).flip(1).reshape(-1)).float().mean()
            ),
        )
    assert report["text_only"]["auc"] == report["delta_only"]["auc"] == 0.5
    out = root / "v3" / enc
    (out / "reciprocal.json").write_text(json.dumps(report, indent=2))
    pd.DataFrame(pair_rows).to_csv(out / "reciprocal.csv", index=False)
    torch.save(c.state_dict(), out / "reciprocal.pt")
    print(enc, report["training"], report["development"], report["full"])


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
