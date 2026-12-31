"""Exploratory training-only fit. Fail closed for weak or confounded heldout evidence."""

import json, sys, torch, numpy as np, pandas as pd
from pathlib import Path
from sarsmith_model.compatibility import *
from sarsmith_model.round2 import SEED
from sklearn.metrics import roc_auc_score


def main(o, enc, stress=False):
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    t = pd.read_parquet(o / "dataset/train.parquet")
    t = t[t.eligible].set_index("pair_uid").to_dict("index")
    p = pd.read_json(o / "pairs.jsonl", lines=True)
    p = p[(p.reason == "accepted") & (p["mode"] == "C2")].drop_duplicates(
        ["anchor", "wrong"]
    )
    root = o / enc
    a = np.load(root / "cache.npy", mmap_mode="r")
    s = np.load(root / "scale.npz")
    idx = {
        k: i for i, k in enumerate(json.loads((root / "key.json").read_text())["keys"])
    }

    def delta(r):
        return torch.tensor(
            (a[idx[r["canonY"]]] - a[idx[r["canonX"]]] - s["mu"]) / s["sd"],
            dtype=torch.float32,
        )

    def batch(part):
        texts = []
        ds = []
        labels = []
        for z in part.itertuples():
            r = t[z.anchor]
            donor = t[z.donor]
            pos = text_features(r)
            alt = text_features(donor)
            neg = text_features(dict(r, S=z.wrong))
            real = delta(r)
            other = delta(donor)
            # Genuine donor context with incompatible observed change and fixed-d substitution.
            texts.extend([pos, neg, alt, alt])
            ds.extend([real, real, other, real])
            labels.extend([1.0, 0.0, 1.0, 0.0])
        return torch.stack(texts), torch.stack(ds), torch.tensor(labels)

    tr = p[~p.heldout]
    va = p[p.heldout]
    assert not set(tr.paper) & set(va.paper)
    if stress:
        # Keep calibration papers untouched. Hold out whole donor/anchor components.
        tr = tr.copy()
        tr["donor_paper"] = [t[q]["paper_id"] for q in tr.donor]
        papers = set(tr.paper) | set(tr.donor_paper)
        assert papers.isdisjoint(set(va.paper) | {t[q]["paper_id"] for q in va.donor})
        folds = []
        while papers:
            group = {min(papers)}
            while True:
                related = tr[tr.paper.isin(group) | tr.donor_paper.isin(group)]
                union = set(related.paper) | set(related.donor_paper)
                if union == group:
                    break
                group = union
            papers -= group
            folds.append(group)
        audit = []
        for group in folds:
            fit = tr[~tr.paper.isin(group)]
            test = tr[tr.paper.isin(group)]
            assert set(fit.donor_paper).isdisjoint(group)
            x, d, y = batch(fit)
            u, v, w = batch(test)
            torch.manual_seed(SEED)
            c = Critic(d.shape[-1])
            opt = torch.optim.AdamW(c.parameters(), lr=0.003)
            for i in range(100):
                opt.zero_grad()
                loss = F.binary_cross_entropy_with_logits(c(x, d), y)
                loss.backward()
                opt.step()
            c.eval().requires_grad_(False)
            res = dict(
                group=sorted(group), anchors=len(test), donor_plans=test.wrong.nunique()
            )
            for key, txt, feature_delta in [
                ("full", u, v),
                ("text_only", u, 0 * v),
                ("delta_only", 0 * u, v),
                ("shuffled", u, v[torch.randperm(len(v))]),
            ]:
                probs = c(txt, feature_delta).sigmoid()
                res[key] = dict(
                    auc=float(roc_auc_score(w, probs)),
                    brier=float((w - probs).square().mean()),
                )
            audit.append(res)
        (root / "component_stress.json").write_text(json.dumps(audit, indent=2))
        print(
            enc,
            len(audit),
            {
                k: round(float(np.mean([x[k]["auc"] for x in audit])), 4)
                for k in ("full", "text_only", "delta_only", "shuffled")
            },
        )
        return
    x, d, y = batch(tr)
    u, v, w = batch(va)
    c = Critic(d.shape[-1])
    opt = torch.optim.AdamW(c.parameters(), lr=0.003)
    for i in range(100):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(c(x, d), y)
        loss.backward()
        opt.step()
    c.requires_grad_(False).eval()

    def metrics(a, b):
        prob = c(a, b).sigmoid()
        return dict(
            auc=roc_auc_score(w, prob),
            brier=float(((prob - w) ** 2).mean()),
            text_pair=float((prob[::4] > prob[1::4]).float().mean()),
            delta_pair=float((prob[2::4] > prob[3::4]).float().mean()),
        )

    report = dict(
        train_papers=tr.paper.nunique(),
        calibration_papers=va.paper.nunique(),
        calibration=len(va),
        train_loss=float(loss.detach()),
        full=metrics(u, v),
        no_text=metrics(u * 0, v),
        no_delta=metrics(u, v * 0),
        shuffled_delta=metrics(u, v[torch.randperm(len(v))]),
        production=False,
        reason="Development fixture only. Insufficient independent calibration evidence.",
    )
    print(report)
    torch.save(c.state_dict(), root / "critic.pt")
    (root / "critic.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], "--stress" in sys.argv)
