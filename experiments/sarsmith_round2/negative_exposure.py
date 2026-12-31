"""Dry plan only. No trained arm reads this file or these proposed exposures."""

import json, sys
import pandas as pd
from pathlib import Path
from sarsmith_model.round2 import code, epoch, Arm, SEED, norm


def run(o):
    out = o / "wave1/negative_review"
    df = pd.read_json(out / "pairs.jsonl", lines=True)
    hold = df.heldout
    valid = df.reason.eq("accepted")
    # Atom-class substitutions can become incoherent even with a real absent feature.
    quality = ~df.wrong.fillna("").str.contains(
        r"(?i)\b(?:thiol atoms?|of increasing size|beside its unfluorinated counterpart)\b"
    )
    pool = df[valid & quality & ~hold]
    rows = pd.read_parquet(o / "dataset/train.parquet")
    rows = rows[rows.eligible].to_dict("records")
    stats = []
    plans = []
    for m in ["C1", "C2"]:
        ix = df["mode"] == m
        for stage, mask in [
            ("mined", ix),
            ("structural", ix & valid),
            ("review", ix & valid & quality),
            ("training", ix & valid & quality & ~hold),
        ]:
            a = df[mask]
            stats.append(
                dict(
                    mode=m,
                    stage=stage,
                    rows=len(a),
                    papers=a.paper.nunique(),
                    anchors=a.anchor.nunique(),
                    strategies=a.wrong.nunique(),
                )
            )
    print(pd.DataFrame(stats).to_string(index=False))
    pd.DataFrame(stats).to_csv(out / "yield.csv", index=False)
    df[valid & ~quality].to_csv(out / "quality_rejections.csv", index=False)
    pool.to_csv(out / "training_candidates.csv", index=False)
    for e in range(5):
        order = epoch(rows, Arm("A4"), e)
        natural = {
            r["pair_uid"]: pos for pos, (r, mask) in enumerate(order) if "Y" in mask
        }
        avail = {
            k: {
                x.anchor: x
                for x in pool[pool["mode"] == k].itertuples()
                if x.anchor in natural
            }
            for k in ["C1", "C2"]
        }
        common = set(avail["C1"]) & set(avail["C2"])
        n = min(map(len, avail.values()))
        # Stratify by paper, vary the first candidate over epochs. Preserve every clean record exactly once.
        for k, group in avail.items():
            count = {}
            selected = []
            for uid in sorted(group, key=lambda u: code(SEED, e, u)):
                a = group[uid]
                count[a.paper] = count.get(a.paper, 0) + 1
                selected.append(
                    (uid not in common, count[a.paper], code(SEED, e, uid), uid)
                )
            assert n <= len(order) // 16
            sample = list(order)
            loc = {r["pair_uid"]: i for i, (r, _) in enumerate(order)}
            chosen = [u for *_, u in sorted(selected)[:n]]
            for j, uid in enumerate(chosen):
                # One per batch, first batch 15 then uniformly across the remaining epoch.
                slot = 16 * (14 + (j * (len(order) // 16 - 15)) // n)
                idx = loc[uid]
                other = sample[slot][0]["pair_uid"]
                sample[slot], sample[idx] = sample[idx], sample[slot]
                loc[uid], loc[other] = slot, idx
                plans.append(
                    dict(
                        mode=k,
                        epoch=e + 1,
                        anchor=uid,
                        paper=group[uid].paper,
                        natural_step=natural[uid] // 16 + 1,
                        proposed_step=slot // 16 + 1,
                        wrong=group[uid].wrong,
                    )
                )
            assert len({loc[u] // 16 for u in chosen}) == n
            assert sorted((r["pair_uid"], m) for r, m in order) == sorted(
                (r["pair_uid"], m) for r, m in sample
            )
        print(e + 1, len(order), len(natural), len(common), n)
    pd.DataFrame(plans).to_csv(out / "proposed.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
