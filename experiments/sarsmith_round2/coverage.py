from pathlib import Path
import json, sys, pandas as pd
from sarsmith_model.round2 import Arm, epoch, norm

root = Path(sys.argv[1])
t = pd.read_parquet(root / "dataset/train.parquet")
t = t[t.eligible]
p = pd.read_json(root / "v3/pairs.jsonl", lines=True)
p = p[(p.reason == "accepted") & ~p.heldout]
keys = [set(p[p["mode"] == k].anchor) for k in ["C1", "C2"]]
print(
    "C1/C2 eligible anchors, intersection",
    len(keys[0]),
    len(keys[1]),
    len(keys[0] & keys[1]),
)
rows = t.to_dict("records")
labels = ["H", "S", "Y"]


def target(r, k):
    return norm(r[k]) if k != "Y" else r["canonY"]


out = []
for m in ["A1", "A2", "A4"]:
    a = Arm(m)
    group = [r for r in rows if not a.core or r["core"]]
    total = {k: {r["pair_uid"] for r in group if r[k]} for k in labels}
    seen = {k: set() for k in labels}
    hs = set()
    all_hs = {(norm(r["H"]), norm(r["S"])) for r in group if r["H"] and r["S"]}
    for e in range(5):
        chosen = epoch(rows, a, e)
        s = {}
        for k in labels:
            ids = {r["pair_uid"] for r, active in chosen if k in active}
            seen[k] |= ids
            exposure = [r for r, active in chosen if k in active]
            s[k + "_direct"] = len(ids)
            s[k + "_unique"] = len({target(r, k) for r in exposure})
            s[k + "_indirect"] = (
                sum(
                    bool(r[k])
                    and k not in active
                    and any(c in active for c in "HSY"["HSY".index(k) + 1 :])
                    for r, active in chosen
                )
                if m != "A1"
                else 0
            )
            s[k + "_unseen_rows"] = len(total[k] - seen[k])
        if m != "A1":
            hs.update(
                (norm(r["H"]), norm(r["S"]))
                for r, active in chosen
                if "S" in active and r["H"]
            )
            s.update(HS_direct_pairs=len(hs), HS_unseen=len(all_hs - hs))
        if m == "A4":
            for i, z in enumerate(keys):
                s["C" + str(i + 1) + "_active"] = sum(
                    r["pair_uid"] in z and "Y" in active for r, active in chosen
                )
                s["C" + str(i + 1) + "_seen"] = len(z & seen["Y"])
        out.append(dict(base=m, epoch=e + 1, **s))
pd.DataFrame(out).to_csv(root / "coverage.csv", index=False)
print(out[-1])
