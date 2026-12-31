"""Partition provenance, supervised label overlap, and safety restoration."""

import pandas as pd, json, sys, itertools
from pathlib import Path
from sarsmith_model.round2 import norm

o = Path(sys.argv[1])


def ids(f):
    return set(json.loads(line)["pair_uid"] for line in f.open())


t = pd.read_parquet(o / "dataset/train.parquet")
t = t[t.core].copy()
historical = ids(
    Path(
        "data/covf_v93_panels_historical_safe/matched_core_train_v2_scoped__HISTORICAL_SAFE.jsonl"
    )
)
prior = ids(o.parent / "final/production/Complete_train.jsonl")
source = (
    pd.read_csv(
        "data/covf_v93_panels_uncapped/pair_level/manifest.csv",
        dtype=str,
        usecols=["pair_uid", "partition"],
    )
    .set_index("pair_uid")
    .partition
)
t["live_split"] = t.pair_uid.map(source)
t["historical"] = t.pair_uid.isin(historical)
t["prior"] = t.pair_uid.isin(prior)
assert t.historical.sum() == len(historical) == 7569
print(t.groupby(["historical", "prior", "live_split", "excluded"]).size())
print("earlier export", len(prior))
t[
    [
        "pair_uid",
        "paper_id",
        "historical",
        "prior",
        "eligible",
        "excluded",
        "live_split",
    ]
].to_csv(o / "review/reconciliation.csv", index=False)
u = {
    k: pd.read_parquet(o / "dataset" / (k + ".parquet"))
    for k in ["train", "validation", "test"]
}
for k, d in u.items():
    assert d.partition.eq(k).all()
    assert set(d[d.core & d.eligible].pair_uid) <= set(d[d.eligible].pair_uid)
    d["doi_norm"] = d.doi.str.replace(
        "^(?:https?://(?:dx[.])?doi[.]org/|doi: *)", "", regex=True
    )
    for f in "GHS":
        d[f + "norm"] = d[f].map(norm)
    d["textpair"] = d.Hnorm + "\t" + d.Snorm
    d["key"] = d.canonX + "\t" + d.Gnorm
overlaps = []
for a, b in itertools.combinations(u, 2):
    for scope in ("all", "eligible"):
        left, right = [d if scope == "all" else d[d.eligible] for d in [u[a], u[b]]]
        for f in [
            "doi_norm",
            "episode_uid",
            "paper_id",
            "key",
            "Gnorm",
            "Hnorm",
            "Snorm",
            "textpair",
            "canonX",
            "canonY",
        ]:
            n = len((set(left[f]) & set(right[f])) - {"", "\t"})
            overlaps.append(dict(left=a, right=b, field=f, scope=scope, count=n))
        x = set(left.canonX) & set(right.canonY)
        y = set(left.canonY) & set(right.canonX)
        overlaps.append(
            dict(
                left=a,
                right=b,
                field="opposite_role_molecules",
                scope=scope,
                count=len(x | y),
            )
        )
pd.DataFrame(overlaps).to_csv(o / "review/overlap.csv", index=False)
monitor = {
    json.loads(x)["paper_id"]
    for x in Path("data/covf_v93_panels/monitor_only_v3.jsonl").open()
}
assert len(monitor) == 24
old = t[(t.live_split == "train") & ~t.historical & t.eligible]
assert (
    len(old) == 211 and len(set(old.paper_id) & monitor) == old.paper_id.nunique() == 18
)
assert set(old.paper_id).isdisjoint(
    set(u["validation"].paper_id) | set(u["test"].paper_id)
)
assert len(prior) == 9260 and len(prior - set(t[t.eligible].pair_uid)) == 375
assert set(t[t.historical].pair_uid) == set(
    t[
        (t.live_split == "train")
        & (t.excluded != "peptide")
        & ~t.paper_id.isin(monitor)
    ].pair_uid
)
print(
    "Verified recovered 211 former diagnostic rows on 18 papers. Diagnostic retired. No validation or test papers."
)
