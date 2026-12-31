"""Reconstruct the broad cohort by identity, then audit eligibility independently."""

import sys, json, hashlib, functools, itertools, os
from pathlib import Path
import pandas as pd
from sarsmith_eval.splits.sarsmith12k import load_historical, digest, EXPECTED, MANIFEST
from sarsmith_model.data.manifest import _h
from sarsmith_model.data.panels import names_a_held_out_programme
from sarsmith_model.data.preflight import (
    peptide_backbone_bonds,
    PEPTIDE_BACKBONE_BOND_THRESHOLD,
)
from sarsmith_eval.molkey import mol_key
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")
source = "df53f6192a20a8668b078c0b4a9b0bd8ee9157fd7f8875ac9a2ffd9dd1b26d5a"
expected = {
    "train": (85233, 3396, 70015, 20379, 7561),
    "validation": (10762, 451, 8839, 2397, 1000),
    "test": (20391, 688, 17021, 4506, 1681),
}


def count(g):
    return [
        len(g),
        g.paper_id.nunique(),
        g.episode_uid.nunique(),
        g.X.nunique(),
        g["query"].nunique(),
        *[g.loc[g[k] != "", k].nunique() for k in "GHSY"],
    ]


def main(root):
    data = Path("data")
    src = root / "manifest.csv"
    out = root / "dataset.tmp"
    out.mkdir(exist_ok=True)
    hist = data / "covf_v93_panels_historical/SPLIT_ASSIGNMENT.json"
    split = load_historical(str(hist))["assignment"]
    other = data / "covf_v93_panels_uncapped/pair_level/manifest.csv"
    assert digest(src) == source and digest(other) == MANIFEST
    a, b = [
        pd.read_csv(f, dtype=str, keep_default_na=False)
        .set_index("pair_uid")
        .sort_index()
        for f in (src, other)
    ]
    assert a.index.is_unique and a.index.equals(b.index)
    diff = {k: int((a[k] != b[k]).sum()) for k in a if not a[k].equals(b[k])}
    print("differences", diff)
    assert set(diff) <= {"partition", "population_audited"}
    d = a[a.population_broad == "True"].reset_index().copy()
    assert d.paper_id.map(split).equals(d.partition)

    def read(k, cols):
        return pd.concat(
            pd.read_parquet(p, columns=cols.split())
            for p in Path("data/v93_recovered_episodes").glob("*_" + k + ".parquet")
        ).fillna("")

    d = (
        d.merge(
            read("pairs", "paper_id episode_uid pair_uid parent_smiles product_smiles"),
            validate="1:1",
        )
        .merge(
            read("episodes", "episode_uid paper_id objective hypothesis_text strategy"),
            validate="m:1",
        )
        .merge(read("papers", "paper_id doi").drop_duplicates(), validate="m:1")
    )
    assert len(d) == 116386
    for k, v in zip(
        "XGHSY",
        ["parent_smiles", "objective", "hypothesis_text", "strategy", "product_smiles"],
    ):
        d[k] = d[v].str.strip()
        wrong = (
            d[k].map(_h) != d[v.replace("_smiles", "").replace("_text", "") + "_hash"]
        )
        print(k, int(wrong.sum()))
        assert not wrong.any()
    d["pattern"] = d.apply(lambda r: "".join(k if r[k] else "-" for k in "GHS"), axis=1)
    d["core"] = (d.population_proxy_filtered == "True") & (d.pattern == "GHS")
    d["query"] = [
        hashlib.sha256(json.dumps([x, g], ensure_ascii=False).encode()).hexdigest()
        for x, g in zip(d.X, d.G)
    ]
    for s, t in d.groupby("partition"):
        c = t[t.core]
        g = t[t.G != ""]
        raw = (
            len(t),
            t.paper_id.nunique(),
            len(g),
            g["query"].nunique(),
            t[t.G == ""].X.nunique(),
        )
        print(s, raw, len(c), c.prompt_group_M2.nunique())
        assert (
            raw == expected[s]
            and (len(c), c.paper_id.nunique(), c.prompt_group_M2.nunique())
            == EXPECTED[s]
        )
        prior = pd.read_csv(
            root.parent / "Research_20261228/SARsmith-12K-v1" / (s + "_manifest.csv"),
            dtype=str,
        )
        assert set(prior.pair_uid) == set(c.pair_uid)
    q = set(
        sum(
            json.load(open(data / "covf_v93_panels/QUARANTINE.json"))[
                "quarantined_pair_uids"
            ].values(),
            [],
        )
    )
    d["excluded"] = ""

    def exclude(k, mask):
        d.loc[pd.Series(mask, index=d.index) & (d.excluded == ""), "excluded"] = k

    exclude("identity", d.pair_uid.isin(q) | (d.identity_quarantined == "True"))
    exclude("reserved", [names_a_held_out_programme(*r) for r in zip(d.G, d.H, d.S)])
    exclude("answer_revealed", d.proxy_product_revealing == "True")
    canon = functools.lru_cache(None)(lambda s: mol_key(s).key or "")
    for k in "XY":
        d["canon" + k] = d[k].map(canon)
    exclude(
        "disconnected",
        d.X.str.contains(".", regex=False) | d.Y.str.contains(".", regex=False),
    )
    exclude("invalid", (d.canonX == "") | (d.canonY == ""))
    exclude("null", d.canonX == d.canonY)
    pep = functools.lru_cache(None)(peptide_backbone_bonds)
    exclude("peptide", d.Y.map(pep) >= PEPTIDE_BACKBONE_BOND_THRESHOLD)
    print(d.groupby(["partition", "excluded"]).size())
    d["doi"] = d.doi.str.lower().str.strip()
    d["directed"] = d.canonX + ">>" + d.canonY
    d["reverse"] = d.canonY + ">>" + d.canonX
    d["eligible"] = d.excluded == ""
    keep = "partition paper_id doi episode_uid pair_uid engine pattern core eligible excluded prompt_group_M2 query X G H S Y canonX canonY".split()
    summary = []
    overlap = {}
    for s, g in d.groupby("partition"):
        g[keep].to_parquet(out / (s + ".parquet"), index=False)
        for core in [False, True]:
            t = g[g.core] if core else g
            for stage, mask in [("raw", t.core.notna()), ("eligible", t.eligible)]:
                u = t[mask]
                summary.append([s, core, stage, "all", *count(u)])
                for pattern, v in u.groupby("pattern"):
                    summary.append([s, core, stage, pattern, *count(v)])
            for reason, v in t[~t.eligible].groupby("excluded"):
                summary.append([s, core, reason, "all", *count(v)])
        for core in [True, False]:
            t = g[g.core] if core else g[g.eligible]
            t[
                [
                    "query",
                    "prompt_group_M2",
                    "pair_uid",
                    "episode_uid",
                    "paper_id",
                    "canonY",
                ]
            ].to_csv(
                out / (s + ("_core" if core else "_extended") + "_refs.csv"),
                index=False,
            )
            if core and s == "test":
                assert len(t.drop_duplicates(["prompt_group_M2", "canonY"])) == 1966
    for s, t in itertools.combinations(expected, 2):
        for stage, dd in [("raw", d), ("eligible", d[d.eligible])]:
            l = dd[dd.partition == s]
            r = dd[dd.partition == t]
            counts = {
                k: len((set(l[k]) - {""}) & set(r[k if k != "reverse" else "directed"]))
                for k in [
                    "paper_id",
                    "doi",
                    "pair_uid",
                    "canonX",
                    "query",
                    "directed",
                    "reverse",
                    "H",
                    "S",
                    "canonY",
                ]
            }
            assert not counts["paper_id"] and not counts["pair_uid"]
            overlap[s + "-" + t + "-" + stage] = counts
    pd.DataFrame(
        summary,
        columns="split core_only stage pattern rows papers episodes X XG G H S Y".split(),
    ).to_csv(out / "waterfall.csv", index=False)
    (out / "audit.json").write_text(
        json.dumps(
            dict(
                source=source,
                assignment=digest(hist),
                local=MANIFEST,
                differences=diff,
                overlap=overlap,
            ),
            indent=2,
        )
    )
    (out / "SHA256SUMS").write_text(
        "".join(
            digest(p) + "  " + p.name + "\n"
            for p in sorted(out.iterdir())
            if p.name != "SHA256SUMS"
        )
    )
    out.rename(root / "dataset")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
