"""Target attribution for v9.3 cofolding, with explicit confidence tiers.

A cofold against the wrong protein produces a confident-looking structure that no downstream
metric catches, so attribution is never guessed: every parent-target assignment carries the
evidence that produced it and a confidence tier, and anything short of good evidence is left
UNATTRIBUTED rather than filled in.

Tiers, strongest first:

``sole_paper_target``
    The publication reports activity against exactly one single-protein target. Unambiguous.
``sole_measured_target``
    The parent molecule itself was measured against exactly one of the paper's targets.
``measured_in_paper_multi``
    The parent was measured against several of the paper's targets. A design target exists but
    this evidence does not single it out -- AMBIGUOUS, not usable without reasoning evidence.
``paper_target_not_measured``
    The paper has targets but this molecule was not measured against any of them here.
``no_paper_target``
    The publication has no single-protein target in ChEMBL at all.

A failed database lookup is never read as proof of incorrect attribution: it maps to an explicit
insufficient-evidence tier.

Usage:
    python experiments/covalentformer/v9_3_1/target_attribution.py --population quant_obj_hyp
"""
from __future__ import annotations

import argparse
import collections
import os
import pickle
import re
import sqlite3
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from src.covalentformer_eval.adapters.v93_reference import V93Reference  # noqa: E402
from src.covalentformer_eval.molkey import mol_key  # noqa: E402

CHEMBL_DB = "/Users/shaharharel/.data/chembl/36/chembl_36.db"
KEY_RE = re.compile(r"^(CHEMBL\d+)__(CHEMBL\d+)$")
GOOD_TIERS = ("sole_paper_target", "sole_measured_target")

#: Where to look for existing complexes.
#:
#: This is a FULL SWEEP of data/, not a hand-maintained list. A hardcoded list undercounted the
#: inventory by 11,240 complexes on 2026-12-23 (22,772 reported against a true 34,012) because it
#: silently omitted lit_cofold_backup, v8_cofold_ext, v6_poses, w4_cifs, v8_cofold_structures and
#: pocketpair_stereo_cifs. An undercount here is expensive in exactly one direction: it makes
#: already-computed complexes look missing and schedules GPU work that has already been done.
DATA_ROOT = "data"


def connect():
    return sqlite3.connect(f"file:{CHEMBL_DB}?mode=ro", uri=True)


def population(ref: V93Reference, name: str) -> pd.DataFrame:
    """The eligible pair rows for a named population."""
    q = ref.eligible_pairs("quantitative")
    if name == "quantitative":
        return q
    if name == "structural":
        return ref.eligible_pairs("structural")
    ph = pd.read_parquet("data/v93_production_reference/tables/pair_hypotheses.parquet")
    ep = pd.read_parquet("data/v93_production_reference/tables/episodes.parquet")
    prim = ref.primary_reading_uids
    hyp = set(ph[ph.reading_uid.isin(prim)].pair_uid)
    qh = q[q.pair_uid.isin(hyp)]
    if name == "quant_hyp":
        return qh
    obj = set(ep[(ep.reading_uid.isin(prim)) & ep.objective.notna()
                 & (ep.objective.astype(str).str.strip() != "")].episode_uid)
    return qh[qh.episode_uid.isin(obj)]


def paper_targets(con, dois) -> pd.DataFrame:
    con.execute("CREATE TEMP TABLE IF NOT EXISTS D(doi TEXT PRIMARY KEY)")
    con.executemany("INSERT OR IGNORE INTO D VALUES (?)", [(d,) for d in dois])
    rows = con.execute("""
        SELECT LOWER(dc.doi), td.chembl_id, COUNT(*)
        FROM D JOIN docs dc ON LOWER(dc.doi)=D.doi
        JOIN activities a ON a.doc_id=dc.doc_id
        JOIN assays s ON s.assay_id=a.assay_id
        JOIN target_dictionary td ON td.tid=s.tid
        WHERE td.target_type='SINGLE PROTEIN'
        GROUP BY 1,2""").fetchall()
    return pd.DataFrame(rows, columns=["doi", "target", "n_act"])


def measured_pairs(con, dois):
    """(doi, molecule_key, target) actually measured in that publication."""
    rows = con.execute("""
        SELECT LOWER(dc.doi), cs.canonical_smiles, td.chembl_id
        FROM D JOIN docs dc ON LOWER(dc.doi)=D.doi
        JOIN activities a ON a.doc_id=dc.doc_id
        JOIN assays s ON s.assay_id=a.assay_id
        JOIN target_dictionary td ON td.tid=s.tid
        JOIN molecule_dictionary md ON md.molregno=a.molregno
        JOIN compound_structures cs ON cs.molregno=md.molregno
        WHERE td.target_type='SINGLE PROTEIN'
        GROUP BY 1,2,3""").fetchall()
    out = collections.defaultdict(set)
    cache = {}
    for doi, smi, tgt in rows:
        k = cache.get(smi)
        if k is None:
            k = mol_key(smi).key or ""
            cache[smi] = k
        if k:
            out[(doi, k)].add(tgt)
    return out


def inventory():
    """Every (ligand_key, target) complex on disk, resolved through ChEMBL.

    Walks DATA_ROOT rather than a fixed store list: see the note on DATA_ROOT.
    """
    have = set()
    for dirpath, dirnames, filenames in os.walk(DATA_ROOT):
        b = os.path.basename(dirpath)
        m = KEY_RE.match(b)
        if m:
            if any(f.endswith("_model_0.cif") for f in filenames):
                have.add((m.group(1), m.group(2)))
            dirnames[:] = []          # a complex dir has no nested complexes
    con = connect()
    ligs = sorted({l for l, _ in have})
    con.execute("CREATE TEMP TABLE L(id TEXT PRIMARY KEY)")
    con.executemany("INSERT OR IGNORE INTO L VALUES (?)", [(x,) for x in ligs])
    smi = dict(con.execute("""SELECT L.id, cs.canonical_smiles FROM L
                              JOIN molecule_dictionary md ON md.chembl_id=L.id
                              JOIN compound_structures cs ON cs.molregno=md.molregno""").fetchall())
    con.close()
    ck = {i: mol_key(s).key for i, s in smi.items()}
    resolved = {(ck[l], t) for l, t in have if ck.get(l)}
    return have, resolved, len(ligs) - sum(1 for v in ck.values() if v)


def attribute(df: pd.DataFrame, papers: pd.DataFrame) -> pd.DataFrame:
    con = connect()
    d = df.merge(papers[["paper_id", "doi"]], on="paper_id", how="left")
    d["doi"] = d.doi.astype(str).str.lower()
    dois = sorted(d.doi.dropna().unique())
    pt = paper_targets(con, dois)
    by_paper = pt.groupby("doi").target.apply(list).to_dict()
    meas = measured_pairs(con, dois)
    con.close()

    keys = {s: mol_key(s).key for s in set(d.parent_smiles.dropna())}
    d["pk"] = d.parent_smiles.map(keys)
    tiers, assigned, alts = [], [], []
    for r in d.itertuples():
        tgts = by_paper.get(r.doi, [])
        if not tgts:
            tiers.append("no_paper_target"); assigned.append(None); alts.append(0); continue
        if len(tgts) == 1:
            tiers.append("sole_paper_target"); assigned.append(tgts[0]); alts.append(1); continue
        m = meas.get((r.doi, r.pk), set()) & set(tgts)
        if len(m) == 1:
            tiers.append("sole_measured_target"); assigned.append(next(iter(m))); alts.append(len(tgts))
        elif len(m) > 1:
            tiers.append("measured_in_paper_multi"); assigned.append(None); alts.append(len(m))
        else:
            tiers.append("paper_target_not_measured"); assigned.append(None); alts.append(len(tgts))
    d["tier"] = tiers
    d["assigned_target"] = assigned
    d["n_alt_targets"] = alts
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--population", default="quant_obj_hyp",
                    choices=["structural", "quantitative", "quant_hyp", "quant_obj_hyp"])
    ap.add_argument("--out", default="data/v93_claude_cohort")
    a = ap.parse_args()

    ref = V93Reference()
    papers = pd.read_parquet("data/v93_production_reference/tables/papers.parquet")
    df = population(ref, a.population)
    print(f"population {a.population}: {len(df):,} pair rows, "
          f"{df.parent_smiles.nunique():,} distinct parents")

    d = attribute(df, papers)
    print("\n=== attribution tiers (pair rows) ===")
    for t, n in d.tier.value_counts().items():
        print(f"   {t:28s} {n:>7,}  ({100*n/len(d):.1f}%)")

    good = d[d.tier.isin(GOOD_TIERS) & d.assigned_target.notna()]
    print(f"\nconfidently attributed pair rows : {len(good):,} ({100*len(good)/len(d):.1f}%)")
    pt_pairs = set(zip(good.pk, good.assigned_target))
    print(f"distinct (parent, target) complexes required : {len(pt_pairs):,}")

    have_raw, have, unresolved = inventory()
    print(f"\ncomplexes on disk {len(have_raw):,}; resolved {len(have):,}; unresolved {unresolved}")
    covered = pt_pairs & have
    missing = pt_pairs - have
    print(f"ALREADY ON DISK   : {len(covered):,}  ({100*len(covered)/max(1,len(pt_pairs)):.1f}%)")
    print(f"STILL REQUIRED    : {len(missing):,}")

    gain = collections.Counter()
    for r in good.itertuples():
        t = (r.pk, r.assigned_target)
        if t in missing:
            gain[t] += 1
    order = [t for t, _ in gain.most_common()]
    print(f"\n{'budget':>9} {'pairs unlocked':>15} {'pairs/complex':>14} {'GPU-h':>7}")
    for b in (250, 500, 1000, len(order)):
        if b > len(order):
            continue
        sel = order[:b]
        g = sum(gain[t] for t in sel)
        print(f"{b:>9,} {g:>15,} {g/b:>14.1f} {b*22/3600:>7.1f}")

    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, f"attribution_{a.population}.csv")
    d.to_csv(p, index=False)
    pd.DataFrame([{"parent_key": k, "target": t, "pairs_unlocked": gain[(k, t)]}
                  for k, t in order]).to_csv(
        os.path.join(a.out, f"required_complexes_{a.population}.csv"), index=False)
    print(f"\nwrote {p} and required_complexes_{a.population}.csv")


if __name__ == "__main__":
    main()
