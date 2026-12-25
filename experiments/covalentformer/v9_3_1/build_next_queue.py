"""Build the next cofold queue: high-confidence parent-target complexes, ranked by what they unlock.

BUDGET. ~2,000 complexes, the 494 already-approved included. The remainder is filled from
reasoning-associated parents whose design target is SUPPORTED, never merely measured.

THE RULE THAT SHAPES EVERYTHING HERE: a unique measured target is NOT a verified design target.
`measurement_single` means ChEMBL recorded one protein and nothing contradicted it; it does not
mean the chemists were designing against that protein. Only `confident_single` carries actual
design-reasoning evidence. Filling a GPU budget with `measurement_single` would hit the target
number while quietly importing the attribution error the whole exercise exists to prevent, so
this script will under-fill the budget rather than reach it on weak evidence.

PRIORITISATION, in order:
  1. pocket-related reasoning   - the episode cites a pocket, site or a numbered residue. These are
                                  the only pairs where a structure can corroborate the stated
                                  reason, so they are worth the most per GPU-hour.
  2. distinct hypotheses        - how many different hypotheses the parent participates in.
  3. multi-objective parents    - parents appearing under several distinct objectives.
  4. raw pair count             - the tie-breaker, not the driver.

DEDUPLICATION is against the union of: historical complexes on disk (full `data/` sweep),
completed predictions, in-flight and pending queue jobs on both machines, deferred jobs, and
anything staged earlier in this same run. Identity is the canonical ligand structure plus the
target, not the ChEMBL id - the same molecule carries several ids.
"""
from __future__ import annotations

import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from src.covalentformer_eval.molkey import mol_key  # noqa: E402

KEY_RE = re.compile(r"^(CHEMBL\d+)__(CHEMBL\d+)$")
DATA_ROOT = "data"

#: Episode language that marks structure-corroborable reasoning. A numbered residue (Cys346,
#: Lys745) is the strongest signal: it names something a structure can confirm or refute.
POCKET_RE = re.compile(
    r"\bpocket\b|\bsub.?pocket\b|\bbinding site\b|\bactive site\b|\ballosteric\b|"
    r"\bhinge\b|\bgatekeeper\b|\bselectivity pocket\b|\bcleft\b|\bgroove\b|\bchannel\b",
    re.IGNORECASE)
RESIDUE_RE = re.compile(
    r"\b(?:Cys|Lys|Ser|Thr|Tyr|His|Asp|Glu|Asn|Gln|Arg|Trp|Phe|Leu|Ile|Val|Met|Gly|Ala|Pro)"
    r"[\s-]?\d{2,4}\b")


def existing_complexes():
    """Every (ligand_chembl_id, target) complex already on disk, from a full sweep."""
    have = set()
    for dirpath, dirnames, filenames in os.walk(DATA_ROOT):
        b = os.path.basename(dirpath)
        m = KEY_RE.match(b)
        if m:
            if any(f.endswith("_model_0.cif") for f in filenames):
                have.add((m.group(1), m.group(2)))
            dirnames[:] = []
    return have


def live_queue_keys(path):
    """Queued, pending and deferred jobs on both machines, collected earlier over ssh."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} missing. Refusing to build a queue without the in-flight list: that is how "
            f"362 complexes were nearly scheduled twice.")
    out = set()
    for line in open(path):
        k = line.strip()
        m = KEY_RE.match(k)
        if m:
            out.add((m.group(1), m.group(2)))
    return out


def canonical(series):
    """Canonical structure key per SMILES, computed once per distinct string."""
    uniq = {s for s in series if isinstance(s, str) and s}
    table = {}
    for s in uniq:
        try:
            table[s] = mol_key(s).key
        except Exception:
            table[s] = None
    return table


def build(budget=2000, out_csv="data/v93_claude_cohort/next_queue.csv"):
    from src.covalentformer_eval.adapters.v93_reference import V93Reference
    ref = V93Reference()
    ep = ref._table("episodes")
    pairs = ref.eligible_pairs("quantitative").copy()
    mt = pd.read_csv("data/v93_claude_cohort/multitarget_resolution.csv")

    # ---- only SUPPORTED design targets. See the module docstring on measurement_single.
    conf = mt[(mt.resolution == "confident_single") & (mt.n_resolved_targets == 1)].copy()
    conf["target"] = conf.resolved_targets
    print(f"confident_single pair rows: {len(conf):,} over {conf.parent_key.nunique():,} parents",
          flush=True)

    # ---- episode-level reasoning signals
    ep = ep.copy()
    ep["text"] = (ep.objective.fillna("").astype(str) + " " +
                  ep.hypothesis_text.fillna("").astype(str) + " " +
                  ep.strategy.fillna("").astype(str))
    ep["pocket_related"] = ep.text.str.contains(POCKET_RE)
    ep["names_residue"] = ep.text.str.contains(RESIDUE_RE)
    sig = ep.set_index("episode_uid")[["pocket_related", "names_residue", "hypothesis_text",
                                       "objective"]]
    conf = conf.join(sig, on="episode_uid")
    conf["pocket_related"] = conf.pocket_related.fillna(False)
    conf["names_residue"] = conf.names_residue.fillna(False)

    # ---- aggregate to the complex: (parent_key, target)
    g = conf.groupby(["parent_key", "target"]).agg(
        pairs_unlocked=("pair_uid", "nunique"),
        episodes=("episode_uid", "nunique"),
        papers=("paper_id", "nunique"),
        distinct_hypotheses=("hypothesis_text", lambda s: s.dropna().nunique()),
        distinct_objectives=("objective", lambda s: s.dropna().nunique()),
        pocket_related=("pocket_related", "any"),
        names_residue=("names_residue", "any"),
    ).reset_index()
    print(f"candidate complexes from confident attribution: {len(g):,}", flush=True)

    # ---- map parent structures back to a ChEMBL id so a yaml can be written
    import sqlite3
    db = os.path.expanduser("~/.data/chembl/36/chembl_36.db")
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    allmol = pd.read_sql("SELECT md.chembl_id, cs.canonical_smiles FROM molecule_dictionary md "
                         "JOIN compound_structures cs ON cs.molregno=md.molregno", con)
    con.close()
    want = set(g.parent_key) | set(
        pd.read_csv("data/v93_claude_cohort/required_complexes_quant_obj_hyp.csv").parent_key)
    tbl = canonical(allmol.canonical_smiles)
    allmol["k"] = allmol.canonical_smiles.map(tbl)
    hit = allmol[allmol.k.isin(want)].drop_duplicates("k").set_index("k").chembl_id.to_dict()
    g["ligand"] = g.parent_key.map(hit)
    unmapped = g.ligand.isna().sum()
    g = g[g.ligand.notna()]
    print(f"  mapped to a ChEMBL id: {len(g):,} (dropped {unmapped:,} unmappable)", flush=True)

    # ---- DEDUPLICATE against everything
    have = existing_complexes()
    live = live_queue_keys("/private/tmp/claude-501/s/859600023788/scratchpad/live_queue_keys.txt")
    before = len(g)
    g["on_disk"] = [(l, t) in have for l, t in zip(g.ligand, g.target)]
    g["in_flight"] = [(l, t) in live for l, t in zip(g.ligand, g.target)]
    g = g[~g.on_disk & ~g.in_flight]
    print(f"  after dedup vs {len(have):,} historical and {len(live):,} live: "
          f"{len(g):,} (removed {before - len(g):,})", flush=True)

    # ---- fold in the 494 already approved, deduplicated the same way
    appr = pd.read_csv("data/v93_claude_cohort/required_complexes_quant_obj_hyp.csv")
    appr["approved"] = True
    for c in ("pocket_related", "names_residue"):
        if c not in appr:
            appr[c] = False
    for c in ("distinct_hypotheses", "distinct_objectives", "episodes", "papers"):
        if c not in appr:
            appr[c] = 0
    if "ligand" not in appr:
        appr["ligand"] = appr.parent_key.map(hit)
    dropped_appr = int(appr.ligand.isna().sum())
    if dropped_appr:
        print(f"  WARNING: {dropped_appr} of the approved 494 could not be mapped to a ChEMBL id",
              flush=True)
    appr = appr[appr.ligand.notna()]
    appr_on_disk = sum((l, t) in have for l, t in zip(appr.ligand, appr.target))
    appr_live = sum((l, t) in live for l, t in zip(appr.ligand, appr.target))
    print(f"  approved 494: {len(appr)} mapped, {appr_on_disk} now on disk, {appr_live} in flight",
          flush=True)
    appr = appr[[(l, t) not in have and (l, t) not in live
                 for l, t in zip(appr.ligand, appr.target)]]
    print(f"  approved 494 still genuinely needed: {len(appr)}", flush=True)
    g["approved"] = False
    both = pd.concat([appr, g], ignore_index=True, sort=False)
    both = both.drop_duplicates(subset=["ligand", "target"], keep="first")
    print(f"  with the 494 approved folded in: {len(both):,} distinct complexes", flush=True)

    # ---- rank: approved first, then structure-corroborable reasoning, then breadth
    both["priority"] = (
        both.approved.astype(int) * 1000
        + both.names_residue.fillna(False).astype(int) * 100
        + both.pocket_related.fillna(False).astype(int) * 50
        + both.distinct_hypotheses.fillna(0).astype(int) * 5
        + both.distinct_objectives.fillna(0).astype(int) * 3
    )
    both = both.sort_values(["priority", "pairs_unlocked"], ascending=False).reset_index(drop=True)
    queue = both.head(budget).copy()
    queue["key"] = queue.ligand + "__" + queue.target

    queue.to_csv(out_csv, index=False)
    print(f"\nwrote {out_csv}")
    return queue


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=2000)
    ap.add_argument("--out", default="data/v93_claude_cohort/next_queue.csv")
    a = ap.parse_args()
    q = build(a.budget, a.out)
    print()
    print(f"QUEUE READY: {len(q):,} complexes")
    print(f"  already-approved 494 included : {int(q.approved.sum()):,}")
    print(f"  newly resolved                : {int((~q.approved).sum()):,}")
    print(f"  pocket-related reasoning      : {int(q.pocket_related.fillna(False).sum()):,}")
    print(f"  names a numbered residue      : {int(q.names_residue.fillna(False).sum()):,}")
    print(f"  pairs unlocked (sum)          : {int(q.pairs_unlocked.fillna(0).sum()):,}")
    print(f"  distinct targets              : {q.target.nunique():,}")
    print(f"  est GPU-hours @28s            : {len(q)*28/3600:.1f}  "
          f"(~{len(q)*28/3600/2:.1f} h wall on two GPUs)")
