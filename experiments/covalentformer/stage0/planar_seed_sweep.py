#!/usr/bin/env python3
"""STEP 2 + STEP 3: reproduce planar_dev at seed 42 and sweep ETKDG seeds.

Does NOT modify scripts/compute_planar_2d_e2.py. It imports _compute_2d_one and
monkeypatches rdkit.Chem.AllChem.ETKDGv3 inside each worker so that the
hardcoded `p.randomSeed = 42` is overwritten by our seed after construction.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/Users/shaharharel/Documents/github/edit-small-mol")
sys.path.insert(0, str(REPO / "scripts"))

COHORTS = ["v2_cond", "v2_cond_DAP", "mol2mol_base", "v1_covaFT", "v1_DAP"]
PLANAR_DIR = REPO / "paper/reproducibility/metrics/planar_2d"

_SEED = 42


def _init(seed):
    """Pin the ETKDG random seed by patching EmbedMolecule.

    NOTE: patching ETKDGv3 does NOT work -- _compute_2d_one writes
    `p.randomSeed = 42` on the very next line, clobbering it, and every seed
    then returns bit-identical values (a false 'seed-stable' result).
    Patching EmbedMolecule makes our write the LAST one before RDKit reads it.
    The useRandomCoords retry re-uses the same `p`, so the seed carries through.
    """
    global _SEED
    _SEED = seed
    import rdkit.Chem.AllChem as _ac
    if not getattr(_ac, "_SEED_PATCHED", False):
        _orig = _ac.EmbedMolecule

        def _patched(mol, p=None, *a, **k):
            if p is None:
                return _orig(mol, *a, **k)
            try:
                p.randomSeed = _SEED
            except Exception:
                pass
            return _orig(mol, p, *a, **k)

        _ac.EmbedMolecule = _patched
        _ac._SEED_PATCHED = True


def _work(args):
    from compute_planar_2d_e2 import _compute_2d_one
    return _compute_2d_one(args)


def run_seed(smiles, seed, workers):
    tasks = list(enumerate(smiles))
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                             initargs=(seed,)) as exc:
        for r in exc.map(_work, tasks, chunksize=64):
            rows.append(r)
    return pd.DataFrame(rows).sort_values("idx").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,1,7,2024,31337")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--n", type=int, default=0, help="0 = all ok rows")
    ap.add_argument("--sample_seed", type=int, default=20260919)
    ap.add_argument("--out", default=str(REPO / "experiments/covalentformer/results/matrix"))
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    long_rows = []
    summary = []
    for coh in COHORTS:
        df = pd.read_csv(PLANAR_DIR / f"{coh}.csv")
        ok = df[df["msg"] == "ok"].copy()
        n_full = len(ok)
        if args.n and n_full > args.n:
            ok = ok.sample(n=args.n, random_state=args.sample_seed)
        ok = ok.reset_index(drop=True)
        smiles = ok["smi"].astype(str).tolist()
        stored = ok["planar_dev_deg"].astype(float).values
        print(f"[{coh}] n_ok_full={n_full} n_used={len(smiles)}", flush=True)

        per_seed = {}
        for sd in seeds:
            t0 = time.time()
            res = run_seed(smiles, sd, args.workers)
            v = res["planar_dev_deg"].astype(float).values
            per_seed[sd] = v
            print(f"   seed={sd} mean={np.nanmean(v):.2f} median={np.nanmedian(v):.2f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
            for i, (s_, val) in enumerate(zip(smiles, v)):
                long_rows.append(dict(cohort=coh, etkdg_seed=sd, i=i, smi=s_,
                                      planar_dev_deg=val,
                                      stored_planar_dev_deg=stored[i]))

        # exactness vs stored at seed 42
        v42 = per_seed.get(42)
        exact = np.nan
        if v42 is not None:
            m = ~np.isnan(v42)
            exact = float(np.mean(np.abs(v42[m] - stored[m]) < 1e-6))

        arr = np.vstack([per_seed[s] for s in seeds])          # seeds x mols
        means = np.nanmean(arr, axis=1); meds = np.nanmedian(arr, axis=1)
        permol_sd = np.nanstd(arr, axis=0, ddof=1)
        rec = dict(cohort=coh, n_ok_full=n_full, n_used=len(smiles),
                   stored_mean=float(np.nanmean(stored)),
                   stored_median=float(np.nanmedian(stored)),
                   exact_frac_seed42=exact,
                   mean_of_permol_sd=float(np.nanmean(permol_sd)),
                   sd_of_cohort_mean_across_seeds=float(np.std(means, ddof=1)),
                   sd_of_cohort_median_across_seeds=float(np.std(meds, ddof=1)))
        for s in seeds:
            v = per_seed[s]
            rec[f"mean_s{s}"] = float(np.nanmean(v))
            rec[f"median_s{s}"] = float(np.nanmedian(v))
            rec[f"frac_lt10_s{s}"] = float(np.nanmean(v < 10))
        summary.append(rec)

    pd.DataFrame(long_rows).to_csv(out / "planar_seed_sweep_long.csv", index=False)
    sdf = pd.DataFrame(summary)
    sdf.to_csv(out / "planar_seed_sweep_summary.csv", index=False)
    print(sdf.to_string())


if __name__ == "__main__":
    main()
