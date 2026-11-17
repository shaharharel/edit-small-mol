#!/usr/bin/env python3
"""STEP 4: seed-independent ENSEMBLE planar_dev.

For each molecule: EmbedMultipleConfs(ETKDGv3, numConfs=N, pruneRmsThresh=0.5),
MMFF-minimise every conformer, then report
  (a) planar_dev of the global minimum-energy conformer
  (b) Boltzmann-weighted mean planar_dev (T=298.15K)
  (c) plain ensemble mean planar_dev
  (d) min planar_dev over the ensemble
plus dE_planar = E(best conformer with dev<10) - E(global min), in kcal/mol.

Run at two master seeds so we can check the ensemble metric is itself stable.
"""
from __future__ import annotations
import argparse, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/Users/shaharharel/Documents/github/edit-small-mol")
COHORTS = ["v2_cond", "v2_cond_DAP", "mol2mol_base", "v1_covaFT", "v1_DAP"]
PLANAR_DIR = REPO / "paper/reproducibility/metrics/planar_2d"

ACRYLAMIDE_SMARTS = "[CH2]=[CH]C(=O)N"
RT = 0.0019872041 * 298.15  # kcal/mol


def _one(args):
    idx, smi, n_conf, seed = args
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    from rdkit.Chem.rdMolTransforms import GetDihedralDeg
    RDLogger.DisableLog("rdApp.*")
    out = dict(idx=idx, smi=smi, n_conf_ok=0, dev_gmin=np.nan, dev_boltz=np.nan,
               dev_ensmean=np.nan, dev_min=np.nan, dE_planar=np.nan, msg="")
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            out["msg"] = "smi_parse_fail"; return out
        matches = mol.GetSubstructMatches(Chem.MolFromSmarts(ACRYLAMIDE_SMARTS))
        if not matches:
            out["msg"] = "no_acrylamide"; return out
        m0 = matches[0]
        b, a, c, n = int(m0[0]), int(m0[1]), int(m0[2]), int(m0[4])
        mh = Chem.AddHs(mol)
        p = AllChem.ETKDGv3()
        p.randomSeed = seed
        p.pruneRmsThresh = 0.5
        ids = list(AllChem.EmbedMultipleConfs(mh, numConfs=n_conf, params=p))
        if not ids:
            out["msg"] = "embed_fail"; return out
        res = AllChem.MMFFOptimizeMoleculeConfs(mh, maxIters=2000)
        devs, energies = [], []
        for cid, (rc, e) in zip(ids, res):
            conf = mh.GetConformer(cid)
            d = abs(GetDihedralDeg(conf, b, a, c, n))
            devs.append(min(d, abs(180.0 - d)))
            energies.append(e)
        devs = np.asarray(devs, float); energies = np.asarray(energies, float)
        good = np.isfinite(devs) & np.isfinite(energies)
        devs, energies = devs[good], energies[good]
        if len(devs) == 0:
            out["msg"] = "no_good_conf"; return out
        e0 = energies.min()
        w = np.exp(-(energies - e0) / RT); w /= w.sum()
        out.update(n_conf_ok=int(len(devs)),
                   dev_gmin=float(devs[int(np.argmin(energies))]),
                   dev_boltz=float(np.sum(w * devs)),
                   dev_ensmean=float(devs.mean()),
                   dev_min=float(devs.min()), msg="ok")
        pl = devs < 10.0
        if pl.any():
            out["dE_planar"] = float(energies[pl].min() - e0)
        return out
    except Exception as e:
        out["msg"] = f"exc:{type(e).__name__}"
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--n_conf", type=int, default=40)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--sample_seed", type=int, default=20260919)
    ap.add_argument("--master_seeds", default="42,1")
    ap.add_argument("--out", default=str(REPO / "experiments/covalentformer/results/matrix"))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    mseeds = [int(s) for s in args.master_seeds.split(",")]

    rows, summ = [], []
    for coh in COHORTS:
        df = pd.read_csv(PLANAR_DIR / f"{coh}.csv")
        ok = df[df["msg"] == "ok"]
        n_full = len(ok)
        if n_full > args.n:
            ok = ok.sample(n=args.n, random_state=args.sample_seed)
        ok = ok.reset_index(drop=True)
        smiles = ok["smi"].astype(str).tolist()
        for ms in mseeds:
            t0 = time.time()
            tasks = [(i, s, args.n_conf, ms) for i, s in enumerate(smiles)]
            with ProcessPoolExecutor(max_workers=args.workers) as exc:
                r = list(exc.map(_one, tasks, chunksize=4))
            r = pd.DataFrame(r)
            r["cohort"] = coh; r["master_seed"] = ms
            r["stored_planar_dev_deg"] = ok["planar_dev_deg"].values
            rows.append(r)
            g = r[r["msg"] == "ok"]
            rec = dict(cohort=coh, master_seed=ms, n_ok_full=n_full,
                       n_used=len(smiles), n_ok=len(g))
            for col in ["dev_gmin", "dev_boltz", "dev_ensmean", "dev_min"]:
                rec[f"{col}_mean"] = float(g[col].mean())
                rec[f"{col}_median"] = float(g[col].median())
                rec[f"{col}_frac_lt10"] = float((g[col] < 10).mean())
            rec["dE_planar_median"] = float(g["dE_planar"].median())
            rec["frac_planar_within_1kcal"] = float((g["dE_planar"] <= 1.0).mean())
            summ.append(rec)
            print(f"[{coh} ms={ms}] n={len(g)} gmin med={rec['dev_gmin_median']:.2f} "
                  f"boltz med={rec['dev_boltz_median']:.2f} "
                  f"ensmean med={rec['dev_ensmean_median']:.2f} ({time.time()-t0:.0f}s)",
                  flush=True)

    pd.concat(rows).to_csv(out / "planar_ensemble_permol.csv", index=False)
    s = pd.DataFrame(summ)
    s.to_csv(out / "planar_ensemble_summary.csv", index=False)
    print(s.to_string())


if __name__ == "__main__":
    main()
