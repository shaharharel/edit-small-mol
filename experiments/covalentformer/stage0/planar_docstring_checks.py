#!/usr/bin/env python3
"""Check the specific mechanistic claims in steer_params.phi_planar_dev's docstring.

1. Canonicalisation sensitivity: does round-tripping the SMILES move the score?
2. Acryloyl-isoindoline: single-conformer seed-42 dev vs best-of-50, and
   E(planar) - E(min).
3. Pre-MMFF planarity: does ETKDG emit a planar acrylamide before minimisation?
"""
from __future__ import annotations
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/Users/shaharharel/Documents/github/edit-small-mol")
sys.path.insert(0, str(REPO / "scripts"))
COHORTS = ["v2_cond", "v2_cond_DAP", "mol2mol_base", "v1_covaFT", "v1_DAP"]
PLANAR_DIR = REPO / "paper/reproducibility/metrics/planar_2d"
OUT = REPO / "experiments/covalentformer/results/matrix"


def _canon_pair(args):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    from compute_planar_2d_e2 import _compute_2d_one
    i, smi = args
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    # a different but equivalent atom ordering: random-root canonical output
    alt = Chem.MolToSmiles(m, rootedAtAtom=int(m.GetNumAtoms() - 1), canonical=True)
    a = _compute_2d_one((0, smi))["planar_dev_deg"]
    b = _compute_2d_one((0, alt))["planar_dev_deg"]
    if a is None or b is None:
        return None
    return dict(i=i, smi=smi, alt=alt, dev_orig=float(a), dev_alt=float(b),
                abs_delta=abs(float(a) - float(b)))


def _premmff(args):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    from rdkit.Chem.rdMolTransforms import GetDihedralDeg
    RDLogger.DisableLog("rdApp.*")
    i, smi, seed = args
    try:
        mol = Chem.MolFromSmiles(smi)
        mt = mol.GetSubstructMatches(Chem.MolFromSmarts("[CH2]=[CH]C(=O)N"))
        if not mt:
            return None
        m0 = mt[0]
        b, a, c, n = int(m0[0]), int(m0[1]), int(m0[2]), int(m0[4])
        mh = Chem.AddHs(mol)
        p = AllChem.ETKDGv3(); p.randomSeed = seed
        if AllChem.EmbedMolecule(mh, p) != 0:
            return None
        conf = mh.GetConformer()
        d = abs(GetDihedralDeg(conf, b, a, c, n)); pre = min(d, abs(180 - d))
        AllChem.MMFFOptimizeMolecule(mh, maxIters=200)
        conf = mh.GetConformer()
        d = abs(GetDihedralDeg(conf, b, a, c, n)); post = min(d, abs(180 - d))
        return dict(i=i, pre=pre, post=post, seed=seed)
    except Exception:
        return None


def main():
    rng = np.random.default_rng(20260919)
    # ---- 1. canonicalisation
    canon_rows = []
    for coh in COHORTS:
        df = pd.read_csv(PLANAR_DIR / f"{coh}.csv")
        ok = df[df["msg"] == "ok"]
        n = min(200, len(ok))
        s = ok.sample(n=n, random_state=20260919)["smi"].astype(str).tolist()
        with ProcessPoolExecutor(max_workers=7) as exc:
            r = [x for x in exc.map(_canon_pair, list(enumerate(s)), chunksize=8) if x]
        for x in r:
            x["cohort"] = coh
        canon_rows += r
        d = np.array([x["abs_delta"] for x in r])
        print(f"[canon {coh}] n={len(d)} mean|delta|={d.mean():.2f} median={np.median(d):.2f} "
              f"frac_changed_basin={np.mean((np.array([x['dev_orig'] for x in r])<10)!=(np.array([x['dev_alt'] for x in r])<10)):.3f}",
              flush=True)
    pd.DataFrame(canon_rows).to_csv(OUT / "planar_canonicalisation.csv", index=False)

    # ---- 2. acryloyl-isoindoline
    from planar_ensemble import _one as ens_one
    iso = "C=CC(=O)N1Cc2ccccc2C1"
    sys.path.insert(0, str(REPO / "experiments/covalentformer/stage0"))
    from compute_planar_2d_e2 import _compute_2d_one
    print("\n[isoindoline] smi=", iso)
    for sd in [42, 1, 7, 2024, 31337]:
        import rdkit.Chem.AllChem as ac
        r = _premmff((0, iso, sd))
        print(f"   seed={sd} pre-MMFF={r['pre']:.2f} post-MMFF={r['post']:.2f}")
    e = ens_one((0, iso, 50, 42))
    print("   ensemble(50):", {k: (round(v, 4) if isinstance(v, float) else v)
                               for k, v in e.items() if k != "smi"})

    # ---- 3. pre-MMFF planarity across cohorts
    pre_rows = []
    for coh in COHORTS:
        df = pd.read_csv(PLANAR_DIR / f"{coh}.csv")
        ok = df[df["msg"] == "ok"]
        s = ok.sample(n=min(200, len(ok)), random_state=20260919)["smi"].astype(str).tolist()
        tasks = [(i, x, 42) for i, x in enumerate(s)]
        with ProcessPoolExecutor(max_workers=7) as exc:
            r = [x for x in exc.map(_premmff, tasks, chunksize=8) if x]
        pre = np.array([x["pre"] for x in r]); post = np.array([x["post"] for x in r])
        print(f"[preMMFF {coh}] n={len(r)} pre mean={pre.mean():.2f} med={np.median(pre):.2f} "
              f"| post mean={post.mean():.2f} med={np.median(post):.2f}", flush=True)
        for x in r:
            x["cohort"] = coh
        pre_rows += r
    pd.DataFrame(pre_rows).to_csv(OUT / "planar_pre_vs_post_mmff.csv", index=False)


if __name__ == "__main__":
    main()
