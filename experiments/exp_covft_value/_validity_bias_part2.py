"""Part 2: denominator-corrected metrics + selectivity of invalidity (v2-cond vs covaFT)."""
import io, contextlib, collections, json, re
import numpy as np, pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem, QED

rdBase.LogToPythonStderr()
ROOT = "/Users/shaharharel/Documents/github/edit-small-mol"
MOL1 = "C=CC(=O)N1Cc2cccc(C(=O)Nc3cn(C(C)C)cn3)c2C1"
mol1 = Chem.MolFromSmiles(MOL1)
mol1_fp = AllChem.GetMorganFingerprintAsBitVect(mol1, 2, nBits=2048)
mol1_ri = mol1.GetRingInfo().NumRings()
mol1_heavy = mol1.GetNumHeavyAtoms()

COHORTS = {
    "covaFT":  f"{ROOT}/experiments/exp_covft_value/samples_covft.csv",
    "v2-cond": f"{ROOT}/data/m1a_v2_ablation/cohort_A_10k.csv",
}

def raw_props(smi):
    """Structural props from an UNSANITIZED parse (works for valence/kekulize failures)."""
    with contextlib.redirect_stderr(io.StringIO()):
        m = Chem.MolFromSmiles(smi, sanitize=False)
    if m is None:
        return None
    try:
        m.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(m)
    except Exception:
        return None
    return dict(heavy=m.GetNumHeavyAtoms(), rings=m.GetRingInfo().NumRings(),
                hetero=sum(1 for a in m.GetAtoms() if a.GetSymbol() not in ("C", "H")),
                stereo=smi.count("@"),
                ring_idx=len(set(re.findall(r"(?<!%)\d", smi))))

res = {}
for name, path in COHORTS.items():
    df = pd.read_csv(path)
    smis = df["SMILES"].astype(str).tolist()
    n_total = len(smis)
    valid, invalid = [], []
    with contextlib.redirect_stderr(io.StringIO()):
        for s in smis:
            (valid if Chem.MolFromSmiles(s) is not None else invalid).append(s)
    n_valid, n_inv = len(valid), len(invalid)

    qeds, tcs, acr = [], [], 0
    ap = Chem.MolFromSmarts("C=CC(=O)N")
    heavy_v, rings_v, het_v = [], [], []
    with contextlib.redirect_stderr(io.StringIO()):
        for s in valid:
            m = Chem.MolFromSmiles(s)
            qeds.append(QED.qed(m))
            fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
            tcs.append(DataStructs.TanimotoSimilarity(fp, mol1_fp))
            acr += m.HasSubstructMatch(ap)
            heavy_v.append(m.GetNumHeavyAtoms()); rings_v.append(m.GetRingInfo().NumRings())
            het_v.append(sum(1 for a in m.GetAtoms() if a.GetSymbol() not in ("C", "H")))
    qeds = np.array(qeds); tcs = np.array(tcs)

    # order-statistic bound: whole-cohort (n_total) median if every invalid ranked worst
    q_pctile = (n_total / 2 - n_inv) / n_valid * 100.0
    med_qed_alln = float(np.percentile(qeds, q_pctile)) if q_pctile > 0 else 0.0
    med_tc_alln = float(np.percentile(tcs, q_pctile)) if q_pctile > 0 else 0.0

    # invalid-molecule structural props (unsanitized)
    ip = [raw_props(s) for s in invalid]
    ip = [x for x in ip if x]
    vp_stereo = [s.count("@") for s in valid]
    vp_ridx = [len(set(re.findall(r"(?<!%)\d", s))) for s in valid]

    res[name] = dict(
        n_total=n_total, n_valid=n_valid, n_invalid=n_inv, validity_pct=100*n_valid/n_total,
        median_qed_over_valid=float(np.median(qeds)),
        median_qed_over_all_generated_worstcase=med_qed_alln,
        qed_percentile_of_valid_that_is_cohort_median=q_pctile,
        median_tc_over_valid=float(np.median(tcs)),
        median_tc_over_all_generated_worstcase=med_tc_alln,
        acryl_pct_over_valid=100*acr/n_valid,
        acryl_pct_over_all_generated=100*acr/n_total,
        # structural comparison invalid vs valid
        invalid_parsed_unsanitized=len(ip),
        heavy_median_valid=float(np.median(heavy_v)),
        heavy_median_invalid=float(np.median([x["heavy"] for x in ip])) if ip else None,
        rings_median_valid=float(np.median(rings_v)),
        rings_median_invalid=float(np.median([x["rings"] for x in ip])) if ip else None,
        hetero_median_valid=float(np.median(het_v)),
        hetero_median_invalid=float(np.median([x["hetero"] for x in ip])) if ip else None,
        stereo_frac_valid=float(np.mean([s > 0 for s in vp_stereo])),
        stereo_frac_invalid=float(np.mean([s.count("@") > 0 for s in invalid])),
        distinct_ringidx_mean_valid=float(np.mean(vp_ridx)),
        distinct_ringidx_mean_invalid=float(np.mean([len(set(re.findall(r"(?<!%)\d", s))) for s in invalid])),
        mol1_heavy=mol1_heavy, mol1_rings=mol1_ri,
        # how many invalid EXCEED Mol1 ring count (i.e. attempted new ring system)
        frac_invalid_more_rings_than_mol1=float(np.mean([x["rings"] > mol1_ri for x in ip])) if ip else None,
        frac_valid_more_rings_than_mol1=float(np.mean([r > mol1_ri for r in rings_v])),
    )
    if "NLL" in df.columns:
        s = df.set_index("SMILES")["NLL"]
        res[name]["nll_median_valid"] = float(df[df["SMILES"].isin(set(valid))]["NLL"].median())
        res[name]["nll_median_invalid"] = float(df[df["SMILES"].isin(set(invalid))]["NLL"].median())

print(json.dumps(res, indent=2))
