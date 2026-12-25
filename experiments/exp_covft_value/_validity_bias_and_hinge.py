"""Task 1: validity-denominator bias. Task 2: reproduce Hinge (novel, after Mol1 mask)."""
import io, json, sys, collections, contextlib
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase, RDLogger
from rdkit.Chem import AllChem, QED

rdBase.LogToPythonStderr()

ROOT = "/Users/shaharharel/Documents/github/edit-small-mol"
MOL1 = "C=CC(=O)N1Cc2cccc(C(=O)Nc3cn(C(C)C)cn3)c2C1"

HINGE_SMARTS = {
    "2_aminopyridine":      "Nc1ccccn1",
    "2_aminopyrimidine":    "Nc1ncccn1",
    "7_azaindole":          "c1ccc2[nH]ccc2n1",
    "pyrrolopyrimidine":    "c1ncc2[nH]ccc2n1",
    "4_aminoquinazoline":   "Nc1ncnc2ccccc12",
    "4_aminoimidazole":     "[nH0]1cnc(N)c1",  # Mol1's hinge
    "2_aminothiazole":      "Nc1nccs1",
}
ACR1 = "C=CC(=O)N"
ACR2 = "[CH2]=[CH]C(=O)N"

COHORTS = {
    "covaFT":  (f"{ROOT}/experiments/exp_covft_value/samples_covft.csv", "SMILES"),
    "base":    (f"{ROOT}/experiments/exp_covft_value/samples_base.csv", "SMILES"),
    "v2-cond": (f"{ROOT}/data/m1a_v2_ablation/cohort_A_10k.csv", "SMILES"),
}

mol1 = Chem.MolFromSmiles(MOL1)
mol1_fp = AllChem.GetMorganFingerprintAsBitVect(mol1, 2, nBits=2048)
acr1_p, acr2_p = Chem.MolFromSmarts(ACR1), Chem.MolFromSmarts(ACR2)
hinge_p = {k: Chem.MolFromSmarts(v) for k, v in HINGE_SMARTS.items()}


def categorize_invalid(smi):
    """Return (top_category, detail)."""
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        raw = Chem.MolFromSmiles(smi, sanitize=False)
    err = buf.getvalue().strip()
    if raw is None:
        low = err.lower()
        if "unclosed ring" in low:
            cat = "SMILES parse: unclosed ring (truncated)"
        elif "extra open parentheses" in low or "unclosed branch" in low:
            cat = "SMILES parse: unclosed branch (truncated)"
        elif "extra close parentheses" in low or "branch" in low:
            cat = "SMILES parse: unbalanced parentheses"
        elif "syntax error" in low:
            cat = "SMILES parse: syntax error"
        elif "ring closure" in low or "duplicated ring closure" in low:
            cat = "SMILES parse: bad ring closure"
        else:
            cat = "SMILES parse: other"
        return cat, err.replace("\n", " | ")[:200]
    # parses structurally; sanitization must be what failed
    probs = Chem.DetectChemistryProblems(raw)
    if probs:
        types = sorted({p.GetType() for p in probs})
        msg = probs[0].Message()
        t = types[0]
        if "Valence" in t:
            cat = "Sanitize: bad valence"
        elif "Kekulize" in t:
            cat = "Sanitize: unkekulizable aromatic ring"
        else:
            cat = f"Sanitize: {t}"
        return cat, msg[:200]
    buf2 = io.StringIO()
    try:
        with contextlib.redirect_stderr(buf2):
            Chem.SanitizeMol(Chem.Mol(raw))
        return "Unclassified (re-parse ok)", ""
    except Exception as e:
        return "Sanitize: other", str(e)[:200]


def analyse(name, path, col):
    df = pd.read_csv(path)
    smis = [s for s in df[col].astype(str).tolist()]
    n_total = len(smis)
    mols, invalid = [], []
    with contextlib.redirect_stderr(io.StringIO()):
        for s in smis:
            m = Chem.MolFromSmiles(s)
            (mols.append(m) if m is not None else invalid.append(s))
    n_valid = len(mols)

    qeds, tcs = [], []
    a1 = a2 = 0
    hinge_cnt = collections.Counter()
    hinge_any = 0
    hinge_novel = 0          # matches >=1 non-4-aminoimidazole hinge
    hinge_novel_strict = 0   # matches >=1 non-4AI hinge AND no 4AI
    for m in mols:
        try:
            qeds.append(QED.qed(m))
        except Exception:
            pass
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        tcs.append(DataStructs.TanimotoSimilarity(fp, mol1_fp))
        if m.HasSubstructMatch(acr1_p):
            a1 += 1
        if m.HasSubstructMatch(acr2_p):
            a2 += 1
        hits = [k for k, p in hinge_p.items() if p is not None and m.HasSubstructMatch(p)]
        for k in hits:
            hinge_cnt[k] += 1
        if hits:
            hinge_any += 1
        others = [k for k in hits if k != "4_aminoimidazole"]
        if others:
            hinge_novel += 1
            if "4_aminoimidazole" not in hits:
                hinge_novel_strict += 1

    # invalid characterisation
    cats = collections.Counter()
    examples = {}
    for s in invalid:
        c, d = categorize_invalid(s)
        cats[c] += 1
        examples.setdefault(c, (s[:90], d))

    return dict(
        name=name, n_total=n_total, n_valid=n_valid, n_invalid=n_total - n_valid,
        validity=100.0 * n_valid / n_total,
        median_qed=float(np.median(qeds)) if qeds else None,
        acryl_C_CC_O_N_pct=100.0 * a1 / n_valid,
        acryl_CH2_CH_pct=100.0 * a2 / n_valid,
        median_tc_mol1=float(np.median(tcs)),
        hinge_any_pct=100.0 * hinge_any / n_valid,
        hinge_novel_pct=100.0 * hinge_novel / n_valid,
        hinge_novel_strict_pct=100.0 * hinge_novel_strict / n_valid,
        hinge_novel_n=hinge_novel, hinge_novel_strict_n=hinge_novel_strict,
        hinge_by_class_pct={k: 100.0 * v / n_valid for k, v in sorted(hinge_cnt.items(), key=lambda x: -x[1])},
        hinge_by_class_n=dict(sorted(hinge_cnt.items(), key=lambda x: -x[1])),
        invalid_categories=dict(cats.most_common()),
        invalid_examples={k: v for k, v in examples.items()},
        invalid_smiles=invalid,
    )


out = {}
for name, (path, col) in COHORTS.items():
    out[name] = analyse(name, path, col)
    print(f"done {name}", file=sys.stderr, flush=True)

# extra: are invalid v2-cond molecules "harder chemistry"? compare length + token stats
v2 = out["v2-cond"]
inv = v2.pop("invalid_smiles")
df = pd.read_csv(COHORTS["v2-cond"][0])
allsmi = df["SMILES"].astype(str).tolist()
invset = set(inv)
val = [s for s in allsmi if s not in invset]
v2["len_invalid_median"] = float(np.median([len(s) for s in inv]))
v2["len_valid_median"] = float(np.median([len(s) for s in val]))
v2["rings_invalid_mean_digitpairs"] = float(np.mean([sum(c.isdigit() for c in s) for s in inv]))
v2["rings_valid_mean_digitpairs"] = float(np.mean([sum(c.isdigit() for c in s) for s in val]))
# NLL comparison (model confidence) if present
if "NLL" in df.columns:
    nll = df.set_index("SMILES")["NLL"]
    v2["nll_invalid_median"] = float(np.median([nll.get(s) if np.isscalar(nll.get(s)) else np.mean(nll.get(s)) for s in inv]))
    v2["nll_valid_median"] = float(np.median(df[~df["SMILES"].isin(invset)]["NLL"]))
for k in ("covaFT", "base"):
    out[k].pop("invalid_smiles", None)

print(json.dumps(out, indent=2))
