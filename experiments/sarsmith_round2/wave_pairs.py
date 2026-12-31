"""Review-only extension of the existing training-only motif ledger."""

import sys, tempfile, re, json
from pathlib import Path
from rdkit import Chem
import pairs
import pandas as pd
from sarsmith_model.round2 import code, Arm, epoch, SEED, norm

GROUPS = [
    {"fluoro": "[#9]", "chloro": "[#17]", "bromo": "[#35]", "iodo": "[#53]"},
    {
        "hydroxy": "[O;H1,-1]",
        "cyano": "C#N",
        "amino": "[N;H1,H2,H3]",
        "nitro": "[N+](=O)[O-]",
    },
    {
        "sulfone": "[#6]S(=O)(=O)[#6]",
        "sulfoxide": "[#6]S(=O)[#6]",
        "sulfide": "[#6][SX2][#6]",
    },
    {"pyridyl": "n1ccccc1", "thienyl": "s1cccc1", "furyl": "o1cccc1"},
    {
        "cyclopropyl": "[C;r3]1CC1",
        "cyclobutyl": "[C;r4]1CCC1",
        "cyclopentyl": "C1CCCC1",
        "cyclohexyl": "C1CCCCC1",
    },
    {
        "imidazole": "[#7]1~[#6]~[#7]~[#6]~[#6]~1",
        "thiazole": "s1cncc1",
        "oxazole": "o1cncc1",
        "triazole": "[#7]1~[#7]~[#7]~[#6]~[#6]~1",
    },
    {
        "carboxyl": "C(=O)[O;H1,-1]",
        "phosphate": "P(=O)(O)O",
        "sulfonic acid": "S(=O)(=O)[O;H1,-1]",
    },
    {"ketone": "[#6][CX3](=O)[#6]", "aldehyde": "[CH](=O)[#6]"},
    {"halogen": "[F,Cl,Br,I]", "halide": "[F,Cl,Br,I]", "thiol": "[S;H1,-1]"},
    {
        "ethyl": "[CH2][CH3]",
        "isopropyl": "[CH]([CH3])[CH3]",
        "tert-butyl": "C([CH3])([CH3])[CH3]",
    },
]


def main(root):
    out = root / "wave1/negative_review"
    out.mkdir(exist_ok=True)
    if not (out / "dataset").exists():
        (out / "dataset").symlink_to(root / "dataset")
    for g in GROUPS:
        pairs.substitutes.append(list(g))
        for k, sm in g.items():
            assert k not in pairs.patterns
            pairs.queries[k] = Chem.MolFromSmarts(sm)
            assert pairs.queries[k]
    pairs.motif = re.compile(
        r"\b(" + "|".join(sorted(pairs.queries, key=len, reverse=True)) + r")\b", re.I
    )
    pairs.main(out)
    for path in (root / "v3/pairs.jsonl", out / "pairs.jsonl"):
        df = pd.read_json(path, lines=True)
        a = df[df.reason == "accepted"]
        print(
            path,
            len(df),
            a.groupby(["mode", "heldout"]).agg(
                n=("anchor", "size"),
                papers=("paper", "nunique"),
                strategies=("wrong", "nunique"),
                anchors=("anchor", "nunique"),
            ),
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
