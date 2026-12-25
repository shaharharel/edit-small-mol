"""Build the SMALL, DETERMINISTIC pose fixtures that exercise C3 and C4 end to end.

Why a committed fixture rather than an embedding at test time: ETKDG coordinates are not
guaranteed stable across RDKit releases, and a geometry test whose geometry moves with the
library version tests the library, not the cascade. The molblocks here are written once and
read back byte-for-byte, so a C3/C4 regression is attributable to the scoring code.

Two poses, because the cascade deliberately scores two different regimes (cascade decision 2):

``pose_prereaction``
    The anchor sulfur sits 3.00 A from the electrophilic carbon at a Burgi-Dunitz angle of
    107.0 deg measured AT that carbon. C3 must PASS on the pre-reaction window and C4 must PASS
    on the angle.
``pose_bonded``
    The same ligand pose with the sulfur placed 1.80 A away, inside the bonded C-S window. C3
    must PASS as a bonded adduct and C4 must come back UNSCORED with ``imposed_bond`` recorded --
    never a pass, because a bond fixed during complex construction is not evidence about the
    model (standing constraint: "never award productive geometry merely because a covalent bond
    was imposed during complex construction").
``pose_wide``
    The sulfur 6.00 A away: a real pose that is neither a bond nor a plausible approach, so C3
    FAILS. It exists so the fixture can distinguish FAILED from UNSCORED.

    python experiments/covalentformer/v9_3_1/make_pose_fixtures.py
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

#: Matches the acrylamide warhead SMARTS on the ZAP70 programme card.
WARHEAD_SMARTS = "[CH2]=[CH]C(=O)[NX3]"
LIGAND_SMILES = "C=CC(=O)Nc1ccc(F)cc1"          # the Mol1 fluoro analogue
EMBED_SEED = 0xC0FFEE
BD_TARGET_DEG = 107.0


def _unit(v):
    return v / np.linalg.norm(v)


def _sg_at(cb, ca, distance, angle_deg):
    """A sulfur position ``distance`` from ``cb`` subtending ``angle_deg`` at ``cb``.

    Solved analytically rather than searched: the direction is built in the plane spanned by
    (cb -> ca) and an arbitrary perpendicular, so the angle is exact to floating point and the
    fixture cannot drift into the tolerance band by accident.
    """
    u = _unit(ca - cb)
    seed = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(seed, u))) > 0.9:
        seed = np.array([0.0, 1.0, 0.0])
    w = _unit(np.cross(u, seed))
    th = math.radians(angle_deg)
    d = math.cos(th) * u + math.sin(th) * w
    return cb + distance * _unit(d)


def build(out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    mol = Chem.AddHs(Chem.MolFromSmiles(LIGAND_SMILES))
    ps = AllChem.ETKDGv3()
    ps.randomSeed = EMBED_SEED
    if AllChem.EmbedMolecule(mol, ps) != 0:
        raise SystemExit("embedding failed")
    AllChem.MMFFOptimizeMolecule(mol)
    mol = Chem.RemoveHs(mol)

    match = mol.GetSubstructMatches(Chem.MolFromSmarts(WARHEAD_SMARTS))
    if not match:
        raise SystemExit("the fixture ligand does not present the programme warhead")
    i_beta, i_alpha = match[0][0], match[0][1]
    conf = mol.GetConformer(0)
    cb = np.array(list(conf.GetAtomPosition(i_beta)))
    ca = np.array(list(conf.GetAtomPosition(i_alpha)))

    block = Chem.MolToMolBlock(mol)
    with open(os.path.join(out_dir, "pose_ligand.mol"), "w") as fh:
        fh.write(block)

    poses = {}
    for name, dist, ang in (("pose_prereaction", 3.00, BD_TARGET_DEG),
                            ("pose_bonded", 1.80, BD_TARGET_DEG),
                            ("pose_wide", 6.00, BD_TARGET_DEG)):
        sg = _sg_at(cb, ca, dist, ang)
        measured_d = float(np.linalg.norm(sg - cb))
        v1, v2 = sg - cb, ca - cb
        measured_a = math.degrees(math.acos(
            float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))))
        poses[name] = {
            "smiles": LIGAND_SMILES,
            "molblock_file": "pose_ligand.mol",
            "anchor_sg_xyz": [round(float(x), 6) for x in sg],
            "declared_distance_A": dist,
            "measured_distance_A": round(measured_d, 6),
            "measured_bd_angle_deg": round(measured_a, 6),
        }
    meta = {
        "_note": ("Deterministic C3/C4 fixtures. The ligand pose is committed as a molblock; "
                  "each entry places the anchor sulfur analytically at a stated distance and "
                  "Burgi-Dunitz angle measured AT the electrophilic carbon."),
        "warhead_smarts": WARHEAD_SMARTS,
        "electrophile_atom_index": int(i_beta),
        "alpha_atom_index": int(i_alpha),
        "poses": poses,
    }
    with open(os.path.join(out_dir, "poses.json"), "w") as fh:
        json.dump(meta, fh, indent=2, sort_keys=True)
    return meta


def _default_out():
    here = os.path.dirname(os.path.abspath(__file__))
    cur = here
    for _ in range(6):
        if os.path.isdir(os.path.join(cur, "tests", "covalentformer_eval")):
            return os.path.join(cur, "tests", "covalentformer_eval", "fixtures")
        nxt = os.path.dirname(cur)
        if nxt == cur:
            break
        cur = nxt
    raise SystemExit(f"cannot locate tests/covalentformer_eval above {here}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    m = build(a.out or _default_out())
    print(json.dumps(m, indent=2, sort_keys=True))
