"""Molecular identity for the CovalentFormer v2 evaluation.

Spec §2, "Molecular key": pinned RDKit canonical isomeric structures after a documented common
cleaning policy; preserve charge, stereo and isotopes; reject invalid, disconnected and empty
outputs for generation; keep raw strings and the standardization version; deduplicate molecular
keys within a query; do not strip stereo for exact scoring.

Two distinct notions live here and must not be confused:

``mol_key(s)``
    The identity used for *exact* scoring. Isomeric, stereo-preserving, charge-preserving,
    isotope-preserving. Two molecules share a key only if RDKit canonicalises them identically.

``scaffold_key(s)``
    Murcko scaffold identity used *only* for the split's stratum-2 scaffold comparison
    (spec §2: "Use canonical graph with atom/bond types and remove stereo for scaffold comparison
    only"). Stereo is removed here and nowhere else.

A generation candidate is additionally subject to ``accept_generated``, which enforces the
rejection rules. Reference molecules from the literature are NOT subject to the connectivity
rule: a reference may legitimately be a salt in the source record, and dropping it would silently
shrink a denominator.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

# Bump when the cleaning policy changes. Stored alongside every key so a frozen reference set can
# be re-derived or invalidated. rdkit's own version is recorded next to it by the caller.
STANDARDIZATION_VERSION = "cfeval-molkey-1"

RDLogger.DisableLog("rdApp.*")


@dataclass(frozen=True)
class MolKey:
    """A molecular identity plus the raw string it came from."""

    key: Optional[str]          # canonical isomeric SMILES, or None when unparseable
    raw: str                    # the string exactly as supplied, never normalised
    standardization: str = STANDARDIZATION_VERSION
    n_fragments: int = 0
    reason: Optional[str] = None   # why key is None, or why a candidate was rejected

    @property
    def ok(self) -> bool:
        return self.key is not None


def _parse(smiles: str) -> Optional[Chem.Mol]:
    if smiles is None:
        return None
    s = smiles.strip()
    if not s:
        return None
    mol = Chem.MolFromSmiles(s)      # sanitises; returns None on invalid valence etc.
    return mol


def mol_key(smiles: str) -> MolKey:
    """Canonical isomeric identity. Stereo, charge and isotopes are preserved."""
    raw = "" if smiles is None else str(smiles)
    mol = _parse(raw)
    if mol is None:
        return MolKey(None, raw, reason="unparseable")
    if mol.GetNumAtoms() == 0:
        return MolKey(None, raw, reason="empty")
    n_frag = len(Chem.GetMolFrags(mol))
    key = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    return MolKey(key, raw, n_fragments=n_frag)


def accept_generated(smiles: str) -> MolKey:
    """``mol_key`` plus the generation-side rejection rules of spec §2.

    Rejects invalid, empty and disconnected outputs. A disconnected output is rejected rather
    than stripped to its largest fragment: silently repairing a model's output would credit it
    for a molecule it did not emit.
    """
    mk = mol_key(smiles)
    if not mk.ok:
        return mk
    if mk.n_fragments != 1:
        return MolKey(None, mk.raw, n_fragments=mk.n_fragments, reason="disconnected")
    return mk


def scaffold_key(smiles: str) -> Optional[str]:
    """Murcko scaffold identity for the split's scaffold stratum ONLY.

    Stereo is removed, per spec §2. An empty scaffold (acyclic molecule) returns None so the
    caller can keep those "separate and unclassified" as the spec requires, rather than letting
    every acyclic molecule collide on the empty string.
    """
    mol = _parse(smiles)
    if mol is None:
        return None
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
    except Exception:
        return None
    if scaf is None or scaf.GetNumAtoms() == 0:
        return None
    Chem.RemoveStereochemistry(scaf)
    key = Chem.MolToSmiles(scaf, isomericSmiles=False, canonical=True)
    return key or None


def dedup_keys(smiles_iter) -> list:
    """Distinct valid keys in first-seen order, as §3's U_K requires within one query."""
    seen, out = set(), []
    for s in smiles_iter:
        mk = mol_key(s)
        if mk.ok and mk.key not in seen:
            seen.add(mk.key)
            out.append(mk.key)
    return out
