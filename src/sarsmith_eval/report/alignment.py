"""Meeting-gallery MCS alignment, shared by reports and judges."""

from rdkit import Chem
from rdkit.Chem import rdDepictor, rdFMCS


def mapmol(x, y):
    m = rdFMCS.FindMCS(
        [x, y],
        timeout=2,
        ringMatchesRingOnly=True,
        bondCompare=rdFMCS.BondCompare.CompareOrderExact,
    )
    # RDKit can segfault when handed an empty explicit atom map.
    if not m.numAtoms or not m.smartsString:
        raise ValueError("No common atoms for aligned depiction")
    s = Chem.MolFromSmarts(m.smartsString)
    a = x.GetSubstructMatch(s)
    b = y.GetSubstructMatch(s)
    if not a or len(a) != len(b):
        raise ValueError("No consistent atom map for aligned depiction")
    mapping = dict(zip(a, b))
    rdDepictor.GenerateDepictionMatching2DStructure(y, x, list(mapping.items()))

    def changes(z, w, t):
        atoms = set(range(z.GetNumAtoms())) - set(t)
        bonds = []
        for bond in z.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            other = w.GetBondBetweenAtoms(t[i], t[j]) if i in t and j in t else None
            if (
                not other
                or other.GetBondType() != bond.GetBondType()
                or other.GetStereo() != bond.GetStereo()
            ):
                bonds.append(bond.GetIdx())
                atoms.update([i, j])
        for i, j in t.items():
            u, v = z.GetAtomWithIdx(i), w.GetAtomWithIdx(j)

            def key(l):
                return (
                    l.GetFormalCharge(),
                    l.GetTotalNumHs(),
                    l.GetProp("_CIPCode") if l.HasProp("_CIPCode") else "",
                )

            if key(u) != key(v):
                atoms.add(i)
        return sorted(atoms), bonds

    return changes(x, y, mapping), changes(y, x, {j: i for i, j in mapping.items()})
