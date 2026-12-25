"""Validate the C3/C4 geometric thresholds against experimentally-determined covalent complexes.

WHY THIS EXISTS. The C3/C4 predicates carry three numbers I chose from the literature rather than
measured: the bonded C-S distance window, the Burgi-Dunitz attack-angle target and tolerance, and
the pre-reaction approach window. Scoring generated structures against invented thresholds would
produce confident numbers with no referent. The decision was explicit: validate atom definitions
and thresholds against reference complexes BEFORE freezing.

WHAT IT MEASURES. For each crystal structure holding a cysteine covalently bonded to a ligand
carbon, it measures the real S-C bond length and the real attack angle. The distribution of
measured values is the evidence; the current thresholds are the hypothesis being tested.

WHAT IT CANNOT TELL US. A crystal structure is a post-reaction adduct. It bounds the BONDED
geometry (C3) well, and says nothing direct about the PRE-REACTION approach window (C4), which
describes a state crystallography does not capture. Any C4 claim from this script would be
circular -- that threshold stays provisional and is reported as unvalidated, not quietly blessed.

Run:
    python3 -I experiments/covalentformer/v9_3_1/validate_c3_c4.py --limit 600
"""
from __future__ import annotations

import argparse
import glob
import math
import os
from collections import Counter

#: Residues that form covalent adducts through a sulfur.
SULFUR_RESIDUES = {"CYS": "SG", "MSE": "SE"}

#: A bonded S-C pair cannot be further apart than this, whatever the refinement.
MAX_BOND_SEARCH_A = 2.60

#: ...nor closer than this. A C-S single bond is ~1.8 A; anything under 1.5 A is a parse artefact
#: (mixed models, alternate conformations, or a misread column), not chemistry. Enforcing the
#: floor makes the earlier bug impossible to reproduce silently.
MIN_BOND_A = 1.50

#: Standard residue names: anything else in a HETATM record is candidate ligand.
STANDARD = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET",
    "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "SEC", "PYL", "MSE", "HOH", "WAT", "DOD",
    "SO4", "PO4", "GOL", "EDO", "ACT", "CL", "NA", "MG", "ZN", "CA", "K", "MN", "FE", "NI", "CU",
    "PEG", "DMS", "TRS", "EPE", "MPD", "IOD", "BR", "F", "NO3", "CO3", "ACY", "FMT", "IMD",
}


def parse_atoms(path):
    """Yield (record, resname, chain, resseq, atomname, element, x, y, z) from a PDB file.

    FIRST MODEL ONLY, and primary altloc only.

    This cost a wrong first result. NMR entries hold 20+ models with identical atom names, so
    reading the whole file and measuring S-C distances mixed atoms from DIFFERENT models: the same
    atom in two models sits ~0 angstrom apart, which produced a 0.06 A "bond" and a 1.09 A median
    against a real S-C bond of ~1.8 A. Alternate conformations (altloc A/B) double-count the same
    atom the same way. Both are filtered here.
    """
    out = []
    try:
        with open(path, "r", errors="ignore") as fh:
            for line in fh:
                if line.startswith("ENDMDL"):
                    break                      # first model only
                if not (line.startswith("ATOM") or line.startswith("HETATM")):
                    continue
                if line[16] not in (" ", "A"):
                    continue                   # primary altloc only
                try:
                    out.append((
                        line[:6].strip(), line[17:20].strip(), line[21], line[22:26].strip(),
                        line[12:16].strip(), (line[76:78].strip() or line[12:14].strip()).upper(),
                        float(line[30:38]), float(line[38:46]), float(line[46:54]),
                    ))
                except ValueError:
                    continue
    except OSError:
        return []
    return out


def dist(a, b):
    return math.sqrt((a[6] - b[6]) ** 2 + (a[7] - b[7]) ** 2 + (a[8] - b[8]) ** 2)


def angle(a, b, c):
    """Angle a-b-c in degrees, b the vertex."""
    v1 = (a[6] - b[6], a[7] - b[7], a[8] - b[8])
    v2 = (c[6] - b[6], c[7] - b[7], c[8] - b[8])
    n1 = math.sqrt(sum(x * x for x in v1))
    n2 = math.sqrt(sum(x * x for x in v2))
    if n1 == 0 or n2 == 0:
        return None
    cosv = max(-1.0, min(1.0, sum(x * y for x, y in zip(v1, v2)) / (n1 * n2)))
    return math.degrees(math.acos(cosv))


def analyse(path):
    """Return measured (bond_length, attack_angle, ligand_resname) for one structure."""
    atoms = parse_atoms(path)
    if not atoms:
        return []
    sulfurs = [a for a in atoms
               if a[0] == "ATOM" and a[1] in SULFUR_RESIDUES and a[4] == SULFUR_RESIDUES[a[1]]]
    ligand = [a for a in atoms if a[0] == "HETATM" and a[1] not in STANDARD and a[5] == "C"]
    if not sulfurs or not ligand:
        return []
    found = []
    for s in sulfurs:
        near = [(dist(s, L), L) for L in ligand
                if MIN_BOND_A <= dist(s, L) <= MAX_BOND_SEARCH_A]
        if not near:
            continue
        near.sort()
        d, c = near[0]
        # attack angle needs a substituent on the attacked carbon: use the ligand heavy atom
        # closest to it that is not the sulfur partner itself
        subs = [(dist(c, o), o) for o in ligand
                if o is not c and 1.2 <= dist(c, o) <= 1.8]
        ang = None
        if subs:
            subs.sort()
            ang = angle(s, c, subs[0][1])
        found.append((d, ang, c[1]))
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb-dir", default="data/covbinder_inpdb/PDB")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.pdb_dir, "*.pdb")))
    if a.limit:
        files = files[:a.limit]
    print(f"structures to scan: {len(files):,}", flush=True)

    bonds, angles, ligs = [], [], Counter()
    with_bond = 0
    for i, f in enumerate(files, 1):
        res = analyse(f)
        if res:
            with_bond += 1
        for d, ang, lig in res:
            bonds.append(d)
            ligs[lig] += 1
            if ang is not None:
                angles.append(ang)
        if i % 100 == 0:
            print(f"  {i}/{len(files)} scanned, {with_bond} with a bonded S-C", flush=True)

    def pct(v, q):
        if not v:
            return float("nan")
        s = sorted(v)
        return s[min(len(s) - 1, int(q * len(s)))]

    print()
    print(f"structures with a cysteine S bonded to a ligand carbon: {with_bond:,}/{len(files):,}")
    print(f"measured S-C contacts: {len(bonds):,}   with an attack angle: {len(angles):,}")
    if bonds:
        print()
        print("=== C3: BONDED S-C BOND LENGTH (angstrom) ===")
        print(f"  min {min(bonds):.2f}  p01 {pct(bonds,.01):.2f}  p05 {pct(bonds,.05):.2f}  "
              f"median {pct(bonds,.50):.2f}  p95 {pct(bonds,.95):.2f}  "
              f"p99 {pct(bonds,.99):.2f}  max {max(bonds):.2f}")
        lo, hi = 1.70, 1.95
        inside = sum(1 for d in bonds if lo <= d <= hi)
        print(f"  current window [{lo}, {hi}] captures {inside:,}/{len(bonds):,} "
              f"({inside/len(bonds)*100:.1f}%) of REAL bonds")
        p01, p99 = pct(bonds, .01), pct(bonds, .99)
        print(f"  empirical 1st-99th percentile: [{p01:.2f}, {p99:.2f}]")
    if angles:
        print()
        print("=== C3/C4: ATTACK ANGLE S-C-substituent (degrees) ===")
        print(f"  min {min(angles):.0f}  p05 {pct(angles,.05):.0f}  median {pct(angles,.50):.0f}  "
              f"p95 {pct(angles,.95):.0f}  max {max(angles):.0f}")
        for tol in (15, 20, 30):
            inside = sum(1 for x in angles if abs(x - 107.0) <= tol)
            print(f"  Burgi-Dunitz 107 +/- {tol:>2}: captures {inside:,}/{len(angles):,} "
                  f"({inside/len(angles)*100:.1f}%)")
    print()
    print("top ligand residues forming the bond:",
          ", ".join(f"{k}({v})" for k, v in ligs.most_common(8)))
    print()
    print("NOTE: a crystal structure is a POST-reaction adduct. These data bound the BONDED")
    print("geometry (C3). They say nothing about the PRE-REACTION approach window (C4), which")
    print("describes a state crystallography does not capture. C4 stays PROVISIONAL.")


if __name__ == "__main__":
    main()
