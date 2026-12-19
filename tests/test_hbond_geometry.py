#!/usr/bin/env python3
"""Hydrogen-bond geometry in experiments/covalentformer/v6/evidence_v4.py.

Three defects were fixed and each has a test here that fails against the old code:

  1. the angle was measured at the LIGAND atom unconditionally, so every protein-donated bond had
     its geometry measured at the acceptor               -> test_protein_donor_is_measured_at_n
  2. only `nb[0]` was used, so the number depended on RDKit atom ordering
                                                         -> test_order_independence_three_neighbours
  3. the criterion was inverted: `>= 100 deg` with "near 180 is best", when 180 deg is exactly
     where there is no hydrogen                          -> test_anti_acceptor_is_not_an_hbond

Run directly (`python tests/test_hbond_geometry.py`) or under pytest. Either way it prints the
numbers, because a geometry test whose output you cannot read is a test you cannot audit.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', 'experiments', 'covalentformer', 'v6'))
import evidence_v4 as ev  # noqa: E402

OUT = []


def say(msg):
    OUT.append(msg)
    print(msg)


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# A tetrahedral sp3 donor at the origin. Three heavy neighbours on three of the four tetrahedral
# directions; the fourth is where the hydrogen must be.
TETRA = [unit((1, 1, 1)), unit((1, -1, -1)), unit((-1, 1, -1)), unit((-1, -1, 1))]
DON = np.zeros(3)
NB3 = [d * 1.47 for d in TETRA[:3]]
H_DIR = TETRA[3]                       # == -normalised sum of the three neighbour unit vectors


def test_ideal_sp3_donor_is_good_geometry():
    """Acceptor sitting exactly where the hydrogen points: h_dev ~ 0, typed as a good H-bond."""
    acc = DON + 2.90 * H_DIR
    g = ev.hbond_geometry(DON, acc, NB3, sp3=True)
    say('[ideal sp3, 3 heavy nb] h_dev=%.1f  h_cone=%.1f  h_off=%.1f  X-D...A=%.1f'
        % (g['h_dev_deg'], g['h_cone_deg'], g['h_off_deg'], g['x_d_a_deg']))
    assert g['h_dev_deg'] < 1.0, g
    assert g['h_cone_deg'] == 0.0, g           # 3 neighbours -> the H direction is determined
    assert g['h_off_deg'] < 1.0, g
    assert abs(g['x_d_a_deg'] - 109.5) < 1.5, g    # the classic angle at its sp3 ideal
    assert float(g['x_d_a_deg']) == round(float(g['x_d_a_deg'])), g   # whole degrees, as stored

    typ = _type_against_backbone_o(acc_is_protein=True, lig_nb=NB3, lig_h=1, lig_sp3=True,
                                   lig_xyz=DON, prot_xyz=acc)
    say('   typing: %s' % typ)
    assert typ.startswith('H-bond, good geometry'), typ


def _old_hbond_angle(don, acc, don_nb):
    """The replaced function, verbatim, so the regression is proved and not asserted.

        v1=don_nb-don; v2=acc-don
        c=v1.dot(v2)/(|v1||v2|)
        return degrees(acos(c))        # "Near 180 deg = well-oriented", typed H-bond at >= 100
    """
    v1 = np.asarray(don_nb, float) - np.asarray(don, float)
    v2 = np.asarray(acc, float) - np.asarray(don, float)
    c = v1.dot(v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return round(float(np.degrees(np.arccos(np.clip(c, -1, 1)))), 0)


def test_anti_acceptor_is_not_an_hbond():
    """The acceptor moved ANTI to the hydrogen direction: it now points straight into the donor's
    three substituents, where no hydrogen can be."""
    acc = DON - 2.90 * H_DIR
    g = ev.hbond_geometry(DON, acc, NB3, sp3=True)
    say('[acceptor anti to the H direction] h_dev=%.1f  h_off=%.1f  X-D...A=%.1f'
        % (g['h_dev_deg'], g['h_off_deg'], g['x_d_a_deg']))
    assert g['h_dev_deg'] > 179.0, g
    assert g['h_off_deg'] > 90.0, g

    typ = _type_against_backbone_o(acc_is_protein=True, lig_nb=NB3, lig_h=1, lig_sp3=True,
                                   lig_xyz=DON, prot_xyz=acc)
    say('   typing: %s' % typ)
    assert not typ.startswith('H-bond'), typ
    assert 'NOT a hydrogen bond' in typ, typ


def test_the_geometry_the_old_cut_called_best_is_rejected():
    """The inverted criterion, on the geometry it most rewarded: an acceptor placed exactly
    OPPOSITE the donor's heavy bond, X-D...A = 180 deg. The old docstring called that
    "well-oriented" and the `>= 100` cut typed it `H-bond, good geometry`. It is the one direction
    in which a hydroxyl's hydrogen can never point -- the H sits on a 70.5 deg cone around it."""
    oh = np.zeros(3)
    cb = np.array([1.43, 0.0, 0.0])
    acc = oh - 2.80 * unit(cb)                    # straight through the C-O bond, 180 deg
    old = _old_hbond_angle(oh, acc, cb)
    g = ev.hbond_geometry(oh, acc, [cb], sp3=True)
    say('[acceptor at X-D...A = 180 deg, the old best case] old angle=%.0f (old cut: %s)'
        % (old, 'H-bond, good geometry' if old >= 100 else 'polar contact, geometry poor'))
    say('   new: h_dev=%.1f  h_cone=%.1f  h_off=%.1f  X-D...A=%.1f'
        % (g['h_dev_deg'], g['h_cone_deg'], g['h_off_deg'], g['x_d_a_deg']))
    assert old >= 100.0 and abs(old - 180.0) < 1.0, old      # the old code called this the best
    assert abs(g['h_off_deg'] - 70.5) < 1.0, g               # 70.5 deg from the nearest H position

    typ = _type_against_backbone_o(acc_is_protein=True, lig_nb=[cb], lig_h=1, lig_sp3=True,
                                   lig_xyz=oh, prot_xyz=acc)
    say('   typing: %s' % typ)
    assert not typ.startswith('H-bond'), typ
    assert 'geometry poor' in typ, typ


def test_order_independence_three_neighbours():
    """Regression for the `nb[0]` defect: permuting the neighbour list must change nothing."""
    import itertools
    acc = DON + 2.90 * unit((-0.9, -1.2, 1.0))     # off-ideal on purpose, so 0 cannot hide a bug
    vals = []
    for perm in itertools.permutations(range(3)):
        g = ev.hbond_geometry(DON, acc, [NB3[k] for k in perm], sp3=True)
        vals.append((g['h_dev_deg'], g['h_off_deg'], g['x_d_a_deg']))
    say('[permutations of 3 neighbours] %d orderings -> %d distinct (h_dev, h_off, X-D...A): %s'
        % (len(vals), len(set(vals)), sorted(set(vals))))
    assert len(set(vals)) == 1, vals

    # the old code's quantity for comparison: angle to nb[k] alone, which is NOT order-independent
    old = {round(math.degrees(math.acos(float(np.clip(
        unit(NB3[k] - DON).dot(unit(acc - DON)), -1, 1)))), 1) for k in range(3)}
    say('   the old nb[0]-only angle over the same three orderings: %s (%d distinct)'
        % (sorted(old), len(old)))
    assert len(old) > 1, 'the fixture must actually expose the ordering defect'


def test_single_neighbour_hydroxyl_uses_the_rotational_cone():
    """A hydroxyl has ONE heavy neighbour and a freely rotating hydrogen, so the H direction is a
    cone, not a ray. An ideally placed acceptor is then ~70 deg off the anti-neighbour axis -- which
    is why the banding runs on `h_off` (distance from the cone) and not on `h_dev` itself."""
    cb = np.array([1.43, 0.0, 0.0])                       # O at origin, C along +x
    phi = math.radians(109.5)
    acc_dir = unit((math.cos(phi), math.sin(phi), 0.0))   # C-O...A at the sp3 ideal
    g = ev.hbond_geometry(np.zeros(3), 2.80 * acc_dir, [cb], sp3=True)
    say('[hydroxyl, 1 heavy nb, ideal C-O...A] h_dev=%.1f  h_cone=%.1f  h_off=%.1f  X-D...A=%.1f'
        % (g['h_dev_deg'], g['h_cone_deg'], g['h_off_deg'], g['x_d_a_deg']))
    assert abs(g['h_cone_deg'] - 70.5) < 0.1, g
    assert g['h_off_deg'] < 1.5, g                         # on the cone -> no deviation
    assert abs(g['x_d_a_deg'] - 109.5) < 1.5, g


def test_degenerate_neighbours_return_none():
    """Two collinear opposite neighbours leave no free valence pointing anywhere: no number is
    better than a number that does not mean what the field says."""
    g = ev.hbond_geometry(np.zeros(3), np.array([0.0, 2.9, 0.0]),
                          [np.array([1.5, 0, 0]), np.array([-1.5, 0, 0])], sp3=True)
    say('[two collinear neighbours] -> %r' % (g,))
    assert g is None
    assert ev.hbond_geometry(np.zeros(3), np.array([0.0, 2.9, 0.0]), None) is None
    assert ev.hbond_geometry(np.zeros(3), np.array([0.0, 2.9, 0.0]), []) is None


# ---------------------------------------------------------------------------------------------
# The protein-donor case: a backbone N-H against a ligand carbonyl oxygen.
def _backbone_nh_fixture():
    """ALA10.N with its CA and the preceding ALA9.C, and a ligand carbonyl O on the N-H vector.

    The N-H direction is fully determined by the two heavy neighbours, so an acceptor placed along
    it must come out at h_dev ~ 0 -- but only if the angle is measured at the NITROGEN. Measured at
    the oxygen (what the old code did on every row of this kind) it is a different number entirely.
    """
    n = np.zeros(3)
    ca = unit((1.0, 0.52, 0.0)) * 1.46                 # CA-N-C(prev) ~ 121 deg
    cprev = unit((-1.0, 0.52, 0.0)) * 1.33
    h_dir = -unit(unit(ca) + unit(cprev))              # == (0, -1, 0)
    o = n + 2.95 * h_dir                               # ligand carbonyl O on the N-H vector
    oc = o + np.array([1.23, 0.0, 0.0])                # ...whose own C is off to the side
    P = [{'el': 'N', 'name': 'N', 'res': 'ALA', 'rn': '10', 'ch': 'A', 'xyz': list(n)},
         {'el': 'C', 'name': 'CA', 'res': 'ALA', 'rn': '10', 'ch': 'A', 'xyz': list(ca)},
         {'el': 'C', 'name': 'C', 'res': 'ALA', 'rn': '9', 'ch': 'A', 'xyz': list(cprev)}]
    return P, n, o, oc, ca, cprev


def test_protein_donor_is_measured_at_n():
    P, n, o, oc, ca, cprev = _backbone_nh_fixture()
    pidx = ev.prot_index(P)
    nbs = ev.prot_heavy_nb(P[0], pidx)
    assert nbs is not None and len(nbs) == 2, nbs      # CA and the preceding carbonyl C
    say('[backbone N-H] prot_heavy_nb found %d neighbours for ALA10.N' % len(nbs))

    # the ligand O is a carbonyl: acceptor only (no hydrogens), so the protein must be the donor
    typ, ang = ev.type_contact('O', P[0], 2.95, p=o, nb_xyz=[oc], lig_q=0, lig_h=0,
                               prot_nb_xyz=nbs, lig_sp3=False)
    say('   typing: %s' % typ)
    say('   angle_deg=%s' % ang)
    assert typ.startswith('H-bond, good geometry'), typ
    assert 'donor ALA10.N,' in typ, typ                  # measured at the NITROGEN, and it says so

    at_n = ev.hbond_geometry(n, o, nbs, sp3=False)
    at_o = ev.hbond_geometry(o, n, [oc], sp3=False)      # what the old code computed instead
    say('   measured at N: h_dev=%.1f  X-D...A=%.1f' % (at_n['h_dev_deg'], at_n['x_d_a_deg']))
    say('   measured at O (the old behaviour): h_dev=%.1f  X-D...A=%.1f'
        % (at_o['h_dev_deg'], at_o['x_d_a_deg']))
    assert at_n['h_dev_deg'] < 1.0, at_n
    assert abs(ang - at_n['x_d_a_deg']) < 1e-6, (ang, at_n)
    assert abs(at_n['x_d_a_deg'] - at_o['x_d_a_deg']) > 20.0, (at_n, at_o)

    # and the X-D...A angle reported is one of the two real X-N...O angles, not an average
    real = sorted(round(math.degrees(math.acos(float(np.clip(
        unit(x - n).dot(unit(o - n)), -1, 1))))) for x in (ca, cprev))
    say('   the two real X-N...O angles: %s ; reported %s (whole degrees, as stored)'
        % (real, ang))
    assert any(abs(ang - r) < 0.6 for r in real), (ang, real)


def test_protein_donor_without_neighbours_says_unknown():
    """If the donor's neighbour coordinates are genuinely unavailable there is no angle to give."""
    P, n, o, oc, _, _ = _backbone_nh_fixture()
    typ, ang = ev.type_contact('O', P[0], 2.95, p=o, nb_xyz=[oc], lig_q=0, lig_h=0,
                               prot_nb_xyz=None, lig_sp3=False)
    say('[protein donor, no neighbour coords] %s (angle_deg=%r)' % (typ, ang))
    assert 'geometry unknown' in typ, typ
    assert not typ.startswith('H-bond'), typ
    assert ang is None


def test_proline_n_is_not_a_donor():
    """PRO's ring nitrogen is a tertiary amide: CA, CD and the preceding C fill it, so there is no
    N-H. `prot_hb_role` used to hand every atom named N the donor role."""
    say('[prot_hb_role] ALA N -> %r ; PRO N -> %r'
        % (ev.prot_hb_role('ALA', 'N'), ev.prot_hb_role('PRO', 'N')))
    assert ev.prot_hb_role('ALA', 'N') == 'donor'
    assert ev.prot_hb_role('PRO', 'N') is None


# ---------------------------------------------------------------------------------------------
# PROT_HEAVY_NB must name only atoms that exist in that residue AND are bonded to it. The heavy-atom
# connectivity below is written out independently of the implementation, from standard PDB
# amino-acid atom naming, so the test is a check and not a restatement.
_BACKBONE = [('N', 'CA'), ('CA', 'C'), ('C', 'O'), ('C', 'OXT'), ('CA', 'CB')]
_SIDECHAIN = {
    'ALA': [],
    'ARG': [('CB', 'CG'), ('CG', 'CD'), ('CD', 'NE'), ('NE', 'CZ'), ('CZ', 'NH1'), ('CZ', 'NH2')],
    'ASN': [('CB', 'CG'), ('CG', 'OD1'), ('CG', 'ND2')],
    'ASP': [('CB', 'CG'), ('CG', 'OD1'), ('CG', 'OD2')],
    'CYS': [('CB', 'SG')],
    'GLN': [('CB', 'CG'), ('CG', 'CD'), ('CD', 'OE1'), ('CD', 'NE2')],
    'GLU': [('CB', 'CG'), ('CG', 'CD'), ('CD', 'OE1'), ('CD', 'OE2')],
    'GLY': [],
    'HIS': [('CB', 'CG'), ('CG', 'ND1'), ('ND1', 'CE1'), ('CE1', 'NE2'), ('NE2', 'CD2'),
            ('CD2', 'CG')],
    'ILE': [('CB', 'CG1'), ('CB', 'CG2'), ('CG1', 'CD1')],
    'LEU': [('CB', 'CG'), ('CG', 'CD1'), ('CG', 'CD2')],
    'LYS': [('CB', 'CG'), ('CG', 'CD'), ('CD', 'CE'), ('CE', 'NZ')],
    'MET': [('CB', 'CG'), ('CG', 'SD'), ('SD', 'CE')],
    'PHE': [('CB', 'CG'), ('CG', 'CD1'), ('CD1', 'CE1'), ('CE1', 'CZ'), ('CZ', 'CE2'),
            ('CE2', 'CD2'), ('CD2', 'CG')],
    'PRO': [('CB', 'CG'), ('CG', 'CD'), ('CD', 'N')],
    'SER': [('CB', 'OG')],
    'THR': [('CB', 'OG1'), ('CB', 'CG2')],
    'TRP': [('CB', 'CG'), ('CG', 'CD1'), ('CD1', 'NE1'), ('NE1', 'CE2'), ('CE2', 'CD2'),
            ('CD2', 'CG'), ('CE2', 'CZ2'), ('CZ2', 'CH2'), ('CH2', 'CZ3'), ('CZ3', 'CE3'),
            ('CE3', 'CD2')],
    'TYR': [('CB', 'CG'), ('CG', 'CD1'), ('CD1', 'CE1'), ('CE1', 'CZ'), ('CZ', 'CE2'),
            ('CE2', 'CD2'), ('CD2', 'CG'), ('CZ', 'OH')],
    'VAL': [('CB', 'CG1'), ('CB', 'CG2')],
}


def _bonds(res):
    bl = list(_BACKBONE) + list(_SIDECHAIN[res])
    if res == 'GLY':
        bl = [b for b in bl if 'CB' not in b]
    out = set()
    for a, b in bl:
        out.add((a, b))
        out.add((b, a))
    return out


def test_prot_heavy_nb_names_are_real_and_bonded():
    bad = []
    for (res, name), nbs in sorted(ev.PROT_HEAVY_NB.items()):
        bonds = _bonds(res)
        atoms = {x for pair in bonds for x in pair}
        for nm in nbs:
            if nm not in atoms:
                bad.append('%s.%s -> %s does not exist in %s' % (res, name, nm, res))
            elif (name, nm) not in bonds:
                bad.append('%s.%s -> %s exists but is not bonded to %s' % (res, name, nm, name))
    say('[PROT_HEAVY_NB] %d entries checked against independent heavy-atom connectivity, '
        '%d problems' % (len(ev.PROT_HEAVY_NB), len(bad)))
    for b in bad:
        say('   BAD: %s' % b)
    assert not bad, bad


def test_prot_heavy_nb_agrees_with_the_ccd_cache():
    """Cross-check against the deposited CCD definitions for whichever standard residues the local
    cache happens to carry. Independent of both the implementation and the table above."""
    checked = 0
    bad = []
    for (res, name), nbs in sorted(ev.PROT_HEAVY_NB.items()):
        ent = ev.CCD.get(res)
        if not ent or 'bonds' not in ent:
            continue
        bonds = set()
        for a, b, _ in ent['bonds']:
            bonds.add((a, b))
            bonds.add((b, a))
        for nm in nbs:
            checked += 1
            if (name, nm) not in bonds:
                bad.append('%s.%s -> %s not a bond in the CCD entry' % (res, name, nm))
    say('[PROT_HEAVY_NB vs CCD cache] %d (atom, neighbour) pairs checkable, %d disagree'
        % (checked, len(bad)))
    for b in bad:
        say('   BAD: %s' % b)
    assert checked > 0, 'no standard residue in the CCD cache -- the cross-check ran on nothing'
    assert not bad, bad


def test_every_protein_hbond_atom_has_a_neighbour_entry():
    """Any protein atom the typing may treat as a donor or acceptor needs an entry, or its rows
    silently fall back to `geometry unknown`."""
    missing = []
    for res in sorted(ev.STD):
        names = {'N', 'O', 'OXT'} | {n for (r, n) in (ev.PROT_DONOR | ev.PROT_ACCEPTOR) if r == res}
        for nm in sorted(names):
            if ev.prot_hb_role(res, nm) and (res, nm) not in ev.PROT_HEAVY_NB:
                missing.append('%s.%s' % (res, nm))
    say('[coverage] protein donor/acceptor atoms with no PROT_HEAVY_NB entry: %s'
        % (missing or 'none'))
    assert not missing, missing


# ---------------------------------------------------------------------------------------------
def _type_against_backbone_o(acc_is_protein, lig_nb, lig_h, lig_sp3, lig_xyz, prot_xyz):
    """Type a ligand donor against a backbone carbonyl O (an acceptor, so the ligand must donate)."""
    pa = {'el': 'O', 'name': 'O', 'res': 'ALA', 'rn': '7', 'ch': 'A', 'xyz': list(prot_xyz)}
    dist = float(np.linalg.norm(np.asarray(prot_xyz) - np.asarray(lig_xyz)))
    typ, _ = ev.type_contact('N', pa, round(dist, 2), p=np.asarray(lig_xyz), nb_xyz=lig_nb,
                             lig_q=0, lig_h=lig_h, prot_nb_xyz=None, lig_sp3=lig_sp3)
    return typ


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    fails = 0
    for t in tests:
        say('--- %s' % t.__name__)
        try:
            t()
            say('    PASS')
        except AssertionError as ex:
            fails += 1
            say('    FAIL: %s' % ex)
    say('')
    say('%d/%d passed' % (len(tests) - fails, len(tests)))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
