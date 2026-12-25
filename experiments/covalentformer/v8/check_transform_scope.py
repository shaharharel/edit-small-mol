"""Gate: does a shared rationale cover ONE transformation or MANY?

WHY THIS EXISTS. The v8 round came back 149/149 clean on forbidden content, which made it look
finished. It was not: 73% of the rows that share a rationale share it across DIFFERENT chemical
edits, which means the sentence is a statement about the series filed as a pair rationale.

WHY NOT JUST CAP REUSE. Because the opposite case is the most valuable data we have. doc15117 has
12 pairs sharing one sentence because it genuinely is ONE decision -- acylate the zinc-binding
sulfonamide -- applied to 12 different scaffolds, and that group teaches the model the reason is
scaffold-independent. Capping on raw reuse would delete it. The axis that matters is whether the
pairs sharing a sentence share the EDIT, so this compares the actual fragment change of each pair
via MCS rather than counting duplicates.

Run it on any submission before accepting it.
"""
import argparse
import collections
import glob
import json
import os

from rdkit import Chem, RDLogger
from rdkit.Chem import rdFMCS

RDLogger.DisableLog('rdApp.*')


def largest_component(mol):
    """Drop salts and counterions: keep only the biggest covalent fragment.

    A labeller proved this one rather than just reporting it. On paper 116422, pairs -01 and -08
    are the SAME edit (primary amine -> guanidine) in two contexts, but -08's molecules carry a
    TFA counterion, so the fragment keys came out ("", "N=CN") against
    ("O=C(O)C(F)(F)F", "N=CN.O=C(O)C(F)(F)F") -- the TFA sitting unchanged on both sides of the
    edit, and the group read as misfiled. A counterion is not part of the transformation, so it
    has no business in the key. This is the third limitation of the same family as the documented
    S->O blindness, and it was the round's only red group.
    """
    if mol is None or mol.GetNumAtoms() == 0:
        return mol
    try:
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    except Exception:
        return mol
    if len(frags) <= 1:
        return mol
    big = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    # MUST be sanitised. My first cut passed sanitizeFrags=False, which leaves RingInfo
    # uninitialised, so FindMCS(ringMatchesRingOnly=True) raised "RingInfo not initialized", the
    # exception was swallowed by transform_key's except, and the pair returned None. The gate then
    # reported 0% misfiled because the salt pair had VANISHED from the comparison rather than
    # because its key now matched -- a false green that looked exactly like a fix.
    try:
        Chem.SanitizeMol(big)
    except Exception:
        return mol
    return big


def transform_key(pr):
    """(leaving fragments, arriving fragments) from the MCS -- scaffold-independent by design."""
    a = largest_component(Chem.MolFromSmiles(pr.get('smiles_before') or ''))
    b = largest_component(Chem.MolFromSmiles(pr.get('smiles_after') or ''))
    if a is None or b is None:
        return None
    try:
        res = rdFMCS.FindMCS([a, b], timeout=5, ringMatchesRingOnly=True)
        if not res or not res.numAtoms:
            return None
        patt = Chem.MolFromSmarts(res.smartsString)
        if patt is None:
            return None

        def rest(m):
            keep = set(m.GetSubstructMatch(patt))
            idx = [i for i in range(m.GetNumAtoms()) if i not in keep]
            return Chem.MolFragmentToSmiles(m, atomsToUse=idx, canonical=True) if idx else ''
        return (rest(a), rest(b))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', required=True)
    ap.add_argument('--answers', required=True)
    ap.add_argument('--verbose', action='store_true')
    a = ap.parse_args()

    pairs = {}
    for p in glob.glob(os.path.join(a.tasks, '*.json')):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        for pr in (d.get('pairs') or []):
            if pr.get('pair_id'):
                pairs[pr['pair_id']] = pr

    groups = collections.defaultdict(list)
    for f in glob.glob(os.path.join(a.answers, '*.jsonl')):
        for l in open(f):
            if not l.strip():
                continue
            try:
                r = json.loads(l)
            except Exception:
                continue
            s = (r.get('rationale_prospective') or '').strip()
            if s and r.get('pair_id'):
                groups[s].append(r['pair_id'])

    keep = misfiled = unknown = 0
    rows_keep = rows_mis = 0
    bad = []
    for s, pids in groups.items():
        if len(pids) < 2:
            continue
        keys, ok = set(), True
        for pid in pids:
            pr = pairs.get(pid)
            k = transform_key(pr) if pr else None
            if k is None:
                ok = False
                break
            keys.add(k)
        if not ok:
            unknown += 1
            continue
        if len(keys) == 1:
            keep += 1
            rows_keep += len(pids)
        else:
            misfiled += 1
            rows_mis += len(pids)
            bad.append((len(pids), len(keys), pids, s))

    tot = rows_keep + rows_mis
    print('shared-rationale groups: %d' % (keep + misfiled + unknown))
    print('  one edit, many scaffolds   : %2d groups, %3d rows   KEEP' % (keep, rows_keep))
    print('  many edits, one sentence   : %2d groups, %3d rows   MOVE TO series_rule'
          % (misfiled, rows_mis))
    if unknown:
        print('  MCS undetermined           : %2d groups' % unknown)
    if tot:
        print('  => %.0f%% of shared rows are misfiled series statements' % (100.0 * rows_mis / tot))
    if bad:
        print('\nMISFILED (fix these before the round is accepted):')
        for n, k, pids, s in sorted(bad, key=lambda t: -t[0]):
            print('  %2d pairs / %2d distinct edits  %s' % (n, k, ', '.join(pids[:4]) +
                                                            ('...' if len(pids) > 4 else '')))
            print('      %s' % s[:110])
            if a.verbose:
                print('      all pairs: %s' % ', '.join(pids))
    raise SystemExit(1 if misfiled else 0)


if __name__ == '__main__':
    main()
