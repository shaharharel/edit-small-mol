#!/usr/bin/env python3
"""Does the pocket in the prompt do any work? The mol1 pocket-swap ablation.

THE HOLE THIS FILLS. The paper's title says "pocket-aware", and every generated sentence cites
residues -- but nothing published so far shows the model USES the table rather than decorating its
output with it. The failure mode is specific and well documented in structure-based design: a model
that has seen enough kinase pockets can emit a plausible kinase rationale from the SMILES alone,
and its performance then survives pocket randomisation. If that is what we have, "pocket-aware" is
not a claim we are entitled to make, and a reviewer will ask for exactly this experiment.

THE DESIGN. One input molecule (mol1, the ZAP70 Cys346 acrylamide), one adapter, one decoding
configuration, N samples per arm. Only the contact table changes:

    true             the real table, from the Boltz-2 covalent cofold (the `no_length` variant,
                     which is the prompt the published 145 were generated from)
    swap_target      every NON-covalent residue identity replaced by residues from a real pocket
                     of a DIFFERENT protein (P03952 plasma kallikrein, PDB 10KZ, taken from this
                     model's own training corpus so the formatting stays in distribution).
                     Distances, angles, atom names and interaction types are untouched.
    shuffle_residue  the same residue identities, permuted across rows. Destroys the mapping from
                     ligand atom to residue while preserving the residue multiset -- so a model
                     that merely knows "ZAP70 pockets contain these residues" is unaffected, and
                     only a model reading the per-atom assignment can notice.
    shuffle_dist     residue identities kept, the distance column permuted. Tests whether the
                     geometry is read at all.
    strip_pocket     every row except the covalent anchor removed.

WHY THE COVALENT ROW IS HELD CONSTANT IN EVERY ARM. The warhead-to-Cys bond is chemistry, not
pocket recognition: destroying it would change what molecule the model thinks it is editing and
the arms would no longer be comparable. The ablation is of the POCKET's identity and geometry,
which is what "pocket-aware" claims.

WHAT IS MEASURED (see score_pocket_swap.py). The decisive number is CITATION FIDELITY: of the
residues cited in the generated sentence, what fraction appear in the table the model was actually
shown, versus the fraction that are the TRUE ZAP70 residues. A model that reads its input tracks
the table it was given; a model that pattern-matches keeps citing ZAP70 whatever it is shown. The
molecule-level measures (generation overlap between arms, edit geometry, funnel pass rate) are
secondary, because a pocket can be read and still not change the chemistry proposed.

A NULL RESULT HERE IS PUBLISHABLE AND MUST NOT BE BURIED: it would say the adapter's value is in
the analogue-pair corpus and the intent labels, not in structure conditioning, and the title has
to change.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))

# A real pocket from a different protein, lifted from this model's own training corpus
# (target P03952, PDB 10KZ, plasma kallikrein -- a serine protease, not a kinase). Using a real
# table rather than invented residue names keeps the decoy in distribution: the point is to change
# WHICH pocket, not to hand the model something it can reject as malformed.
DECOY_TARGET = 'P03952'
DECOY_PDB = '10KZ'
DECOY_RESIDUES = ['ARG416', 'ASP572', 'CYS602', 'GLY576', 'GLY599', 'GLY601',
                  'LEU418', 'LYS575', 'SER578', 'SER597', 'TRP598']

ROW_RE = re.compile(r'^(?P<atom>\S+)\s+(?P<el>\S+)\s+(?P<faces>\S+)\s+(?P<chain>\S+)\s+'
                    r'(?P<dist>\S+)\s+(?P<ang>\S+)\s*\|\s*(?P<txt>.*)$')


def split_prompt(prompt):
    """Return (head, header_lines, rows, tail). Rows are the per-atom contact lines."""
    i = prompt.find('MEASURED POCKET CONTACTS')
    j = prompt.find('### Response:')
    assert i > 0 and j > i, 'prompt does not have the expected pocket-table shape'
    head, body, tail = prompt[:i], prompt[i:j], prompt[j:]
    lines = body.rstrip('\n').split('\n')
    # Exactly TWO header lines: the caption and the column names. Taking three ate the first
    # contact row -- which is the covalent one -- so the covalent anchor silently became part of
    # the header, `strip_pocket` came out empty, and swap_target was free to rename CYS346.
    hdr, rows = lines[:2], lines[2:]
    assert hdr[1].lstrip().startswith('atom'), 'unexpected table header: %r' % hdr[1]
    rows = [r for r in rows if r.strip()]
    return head, hdr, rows, tail


def is_covalent(row):
    return 'COVALENT BOND' in row


def residue_of(row):
    m = ROW_RE.match(row)
    if not m:
        return None
    f = m.group('faces')
    return f.split('.')[0] if '.' in f else None


def rewrite(row, new_res=None, new_dist=None):
    """Rebuild one row with a different residue and/or distance, preserving column widths."""
    m = ROW_RE.match(row)
    if not m:
        return row
    g = m.groupdict()
    faces, txt = g['faces'], g['txt']
    if new_res:
        old = residue_of(row)
        if old:
            atom = faces.split('.', 1)[1] if '.' in faces else ''
            # The atom name has to stay chemically possible for the NEW residue, or the swap
            # becomes detectable as malformed rather than merely wrong: the first version emitted
            # `ARG416.SG`, and arginine has no SG. Backbone names are valid in every residue;
            # any side-chain name is replaced by CB, which exists in all but glycine.
            # Everything that is not a backbone name becomes CA, which exists in all 20 residues.
            # CB would have been more informative but it does not exist in glycine, so the CB/CA
            # ratio would then shift whenever a shuffle moved a glycine -- and a check of the
            # per-arm atom-name distributions caught exactly that (true 15 CB / 3 CA against
            # shuffle_residue 12 / 6). Collapsing to CA costs the same information in every arm,
            # which is the only property that matters here.
            if atom and atom not in ('N', 'C', 'O'):
                atom = 'CA'
            faces = '%s.%s' % (new_res, atom) if atom else new_res
            # the interaction text names the residue too; a swap that leaves the old name in the
            # prose would let the model recover the truth from the sentence it is meant to lose
            txt = txt.replace(old, new_res)
    dist = new_dist if new_dist is not None else g['dist']
    return '%-5s %-2s %-15s %-6s %5s  %4s | %s' % (g['atom'], g['el'], faces, g['chain'],
                                                   dist, g['ang'], txt)


def build_arms(prompt, seed=0):
    head, hdr, rows, tail = split_prompt(prompt)
    rnd = random.Random(seed)
    cov = [r for r in rows if is_covalent(r)]
    non = [r for r in rows if not is_covalent(r)]
    arms = {}

    # Canonicalise the atom names ONCE, before any arm is built, by rewriting every non-covalent
    # row with its own residue. Every arm is then derived from the same canonical rows, so the
    # atom-name distribution is identical across arms by construction and cannot be used to tell
    # them apart. Done per-arm instead, it was not: shuffle_dist kept real side-chain names while
    # true and swap_target did not.
    non = [rewrite(r, new_res=residue_of(r)) if residue_of(r) else r for r in non]
    arms['true'] = _merge(rows, cov, non)

    # --- swap_target: real residues from a different protein, geometry untouched -------------
    pool = list(DECOY_RESIDUES)
    mapping, out = {}, []
    for r in non:
        res = residue_of(r)
        if res is None:
            out.append(r)
            continue
        # a consistent mapping, so one decoy residue is not asked to be two different things in
        # the same table -- an inconsistent pocket is malformed, and we are testing a WRONG
        # pocket, not a broken one
        if res not in mapping:
            mapping[res] = pool[len(mapping) % len(pool)]
        out.append(rewrite(r, new_res=mapping[res]))
    arms['swap_target'] = _merge(rows, cov, out)

    # --- shuffle_residue: same multiset, permuted assignment ---------------------------------
    present = [residue_of(r) for r in non]
    perm = [p for p in present if p]
    rnd.shuffle(perm)
    it, out = iter(perm), []
    for r in non:
        out.append(rewrite(r, new_res=next(it)) if residue_of(r) else r)
    arms['shuffle_residue'] = _merge(rows, cov, out)

    # --- shuffle_dist: identities kept, distances permuted -----------------------------------
    dists = [ROW_RE.match(r).group('dist') for r in non if ROW_RE.match(r)]
    rnd.shuffle(dists)
    it, out = iter(dists), []
    for r in non:
        out.append(rewrite(r, new_dist=next(it)) if ROW_RE.match(r) else r)
    arms['shuffle_dist'] = _merge(rows, cov, out)

    # --- strip_pocket: the covalent anchor alone ---------------------------------------------
    arms['strip_pocket'] = list(cov)

    return head, hdr, tail, arms


def _merge(original, cov, new_non):
    """Put the rewritten non-covalent rows back in their original positions."""
    it = iter(new_non)
    return [r if is_covalent(r) else next(it) for r in original]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=os.path.join(HERE, 'mol1_prompt_variants.jsonl'))
    ap.add_argument('--variant', default='no_length',
                    help='which mol1 prompt variant to ablate; no_length is the one the '
                         'published 145 were generated from')
    ap.add_argument('--out', default=os.path.join(HERE, 'mol1_pocket_swap.jsonl'))
    ap.add_argument('--samples', type=int, default=64, help='rows per arm')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    src = [json.loads(l) for l in open(a.src)]
    base = [r for r in src if r.get('variant') == a.variant and r.get('split') == 'val']
    assert len(base) == 1, 'expected exactly one val row for variant %s, got %d' % (
        a.variant, len(base))
    base = base[0]

    head, hdr, tail, arms = build_arms(base['prompt'], a.seed)
    true_res = sorted({residue_of(r) for r in arms['true'] if residue_of(r)})

    n = 0
    with open(a.out, 'w') as f:
        for arm_name, rows in arms.items():
            table_res = sorted({residue_of(r) for r in rows if residue_of(r)})
            prompt = head + '\n'.join(hdr + rows) + '\n\n' + tail
            for i in range(a.samples):
                d = dict(base)
                d.update(pair='MOL1 pocketswap %s s%02d' % (arm_name, i),
                         prompt=prompt, swap_arm=arm_name,
                         table_residues=table_res,
                         true_table_residues=true_res,
                         n_atom_rows=len(rows),
                         POCKET_ABLATION=True)
                f.write(json.dumps(d) + '\n')
                n += 1
        # the loader requires one excluded REJECT row with an empty completion
        d = dict(base)
        d.update(pair='MOL1 pocketswap loader-required reject', split='excluded',
                 verdict='REJECT', completion='', swap_arm='excluded',
                 POCKET_ABLATION=True)
        f.write(json.dumps(d) + '\n')

    print('wrote %s  (%d rows, %d arms x %d samples)' % (a.out, n, len(arms), a.samples))
    for k, rows in arms.items():
        res = sorted({residue_of(r) for r in rows if residue_of(r)})
        print('  %-16s %2d rows  %2d residues  %s' % (k, len(rows), len(res), ','.join(res[:8])))
    print('\ntrue residues (the set a pattern-matching model would keep citing):')
    print('  ' + ', '.join(true_res))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
