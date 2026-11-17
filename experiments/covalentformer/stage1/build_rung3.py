#!/usr/bin/env python
"""Rung 3 of the LLM ladder: the 2,360 real complexes, pocket-conditioned, SITE PREDICTED.

THE CONSTRAINT THAT SHAPES THIS FILE. The plan says rung 3 is "pocket-conditioned, site
PREDICTED not conditioned". The 63-d reaction vector CANNOT be handed to the model, because
its nucleophile one-hot sits at rxn[6:15] (pre) and rxn[27:36] (post) -- feeding it would hand
over the exact answer the model is supposed to infer. Verified on a real row: rxn[6:15] decodes
to SER for the first train complex. So the prompt carries the HIT and the POCKET only, and the
response carries BOTH the predicted reacting residue AND the analogue.

WHY THE POCKET IS SAFE TO GIVE. The 56-d pocket vector is built from residue CLASSES
(hydrophobic / aromatic / charged / polar) in 4 lateral quadrants x 3 shells, plus 4 free depths
and 4 signed-z buriedness fractions. It never names a residue, and the extractor excludes atoms
inside 2.6 A of the electrophile, so the reacting side chain itself is not in the description.

WHY IT IS RENDERED AS TEXT. A language model reads structured prose better than 56 raw floats,
and the numbers here are counts and distances with physical meaning. The rendering is lossy by
design -- it keeps what the u_y gate says is real (lateral direction, free depth) and does not
pretend the axial detail is trustworthy: G3-uy measured u_y at +0.1048 against a 0.15 gate with
u_z at +0.0028, i.e. the z direction is noise.
"""
from __future__ import annotations
import os, sys, re, json, argparse, collections

NUC = ['CYS', 'SER', 'THR', 'TYR', 'LYS', 'ASP', 'GLU', 'HIS', 'SEC']
ELEM = ['C', 'B', 'P', 'S', 'N', 'SE']
QUAD = ['-x-y', '+x-y', '-x+y', '+x+y']
SHELL = ['<4A', '4-7A', '7-10A']
RCLASS = ['hydrophobic', 'aromatic', 'charged', 'polar']
OP_TEXT = {
    'GROW': 'grow the substituent', 'TRIM': 'trim the substituent',
    'LINK_EXTEND': 'lengthen the linker', 'LINK_SHORTEN': 'shorten the linker',
    'REPLACE': 'replace a group', 'NONE': 'make no size change',
}


def render_pocket_short(p):
    """COMPACT rendering -- the pre-registered alternative to the verbose one.

    Keeps only what the gate says is real: lateral quadrant bias and free depth. G3-uy measures
    u_y at +0.1048 (below the 0.15 gate but the only direction above null) and u_z at +0.0028,
    i.e. the axial detail is noise. The verbose rendering spends ~500 tokens dressing that noise
    up as prose; this spends ~40 on the part that survived a descriptor null."""
    occ, near, zsg = p[:48], p[48:52], p[52:56]
    cells = []
    for q in range(4):
        tot = sum(occ[q * 12:(q + 1) * 12])
        cells.append('%s: %d contacts, wall %.1f A, %.0f%% attack-side'
                     % (QUAD[q], int(tot), near[q], 100.0 * zsg[q]))
    return '  ' + '; '.join(cells)


def render_pocket(p):
    """56-d -> compact prose. 48 occupancy cells + 4 free depths + 4 buriedness fractions."""
    occ, near, zsg = p[:48], p[48:52], p[52:56]
    lines = []
    for q in range(4):
        parts = []
        for s in range(3):
            for c in range(4):
                v = occ[q * 12 + s * 4 + c]
                if v > 0:
                    parts.append('%d %s at %s' % (int(v), RCLASS[c], SHELL[s]))
        depth = near[q]
        bur = zsg[q]
        lines.append('  quadrant %s: %s; nearest wall %.1f A; %.0f%% of contacts on the '
                     'attack side' % (QUAD[q], '; '.join(parts) if parts else 'open',
                                      depth, 100.0 * bur))
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/covrxn_clean2')
    ap.add_argument('--out-dir', default='data/ladder')
    ap.add_argument('--short-pocket', action='store_true')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    missing = []
    for split in ('train', 'valid', 'test', 'mpro'):
        src = os.path.join(a.data, '%s.jsonl' % split)
        if not os.path.exists(src):
            # LOUD, not silent. This `continue` is why rung3_mpro.jsonl never existed: the build
            # ran on a host where data/covrxn_clean2 was absent, and a MISSING FOLD -- 1895 rows,
            # 39% of the corpus, and by standing rule always its own fold -- produced no output
            # and no warning. The ladder was evaluated on test only for the whole build.
            print('  WARNING: fold %r SKIPPED, no source at %s' % (split, src))
            missing.append(split)
            continue
        out = os.path.join(a.out_dir, 'rung3%s_%s.jsonl' % (a.tag, split))
        n = 0
        nuc_dist = collections.Counter()
        leaked = 0
        with open(out, 'w') as fo:
            for l in open(src):
                r = json.loads(l)
                pre = r['rxn'][:21]
                nb = pre[6:15]
                nuc = NUC[nb.index(max(nb))] if max(nb) > 0 else None
                eb = pre[:6]
                elem = ELEM[eb.index(max(eb))] if max(eb) > 0 else 'C'
                if nuc is None:
                    continue
                prompt = (
                    'Covalent hit-to-lead. The hit below binds covalently through a %s '
                    'electrophile. You are given the binding pocket around the reaction centre, '
                    'described in the reaction frame (+z is the attack direction).\n\n'
                    'Hit: %s\n\nPocket:\n%s\n\n'
                    'Task: %s. State which protein residue the warhead reacts with, then give '
                    'the analogue.' % (elem, r['hit'], (render_pocket_short if a.short_pocket else render_pocket)(r['pocket']),
                                       OP_TEXT.get(r['op'], 'edit the molecule')))
                # SITE-LEAK GUARD, WORD-BOUNDED. A naive substring test rejected 455 train rows
                # (19.3%) -- every single one a THR, because 'THR' is inside the word "through"
                # in my own prompt ("binds covalently through a C electrophile"). That silently
                # erased the entire THR population, 9.3% of the real complexes, while looking
                # like a leak guard doing its job. The residue code must match as a TOKEN.
                if re.search(r'\b%s\b' % nuc, prompt.upper()):
                    leaked += 1
                    continue
                fo.write(json.dumps({
                    'instruction': prompt,
                    'output': 'Residue: %s\nAnalogue: %s' % (nuc, r['analogue']),
                    'nucleophile': nuc, 'op': r['op'], 'protein': r.get('protein'),
                    'hit': r['hit'], 'analogue': r['analogue']}) + '\n')
                n += 1
                nuc_dist[nuc] += 1
        print('%-6s %5d rows -> %s' % (split, n, out))
        print('        site-leak rejects: %d | nucleophiles: %s'
              % (leaked, dict(nuc_dist.most_common())))


if __name__ == '__main__':
    main()
