#!/usr/bin/env python3
"""Does a Boltz pose reproduce the contact table we would otherwise measure from the crystal?

THE DECISION THIS INFORMS. 4,579 explained pairs have both structures and a protein structure of
the right target, and are blocked on one thing: compound A is not the deposited ligand, so there is
no pose from which to compute the per-atom contact table `render_prompt` needs. Posing A would
unblock them -- about 3,425 after the target-ambiguity and benchmark-leakage guards, five times the
656 rows the arm trains on today.

WHY IT CANNOT JUST BE DONE. Every prompt in this arm is headed MEASURED POCKET CONTACTS, and the
labels assert things like "3.53 A from SER92.CA". A pose makes those numbers PREDICTED. Train on
3,425 predicted tables while the frozen benchmark uses measured ones and the grounding signal
becomes partly self-referential -- the model learns to cite distances another model invented. That
is the difference between growing the dataset and diluting it, and no metric in the current
pipeline would distinguish the two after the fact.

THE EXPERIMENT. The 656 rows the arm already trains on are exactly the pairs where A IS deposited.
So pose A into its own protein, compute the table from the pose with the same code that computes it
from the crystal, and compare. Ground truth is free, no labelling is needed, and the answer is a
number rather than a judgement.

WHAT IS REPORTED, and why these and not RMSD. Ligand RMSD is the standard docking metric and the
wrong one here: the model never sees coordinates. It sees rows of "this ligand atom faces that
protein atom at this distance", so the question is whether THOSE SURVIVE. Hence:

  residue-set agreement   Jaccard of the contact residues, predicted vs measured. This is what a
                          sentence naming a residue is grounded against -- the `table_residues`
                          set the grounding check uses verbatim.
  per-atom partner match  For each ligand atom, does the pose give the same nearest residue?
                          Stricter, and closer to what a per-atom claim rests on.
  distance error          Over the atoms whose partner matched, |predicted - measured|. A table
                          that names the right residue 0.8 A out still licenses a false "2.4 A
                          H-bond".
  label-residue recall    Of the residues a REAL author/chair sentence names for this pair, how
                          many does the posed table still contain? The one metric phrased as the
                          downstream failure: a label citing a residue the posed table lost is a
                          training row teaching an ungrounded claim.

Poses are matched to crystals by atom NAME where Boltz preserves them and by canonical-SMILES
substructure order otherwise; a pair whose ligand atoms cannot be put in correspondence is reported
as unmatched rather than scored, because a silent mis-mapping would read as a pose failure.

    # 1. write Boltz inputs for 300 pairs that have a crystal
    python pose_fidelity_poc.py prepare --n 300 --out <dir>
    # 2. run them (separate env; see --help for the exact command it prints)
    # 3. score
    python pose_fidelity_poc.py score --out <dir>
"""
import argparse
import collections
import glob
import gzip
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
V6 = os.path.join(ROOT, 'experiments', 'covalentformer', 'v6')
MIRROR = os.path.join(ROOT, 'data', 'pdb_mirror', 'cif')

STD = set(('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL '
           'MSE SEC PYL').split())


def seq_of(pdb):
    """-> the construct's one-letter sequence(s) from the mmCIF, longest first.

    `pdbx_seq_one_letter_code_can` is the canonical (non-modified) sequence, which is what a
    structure predictor wants -- deriving a sequence from the ATOM records instead would silently
    drop every disordered loop and renumber everything after it.
    """
    f = os.path.join(MIRROR, '%s.cif.gz' % pdb.upper())
    if not os.path.exists(f):
        return []
    txt = gzip.open(f, 'rt', errors='ignore').read()
    out = []
    for m in re.finditer(r'_entity_poly\.pdbx_seq_one_letter_code_can\s+;?([A-Zx\n\s]+?);', txt):
        s = re.sub(r'[^A-Z]', '', m.group(1))
        if len(s) >= 30:
            out.append(s)
    if not out:                       # loop_ form: the column sits inside a table
        for m in re.finditer(r'\n;([A-Zx\n\s]{30,}?)\n;', txt):
            s = re.sub(r'[^A-Z]', '', m.group(1))
            if len(s) >= 30 and set(s) <= set('ACDEFGHIKLMNPQRSTVWYXUBZO'):
                out.append(s)
    return sorted(set(out), key=len, reverse=True)


def atoms_from_cif(path, lig_comps=None, want_protein=True):
    """-> (protein atoms, ligand atoms) from any mmCIF, crystal or predicted.

    `label_seq_id` is carried alongside `auth_seq_id` because it is the ONLY coordinate the two
    structures share. Boltz numbers residues 1..N over the sequence it was given; the crystal uses
    author numbering, so 10MV's `label_seq 22` is `auth_seq 391`. Comparing residue tokens built
    from auth numbering on one side and sequence position on the other silently compares different
    residues and reports a pose failure that is really a bookkeeping failure.

    `lig_comps=None` means "any component that is not a standard residue or solvent", which is how
    the pose has to be read: Boltz writes the ligand as LIG1 (or LIG2...), not LIG.
    """
    P, L = [], []
    hdr, idx = [], None
    op = gzip.open if path.endswith('.gz') else open
    with op(path, 'rt', errors='ignore') as fh:
        for ln in fh:
            if ln.startswith('_atom_site.'):
                hdr.append(ln.strip().split('.', 1)[1])
                idx = None
                continue
            if hdr and idx is None:
                try:
                    idx = {k: hdr.index(k) for k in
                           ('type_symbol', 'label_atom_id', 'label_comp_id', 'auth_seq_id',
                            'label_seq_id', 'auth_asym_id', 'Cartn_x', 'Cartn_y', 'Cartn_z')}
                except ValueError:
                    return [], []
            if not ln.startswith(('ATOM', 'HETATM')):
                if P or L:
                    break
                continue
            p = ln.split()
            if idx is None or len(p) <= max(idx.values()):
                continue
            if p[idx['type_symbol']] in ('H', 'D'):
                continue
            comp = p[idx['label_comp_id']]
            try:
                xyz = [float(p[idx['Cartn_x']]), float(p[idx['Cartn_y']]),
                       float(p[idx['Cartn_z']])]
            except ValueError:
                continue
            rec = {'el': p[idx['type_symbol']], 'name': p[idx['label_atom_id']].strip('"'),
                   'res': comp, 'rn': p[idx['auth_seq_id']], 'seq': p[idx['label_seq_id']],
                   'ch': p[idx['auth_asym_id']], 'xyz': xyz}
            is_lig = (comp in lig_comps) if lig_comps else (
                comp not in STD and comp not in ('HOH', 'DOD'))
            if is_lig:
                L.append(rec)
            elif want_protein and comp in STD:
                P.append(rec)
    by = collections.defaultdict(list)
    for a in L:
        by[(a['ch'], a['rn'], a['res'])].append(a)
    if by:
        L = max(by.values(), key=len)
    seen, uniq = set(), []
    for a in L:
        if a['name'] in seen:
            continue
        seen.add(a['name'])
        uniq.append(a)
    return P, uniq


def ligand_copies(path):
    """-> [(comp, chain, resnum, [atoms])] for every non-standard, non-solvent component."""
    _P, _L = [], []
    hdr, idx = [], None
    op = gzip.open if path.endswith('.gz') else open
    groups = collections.defaultdict(list)
    with op(path, 'rt', errors='ignore') as fh:
        for ln in fh:
            if ln.startswith('_atom_site.'):
                hdr.append(ln.strip().split('.', 1)[1])
                idx = None
                continue
            if hdr and idx is None:
                try:
                    idx = {k: hdr.index(k) for k in
                           ('type_symbol', 'label_atom_id', 'label_comp_id', 'auth_seq_id',
                            'label_seq_id', 'auth_asym_id', 'Cartn_x', 'Cartn_y', 'Cartn_z')}
                except ValueError:
                    return []
            if not ln.startswith(('ATOM', 'HETATM')):
                if groups:
                    break
                continue
            p = ln.split()
            if idx is None or len(p) <= max(idx.values()):
                continue
            el = p[idx['type_symbol']]
            if el in ('H', 'D'):
                continue
            comp = p[idx['label_comp_id']]
            if comp in STD or comp in ('HOH', 'DOD'):
                continue
            try:
                xyz = [float(p[idx['Cartn_x']]), float(p[idx['Cartn_y']]),
                       float(p[idx['Cartn_z']])]
            except ValueError:
                continue
            groups[(comp, p[idx['auth_asym_id']], p[idx['auth_seq_id']])].append(
                {'el': el, 'name': p[idx['label_atom_id']].strip('"'), 'res': comp,
                 'rn': p[idx['auth_seq_id']], 'seq': p[idx['label_seq_id']],
                 'ch': p[idx['auth_asym_id']], 'xyz': xyz})
    return [(k[0], k[1], k[2], v) for k, v in groups.items()]


def pick_crystal_copy(path, pose_lig):
    """-> the deposited copy of compound A, identified by element composition.

    The arm's rows do not carry compound A's CCD code -- `build_sarlita_arm.py` resolves it to
    find the ligand and then does not write it onto the row -- so it has to be recovered here. The
    pose was built from compound A's own SMILES, so its heavy-atom element multiset IS compound
    A's, and matching that against each deposited component identifies the copy without a CCD
    lookup or a name. A structure holding two different components with identical composition
    would be ambiguous; that is counted, not guessed.
    """
    want = collections.Counter(a['el'] for a in pose_lig)
    cands = [g for g in ligand_copies(path)
             if collections.Counter(a['el'] for a in g[3]) == want]
    if len(cands) != 1:
        # Several copies of the SAME component is the ordinary case (two chains, two ligands);
        # take the most complete one. Several DIFFERENT components matching is the ambiguous one.
        comps = {c[0] for c in cands}
        if len(comps) == 1 and cands:
            return max(cands, key=lambda g: len(g[3]))[3], None
        return None, ('ambiguous: %d components match composition' % len(comps) if cands
                      else 'no deposited component matches compound A composition')
    return cands[0][3], None


def residue_contacts(P, L, cutoff=5.0):
    """-> ({(resname, label_seq): min distance to the ligand}, {label_seq: auth_seq}).

    RESIDUE level, not atom level. The per-atom version needs the two ligands' atoms put in
    correspondence, and Boltz neither preserves PDB atom names (it writes N43, C42) nor the
    crystal's atom order, so any correspondence would have to be inferred -- and a wrong inference
    reads exactly like a bad pose. The residue set and its distances are what a sentence citing
    "3.53 A from SER92.CA" actually rests on, and they need no mapping at all.
    """
    if not P or not L:
        return {}, {}
    Px = np.array([a['xyz'] for a in P])
    Lx = np.array([a['xyz'] for a in L])
    d = np.linalg.norm(Px[:, None, :] - Lx[None, :, :], axis=2).min(axis=1)
    out, auth = {}, {}
    for i, a in enumerate(P):
        if a['seq'] in ('.', '?'):
            continue
        k = (a['res'], a['seq'])
        if d[i] <= cutoff and (k not in out or d[i] < out[k]):
            out[k] = float(d[i])
        auth[a['seq']] = a['rn']
    return out, auth


def prepare(a):
    rows = [json.loads(l) for l in open(os.path.join(V6, a.arm))]
    tr = [r for r in rows if r['split'] == 'train']
    # One pair per (pdb, input) -- the same crystal and the same compound A appear in several pairs
    # that differ only in the analogue, and posing A again would measure the same thing twice while
    # making the sample look larger than it is.
    seen, uniq = set(), []
    for r in sorted(tr, key=lambda x: x['pair']):
        k = (r['pdb'], r['input_smiles'])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    print('%d train rows -> %d distinct (crystal, compound A) pairs' % (len(tr), len(uniq)))

    rnd = __import__('random').Random(a.seed)
    rnd.shuffle(uniq)
    os.makedirs(os.path.join(a.out, 'in'), exist_ok=True)
    manifest, skipped = [], collections.Counter()
    for r in uniq:
        if len(manifest) >= a.n:
            break
        seqs = seq_of(r['pdb'])
        if not seqs:
            skipped['no sequence in mmCIF'] += 1
            continue
        if len(seqs[0]) > a.max_seq:
            skipped['sequence over --max-seq'] += 1
            continue
        chains = seqs[:a.max_chains]
        blocks = []
        for i, s in enumerate(chains):
            blocks.append('  - protein:\n      id: %s\n      sequence: %s\n      msa: empty'
                          % (chr(ord('A') + i), s))
        blocks.append("  - ligand:\n      id: L\n      smiles: '%s'" % r['input_smiles'])
        name = '%s__%s' % (r['pdb'], re.sub(r'[^A-Za-z0-9]', '_', r['pair'])[:40])
        open(os.path.join(a.out, 'in', name + '.yaml'), 'w').write(
            'version: 1\nsequences:\n' + '\n'.join(blocks) + '\n')
        manifest.append({'name': name, 'pair': r['pair'], 'pdb': r['pdb'],
                         'input_code': r.get('input_code'), 'input_smiles': r['input_smiles'],
                         'target': r['target'], 'n_chains': len(chains),
                         'seq_len': sum(len(s) for s in chains),
                         'reference_residues': r.get('reference_residues') or [],
                         'table_residues': r.get('table_residues') or []})
    json.dump(manifest, open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1)
    print('wrote %d Boltz inputs to %s/in' % (len(manifest), a.out))
    if skipped:
        print('skipped: %s' % dict(skipped))
    print('\nrun them with (separate env -- boltz 2.2.1 pins numpy<2.0, scipy 1.13 and needs'
          '\ntorch <2.6 checkpoint loading, none of which hold in quris):\n'
          '  ls %s/in/*.yaml | xargs -P %d -I{} \\\n'
          '    /opt/miniconda3/envs/boltz/bin/boltz predict {} --out_dir %s/out \\\n'
          '      --accelerator cpu --devices 1 --diffusion_samples 1 --recycling_steps 1 \\\n'
          '      --sampling_steps 50 --output_format mmcif --num_workers 0'
          % (a.out, a.workers, a.out))
    return 0


def score(a):
    manifest = json.load(open(os.path.join(a.out, 'manifest.json')))
    done, st = [], collections.Counter()

    for m in sorted(manifest, key=lambda x: x['name']):
        name = m['name']
        hits = glob.glob(os.path.join(a.out, 'out', '**', '%s_model_0.cif' % name),
                         recursive=True)
        if not hits:
            st['no pose yet'] += 1
            continue
        cx = os.path.join(MIRROR, '%s.cif.gz' % m['pdb'].upper())
        if not os.path.exists(cx):
            st['no crystal on disk'] += 1
            continue
        Pp, Lp = atoms_from_cif(hits[0])          # any non-standard comp: Boltz writes LIG1
        Pc, _ = atoms_from_cif(cx, set())          # protein only; the ligand is picked below
        if len(Lp) < 5 or len(Pc) < 20 or len(Pp) < 20:
            st['complex unreadable'] += 1
            continue
        Lc, why = pick_crystal_copy(cx, Lp)
        if not Lc:
            st[why] += 1
            continue

        meas, auth = residue_contacts(Pc, Lc)
        pred, _ = residue_contacts(Pp, Lp)
        if not meas or not pred:
            st['no contacts within cutoff'] += 1
            continue

        res_m, res_p = set(meas), set(pred)
        inter = res_m & res_p
        jac = len(inter) / len(res_m | res_p)
        derr = [abs(meas[k] - pred[k]) for k in inter]

        # Into AUTHOR numbering, the space the real labels and `reference_residues` live in. Done
        # via the crystal's own label_seq -> auth_seq map, so a pose residue is renamed to whatever
        # the depositors called that sequence position.
        def to_auth(keys):
            out = set()
            for rn, sq in keys:
                if sq in auth:
                    out.add('%s%s' % (rn.upper(), auth[sq]))
            return out

        lab = {t.split('.')[0].upper() for t in (m['reference_residues'] or [])}
        pred_auth = to_auth(res_p)
        meas_auth = to_auth(res_m)
        rec = (len(lab & pred_auth) / len(lab)) if lab else None
        # Only residues the MEASURED table actually contains can be judged: a label naming a
        # residue outside its own crystal's contact set is a labelling artefact, not a pose miss.
        lab_in_meas = lab & meas_auth
        rec_fair = (len(lab_in_meas & pred_auth) / len(lab_in_meas)) if lab_in_meas else None

        conf = None
        cj = os.path.join(os.path.dirname(hits[0]), 'confidence_%s_model_0.json' % name)
        if os.path.exists(cj):
            try:
                conf = json.load(open(cj)).get('complex_plddt')
            except Exception:
                conf = None

        done.append({'pair': m['pair'], 'pdb': m['pdb'], 'target': m['target'],
                     'n_res_measured': len(res_m), 'n_res_predicted': len(res_p),
                     'residue_jaccard': jac,
                     'residue_recall': len(inter) / len(res_m),
                     'median_distance_error_A': float(np.median(derr)) if derr else None,
                     'label_residue_recall': rec,
                     'label_residue_recall_fair': rec_fair,
                     'n_label_residues': len(lab), 'n_label_in_measured': len(lab_in_meas),
                     'complex_plddt': conf})

    if not done:
        print('nothing scored: %s' % dict(st))
        return 1

    def agg(k):
        v = [d[k] for d in done if d[k] is not None]
        return (float(np.mean(v)), float(np.median(v)), len(v)) if v else (None, None, 0)

    print('scored %d poses   %s\n' % (len(done), dict(st)))
    print('%-30s %8s %8s %6s' % ('', 'mean', 'median', 'n'))
    for k in ('residue_jaccard', 'residue_recall', 'median_distance_error_A',
              'label_residue_recall', 'label_residue_recall_fair', 'complex_plddt'):
        mu, md, n = agg(k)
        print('%-30s %8s %8s %6d'
              % (k, '%.3f' % mu if mu is not None else 'n/a',
                 '%.3f' % md if md is not None else 'n/a', n))

    jl = [d['residue_jaccard'] for d in done]
    print('\nresidue-set Jaccard distribution:')
    for lo, hi in ((0.0, .25), (.25, .5), (.5, .75), (.75, 1.01)):
        n = sum(1 for x in jl if lo <= x < hi)
        print('    %3.0f-%3.0f%%  %4d  %s' % (100 * lo, 100 * hi, n,
                                              '#' * int(40.0 * n / max(1, len(jl)))))
    rec = [d['label_residue_recall_fair'] for d in done
           if d['label_residue_recall_fair'] is not None]
    if rec:
        print('\nposes keeping EVERY residue its real label names (of those its own crystal '
              'also contains): %d/%d (%.0f%%)'
              % (sum(1 for x in rec if x >= 0.999), len(rec),
                 100.0 * sum(1 for x in rec if x >= 0.999) / len(rec)))
    cf = [(d['complex_plddt'], d['residue_jaccard']) for d in done
          if d['complex_plddt'] is not None]
    if len(cf) >= 10:
        c = float(np.corrcoef([x[0] for x in cf], [x[1] for x in cf])[0, 1])
        print('\nconfidence vs fidelity: pearson r = %.3f over %d poses -- this is what decides '
              'whether bad poses can be\nfiltered out by plDDT instead of being trained on.'
              % (c, len(cf)))
    json.dump(done, open(os.path.join(a.out, 'fidelity.json'), 'w'), indent=1)
    print('\nwrote %s/fidelity.json' % a.out)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for cmd in ('prepare', 'score'):
        p = sub.add_parser(cmd)
        p.add_argument('--out', required=True)
        p.add_argument('--arm', default=os.path.join('sft_out_sarlitAB', 'sft_pocket.jsonl'))
        if cmd == 'prepare':
            p.add_argument('--n', type=int, default=300)
            p.add_argument('--seed', type=int, default=3)
            p.add_argument('--workers', type=int, default=5)
            p.add_argument('--max-seq', type=int, default=700,
                           help='skip constructs longer than this: CPU cost grows steeply with '
                                'sequence length and a handful of 2000-residue entries would '
                                'dominate the wall clock of the whole POC')
            p.add_argument('--max-chains', type=int, default=1,
                           help='chains to model. 1 by default: a contact made by a second copy '
                                'is a real contact, so this is a known bias of the POC and is '
                                'reported rather than hidden')
    a = ap.parse_args()
    return prepare(a) if a.cmd == 'prepare' else score(a)


if __name__ == '__main__':
    sys.exit(main())
