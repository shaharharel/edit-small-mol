#!/usr/bin/env python
"""Build PocketPair-literature: the same SFT corpus shape as the 21k, from literature triplets.

WHAT MAKES THIS DIFFERENT FROM THE 21k, and why both are worth having.

The 21k corpus is a chemist's RECONSTRUCTION: given a matched pair and its potency delta, a
labeller writes the reason the edit was probably made. Here the reason is the author's own, pulled
from the paper, and 64% of the episodes are `design_reason` -- stated before the result was known
rather than rationalised after it. That is the signal the 21k structurally cannot contain.

TWO CORPORA, because they answer different questions:

  9k   every within-assay triplet whose input molecule has a cofolded pocket. 58.8% of these edits
       did NOT improve potency -- they are the edits a chemist made and explained, including the
       ones that failed. This is the honest distribution and the novel part of the dataset.
  5k   the potency-ordered subset, where the analogue is the more potent compound. Same shape as
       the 21k by construction, so a head-to-head against chemdfm-21k measures the LABEL SOURCE
       rather than the task.

THE PROMPT IS THE 21k's PROMPT, byte for byte in structure: the same instruction, the same TARGET
and INPUT SMILES lines, the same contact table with its "NOTHING WITHIN 4.0 A" completeness line.
A model trained here must be comparable to one trained there, and a prompt that differs in wording
would confound the comparison with a formatting change.

    python experiments/covalentformer/build_pocketpair_literature.py --out data/pocketpair_lit
"""
from __future__ import annotations

import argparse
import collections
import glob
import importlib.util
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    # THE RETARGETED SET. The first build keyed on the document's modal target, which for a paper
    # whose main readout is a whole-animal or ADMET assay is an ORGANISM or a bucket, not a
    # protein: 61.9% of triplets carried the wrong target, so their TARGET line and their contact
    # table described a different protein entirely.
    ap.add_argument('--triplets', default='data/lit_triplets/lit_triplets_retargeted.jsonl')
    ap.add_argument('--single-protein-only', action='store_true', default=True,
                    help='a pocket can only be built for a SINGLE PROTEIN target')
    ap.add_argument('--out', default='data/pocketpair_lit')
    ap.add_argument('--val-frac', type=float, default=0.05)
    ap.add_argument('--val-docs', dest='val_docs', default=None,
                    help='file of doc_ids, one per line, to use as the validation papers instead '
                         'of a fresh shuffle. REQUIRED when a rebuild has to stay comparable with '
                         'an earlier one: the split is by paper, and a reshuffle moved 32 of the '
                         '34 common-eval papers into the training half, which would have made '
                         'the new arm look better for the only reason that matters least.')
    ap.add_argument('--seed', type=int, default=20261116)
    # ---- v2 FLAGS. All default OFF, so the published v1 corpora stay reproducible from this
    # same script. Each one answers a defect the QA round measured, and each is listed with the
    # measurement that justifies it.
    ap.add_argument('--table-radius', dest='table_radius', type=float, default=4.0,
                    help='the per-atom contact table cutoff. 4.0 is what every published arm was '
                         'built with; 5.0 is the measured improvement and should be the default '
                         'for new builds. Of the residue mentions in literature rationales that '
                         'are correct and within 5 A, 61.7%% are already in the 4 A table, 22.1%% '
                         'sit in the 4-5 A band this cutoff decides, and 16.2%% are inside 4 A but '
                         'invisible to a table that lists one partner per LIGAND atom. Counting '
                         'residues, widening buys little (11.5 -> 12.1); counting what chemists '
                         'actually cite, it buys more than the per-residue block does.')
    ap.add_argument('--residue-block-A', dest='residue_block_A', type=float, default=0.0,
                    help='append a line naming EVERY residue within this many angstroms of any '
                         'ligand atom. The per-atom table lists only the NEAREST protein atom '
                         'per ligand atom, which silently drops ~29%% of the real sub-4 A '
                         'contacts (11.8 residues shown where 16.5 are in range). 5.0 lifts the '
                         'share of cited residues the prompt can support from 24%% to 37%%; 8.0 '
                         'adds 6 more points while tripling the table, at which point "in the '
                         'table" stops discriminating. Use 5.0.')
    ap.add_argument('--drop-prescriptive', dest='drop_prescriptive', action='store_true',
                    help='drop rows whose reason opens Avoid/Retain/Keep/Preserve/Prefer. A '
                         'conservation instruction describes the INPUT, and the pair is only '
                         'drawn when the edit touches the named feature -- so the analogue is '
                         'usually the very thing the sentence forbids. Measured on 60 such rows: '
                         '46.7%% [33.7-60.0] are inversions. This regex catches 92.9%% of them '
                         'at 83.9%% precision and costs 14.7%% of the 9k.')
    ap.add_argument('--max-heavy', dest='max_heavy', type=int, default=0,
                    help='drop inputs above this many heavy atoms. Peptides of 150-220 atoms get '
                         'pocket tables covering only 36-55%% of themselves.')
    ap.add_argument('--drop-multifragment', dest='drop_multifragment', action='store_true',
                    help='drop rows whose input or analogue SMILES has a counterion or solvate')
    ap.add_argument('--pose-glob', dest='pose_glob', action='append', default=None,
                    help='extra glob(s), relative to the repo root, matching cofold cif files '
                         'named <molecule>__<target>_model_0.cif. The v6 campaign writes to '
                         'data/lit_cofold_backup/<machine>_<run>/chunk_*/boltz_results_*/'
                         'predictions/*/ which is one directory shallower than the original '
                         'data/complexes layout, so without this the builder silently finds zero '
                         'poses and every row is dropped as "no cofold" -- a clean zero, not an '
                         'error. Repeatable; the built-in data/complexes glob is always included.')
    ap.add_argument('--max-per-prompt-reason', dest='max_per_prompt_reason', type=int, default=0,
                    help='cap rows sharing BOTH prompt and reason. 66.9%% of the 9k sits in such '
                         'a group (worst case 44 different answers to one identical question), '
                         'which puts a 1.495-nat floor under the loss no model can cross.')
    a = ap.parse_args()

    import numpy as np
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    w3 = load(os.path.join(HERE, 'build_w3_pocket_prompts.py'), 'w3pp')
    ev4 = load(os.path.join(HERE, 'v6', 'evidence_v4.py'), 'ev4')

    rows = [json.loads(l) for l in open(a.triplets)]
    print('within-assay triplets: %d' % len(rows))

    # canonical SMILES -> a cif path, over every cofold we hold
    import csv
    byid = collections.defaultdict(list)
    for p in glob.glob(os.path.join(ROOT, 'data/complexes/*/*/*/*/predictions/*/*_model_0.cif')):
        byid[os.path.basename(p)[:-len('_model_0.cif')].split('__')[0]].append(p)
    cache = {}

    def canon(s):
        if s not in cache:
            m = Chem.MolFromSmiles(s or '')
            cache[s] = Chem.MolToSmiles(m) if m else None
        return cache[s]

    # KEYED ON (molecule, target). Keying on the molecule alone attached a cofold of the right
    # compound against the WRONG protein to 73 of 100 review cards, and would do the same to a
    # training prompt -- a contact table from a different protein is worse than none.
    pose = {}
    # A PRECOMPUTED INDEX beats globbing. Three separate attempts at pose globs silently indexed
    # 19,272 of the 25,042 available poses -- a fixed-depth pattern misses dirs at other depths,
    # and a '**' pattern without recursive=True matches nothing at all. Both failures are silent:
    # the rows just vanish into "no cofold". `find` has no depth assumptions, so build the index
    # once and pass it in.
    _pi = os.path.join(ROOT, 'data/pose_index.json')
    if os.path.exists(_pi):
        for _k, _v in json.load(open(_pi)).items():
            if '__' in _k:
                _a, _b = _k.split('__', 1)
                pose.setdefault((_a, _b), _v)
        print('pose index loaded: %d (molecule,target) keys' % len(pose))
    _globs = ['data/complexes/*/*/*/*/predictions/*/*_model_0.cif'] + list(a.pose_glob or [])
    # recursive=True, because a '**' pattern without it behaves like a single '*' and silently
    # matches nothing. That indexed 19,272 of 25,042 available poses and dropped 3,289 rows as
    # "no cofold" whose cofolds we actually hold -- the third time this exact trap has cost rows.
    for _g in _globs:
        for p_ in glob.glob(os.path.join(ROOT, _g), recursive=True):
            job = os.path.basename(p_)[:-len('_model_0.cif')]
            if '__' in job:
                anchor_id, tgt_id = job.split('__', 1)
                pose.setdefault((anchor_id, tgt_id), p_)
    import sqlite3 as _sq
    _db = os.path.join(ROOT, 'data/chembl_db/chembl/36/chembl_36.db')
    idmap = {}
    if os.path.exists(_db):
        _con = _sq.connect(_db)
        _want = sorted({r['input_smiles'] for r in rows})
        for i in range(0, len(_want), 900):
            c = _want[i:i+900]
            for smi, cid in _con.execute(
                    'SELECT cs.canonical_smiles, md.chembl_id FROM compound_structures cs '
                    'JOIN molecule_dictionary md USING (molregno) '
                    'WHERE cs.canonical_smiles IN (%s)' % ','.join('?'*len(c)), c):
                idmap.setdefault(smi, cid)
    print('(molecule, target) poses indexed: %d | molecule ids: %d' % (len(pose), len(idmap)))

    # target names, so the TARGET line matches the 21k's
    names = {}
    db = os.path.join(ROOT, 'data/chembl_db/chembl/36/chembl_36.db')
    if os.path.exists(db):
        import sqlite3
        con = sqlite3.connect(db)
        for cid, nm in con.execute('SELECT chembl_id, pref_name FROM target_dictionary'):
            if nm:
                names[cid] = nm
        con.close()

    import re as _re
    PRESCRIPTIVE = _re.compile(r'^\s*(Avoid|Retain|Keep|Preserve|Prefer)\b', _re.I)
    KEEPS_BUILDING = _re.compile(r'\band (add|vary|test)\b', _re.I)

    tally = collections.Counter()
    built, table_cache = [], {}
    for r in rows:
        if a.single_protein_only and r.get('target_type') != 'SINGLE PROTEIN':
            tally['target is not a single protein'] += 1
            continue
        reason_text = ' '.join((r.get('reason') or '').split())
        if a.drop_prescriptive and PRESCRIPTIVE.match(reason_text) \
                and not KEEPS_BUILDING.search(reason_text):
            tally['reason forbids what the analogue does'] += 1
            continue
        if a.drop_multifragment and ('.' in (r['input_smiles'] or '')
                                     or '.' in (r['analogue_smiles'] or '')):
            tally['counterion or solvate in a SMILES'] += 1
            continue
        if a.max_heavy:
            _m = Chem.MolFromSmiles(r['input_smiles'] or '')
            if _m is None or _m.GetNumHeavyAtoms() > a.max_heavy:
                tally['input too large to be a hit-to-lead start'] += 1
                continue
        # PREFER THE ID THE TRIPLET CARRIES. The SMILES->ChEMBL lookup below matches ChEMBL's
        # canonical_smiles as a STRING, so a triplet whose SMILES was round-tripped through RDKit
        # (as the v6 resolver's are) can miss its own compound and be dropped as "no cofold".
        # The v6 triplets are resolved FROM compound_records, so they already know the id.
        _mid = r.get('input_chembl_id') or idmap.get(r['input_smiles'])
        cif = pose.get((_mid, r.get('target_chembl_id')))
        if not cif:
            tally['no cofold of this molecule against this target'] += 1
            continue
        key = (cif, r['input_smiles'])
        if key not in table_cache:
            try:
                prot, lig = w3.read_cofold(cif)
            except Exception:
                table_cache[key] = None
                prot = None
            if prot:
                lines, missing = [], []
                for L in lig:
                    best, bd = w3.nearest(L, prot)
                    if best is None or bd > a.table_radius:
                        missing.append(L['name'])
                        continue
                    typ, ang = ev4.type_contact(L['el'], best, bd)
                    lines.append('%-5s %-2s %-15s %-6s %5.2f  %4s | %s'
                                 % (L['name'], L['el'],
                                    '%s%s.%s' % (best['res'], best['rn'], best['name']),
                                    best['chain'], bd, ang if ang is not None else '-', typ))
                # THE RESIDUE BLOCK. The per-atom table answers "what does this atom touch", and
                # a reason that names a residue is answering "what is in this pocket" -- a
                # question the table cannot be read backwards to answer, because one residue
                # close to three ligand atoms appears at most once and only where it happens to
                # be the nearest. Listing residues with their closest approach costs one line.
                block = ''
                if a.residue_block_A > 0:
                    near = {}
                    for p in prot:
                        pk = (p['res'], p['rn'])
                        x, y, z = p['xyz']
                        d = min(((x - L['xyz'][0]) ** 2 + (y - L['xyz'][1]) ** 2
                                 + (z - L['xyz'][2]) ** 2) ** 0.5 for L in lig)
                        if d <= a.residue_block_A and (pk not in near or d < near[pk]):
                            near[pk] = d
                    if near:
                        block = ('POCKET RESIDUES WITHIN %.1f A of any ligand atom, with closest '
                                 'approach:\n%s\n'
                                 % (a.residue_block_A,
                                    ', '.join('%s%s %.1f' % (k[0], k[1], v) for k, v in
                                              sorted(near.items(), key=lambda kv: kv[1]))))
                table_cache[key] = (lines, missing, block) if lines else None
            else:
                table_cache[key] = None
        tc = table_cache[key]
        if not tc:
            tally['pose unreadable or no contacts'] += 1
            continue
        lines, missing, block = tc
        tgt = r.get('target_chembl_id')
        tname = r.get('target_name') or names.get(tgt, tgt)
        prompt = (
            '### Instruction:\n'
            'You are a medicinal chemist. Given a target, an input ligand and the measured '
            'contacts that ligand makes in the binding site, propose one analogue and give the '
            'design reason for it. Answer with the reason, then a line beginning "SMILES: " and '
            'nothing else.\n\n'
            '### Input:\n'
            'TARGET: %s\n'
            'INPUT SMILES: %s\n\n'
            'MEASURED POCKET CONTACTS of the input ligand, one row per heavy atom '
            '(nearest protein atom within %.1f A):\n'
            'atom  el faces           chain  dist   ang | interaction\n'
            '%s\n' % (tname, r['input_smiles'], a.table_radius, '\n'.join(lines)))
        if missing:
            prompt += ('NOTHING WITHIN %.1f A (listed, so the table is complete): %s\n'
                       % (a.table_radius, ', '.join(missing)))
        prompt += block
        prompt += '\n### Response:\n'
        reason = ' '.join((r['reason'] or '').split())
        built.append({
            'pair': '%s::%s->%s' % (r['doc_id'], r['label_a'], r['label_b']),
            'task_id': '%s::%s->%s' % (r['doc_id'], r['label_a'], r['label_b']),
            'doc_id': r['doc_id'], 'target_chembl_id': tgt, 'target': tname,
            'target_type': r.get('target_type'),
            'input_smiles': r['input_smiles'], 'analogue_smiles': r['analogue_smiles'],
            'sentence': reason, 'completion': '%s\nSMILES: %s' % (reason, r['analogue_smiles']),
            'prompt': prompt, 'arm': 'pocket',
            'intent_class': r.get('intent_class'),
            'potency_gain_log': r.get('delta_p'), 'assay_id': r.get('assay_id'),
            'std_type': r.get('std_type'), 'source': 'lit_v53',
        })
        tally['built'] += 1

    # THE DEGENERACY CAP, applied last so it sees the rows that survived every other filter.
    # Kept deterministic by sorting on task_id rather than shuffling: a corpus that changes
    # between builds cannot be compared with one trained yesterday.
    if a.max_per_prompt_reason:
        seen, capped = collections.Counter(), []
        for b in sorted(built, key=lambda x: x['task_id']):
            k = (b['prompt'], b['sentence'])
            if seen[k] >= a.max_per_prompt_reason:
                tally['same question already answered %d ways' % a.max_per_prompt_reason] += 1
                continue
            seen[k] += 1
            capped.append(b)
        built = capped

    print()
    for k, v in tally.most_common():
        print('  %-44s %6d' % (k, v))

    # SPLIT BY PAPER, not by row. Several triplets of one paper share a reason verbatim, so a row
    # split would put the same sentence in train and val and read as generalisation.
    rng = random.Random(a.seed)
    # key=str, because a merged triplet file can carry doc_id as int from one round and str from
    # another, and a bare sorted() over the mixed set raises TypeError -- AFTER the 45-minute
    # prompt loop has already run and before anything is written.
    docs = sorted({b['doc_id'] for b in built}, key=str)
    if a.val_docs:
        # doc_id is an int in the triplets and a string in a text file, and a set of strings
        # intersected with a set of ints is silently empty -- which pinned ZERO val papers and
        # produced a corpus with no validation split at all. Match on the string form of both.
        want = {l.strip() for l in open(a.val_docs) if l.strip()}
        val = {d for d in docs if str(d) in want}
        missing = len(want) - len(val)
        print('\nval papers pinned from %s: %d given, %d survive this build\'s filters'
              % (a.val_docs, len(want), len(val)))
    else:
        rng.shuffle(docs)
        n_val = max(1, int(len(docs) * a.val_frac))
        val = set(docs[:n_val])
    for b in built:
        b['split'] = 'val' if b['doc_id'] in val else 'train'

    out = os.path.join(ROOT, a.out)
    os.makedirs(out, exist_ok=True)
    full = [b for b in built]
    pot = [b for b in built if (b['potency_gain_log'] or 0) > 0]
    for name, rs in (('sft_pocket_9k.jsonl', full), ('sft_pocket_5k_potency.jsonl', pot)):
        with open(os.path.join(out, name), 'w') as fh:
            for b in rs:
                fh.write(json.dumps(b) + '\n')
        tr = sum(1 for b in rs if b['split'] == 'train')
        print('\n%-28s %6d rows (train %d / val %d) over %d papers, %d targets'
              % (name, len(rs), tr, len(rs) - tr, len({b['doc_id'] for b in rs}),
                 len({b['target_chembl_id'] for b in rs})))
        print('  design_reason %d | post_hoc %d'
              % (sum(1 for b in rs if b['intent_class'] == 'design_reason'),
                 sum(1 for b in rs if b['intent_class'] == 'post_hoc_explanation')))
    json.dump({'val_docs': sorted(val), 'seed': a.seed, 'val_frac': a.val_frac},
              open(os.path.join(out, 'MANIFEST.json'), 'w'), indent=1)
    print('\nwrote %s' % out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
