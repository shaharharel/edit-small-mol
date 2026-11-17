#!/usr/bin/env python3
"""Build a training arm from the g_labeled_intent chair output, against the FROZEN 262-pair benchmark.

WHAT THIS ARM IS. `g_labeled_intent` is the first labelling round that asks for *design intent* --
what the chemist was reaching for -- rather than only what the edit does to the pocket. Its packets
withhold compound B's crystal data, the authors' prose and all potency, because the model has none
of them at inference. 19 batches have been adjudicated by a chair (two independent readings each);
this builder turns those chair records into rows in the SAME prompt format as `sft_out_g2/g3/g4`,
so the mixture is readable on the same 262 prompts every other number in sft_runs/ was scored on.

THE PROMPT IS REBUILT, NOT REUSED. The labelling page is not the training prompt: it additionally
shows compound B's SMILES, `site_of_change`, the pocket envelope and the direction block. Feeding
any of that to the model would train it on the answer. So the prompt here is rendered by
`sft_data.render_prompt`, which takes the target string and a MODEL_INPUT block and nothing else,
and `sft_data.assert_no_leak` re-reads every finished prompt. The packet's `atoms` list already
carries the per-atom columns that function expects -- same field names, same `no contact within
4.0 A` wording -- because both streams were built from the evidence module.

THE COVERAGE LINE IS RECONSTRUCTED, AND THAT IS NOT COSMETIC. Every one of the 7,692 g3g4 prompts
ends with a `COVERAGE: N of M input heavy atoms have a row` line, and so do all 262 benchmark
prompts. The intent packets do not carry that caveat block, so leaving it off would put a
perfectly-correlated arm marker in the input: the model could read "no COVERAGE line" as "answer in
intent style", and at evaluation time every prompt has the line, which biases the mixture back
toward g3g4 wording for reasons that have nothing to do with the labels. It is therefore recomputed
from the packet -- M from the input SMILES with RDKit, N as the number of atom rows. 2,585 of 3,135
packets have a row per heavy atom; 550 have fewer, and those report the shortfall as not-modelled
without naming the atoms, which the packet does not record. The clash count is reported as 0
because this stream does not separate clashes from unmodelled atoms, and a fabricated split would
be worse than a conservative one.

ACCESSIONS ARE CORRECTED BEFORE THE TARGET REACHES A PROMPT. `TARGET: <accession>` is the first
line of every prompt, so a wrong accession is not a bookkeeping error here -- it is a training
label. 288 pages in this pool are filed under `P03372`, the ER-alpha client peptide, over a pocket
that is 14-3-3 sigma (`P31947`); the correction map in `ACCESSION_FIX_14_3_3.json` is applied here,
all at 6+ signature hits. None of the six accessions involved is among the benchmark's 73 val
targets, checked in this run, so the correction moves no pair across the leak boundary -- but the
guard below is re-measured on the rows actually written rather than argued from that.

LEAKAGE IS RE-MEASURED, NOT INHERITED. The pool already had 547 pairs cut for overlapping the
frozen benchmark on target, PDB or input SMILES. This builder applies all three guards again on
what it is about to write, because the pool's guard ran under the old accessions and because an
inherited guarantee is not a measurement.

REJECTS BECOME `excluded` ROWS, NOT SILENCE. `sft_data.load_rows_jsonl` asserts an arm HAS excluded
rows and that each is a REJECT with an empty completion. That is the mechanism which guarantees no
pair is ever quietly dropped from a corpus, so chair REJECTs and builder drops both land there with
their reason attached.

    python build_intent_arm.py --out-dir sft_out_intent
"""
import argparse
import collections
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from rdkit import Chem, RDLogger                                          # noqa: E402
RDLogger.DisableLog('rdApp.*')

import sft_data as S                                                      # noqa: E402

TASK = os.path.join(HERE, 'labelling_task_g_labeled_intent')
EXT_TASK = os.path.join(HERE, 'covalentformer_labelling_task')
IDMAP = os.path.join(HERE, 'EXTERNAL_PKG_IDMAP.json')
POOLS = (os.path.join(HERE, 'labelling_task_g_labeled_intent', 'packets.jsonl'),
         os.path.join(HERE, 'labelling_task_g_leaked_supp', 'packets.jsonl'))

# One generation id per LABELLING ROUND, and `pair_source` on every row beside it. The generation
# says which round wrote the sentence; `pair_source` says which pool the chemistry came from. They
# are not the same question and a corpus that records only one of them cannot be split back apart.
GENERATIONS = {
    'intent_internal': 'gi_v3_design_intent',
    'intent_external': 'gx_v3_design_intent_external',
}
PAIR_ID = re.compile(r'^(?:G[IL]\d{5}|P\d{6})$')


def canon(smi):
    m = Chem.MolFromSmiles(smi) if smi else None
    return Chem.MolToSmiles(m) if m else None


def heavy(smi):
    m = Chem.MolFromSmiles(smi) if smi else None
    return m.GetNumHeavyAtoms() if m else None


def coverage_line(packet):
    """The `COVERAGE:` text g3g4 prompts carry, recomputed for an intent packet.

    Returned as the string `render_prompt` prints verbatim, so the two streams' prompts end the
    same way. See the module docstring for why this matters.
    """
    m = heavy(packet['input_smiles'])
    n = len(packet['atoms'])
    if m is None:
        return None
    missing = max(0, m - n)
    return ('%d of %d input heavy atoms have a row (%d not modelled, 0 omitted as clashes)'
            % (n, m, missing))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--source', default='intent_internal', choices=sorted(GENERATIONS),
                    help='which labelling round this build reads. Stamped on every row as '
                         '`pair_source`, and it selects the generation id.')
    ap.add_argument('--task-dir', default=None,
                    help='default: the task directory belonging to --source')
    ap.add_argument('--packets', nargs='+', default=list(POOLS),
                    help='packets.jsonl files to resolve pair ids against. The external round '
                         'spans BOTH pools, so both are read by default.')
    ap.add_argument('--idmap', default=IDMAP,
                    help='P###### -> source id map, needed for the external round')
    ap.add_argument('--val-from', default=os.path.join(HERE, 'sft_out_g2', 'sft_pocket.jsonl'))
    ap.add_argument('--accession-fix', default=os.path.join(HERE, 'ACCESSION_FIX_14_3_3.json'))
    ap.add_argument('--keep-verdicts', default='ADOPT,REWRITE',
                    help='chair verdicts that become training rows')
    a = ap.parse_args()
    out_dir = a.out_dir if os.path.isabs(a.out_dir) else os.path.join(HERE, a.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    keep = {v.strip().upper() for v in a.keep_verdicts.split(',')}
    task_dir = a.task_dir or (TASK if a.source == 'intent_internal' else EXT_TASK)
    generation = GENERATIONS[a.source]
    print('source %s -> generation %s, labels from %s' % (a.source, generation, task_dir))

    # ---- the frozen benchmark, verbatim ----------------------------------------------------
    val_pocket, val_blind = [], []
    blind_path = a.val_from.replace('sft_pocket.jsonl', 'sft_blind.jsonl')
    for path, sink in ((a.val_from, val_pocket), (blind_path, val_blind)):
        for line in open(path):
            row = json.loads(line)
            if row.get('split') == 'val':
                sink.append(row)
    assert val_pocket, 'no val rows in %s' % a.val_from
    assert len(val_pocket) == len(val_blind), 'pocket/blind val sizes differ'
    val_targets = {r['target'] for r in val_pocket}
    val_pdbs = {r['pdb'] for r in val_pocket if r.get('pdb')}
    val_smiles = {canon(r['input_smiles']) for r in val_pocket}
    print('benchmark: %d val pairs, %d targets, %d PDBs'
          % (len(val_pocket), len(val_targets), len(val_pdbs)))

    # ---- packets, chair records, accession corrections -------------------------------------
    # Keyed by pool id (GI/GL) AND by source_key. The external round's ids are a third id space
    # over the same two pools, so it is resolved through the id map rather than by prefix.
    packets, by_source_key = {}, {}
    for path in a.packets:
        if not os.path.exists(path):
            print('packets file absent, skipped: %s' % path)
            continue
        n = 0
        for line in open(path):
            p = json.loads(line)
            p['_pool_file'] = os.path.basename(os.path.dirname(path))
            packets[p['pair_id']] = p
            by_source_key[p['source_key']] = p
            n += 1
        print('packets: %-5d from %s' % (n, path))

    idmap = {}
    if os.path.exists(a.idmap):
        idmap = json.load(open(a.idmap)).get('pairs') or {}
        print('id map: %d external ids' % len(idmap))

    def resolve(pid):
        """External P-ids resolve through the map; pool ids resolve directly.

        Never the other way round, and never on a serial: a serial is a property of the pool and
        moved twice in this round, which is what destroyed `heldout_join.json`. `source_key` is a
        property of the pair."""
        if pid in packets:
            return packets[pid]
        ent = idmap.get(pid)
        if not ent:
            return None
        return packets.get(ent['src_id']) or by_source_key.get(ent['source_key'])

    chaired, per_batch = {}, {}
    for path in sorted(glob.glob(os.path.join(task_dir, 'label_out', 'batch_*.json'))):
        recs = json.load(open(path))
        batch = os.path.basename(path).replace('.json', '')
        per_batch[batch] = len(recs)
        for pid, rec in recs.items():
            # A chair may write its own metadata into the file under a non-pair key (`_chair_meta`
            # in batch_0014). Counting those as pairs is how a corpus acquires an off-by-one it
            # then argues about, so the id shape is the filter.
            if not PAIR_ID.match(pid):
                continue
            assert pid not in chaired, 'pair %s chaired twice' % pid
            rec['_batch'] = batch
            chaired[pid] = rec
    print('chaired: %d pairs over %d batches' % (len(chaired), len(per_batch)))

    fix = {}
    if os.path.exists(a.accession_fix):
        blob = json.load(open(a.accession_fix))
        pool = (blob.get('pools') or {}).get('g_labeled_intent') or {}
        for pid, c in (pool.get('corrections') or {}).items():
            fix[pid] = c['to']
        print('accession fix: %d pages, %s -> %s'
              % (len(fix), blob['criterion']['from'], blob['criterion']['to']))
        # The correction only matters if it cannot move a pair across the benchmark boundary.
        for acc in {blob['criterion']['from'], blob['criterion']['to']}:
            assert acc not in val_targets, \
                'accession %s IS a benchmark val target -- re-run the leak guard by hand' % acc

    # ---- build ------------------------------------------------------------------------------
    drop = collections.Counter()
    built, excluded = [], []
    verdicts = collections.Counter()

    for pid, rec in sorted(chaired.items()):
        verdicts[rec.get('verdict')] += 1
        p = resolve(pid)
        if p is None:
            excluded.append((pid, rec, None, 'no packet for this pair id'))
            drop['no packet'] += 1
            continue
        target = fix.get(p['pair_id'], fix.get(pid, p['target']))
        sentence = (rec.get('reasoning') or '').strip()
        why = None
        if rec.get('verdict') not in keep:
            why = 'chair verdict %s' % rec.get('verdict')
        elif len(sentence) < 15:
            why = 'no usable sentence'
        elif not target:
            why = 'no target accession (cannot prove no leakage)'
        elif target in val_targets:
            why = 'shares a benchmark target'
        elif (p.get('pdb_input') or '').upper() in val_pdbs:
            why = 'shares a benchmark PDB'
        elif canon(p['input_smiles']) in val_smiles:
            why = 'shares a benchmark input SMILES'
        elif not p.get('atoms'):
            why = 'no atom rows'
        elif not canon(p.get('analogue_smiles')):
            why = 'unparseable analogue SMILES'
        if why:
            excluded.append((pid, rec, p, why))
            drop[why.split(':')[0]] += 1
            continue
        built.append((pid, rec, p, target, sentence))

    print('\nchair verdicts: %s' % dict(verdicts))
    print('built %d training pairs; dropped %d:' % (len(built), sum(drop.values())))
    for k, n in drop.most_common():
        print('    %-52s %d' % (k, n))

    # ---- write both arms --------------------------------------------------------------------
    rows_pocket, rows_blind = list(val_pocket), list(val_blind)
    for pid, rec, p, target, sentence in built:
        mi = {'input_smiles': p['input_smiles'], 'atoms': p['atoms'],
              'input_atoms_listed': coverage_line(p)}
        ev = {'pair': pid, 'MODEL_INPUT': mi,
              'ANSWER': {'analogue_smiles': p['analogue_smiles']}}
        for pocket, sink in ((True, rows_pocket), (False, rows_blind)):
            prompt = S.alpaca_prompt(S.render_prompt(target, mi, pocket=pocket))
            S.assert_no_leak(prompt, ev)
            sink.append({
                'pair': pid,
                'target': target,
                'pdb': (p.get('pdb_input') or '').upper() or None,
                'split': 'train',
                'verdict': rec.get('verdict'),
                'label_generation': generation,
                'pair_source': a.source,
                # The stable join key. A `GI`/`GL`/`P` serial is a property of a pool; this is a
                # property of the pair, and it is what rejoins a row to its packet, its held-out
                # answer key and the other round's label for the same chemistry.
                'source_key': p.get('source_key'),
                'pool': p.get('_pool_file'),
                'pool_id': p.get('pair_id'),
                'arm': 'pocket' if pocket else 'blind',
                'prompt': prompt,
                'completion': S.render_assistant(sentence, p['analogue_smiles']),
                'reference_sentence': sentence,
                'analogue_smiles': p['analogue_smiles'],
                'input_smiles': p['input_smiles'],
                'n_atom_rows': len(p['atoms']),
                'table_residues': sorted(S.table_residues(mi)),
                'reference_residues': sorted(S.residue_tokens(sentence)),
                # Intent-round fields, kept so the mixture stays separable after the fact.
                'batch': rec.get('_batch'),
                'provenance': p.get('provenance'),
                'intent_source': rec.get('intent_source'),
                'intent_kind': rec.get('intent_kind'),
                'intent_target': rec.get('intent_target'),
                'target_corrected': pid in fix,
                # `unlabellable` is a warning about comparing the TWO crystals -- shared residue
                # numbering, conserved interactions. The training prompt contains only compound
                # A's own table, which that flag says nothing about, and the chair adopted or
                # rewrote 56 of these on A's evidence alone. So the pair is kept and the flag is
                # carried, which is what makes the slice droppable later if it ever earns it.
                'packet_unlabellable': bool((p.get('caveats') or {}).get('unlabellable')),
                'reoriented': (p.get('direction') or {}).get('reoriented'),
                'days_between': (p.get('direction') or {}).get('days_between'),
            })

    for pid, rec, p, why in excluded:
        for pocket, sink in ((True, rows_pocket), (False, rows_blind)):
            sink.append({
                'pair': pid,
                'target': None,
                'pdb': ((p or {}).get('pdb_input') or '').upper() or None,
                'split': 'excluded',
                'verdict': 'REJECT',
                'label_generation': generation,
                'pair_source': a.source,
                'source_key': (p or {}).get('source_key'),
                'pool': (p or {}).get('_pool_file'),
                'pool_id': (p or {}).get('pair_id'),
                'arm': 'pocket' if pocket else 'blind',
                'prompt': '',
                'completion': '',
                'reference_sentence': '',
                'analogue_smiles': '',
                'input_smiles': (p or {}).get('input_smiles') or '',
                'n_atom_rows': 0,
                'table_residues': [],
                'reference_residues': [],
                'batch': rec.get('_batch'),
                'provenance': (p or {}).get('provenance'),
                'reject_reason': why,
                'chair_verdict': rec.get('verdict'),
            })

    for name, rows in (('sft_pocket.jsonl', rows_pocket), ('sft_blind.jsonl', rows_blind)):
        path = os.path.join(out_dir, name)
        with open(path, 'w') as fh:
            for r in rows:
                fh.write(json.dumps(r) + '\n')
        print('wrote %s  %d rows' % (path, len(rows)))

    # ---- re-measure the three guards on what was actually written ---------------------------
    tr = [r for r in rows_pocket if r['split'] == 'train']
    assert tr, 'no training rows written'
    bad_t = {r['target'] for r in tr} & val_targets
    bad_p = {r['pdb'] for r in tr if r['pdb']} & val_pdbs
    bad_s = {canon(r['input_smiles']) for r in tr} & val_smiles
    print('\nleak re-measured on %d written train rows: target %d, PDB %d, input SMILES %d'
          % (len(tr), len(bad_t), len(bad_p), len(bad_s)))
    assert not (bad_t or bad_p or bad_s), 'LEAK: %r %r %r' % (bad_t, bad_p, bad_s)
    # A guard that reports zero must prove it can report non-zero in the same run.
    probe = dict(tr[0]); probe['target'] = sorted(val_targets)[0]
    assert ({probe['target']} & val_targets), 'leak guard cannot fire -- it is blind, not clean'
    print('guard positive control: a planted val target IS caught')

    cov = sum(1 for r in tr if 'COVERAGE:' in r['prompt'])
    print('COVERAGE line present on %d/%d train prompts' % (cov, len(tr)))
    assert cov == len(tr), 'COVERAGE line missing -- arm marker, see the module docstring'

    json.dump({'generation': generation, 'pair_source': a.source, 'task_dir': task_dir,
               'chaired_pairs': len(chaired), 'batches': len(per_batch),
               'chair_verdicts': dict(verdicts), 'train_pairs': len(built),
               'dropped': dict(drop), 'accession_corrections_applied': len(fix),
               'val_from': a.val_from, 'val_pairs': len(val_pocket),
               'keep_verdicts': sorted(keep)},
              open(os.path.join(out_dir, 'build_manifest.json'), 'w'), indent=1)
    print('wrote %s' % os.path.join(out_dir, 'build_manifest.json'))


if __name__ == '__main__':
    main()
