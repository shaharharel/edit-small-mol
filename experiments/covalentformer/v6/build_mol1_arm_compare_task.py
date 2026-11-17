#!/usr/bin/env python3
"""Build a BLIND multi-arm mol1 chemist task: which arm's analogues would a chemist make?

    python build_mol1_arm_compare_task.py \
        --arm g3g4 /path/funnel_g3g4_v2.json \
        --arm int_ext /path/funnel_int_ext_v2.json \
        --task-dir ~/Downloads/covalentformer_labelling_task/mol1_arm_compare

WHY A SEPARATE SCRIPT FROM build_mol1_round2_task.py. That one ships the survivors of ONE funnel and
asks "which of these would you make". This one interleaves the survivors of SEVERAL arms to answer a
different question -- did the newer corpus actually produce better analogues on mol1 -- which needs
the arm hidden on the page and recorded only in the key. Everything a reviewer reads (the header,
the atom-name mapping, the already-checked-by-rule list, the three axes) is IMPORTED from that
script rather than restated, so the two rounds stay comparable and the brief cannot drift between
them. It also writes its own key path: build_mol1_round2_task.py hardcodes
`mol1_round2_KEY_DO_NOT_SHIP.json`, and reusing it would silently overwrite the round-2 answers.

IDS CARRY NO ARM. Candidates are pooled, shuffled under a fixed seed, then numbered `ac_001...` in
shuffled order, so neither the id nor the position leaks the arm. The per-arm counts are printed to
the operator and written to the key, never into the task tree -- and the script asserts that no
file it writes contains any arm name.

A MOLECULE+SENTENCE PRODUCED BY TWO ARMS IS NOT ATTRIBUTED TO EITHER. Sampling the same pocket at
the same temperature does collide, and counting one physical page twice -- once per arm -- would
inflate both arms with the same judgement. Such items ship once, carry `arms: [...]` in the key,
and `score_mol1_arm_compare.py` leaves them out of the per-arm rates while still reporting them.
"""
import argparse
import collections
import importlib.util
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', nargs=2, action='append', required=True,
                    metavar=('NAME', 'FUNNEL_JSON'),
                    help='repeatable; NAME is recorded in the key only')
    ap.add_argument('--task-dir', required=True)
    ap.add_argument('--per-batch', type=int, default=21)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--key-out', default=os.path.join(HERE, 'mol1_arm_compare_KEY_DO_NOT_SHIP.json'))
    a = ap.parse_args()

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    r2 = load('r2', 'build_mol1_round2_task.py')     # HEADER, CASE, VERIFY, start_here
    tr = load('tr', 'build_mol1_candidate_task.py')  # prompt -> contact table

    task = os.path.expanduser(a.task_dir)
    arm_names = [n for n, _ in a.arm]
    assert len(set(arm_names)) == len(arm_names), 'duplicate arm name'

    # Pool, keyed by the page a reviewer would see. Identical (molecule, sentence) from two arms is
    # ONE page, so it gets one id and both arms.
    pool = {}
    for name, path in a.arm:
        for c in json.load(open(os.path.expanduser(path)))['kept']:
            m = Chem.MolFromSmiles(c['smiles'])
            k = (Chem.MolToSmiles(m), ' '.join(c['sentence'].split()))
            pool.setdefault(k, {'cand': c, 'arms': []})['arms'].append(name)
    cands = list(pool.values())

    base = json.loads(open(os.path.join(HERE, 'mol1_prompt_variants.jsonl')).readline())
    nl = [json.loads(l) for l in open(os.path.join(HERE, 'mol1_prompt_variants.jsonl'))]
    prompt = [r for r in nl if r.get('variant') == 'no_length'][0]['prompt']
    table = prompt[prompt.index('MEASURED POCKET CONTACTS'):prompt.index('### Response')].strip()

    rng = random.Random(a.seed)
    rng.shuffle(cands)
    for n, e in enumerate(cands, 1):
        e['id'] = 'ac_%03d' % n

    bymol = collections.defaultdict(list)
    for e in cands:
        bymol[Chem.MolToSmiles(Chem.MolFromSmiles(e['cand']['smiles']))].append(e['id'])

    for sub in ('batches', 'score_out', 'tools'):
        os.makedirs(os.path.join(task, sub), exist_ok=True)

    nb = max(1, -(-len(cands) // a.per_batch))
    batches, lo = [], 0
    for k in range(nb):
        size = len(cands) // nb + (1 if k < len(cands) % nb else 0)
        batches.append(cands[lo:lo + size]); lo += size

    # Round 2 has already been run and returned, so shipping its header verbatim would label a new
    # round with a used name and collide with the team's own filing. Only the round NUMBER is
    # rewritten; every instruction, rule and axis stays exactly as round 2 stated it, which is the
    # point of importing them.
    header = r2.HEADER.replace('ROUND 2', 'ROUND 3').replace('round 2', 'round 3')
    note = ('THIS ROUND COMPARES TWO MODEL VERSIONS. Each page below is one candidate from one of\n'
            'two fine-tuned models, interleaved and shuffled; which page came from which is '
            'recorded\nonly in our key. Judge each page on its own merits -- do not try to sort '
            'them into groups.\n\n')
    header = header.replace('READ BEFORE SCORING', note + 'READ BEFORE SCORING')

    manifest, key = {}, {}
    for bi, batch in enumerate(batches, 1):
        name = 'batch_%02d.txt' % bi
        manifest[name] = [e['id'] for e in batch]
        body = header % {'b': bi, 'nb': nb, 'n': len(batch),
                         'inp': base['input_smiles'], 'table': table}
        for e in batch:
            c = e['cand']
            body += r2.CASE % {'id': e['id'], 'smiles': c['smiles'], 'sentence': c['sentence']}
            key[e['id']] = {'arms': sorted(e['arms']), 'variant': c.get('variant'),
                            'decode': c.get('decode'), 'reward': c.get('reward'),
                            'smiles': c['smiles'], 'sentence': c['sentence'],
                            'edited_groups': c.get('edited_groups'),
                            'cited_owners': c.get('cited_owners')}
        open(os.path.join(task, 'batches', name), 'w').write(body)

    for mol, ids in bymol.items():
        if len(ids) > 1:
            for i_ in ids:
                key[i_]['duplicate_molecule_with'] = [x for x in ids if x != i_]

    json.dump(manifest, open(os.path.join(task, 'batch_manifest.json'), 'w'), indent=1)
    json.dump(key, open(a.key_out, 'w'), indent=1)
    kick = r2.start_here(nb, len(cands), len(bymol),
                         collections.Counter(e['cand'].get('variant') for e in cands))
    kick = kick.replace('round 2', 'round 3').replace('Round 2', 'Round 3')
    kick = kick.replace('## What to do', note.replace('\n', ' ').strip()
                        + '\n\n## What to do')
    open(os.path.join(task, 'START_HERE.md'), 'w').write(kick)
    open(os.path.join(task, 'tools', 'verify_output.py'), 'w').write(r2.VERIFY)

    # The arm is the thing being measured, so a reviewer must not be able to read it anywhere.
    # Matched on WORD boundaries, not substrings: the bare word "arm" lives inside "warhead" and
    # the brief itself says "a 2-(diethylamino)ethyl arm", so a substring test fails the build on
    # its own instructions. Tokens shorter than 4 characters are too generic to test this way.
    import re as _re
    banned = sorted({n.lower() for n in arm_names} | {'g3g4', 'int_ext', 'intent', 'external',
                                                      'chemdfm', 'adapter', 'checkpoint',
                                                      'sft_runs', 'lora', 'sarlit'})
    banned = [b for b in banned if len(b) >= 4]
    hits = []
    for root, _, files in os.walk(task):
        for f in files:
            p = os.path.join(root, f)
            if 'KEY' in f.upper():
                hits.append(os.path.relpath(p, task)); continue
            if f.endswith(('.txt', '.md', '.json')):
                low = open(p, errors='replace').read().lower()
                hits += ['%s: %s' % (os.path.relpath(p, task), b) for b in banned
                         if _re.search(r'(?<![a-z0-9])%s(?![a-z0-9])' % _re.escape(b), low)]
    assert not hits, 'task tree leaks the arm: %s' % hits

    sole = collections.Counter(e['arms'][0] for e in cands if len(e['arms']) == 1)
    both = [e['id'] for e in cands if len(e['arms']) > 1]
    print('%d pages in %d batches (<=%d each); %d distinct molecules'
          % (len(cands), nb, a.per_batch, len(bymol)))
    print('per-arm, KEY ONLY: %s' % dict(sole))
    print('produced by more than one arm (excluded from per-arm rates): %d %s'
          % (len(both), both))
    print('task -> %s\nkey  -> %s' % (task, a.key_out))
    print('clean: no file in the task tree names an arm')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
