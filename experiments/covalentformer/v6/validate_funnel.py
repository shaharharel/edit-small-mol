#!/usr/bin/env python3
"""Does the mol1 funnel discard only bad candidates? Measured, against chemists.

    python validate_funnel.py

WHY. `funnel_mol1.py` was validated per RULE -- the caveat rule agrees with the chemists'
`caveat_respected` axis 94% of the time, the ownership rule 83% -- and those numbers are real. But a
funnel is not a rule, it is a DECISION about a molecule, and no one had ever measured the decision.
Round 1 makes that measurable: all 181 candidates went to three external chemists, so for every
candidate there is a majority verdict on `would_make_it`, which is the thing selection is for.

This replays the funnel over those same 181 pages and scores it as a classifier against that
majority. It reports both arms of the 2026-10-29 fix:

    strict  sentence defects discard the molecule -- the funnel as it shipped
    split   only MOLECULE gates discard; sentence defects ride along as flags

RECALL IS THE NUMBER THAT MATTERS HERE, not precision. A page shown to a chemist costs a slot; a
good molecule thrown away costs the molecule, and nothing downstream can recover it. The round-1
base rate is 44/181 = 0.243, so a funnel is only worth running if it beats that on precision by
more than it gives up on recall.

The chemists' verdicts are read from the round-1 task folder, which is outside the repo (it was
handed out and returned). Nothing here writes to it.
"""
import argparse
import collections
import glob
import importlib.util
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.expanduser('~/Downloads/covalentformer_labelling_task/mol1_candidate_pick')
AXES = ['molecule_is_sound_analogue', 'claim_matches_molecule', 'ownership_correct',
        'caveat_respected', 'would_make_it']


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read_pages(task):
    """The candidates as the chemists actually saw them, parsed back off the handed-out batches.

    Read from the batch text rather than from any funnel output, so a candidate's sentence and
    SMILES are the ones that were judged -- not a re-generated pair that might differ.
    """
    items = {}
    for f in sorted(glob.glob(os.path.join(task, 'batches', 'batch_*.txt'))):
        t = open(f).read()
        for m in re.finditer(r'^  (item_\d+)\n    molecule:\s*(\S+)\n    reasoning:\s*(.+?)\n',
                             t, re.M):
            items[m.group(1)] = {'smiles': m.group(2),
                                 'sentence': ' '.join(m.group(3).split())}
    return items


def read_majority(task, items):
    """Per-candidate majority on each axis. A candidate with no vote is excluded, not assumed."""
    rev = collections.defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(task, 'score_out', 'batch_*_rev*.json'))):
        who = re.search(r'rev([A-Z])', os.path.basename(f)).group(1)
        for k, v in (json.load(open(f)).get('candidates') or {}).items():
            rev[who][k] = v
    maj = {}
    for it in items:
        votes = {a: [rev[w][it].get(a) for w in rev
                     if it in rev[w] and isinstance(rev[w][it].get(a), bool)] for a in AXES}
        if not votes['would_make_it']:
            continue
        maj[it] = {a: sum(1 for x in votes[a] if x) * 2 > len(votes[a]) for a in AXES}
        maj[it]['_n_reviewers'] = len(votes['would_make_it'])
    return maj, sorted(rev)


def classify(p, mi, inp, rw, fn, owner, strict):
    """-> (kept, stage it died at, the sentence flags it carries)."""
    mf = fn.molecule_failures(inp, p['smiles'], rw)
    if mf:
        return False, 'molecule: %s' % mf[0], []
    c = dict(p)
    flags = fn.sentence_flags(c, mi, inp, rw, owner)
    if not strict:
        return True, 'kept', flags
    s = rw.score(mi, p['sentence'], p['smiles'], inp)
    if s['total'] == 0.0:
        return False, 'verifier zero', flags
    if any(f.startswith('caveat') for f in flags):
        return False, 'caveat', flags
    if any(f.startswith(('ownership', 'no group-level')) for f in flags):
        return False, 'ownership', flags
    return True, 'kept', flags


def report(rows, label):
    K = [r for r in rows if r['kept']]
    D = [r for r in rows if not r['kept']]
    good = sum(1 for r in rows if r['would_make_it'])
    gk = sum(1 for r in K if r['would_make_it'])
    out = {
        'funnel': label, 'n': len(rows), 'kept': len(K), 'dropped': len(D),
        'chemist_approved': good, 'base_rate': round(good / len(rows), 3),
        'kept_and_approved': gk,
        'precision': round(gk / len(K), 3) if K else None,
        'recall': round(gk / good, 3) if good else None,
        'approved_but_dropped': good - gk,
        'where_approved_died': dict(collections.Counter(
            r['stage'] for r in rows if r['would_make_it'] and not r['kept'])),
    }
    print('\n%s' % label.upper())
    print('  kept            %3d   of them approved %3d   precision %s'
          % (out['kept'], gk, out['precision']))
    print('  dropped         %3d   of them approved %3d   <- lost'
          % (out['dropped'], out['approved_but_dropped']))
    print('  approved base rate %d/%d = %.3f        RECALL %s'
          % (good, len(rows), out['base_rate'], out['recall']))
    for st, n in sorted(out['where_approved_died'].items(), key=lambda t: -t[1]):
        print('      lost at %-22s %d' % (st, n))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default=TASK)
    ap.add_argument('--out', default=os.path.join(HERE, 'mol1_funnel_validation.json'))
    a = ap.parse_args()

    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    rw = load('rw', 'reward_verifiers.py')
    tr = load('tr', 'build_mol1_candidate_task.py')
    fn = load('fn', 'funnel_mol1.py')

    base = json.loads(open(os.path.join(HERE, 'mol1_prompt_variants.jsonl')).readline())
    mi = tr.model_input_from_prompt(base['prompt'], base['input_smiles'])
    inp = base['input_smiles']
    owner = {}
    for at in mi['atoms']:
        owner[(str(at['faces']).split('.')[0], round(at['distance_A'], 2))] = \
            fn.GROUP_OF.get(at['atom'])

    items = read_pages(a.task)
    maj, who = read_majority(a.task, items)
    print('round-1 task  %s' % a.task)
    print('  pages parsed %d, with >=1 chemist verdict %d, reviewers %s'
          % (len(items), len(maj), ','.join(who)))

    res = {}
    rows_by = {}
    for label, strict in (('strict (as shipped)', True), ('split (molecule gates only)', False)):
        rows = []
        for it, p in items.items():
            if it not in maj:
                continue
            kept, stage, flags = classify(p, mi, inp, rw, fn, owner, strict)
            rows.append({'item': it, 'kept': kept, 'stage': stage, 'n_flags': len(flags),
                         'flags': flags, **maj[it]})
        res[label] = report(rows, label)
        rows_by[label] = rows

    # Do the sentence flags carry ANY signal about the molecule? If a flag count predicted
    # `would_make_it`, filtering on wording would be defensible after all. This is the check that
    # decides whether the fix is right, so it is measured rather than argued.
    # Do the sentence flags carry ANY signal about the MOLECULE? If flag-free candidates were
    # approved more often, filtering wording would be defensible after all.
    #
    # Counted over the MOLECULE-GATE SURVIVORS ONLY. A candidate killed by a molecule gate never
    # has its sentence read, so it carries an empty flag list for want of checking, not for being
    # clean -- pooling those in makes the flag-free group look 7x larger and far worse than it is.
    print('\nis a sentence flag evidence against the MOLECULE? (survivors only)')
    sp = [r for r in rows_by['split (molecule gates only)'] if r['kept']]
    by = collections.defaultdict(lambda: [0, 0])
    for r in sp:
        b = by['0 flags' if r['n_flags'] == 0 else '1+ flags']
        b[0] += r['would_make_it']
        b[1] += 1
    for k in sorted(by):
        g, n = by[k]
        print('  %-9s approved %3d/%3d = %.3f' % (k, g, n, g / n if n else 0))
    res['flag_vs_approval'] = {k: {'approved': by[k][0], 'n': by[k][1]} for k in by}

    # And per family, against the chemists' OWN same-named axis -- the rules are accurate about the
    # sentence and silent about the molecule, which is the whole case for the split.
    fam = collections.defaultdict(lambda: [0, 0])
    for r in sp:
        for g in set(f.split(':')[0] for f in r['flags']) or {'<no flag>'}:
            fam[g][0] += r['would_make_it']
            fam[g][1] += 1
    for g, (gd, n) in sorted(fam.items(), key=lambda t: -t[1][1]):
        print('  %-38s approved %3d/%3d = %.3f' % (g, gd, n, gd / n))
    res['flag_family_vs_approval'] = {g: {'approved': fam[g][0], 'n': fam[g][1]} for g in fam}

    json.dump({'task': a.task, 'reviewers': who, 'summary': res, 'rows': rows_by},
              open(a.out, 'w'), indent=1)
    print('\nwrote %s' % os.path.relpath(a.out, HERE))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
