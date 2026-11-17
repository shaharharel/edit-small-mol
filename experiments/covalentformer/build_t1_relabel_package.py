#!/usr/bin/env python
"""Build the T1 relabel package: T1's own packets, shipped under the T2/T3 contract.

WHY RELABEL AT ALL. T1 (`PocketPair-Potency-10k`) was labelled under contract v11, which
differs from the v12 used for T2 and T3 in two measured ways:

    residue citation   MANDATORY in v11   ->   97.8% of T1 labels cite one, against 75.7%
    confidence         83% of T1 labels say "low", and exactly ONE of 11,500 says "high";
                       T2/T3 say "medium" 90% of the time

The citation gap is a contract difference. The confidence gap is the one that makes T1
unusable alongside the others: any downstream filtering or weighting on confidence would be
reading an artefact of which contract the labeller held.

WHY THIS IS A CLEAN EXPERIMENT, NOT JUST A REPAIR. The T1 and T3 packet schemas are
IDENTICAL -- same packet keys, same task keys, same fields. So shipping T1's own 1,172
packets under the v12 contract changes exactly one variable. The relabelled set can be
compared against T1's existing labels task-for-task, which measures what the contract change
does rather than assuming it.

WHAT THIS PACKAGE DELIBERATELY DOES NOT DO. It does not fix the known v12 defect. The T2 QA
panel found v12's citation wording over-corrected -- stratum B scored 83.3% against C's 0.0%
on `pocket_reason_available = yes_specific`. Relabelling into v12 propagates that. The
alternative was to invent a v13 here, which would leave the relabelled T1 matching neither
T2/T3 nor the old T1, so the whole point of relabelling would be lost. Consistency with the
20k is what this is for; the wording fix belongs in a T4 that would relabel everything.

Usage:
  python experiments/covalentformer/build_t1_relabel_package.py \
      --t1 ~/Downloads/covalentformer_labelling_task/w4_hit2lead_intent \
      --t3 ~/Downloads/covalentformer_labelling_task/w4_hit2lead_intent_t3 \
      --out ~/Downloads/covalentformer_labelling_task/w4_hit2lead_intent_t1relabel
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

NOTE = """
## Why you are seeing these pairs again

These pairs were labelled once before, under an earlier version of this contract. You are
**not** correcting anyone's work and you should **not** try to guess what the previous
sentence said -- you will never see it, and a sentence written to agree with one would be
worse than useless to us.

The earlier contract required a residue citation in every sentence. This one does not, and
that single difference changed the labels in a way we can measure: 97.8% of the old labels
cite a residue against 75.7% under this contract, and almost every old label was marked
"low" confidence while almost every new one is marked "medium". We are relabelling so the
whole corpus is one instrument rather than two.

So: **write the sentence this contract asks for, and set the confidence you actually feel.**
If a pair genuinely has no residue-level reason, say so and leave `cited_residues` empty --
that is a real finding about the pair, not a gap in your work.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--t1', required=True, help='the ORIGINAL T1 package (source of packets)')
    ap.add_argument('--t3', required=True, help='T3 (source of the v12 contract and checker)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-labellers', type=int, default=5)
    ap.add_argument('--double-frac', type=float, default=0.15)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    t1, t3 = Path(os.path.expanduser(a.t1)), Path(os.path.expanduser(a.t3))
    out = Path(os.path.expanduser(a.out))
    if out.exists():
        sys.exit(f'{out} exists -- refusing to overwrite a handed-out package')
    (out / 'packets').mkdir(parents=True)
    (out / 'submissions').mkdir()

    # The packets are T1's, unchanged. Verified identical in schema to T3's, so the only
    # variable that moves is the contract.
    src = sorted((t1 / 'packets').glob('*.json'))
    if not src:
        sys.exit(f'no packets in {t1}/packets')
    t3_keys = None
    for p3 in sorted((t3 / 'packets').glob('*.json'))[:1]:
        d3 = json.loads(p3.read_text())
        t3_keys = (set(d3), set((d3.get('tasks') or [{}])[0]))
    n_tasks = 0
    skew = []
    stripped = {}
    for f in src:
        d = json.loads(f.read_text())
        # NORMALISE THE TASK KEYS TO EXACTLY T3'S SET.
        #
        # 167 of T1's 10,000 tasks carry fields T3 tasks do not -- 130 have `edit_type` AND
        # `stereo_centres`, 37 have `edit_type` alone. Those fields are SHOWN to the
        # labeller, so leaving them in would mean 1.7% of the relabelled set was produced
        # under a different stimulus. The relabelled 10k is going to be combined with the
        # 20k, so "almost identical" is not good enough: an extra field on a stereo task is
        # precisely the kind of cue that changes what a labeller writes about a stereo pair.
        #
        # The dropped values are recorded in BUILD.json rather than discarded silently.
        if t3_keys:
            if set(d) != t3_keys[0]:
                skew.append(f'{f.name}: packet keys')
            for t in (d.get('tasks') or []):
                extra = set(t) - t3_keys[1]
                missing = t3_keys[1] - set(t)
                if missing:
                    skew.append(f'{f.name}: task missing {sorted(missing)}')
                for k in extra:
                    stripped.setdefault(k, []).append(t.get('task_id'))
                    t.pop(k, None)
        n_tasks += len(d.get('tasks') or [])
        (out / 'packets' / f.name).write_text(json.dumps(d, indent=1))

    # contract, checker and example come from T3 verbatim -- that is the point
    for name in ('CONTRACT.md', 'check_my_submission.py', 'EXAMPLE_packet.json',
                 'EXAMPLE_submission.json', 'START_HERE.md'):
        s = t3 / name
        if s.exists():
            shutil.copy(s, out / name)
    # append the relabel note to START_HERE so a labeller understands the repeat
    sh = out / 'START_HERE.md'
    if sh.exists():
        sh.write_text(sh.read_text().rstrip() + '\n' + NOTE)
    else:
        sh.write_text('# T1 relabel\n' + NOTE)

    # assignments: fresh, and deliberately NOT the same labeller-to-packet mapping as T1
    rnd = random.Random(a.seed)
    docs = [f.stem for f in src]
    rnd.shuffle(docs)
    labs = [f'lab{i+1:02d}' for i in range(a.n_labellers)]
    n_double = int(round(len(docs) * a.double_frac))
    doubled = set(docs[:n_double])
    rows = [(labs[i % len(labs)], d) for i, d in enumerate(docs)]
    for j, d in enumerate(sorted(doubled)):
        first = next(l for l, x in rows if x == d)
        second = labs[(labs.index(first) + 1 + j) % len(labs)]
        if second == first:
            second = labs[(labs.index(first) + 2) % len(labs)]
        rows.append((second, d))
    with open(out / 'ASSIGNMENTS.tsv', 'w') as fh:
        fh.write('labeller_id\tpacket_id\tpacket\n')
        for lab, d in sorted(rows):
            fh.write(f'{lab}\t{d}\tpackets/{d}.json\n')

    (out / 'BUILD.json').write_text(json.dumps({
        'what': 'T1 packets relabelled under the T2/T3 (v12) contract',
        'packets_from': str(t1), 'contract_from': str(t3),
        'n_packets': len(src), 'n_tasks': n_tasks,
        'n_labellers': a.n_labellers, 'double_labelled': sorted(doubled),
        'double_frac': a.double_frac, 'seed': a.seed,
        'schema_skew_vs_t3': skew,
        'task_fields_stripped_to_match_t3': {k: len(v) for k, v in stripped.items()},
        'stripped_task_ids': {k: v for k, v in stripped.items()},
        'why': 'v11 required a residue citation (97.8% cited, 83% low confidence); v12 does '
               'not (75.7% cited, 90% medium). Relabelling makes the corpus one instrument.',
        'known_limitation': 'v12 citation wording over-corrects (T2 QA panel: stratum B 83.3% '
                            'vs C 0.0% on pocket_reason_available=yes_specific). This package '
                            'propagates that deliberately, for consistency with the 20k.',
    }, indent=2))

    # ---- QA, verified not asserted ----
    probs = list(f'schema: {x}' for x in skew)
    # re-read what was WRITTEN and assert task-key identity with T3
    shapes = set()
    for f in (out / 'packets').glob('*.json'):
        d = json.loads(f.read_text())
        shapes.add(tuple(sorted(d)))
        for t in (d.get('tasks') or []):
            shapes.add(tuple(sorted(t)))
    want = {tuple(sorted(t3_keys[0])), tuple(sorted(t3_keys[1]))} if t3_keys else set()
    if t3_keys and shapes != want:
        extra = shapes - want
        probs.append(f'emitted packets do not match T3 exactly; unexpected shapes: '
                     f'{[sorted(x) for x in list(extra)[:2]]}')
    for p in out.rglob('*'):
        if 'KEY' in p.name.upper():
            probs.append(f'answer key inside the package: {p}')
    for f in (out / 'packets').glob('*.json'):
        t = f.read_text()
        if 'double_label' in t:
            probs.append(f'{f.name} mentions double_label -- unblinds the measurement')
        if '/Users/' in t:
            probs.append(f'{f.name} contains a home path')
    # the shipped checker must reject the shipped example's placeholder
    ex = out / 'EXAMPLE_submission.json'
    chk = out / 'check_my_submission.py'
    if ex.exists() and chk.exists():
        probe = out / 'submissions' / f'lab01__{docs[0]}.json'
        shutil.copy(ex, probe)
        r = subprocess.run([sys.executable, 'check_my_submission.py', str(probe.relative_to(out))],
                           cwd=out, capture_output=True, text=True)
        probe.unlink()
        if r.returncode == 0:
            probs.append('the shipped checker PASSED the example submission -- it should '
                         'reject its placeholder content')

    print(f'package: {out}')
    print(f'  {len(src)} packets, {n_tasks:,} tasks, {a.n_labellers} labellers, '
          f'{len(doubled)} double-labelled ({a.double_frac:.0%})')
    print(f'  contract + checker taken verbatim from {t3.name}')
    if probs:
        print('\nQA PROBLEMS:')
        for p in probs[:12]:
            print(f'  {p}')
        sys.exit(1)
    print('\nQA: schema matches T3, no key inside, no double_label in packets, no home '
          'paths, checker rejects the example placeholder. SHIPPABLE.')


if __name__ == '__main__':
    main()
