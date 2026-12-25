"""Blinded head-to-head between two extraction rounds on THE SAME pairs.

Stage 1 compared v7.2 against v7.1 numbers taken from different papers, so "overreach fell from
21.3% to 10.3%" could have meant nothing more than that the second set of papers was easier. This
round removes that: both rounds answered the same 666 pairs from the same 60 papers, so the only
difference is the instruction text.

WHAT IS HIDDEN
  Which round is which   Order randomised per item, key written outside the packet. If the revised
                         instructions made rationales longer or more hedged, a judge who knew the
                         provenance could rank by style alone.
  The evidence quotes    Both rounds quote verbatim, so quotes are not a provenance tell here --
                         but they would let "has evidence" stand in for "is better reasoning",
                         which is measured separately and mechanically.
  The paper              A judge holding the paper grades recall of it. The question is whether the
                         sentence tells a chemist something worth acting on.

A pair_id is only usable when it denotes the SAME molecules in both rounds. Task building is
deterministic but not guaranteed stable across rebuilds, and one id did drift; comparing two
different transformations under one id would silently corrupt the result, so ids whose
before/after SMILES disagree are dropped and counted.

    python experiments/covalentformer/build_v71_v72_headtohead.py \
        --old-verdicts data/v7_extraction/verdicts --old-tasks data/v7_extraction/tasks \
        --new-verdicts data/v7_stage2/verdicts     --new-tasks data/v7_stage2/tasks \
        --n 160 --out data/v7_judge/v71v72 --key-out data/v7_judge/v71v72_KEY.json
"""
import argparse
import glob
import json
import os
import random

INSTRUCTIONS = """# Which explanation is more useful?

Each item gives a compound pair from a medicinal-chemistry paper: a starting molecule, the analogue
the authors made, the protein target, and the measured potency change. Then two explanations,
**A** and **B**, of why the change was made.

Both were written by someone reading the same paper under different guidance. You are not told
which is which. They may differ in length, hedging and style in ways that do not track quality —
judge the content.

You do not have the paper. That is deliberate: the question is not who remembered the paper better,
it is which explanation tells a working chemist something worth acting on about this molecule.

For each item, answer as JSON, one object per line:

- `item_id`
- `more_useful` — `A` | `B` | `equal` | `neither`. Which would you rather have in front of you when
  deciding what to make next in this series?
- `why` — one clause. What made the difference.
- `a_states_purpose` / `b_states_purpose` — `yes` | `no`. Does it say what the change was meant to
  achieve, as opposed to restating what changed or reporting that it worked?
- `a_overreaches` / `b_overreaches` — `yes` | `no`. Does it assert a mechanism, interaction or
  property effect more specific than a paper could reasonably support for this one pair? Judge the
  claim's strength, not whether you personally agree with it.
- `a_specific_to_pair` / `b_specific_to_pair` — `yes` | `no`. Could this sentence be about this
  particular transformation, or would it fit any analogue in the series equally well? `yes` means
  it is specific to this pair.

One of the two may be **empty**, meaning that reader declined to give a reason. Treat it on its
merits: sometimes nothing is the honest answer and beats a guess, sometimes it is a gap.

Answer every item.
"""


def load_verdicts(d):
    out = {}
    for f in glob.glob(os.path.join(d, 'v7_*.jsonl')):
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get('pair_id'):
                out[r['pair_id']] = r
    return out


def load_ctx(d):
    out = {}
    for f in glob.glob(os.path.join(d, 'paper_*.json')):
        t = json.load(open(f))
        for p in t['pairs']:
            out[p['pair_id']] = {'doc': t['doc_id'], 'pair': p}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--old-verdicts', required=True)
    ap.add_argument('--old-tasks', required=True)
    ap.add_argument('--new-verdicts', required=True)
    ap.add_argument('--new-tasks', required=True)
    ap.add_argument('--n', type=int, default=160)
    ap.add_argument('--seed', type=int, default=31)
    ap.add_argument('--out', required=True)
    ap.add_argument('--key-out', required=True)
    a = ap.parse_args()

    if os.path.abspath(a.key_out).startswith(os.path.abspath(a.out) + os.sep):
        ap.error('--key-out is inside --out; that ships the answer key with the packet')

    old, new = load_verdicts(a.old_verdicts), load_verdicts(a.new_verdicts)
    c_old, c_new = load_ctx(a.old_tasks), load_ctx(a.new_tasks)

    shared = sorted(set(old) & set(new) & set(c_old) & set(c_new))
    drift = [p for p in shared
             if (c_old[p]['pair'].get('smiles_before'), c_old[p]['pair'].get('smiles_after'))
             != (c_new[p]['pair'].get('smiles_before'), c_new[p]['pair'].get('smiles_after'))]
    usable = [p for p in shared if p not in drift]

    rng = random.Random(a.seed)
    rng.shuffle(usable)
    # keep the natural rate of items where one side is empty: those are the sharpest items in the
    # set, because they ask whether a chemist prefers an honest silence to a reached-for reason
    def empt(p):
        return not (old[p].get('rationale') or '').strip() or not (new[p].get('rationale') or '').strip()
    emp = [p for p in usable if empt(p)]
    rest = [p for p in usable if not empt(p)]
    rate = len(emp) / max(1, len(usable))
    n_emp = min(len(emp), round(a.n * rate))
    picked = emp[:n_emp] + rest[:a.n - n_emp]
    rng.shuffle(picked)

    os.makedirs(a.out, exist_ok=True)
    items, key = [], []
    for i, pid in enumerate(picked):
        p = c_new[pid]['pair']
        o = (old[pid].get('rationale') or '').strip()
        nw = (new[pid].get('rationale') or '').strip()
        flip = rng.random() < 0.5
        A, B = (o, nw) if flip else (nw, o)
        iid = 'V%03d' % i
        items.append({'item_id': iid,
                      'target': p.get('target'),
                      'starting_molecule': p.get('smiles_before'),
                      'analogue_made': p.get('smiles_after'),
                      'potency_change_log10': p.get('potency_change_log10'),
                      'explanation_A': A,
                      'explanation_B': B})
        key.append({'item_id': iid, 'pair_id': pid, 'doc_id': c_new[pid]['doc'],
                    'A_is': 'v7.1' if flip else 'v7.2',
                    'B_is': 'v7.2' if flip else 'v7.1',
                    'v71_rationale': o, 'v72_rationale': nw,
                    'v71_empty': not o, 'v72_empty': not nw})

    # a provenance tell would invalidate the whole round, so assert rather than trust
    assert len({k['A_is'] for k in key}) == 2, 'one round always landed in slot A'
    bal = sum(1 for k in key if k['A_is'] == 'v7.1') / len(key)
    assert 0.35 < bal < 0.65, 'slot assignment is unbalanced: %.2f' % bal
    # Check FIELD NAMES, not substrings: a rationale may legitimately say "the series covers
    # compounds 7a-7f", and "quote" or "covers" appearing in prose is not a provenance leak. The
    # leak to guard against is a structural field that says which round an item came from.
    keys = set()
    for it in items:
        keys |= set(it)
    forbidden = {'quote', 'covers', 'applies_to', 'pair_id', 'doc_id', 'binding_site',
                 'v6_rationale_for_reference', 'label_absent', 'barely_discussed', 'round'}
    leaked = keys & forbidden
    assert not leaked, 'provenance field(s) %s leaked into the packet' % sorted(leaked)
    blob = json.dumps(items)
    for tell in ('v7.1', 'v7.2', 'v7_stage', 'stage2', 'rationale_for_reference'):
        assert tell not in blob, 'provenance tell %r leaked into the packet' % tell

    B = 20
    for j in range(0, len(items), B):
        json.dump({'batch': j // B + 1, 'items': items[j:j + B]},
                  open(os.path.join(a.out, 'batch_%02d.json' % (j // B + 1)), 'w'), indent=1)
    open(os.path.join(a.out, 'INSTRUCTIONS.md'), 'w').write(INSTRUCTIONS)
    json.dump(key, open(a.key_out, 'w'), indent=1)

    print('shared pair_ids: %d | dropped for molecule drift: %d | usable: %d'
          % (len(shared), len(drift), len(usable)))
    print('packet: %d items in %d batches -> %s' % (len(items), (len(items) + B - 1) // B, a.out))
    print('  items where one side is empty: %d (%.1f%%, natural rate %.1f%%)'
          % (n_emp, 100 * n_emp / len(items), 100 * rate))
    print('  slot balance: %.0f%% of items have v7.1 as A' % (100 * bal))
    print('key (NOT in the packet): %s' % a.key_out)


if __name__ == '__main__':
    main()
