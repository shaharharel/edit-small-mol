#!/usr/bin/env python
"""Does the rationale change the molecule? And how much chemistry does each arm invent?

TWO QUESTIONS, ONE PASS, because both read the same generation files.

**1. Intent -> molecule dependence.** The three M arms share their inputs and their pocket and
differ in exactly one thing: the rationale M is given. `pipeline` gets R's own sampled
sentence, `oracle` gets the chemists' sentence for that pair, `mismatch` gets a sentence
written for a DIFFERENT pair. So joining them on `pair` and comparing the molecules measures
the thing section 8.3 claims and the section-3 table cannot show: whether the rationale
actually decides what gets built, or merely narrates it afterwards.

If the rationale were decorative, all three arms would emit the same molecule for a given
input. If it is load-bearing, the molecule moves when the sentence moves -- and it should move
FURTHER for a mismatched sentence than for a different-but-valid one.

Reported per arm pair: how often the molecule is literally identical, the median Tanimoto
between the two arms' molecules, and how often one arm echoes the input while the other does
not. Recovery@1 cannot see any of this: a pair where both arms miss the crystal analogue but
propose completely different molecules scores 0 in both, and that is exactly the case that
tells us the rationale is doing work.

**2. Invented chemistry.** Each record carries `named_residues` and `ungrounded_residues` --
residues the sentence names that are NOT rows of that pair's own contact table. The per-arm
rate is the fraction of sentences naming at least one, and the per-sentence rate is what the
section-3 column reports. This is computed, not panelled, so it is available for every arm
including the three DESRO variants.

What it is NOT: a measure of whether the residue is the RIGHT one. Groundedness here is set
membership -- it asks only whether a named residue appears somewhere in the table. The
R-intent panel put automated groundedness at 0.897 against 47.5% reviewer-confirmed atom
ownership, a 42-point gap, so a low invented-chem rate is necessary and nowhere near
sufficient.

Usage:
  python experiments/covalentformer/score_intent_dependence.py \
      --gens results/covf_rm_eval/gens results/desro_eval/gens
"""
import argparse
import itertools
import json
import statistics as st
from pathlib import Path

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog('rdApp.*')
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def load(path):
    rows = {}
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get('pair'):
                rows[r['pair']] = r
    return rows


def tc(a, b):
    ma, mb = Chem.MolFromSmiles(a or ''), Chem.MolFromSmiles(b or '')
    if ma is None or mb is None:
        return None
    return DataStructs.TanimotoSimilarity(FP.GetFingerprint(ma), FP.GetFingerprint(mb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens', nargs='+', required=True)
    ap.add_argument('--json-out')
    a = ap.parse_args()

    arms = {}
    for d in a.gens:
        for f in sorted(Path(d).glob('*.jsonl')):
            arms[f.stem] = load(f)
    if not arms:
        raise SystemExit('no generation files found')

    # ---------- 2. invented chemistry, every arm ----------
    print('=== INVENTED CHEMISTRY (computed, not panelled) ===')
    print(f"{'arm':26} {'rows':>5} {'names a res':>12} {'res/sent':>9} "
          f"{'sent w/ invented':>17} {'invented/sent':>14}")
    print('-' * 90)
    inv = {}
    for name, rows in sorted(arms.items()):
        rs = list(rows.values())
        withmol = [r for r in rs if r.get('gen_sentence')]
        if not withmol:
            print(f'{name[:26]:26} {len(rs):5d}   (no sentences)')
            continue
        named = [len(r.get('named_residues') or []) for r in withmol]
        ung = [len(r.get('ungrounded_residues') or []) for r in withmol]
        n_any = sum(1 for x in named if x)
        n_inv = sum(1 for x in ung if x)
        inv[name] = dict(rows=len(rs), names_a_residue=n_any / len(withmol),
                         res_per_sent=st.mean(named),
                         sent_with_invented=n_inv / len(withmol),
                         invented_per_sent=st.mean(ung))
        print(f'{name[:26]:26} {len(rs):5d} {n_any/len(withmol):11.1%} '
              f'{st.mean(named):9.2f} {n_inv/len(withmol):17.1%} {st.mean(ung):14.3f}')

    # ---------- 1. intent -> molecule dependence ----------
    rm = {k: v for k, v in arms.items() if k in ('pipeline', 'oracle', 'mismatch')}
    if len(rm) >= 2:
        print('\n=== DOES THE RATIONALE CHANGE THE MOLECULE? ===')
        print('Same input, same pocket. Only the rationale differs between arms.\n')
        print(f"{'arm A':12} {'arm B':12} {'pairs':>6} {'identical mol':>14} "
              f"{'median Tc':>10} {'Tc<0.5':>8} {'echo flips':>11}")
        print('-' * 78)
        dep = {}
        for x, y in itertools.combinations(sorted(rm), 2):
            shared = sorted(set(rm[x]) & set(rm[y]))
            if not shared:
                continue
            same = 0
            tcs = []
            echo_flip = 0
            for p in shared:
                ra, rb = rm[x][p], rm[y][p]
                sa, sb = ra.get('gen_smiles_canonical'), rb.get('gen_smiles_canonical')
                if sa and sb and sa == sb:
                    same += 1
                t = tc(sa, sb)
                if t is not None:
                    tcs.append(t)
                if bool(ra.get('echo')) != bool(rb.get('echo')):
                    echo_flip += 1
            med = st.median(tcs) if tcs else float('nan')
            low = sum(1 for t in tcs if t < 0.5) / len(tcs) if tcs else 0
            dep[f'{x}|{y}'] = dict(pairs=len(shared), identical=same / len(shared),
                                   median_tc=med, frac_tc_below_0_5=low,
                                   echo_flips=echo_flip / len(shared))
            print(f'{x:12} {y:12} {len(shared):6d} {same/len(shared):13.1%} '
                  f'{med:10.3f} {low:8.1%} {echo_flip/len(shared):11.1%}')

        print('\nHow to read it: identical-molecule near 100% would mean the rationale is')
        print('decorative -- M builds the same thing whatever it is told. A low median Tanimoto')
        print('means the molecule genuinely tracks the sentence. And the mismatch comparisons')
        print('should diverge MORE than oracle-vs-pipeline, because a sentence written for a')
        print('different pair points somewhere the pocket does not support.')

        # does the molecule move TOWARD what the rationale asked for?
        if 'oracle' in rm and 'mismatch' in rm:
            print('\n=== AND DOES IT MOVE TOWARD THE RIGHT ANSWER? ===')
            print(f"{'arm':12} {'pairs':>6} {'median Tc to the reference analogue':>36}")
            print('-' * 58)
            for name in sorted(rm):
                rows = rm[name]
                ts = []
                for r in rows.values():
                    t = tc(r.get('gen_smiles_canonical'), r.get('reference_smiles'))
                    if t is not None:
                        ts.append(t)
                if ts:
                    print(f'{name:12} {len(ts):6d} {st.median(ts):36.3f}')
            print('\nThis is the softer version of recovery: not "is it the crystal analogue"')
            print('but "is it closer to it". An arm can score 0 on exact recovery and still be')
            print('measurably nearer the answer, which is what a working rationale should buy.')

    if a.json_out:
        Path(a.json_out).write_text(json.dumps(
            {'invented_chemistry': inv,
             'molecule_dependence': dep if len(rm) >= 2 else {}}, indent=1))
        print(f'\nwrote {a.json_out}')


if __name__ == '__main__':
    main()
