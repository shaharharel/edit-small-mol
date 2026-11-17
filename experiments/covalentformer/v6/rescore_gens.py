#!/usr/bin/env python3
"""Re-score generations already on disk, without regenerating.

WHY THIS EXISTS. Three scoring defects were found after the generations had been produced, and
each cost 30 minutes of A100 time to regenerate for no reason -- the model's completions are
exactly what they were, only the arithmetic over them was wrong:

  1. `sentences_naming_a_residue` came out 0.0 on the ChEMBL potency corpora because the naming
     counter was gated on the presence of a contact table, which that corpus stores under
     `cited_residues` (and in the prompt text) rather than `table_residues`. The completions
     named a residue 190 times out of 200.
  2. groundedness was reported as None for the same reason, so the one question that matters
     for the blind arm -- does it name residues it was never shown? -- went unanswered.
  3. `distinct_fraction_of_valid` was read as a diversity measure when the evaluated slice was
     the HEAD of val: 200 rows carrying only 38 distinct input ligands across 10 targets, which
     caps distinct greedy outputs at 38 no matter how good the model is.

So this joins each generation back to its corpus row by `pair`, recomputes the summary with the
fixed scorer, and additionally reports the figures per DISTINCT INPUT, which is the only
denominator under which a diversity number means anything.

Usage (on the box):
  python rescore_gens.py --gen-dir covf_v6/gen_21k_eval --corpora sft_out_potency_21k sft_out_g3g4
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_sft import row_table_residues, score  # noqa: E402
from sft_data import residue_tokens             # noqa: E402


def load_corpus(d):
    """-> {(arm, pair): row}. THE ARM IS PART OF THE KEY, AND THAT IS THE WHOLE POINT.

    A pair id exists once per arm: `sft_pocket.jsonl` carries the contact table in its prompt,
    `sft_blind.jsonl` carries "No pocket structure is provided." for the SAME pair. Keying on the
    pair alone let the blind row win (it sorts first), so the pocket cells were scored against a
    prompt with no table in it -- which is what produced groundedness 0.28 and 0.12 on rows whose
    named residues are, on inspection, all present in the real table.
    """
    by = {}
    for f in glob.glob(os.path.join(d, 'sft_*.jsonl')):
        arm = os.path.basename(f)[len('sft_'):-len('.jsonl')]
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            by[(arm, r.get('pair'))] = r
    return by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gen-dir', required=True)
    ap.add_argument('--corpora', nargs='+', required=True)
    ap.add_argument('--out', default=None, help='write a combined JSON here')
    a = ap.parse_args()

    corpus = {}
    for d in a.corpora:
        corpus.update(load_corpus(os.path.expanduser(d)))

    report = {}
    for gf in sorted(glob.glob(os.path.join(os.path.expanduser(a.gen_dir), '*/generations.jsonl'))):
        name = os.path.basename(os.path.dirname(gf))
        recs = [json.loads(l) for l in open(gf) if l.strip()]
        arm = json.load(open(os.path.join(os.path.dirname(gf), 'eval_summary.json'))).get('arm')
        rows, gens, missing = [], [], 0
        for rec in recs:
            row = corpus.get((arm, rec.get('pair')))
            if row is None:
                missing += 1
                continue
            # THE BLIND ARM IS SCORED AGAINST THE POCKET ARM'S TABLE, deliberately. Its own
            # prompt contains no table, so grounding computed from it would fall back to the
            # label's two cited residues and score every other correct contact as invented.
            # A residue named without having been shown the table is a hallucination even when
            # it happens to be right, which is exactly the question the blind arm exists to ask.
            if arm == 'blind':
                ref = corpus.get(('pocket', rec.get('pair')))
                if ref is not None:
                    row = dict(row)
                    row['table_residues'] = sorted(row_table_residues(ref))
            rows.append(row)
            gens.append(rec.get('completion') or '')
        if not rows:
            print('%-24s no corpus rows matched (%d generations)' % (name, len(recs)))
            continue
        summary, out_recs = score(rows, gens)
        # per-distinct-input view: one row per input ligand, so "distinct molecules" is a
        # statement about the model rather than about how the slice was cut
        seen, uniq = set(), []
        for row, rec in zip(rows, out_recs):
            k = row.get('input_smiles')
            if k in seen:
                continue
            seen.add(k)
            uniq.append(rec)
        valid_u = [x for x in uniq if x['valid']]
        summary['n_distinct_inputs'] = len(seen)
        summary['distinct_outputs_per_distinct_input'] = (
            round(len({x['gen_smiles_canonical'] for x in valid_u}) / len(valid_u), 4)
            if valid_u else None)
        summary['rows_unmatched_to_corpus'] = missing
        summary['scored_against_arm'] = arm
        report[name] = summary
        print('%-24s rows %3d  inputs %3d  valid %.3f  names_residue %.3f  '
              'grounded_micro %s  distinct/input %s'
              % (name, summary['n_rows'], len(seen),
                 summary['smiles_validity_of_all_rows'],
                 summary['sentences_naming_a_residue'],
                 summary['groundedness_micro'],
                 summary['distinct_outputs_per_distinct_input']))
    if a.out:
        json.dump(report, open(os.path.expanduser(a.out), 'w'), indent=2)
        print('\nwrote', a.out)


if __name__ == '__main__':
    main()
