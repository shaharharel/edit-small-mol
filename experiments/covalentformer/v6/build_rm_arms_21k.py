#!/usr/bin/env python3
"""Split the 21k joint corpus into an R arm (intent only) and an M arm (molecule from intent).

WHY THIS IS A TRANSFORM AND NOT A NEW LABELLING ROUND. The 21k rows are already joint: the
instruction asks the model to "propose one analogue and give the design reason for it. Answer
with the reason, then a line beginning 'SMILES: '", and each row carries the reason in
`sentence` and reason+SMILES in `completion`. So both arms are recoverable exactly:

    R arm:  prompt unchanged                      -> target = the reason, no SMILES line
    M arm:  prompt + the reason handed to it       -> target = the SMILES line alone

WHAT THE 14k R/M SPLIT TAUGHT US, and why this is worth running again on 21k. On the 14k
corpus the split was decisively asymmetric: M worked and R did not. M handed a chemist's
sentence reached 0.698 median Tanimoto to the crystallised analogue against 0.518 on R's own
sentence (+0.180, p = 3e-27, 262 paired pairs), while R's sentence beat a deliberately
MISMATCHED sentence by only +0.007 (p = 0.21, not significant). R named a residue in 100% of
sentences but matched the chemists' residue set 5.4% of the time and invented a residue in
27.1%. The diagnosis was that token-level cross-entropy never ties the named residue to the
contact table in the prompt.

So the 21k run is a falsification test, not an expected win: if R fails here too, with 2.4x the
data and ChEMBL potency pairs instead of crystal pairs, then the problem is the objective
rather than the corpus, and GRPO-through-M becomes the only route left.

THE M PROMPT MUST NOT LEAK THE ANSWER. `completion` contains the reason AND the SMILES. The M
prompt is built from the reason only, and the SMILES line is stripped before it is appended --
checked per row, not assumed. A row whose completion does not contain a parseable "SMILES:"
line is dropped and counted rather than guessed at.

SPLITS ARE INHERITED UNCHANGED. The 21k split is by TARGET (val_fraction_by_target 0.15, 32
val targets), which is the property that makes its val a real generalisation test. Re-splitting
here would silently destroy that, so `split` is copied verbatim and the per-split counts are
printed for comparison against the manifest.

Usage (on the box, inside covf_v6):
  python build_rm_arms_21k.py --src sft_out_potency_21k --out-r sft_out_21k_R --out-m sft_out_21k_M
"""
import argparse
import collections
import json
import os
import re
import sys

SMILES_LINE = re.compile(r'^\s*SMILES\s*:\s*(\S+)\s*$', re.M | re.I)

R_SUFFIX = ('\n\nAnswer with the design reason only. Do not propose a structure and do not '
            'write a SMILES line.')
M_PREFIX = '\n\nDESIGN REASON (given):\n'
M_SUFFIX = ('\n\nAnswer with a single line beginning "SMILES: " and nothing else.')


def strip_smiles(text):
    """-> (reason_without_smiles_line, smiles) or (None, None) if no SMILES line."""
    m = SMILES_LINE.search(text or '')
    if not m:
        return None, None
    reason = SMILES_LINE.sub('', text).strip()
    return reason, m.group(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--out-r', dest='out_r', required=True)
    ap.add_argument('--out-m', dest='out_m', required=True)
    ap.add_argument('--arms', nargs='+', default=['pocket', 'blind'])
    a = ap.parse_args()

    for d in (a.out_r, a.out_m):
        os.makedirs(d, exist_ok=True)

    report = {}
    for arm in a.arms:
        src = os.path.join(a.src, f'sft_{arm}.jsonl')
        if not os.path.exists(src):
            print(f'  skip {arm}: {src} missing')
            continue
        stat = collections.Counter()
        spl_r = collections.Counter()
        spl_m = collections.Counter()
        fr = open(os.path.join(a.out_r, f'sft_{arm}.jsonl'), 'w')
        fm = open(os.path.join(a.out_m, f'sft_{arm}.jsonl'), 'w')
        for line in open(src):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            stat['rows'] += 1
            # THE LOADER'S INVARIANT. sft_data.load_rows_jsonl asserts that the `excluded`
            # split is exactly the REJECT rows with empty completions. Those rows carry no
            # "SMILES:" line, so the SMILES filter below silently dropped all 12 and the
            # assertion then failed at train time. They must be passed through verbatim.
            if r.get('split') == 'excluded':
                for fh in (fr, fm):
                    fh.write(json.dumps(r) + '\n')
                stat['excluded_passed_through'] += 1
                continue
            comp = r.get('completion') or ''
            reason, smi = strip_smiles(comp)
            if not smi:
                stat['dropped_no_smiles_line'] += 1
                continue
            # the reason as the corpus recorded it, preferred over the stripped completion
            sent = (r.get('sentence') or reason or '').strip()
            if not sent:
                stat['dropped_no_reason'] += 1
                continue

            # ---- R: same prompt, reason as the target ----
            rr = dict(r)
            rr['prompt'] = r['prompt'] + R_SUFFIX
            rr['completion'] = sent
            rr['rm_arm'] = 'R'
            fr.write(json.dumps(rr) + '\n')
            spl_r[r.get('split')] += 1

            # ---- M: prompt + reason, SMILES as the target ----
            mm = dict(r)
            mm['prompt'] = r['prompt'] + M_PREFIX + sent + M_SUFFIX
            mm['completion'] = f'SMILES: {smi}'
            mm['rm_arm'] = 'M'
            # THE ANSWER MUST NOT BE IN THE M PROMPT -- but a naive substring test is
            # wrong here. A truncation edit makes the analogue a SUBSTRING of the input
            # SMILES, so `smi in prompt` flags 91 perfectly good rows whose analogue is
            # simply the input with a group removed. Verified: all 91 are substrings of
            # input_smiles and none appears in the reason or anywhere else. The same trap
            # cost 182 rows in build_potency_corpus.py, and the same fix applies -- test
            # outside the line that legitimately carries the input structure.
            inp = (r.get('input_smiles') or '')
            probe = mm['prompt'].replace(inp, '\x00') if inp else mm['prompt']
            if smi in probe:
                stat['LEAK_smiles_in_m_prompt'] += 1
                continue
            if inp and smi in inp:
                stat['analogue_is_substring_of_input'] += 1
            fm.write(json.dumps(mm) + '\n')
            spl_m[r.get('split')] += 1
        fr.close()
        fm.close()
        report[arm] = dict(stat=dict(stat), r_splits=dict(spl_r), m_splits=dict(spl_m))
        print(f'{arm}:')
        print(f'   source rows        {stat["rows"]:,}')
        print(f'   dropped: no SMILES line {stat["dropped_no_smiles_line"]:,}, '
              f'no reason {stat["dropped_no_reason"]:,}, '
              f'LEAK {stat["LEAK_smiles_in_m_prompt"]:,}')
        print(f'   R splits {dict(spl_r)}')
        print(f'   M splits {dict(spl_m)}')
        if stat['LEAK_smiles_in_m_prompt']:
            print('   !! rows were dropped because the target SMILES appeared in the M '
                  'prompt -- investigate before training')

    # carry a manifest so the provenance is not lost
    for d, which in ((a.out_r, 'R'), (a.out_m, 'M')):
        src_man = os.path.join(a.src, 'MANIFEST.json')
        base = json.load(open(src_man)) if os.path.exists(src_man) else {}
        base['derived'] = {
            'from': a.src, 'arm': which,
            'what': ('R: prompt -> design reason, no SMILES'
                     if which == 'R' else
                     'M: prompt + given reason -> SMILES only'),
            'splits_inherited_by_target': True,
            'report': report,
            'prior_result_14k': ('M works, R does not: M+chemist sentence 0.698 Tc vs '
                                 '0.518 on R sentence (p=3e-27); R vs mismatched sentence '
                                 '+0.007 (p=0.21, ns); R invents a residue in 27.1%'),
        }
        json.dump(base, open(os.path.join(d, 'MANIFEST.json'), 'w'), indent=1)
    print(f'\nwrote {a.out_r} and {a.out_m}')


if __name__ == '__main__':
    main()
