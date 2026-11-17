#!/usr/bin/env python3
"""Score the free-prompt sampling output of `sample_programmes.py`.

    python score_free_gens.py gens_btk_int_ext.jsonl [gens_mol1_int_ext.jsonl ...]

WHY NOT big_table.py. That script reads ONE completion per row and looks each row up in
`sft_out_g2/sft_pocket.jsonl` by pair id to find a reference analogue. Neither holds here:
`sample_programmes.py` writes a LIST of n generations per prompt, and these prompts are free
generation on targets that may have no bench row at all (ZAP70 has none in any corpus). Run as-is
it reports validity 0.000, which looks like total model failure and is really a shape mismatch --
so this scorer exists to keep that number from being quoted.

EVERY METRIC HERE IS REFERENCE-FREE except `tc_to_reference`, which is reported only when the
prompt file carried reference analogues and is NOT a quality measure: a different valid analogue
scores low. The reference analogues were never shown to the model.

GREEDY IS REPORTED SEPARATELY FROM SAMPLED, always. On v4 the sampled reward rose +0.117 while the
greedy holdout stayed flat, so pooling the two hides exactly the failure mode that mattered. The
`decode` field carries which is which.
"""
import collections
import json
import os
import re
import statistics
import sys

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import covalent_stats as C  # noqa: E402

RDLogger.DisableLog('rdApp.*')

AA = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE', 'LEU', 'LYS',
      'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'}

# The one unambiguous purpose form. `intent_axes.py`'s gerund and modal rules fire on the house
# template's "...while retaining the 2.80 A LEU168 hydrogen bond" and on "should remove", which are
# a preserved contact and a predicted consequence, not an aim -- 290 of 312 gerund hits were
# `retaining`. Only the infinitive of purpose is counted here.
GOAL = (r'(?:gain|form|pick\s+up|make|establish|improve|increase|reduce|lower|block|avoid|'
        r'prevent|enhance|exploit|engage|reach|occupy|fill|displace|mimic|probe|test|'
        r'strengthen|stabilis|stabiliz|target)')
INFINITIVE = re.compile(r'\b(?:in\s+order\s+to|so\s+as\s+to|to)\s+(?:\w+\s+){0,2}' + GOAL, re.I)


def canon(s):
    m = Chem.MolFromSmiles(s or '')
    return Chem.MolToSmiles(m) if m else None


def fp(s):
    m = Chem.MolFromSmiles(s or '')
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) if m else None


def heavy(s):
    m = Chem.MolFromSmiles(s or '')
    return m.GetNumHeavyAtoms() if m else None


def residues(text):
    return {m.group(0).upper() for m in re.finditer(r'[A-Z]{3}\d+', (text or '').upper())
            if m.group(0)[:3].upper() in AA}


def score(items, prompts):
    """items: [(prompt_row, generation)]. One row of the output table."""
    n = len(items)
    valid, canons = 0, []
    tc_in, tc_ref, hd = [], [], []
    wh_tot = wh_kept = 0
    g_hit = g_tot = 0
    fully = 0
    sent_n = inf_n = 0
    for pr, g in items:
        c = canon(g.get('gen_smiles'))
        if c:
            valid += 1
            canons.append(c)
            gf, inf_fp = fp(c), fp(pr['input_smiles'])
            if gf is not None and inf_fp is not None:
                tc_in.append(DataStructs.TanimotoSimilarity(gf, inf_fp))
            for ref in (pr.get('reference_smiles') or []):
                rf = fp(ref)
                if gf is not None and rf is not None:
                    tc_ref.append(DataStructs.TanimotoSimilarity(gf, rf))
            hg, hi = heavy(c), heavy(pr['input_smiles'])
            if None not in (hg, hi):
                hd.append(hg - hi)
            wi = C.warheads_in(pr['input_smiles'])
            if wi:
                wh_tot += 1
                if (C.warheads_in(c) or set()) & wi:
                    wh_kept += 1
        s = g.get('gen_sentence')
        named = residues(s)
        if named:
            tbl = set(pr.get('table_residues') or [])
            hit = sum(1 for x in named if x in tbl)
            g_hit += hit
            g_tot += len(named)
            fully += (hit == len(named))
        if s:
            sent_n += 1
            inf_n += bool(INFINITIVE.search(s))

    m = lambda x: round(statistics.mean(x), 3) if x else None   # noqa: E731
    return {
        'n': n,
        'validity': round(valid / n, 3) if n else None,
        'uniqueness': round(len(set(canons)) / valid, 3) if valid else None,
        'tc_to_input': m(tc_in),
        'tc_to_reference': m(tc_ref),
        'heavy_delta': m(hd),
        'warhead_kept': round(wh_kept / wh_tot, 3) if wh_tot else None,
        'warhead_n': wh_tot,
        'grounded_micro': round(g_hit / g_tot, 3) if g_tot else None,
        'fully_grounded': round(fully / sent_n, 3) if sent_n else None,
        'infinitive_of_purpose': round(inf_n / sent_n, 3) if sent_n else None,
    }


COLS = ['n', 'validity', 'uniqueness', 'tc_to_input', 'tc_to_reference', 'heavy_delta',
        'warhead_kept', 'warhead_n', 'grounded_micro', 'fully_grounded',
        'infinitive_of_purpose']


def main(paths):
    for path in paths:
        rows = [json.loads(l) for l in open(path)]
        by = collections.defaultdict(list)
        for r in rows:
            for g in r.get('generations') or []:
                by['sampled' if g.get('decode') != 'greedy' else 'greedy'].append((r, g))
                by['ALL'].append((r, g))

        tgt = sorted({r.get('target') for r in rows})
        caveat = ''
        if any(r.get('HELD_OUT_BUT_SELECTED_ON') for r in rows):
            caveat = ('  held-out-but-SELECTED-ON: every prompt sits in the val split the best '
                      'checkpoint was chosen on, so this is not a prospective test')
        if any(r.get('PREDICTED_GEOMETRY') for r in rows):
            caveat += '\n  PREDICTED geometry: the contact table is a Boltz pose, not a crystal'

        print('\n%s  (%d prompts, target %s)' % (os.path.basename(path), len(rows),
                                                 ','.join(t for t in tgt if t)))
        if caveat:
            print(caveat)
        print('| decode | ' + ' | '.join(COLS) + ' |')
        print('|---' * (len(COLS) + 1) + '|')
        for k in ('ALL', 'greedy', 'sampled'):
            if not by[k]:
                continue
            s = score(by[k], rows)
            print('| %s | ' % k + ' | '.join('-' if s[c] is None else str(s[c]) for c in COLS)
                  + ' |')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
