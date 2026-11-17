#!/usr/bin/env python
"""Score generations from the common literature eval set. One scorer for every arm.

WHAT IS MEASURED, and why each one is here rather than a loss.

  valid / parses          a proposal that is not a molecule is not a proposal.
  identical to input      THE BASELINE THAT MATTERS. 90% of a reference analogue's SMILES tokens
                          are a subsequence of its input, so copying the input scores well on
                          anything token-based. A model that mostly echoes its input has learned
                          the format, not the chemistry, and this is the number that says so.
  exact match to ref      the paper's actual next compound. Rare, and an underestimate of quality
                          (many good analogues are not the one the authors made), so it is a floor.
  Tanimoto to ref         how close the proposal is to what the chemists did.
  edit size               heavy-atom change, against the reference pair's. A model drifting to
                          much larger edits is not doing hit-to-lead.
  reason grounding        of the residues the model NAMES in its reason, how many appear in the
                          contact table it was given. This is the pocket claim, scored on the
                          model's own output -- the corpus itself only manages 24%, so an arm
                          that beats its training data here is doing something real and one that
                          falls below it is hallucinating residue names from the target.
  uniqueness              distinct molecules per distinct prompt, which only means something when
                          sampling; under greedy decoding it reports the set's redundancy.

Scored separately for the potency-improving and non-improving halves, because the 5k arm never
saw a non-improving pair and a pooled number would hide that.

    python experiments/covalentformer/score_lit_eval.py --gens gens_lit9k.jsonl --tag lit9k
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
AA3 = ('Ala Arg Asn Asp Cys Gln Glu Gly His Ile Leu Lys Met Phe Pro Ser Thr Trp Tyr Val').split()
AA = {a.upper() for a in AA3}
RES_RE = re.compile(r'\b(%s)[\s\-]?(\d{1,4})\b' % '|'.join(AA3 + [a.upper() for a in AA3]), re.I)
SMI_RE = re.compile(r'SMILES:\s*(\S+)')


def table_residues(prompt):
    out = set()
    body = prompt.split('interaction\n', 1)
    if len(body) < 2:
        return out
    for line in body[1].splitlines():
        if line.startswith('NOTHING WITHIN'):
            break
        p = line.split()
        if len(p) >= 3 and '.' in p[2]:
            m = re.match(r'^([A-Za-z]{3})(\d{1,4})$', p[2].split('.')[0])
            if m and m.group(1).upper() in AA:
                out.add((m.group(1).upper(), int(m.group(2))))
    return out


def named_residues(text):
    return {(m.group(1).upper(), int(m.group(2)))
            for m in RES_RE.finditer(text or '') if m.group(1).upper() in AA}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens', required=True, help='output of gen_from_prompts.py')
    ap.add_argument('--eval', default='data/pocketpair_lit/lit_common_eval.jsonl')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--out', default='data/pocketpair_lit/eval_scores.json')
    a = ap.parse_args()

    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    fpg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    ev = {r['eval_id']: r for r in (json.loads(l) for l in open(
        os.path.join(ROOT, a.eval) if not os.path.exists(a.eval) else a.eval))}
    gens = [json.loads(l) for l in open(a.gens)]
    print('%s: %d generations over %d eval rows' % (a.tag, len(gens), len(ev)))

    def canon(s):
        m = Chem.MolFromSmiles(s or '')
        return (Chem.MolToSmiles(m), m) if m else (None, None)

    def fp(m):
        return fpg.GetFingerprint(m)

    buckets = {'all': [], 'improving': [], 'non_improving': []}
    per_prompt = collections.defaultdict(set)
    for g in gens:
        r = ev.get(g.get('eval_id')) or ev.get(g.get('task_id'))
        if r is None:
            continue
        text = g.get('generation') or g.get('completion') or g.get('output') or ''
        # PREFER THE GENERATOR'S OWN EXTRACTION. gen_from_prompts.py pulls the SMILES with
        # eval_sft's extractor and ships it as `gen_smiles`; re-finding it here with a second
        # regex is how two runs of the same model come to disagree about validity. The regex is
        # only the fallback for generations produced before that field existed.
        smi = g.get('gen_smiles')
        if not smi:
            m = SMI_RE.search(text)
            smi = m.group(1) if m else None
        cg, mg = canon(smi)
        ci, mi = canon(r['input_smiles'])
        cr, mr = canon(r['ref_analogue_smiles'])
        reason = text.split('SMILES:')[0].strip()
        tr = table_residues(r['prompt'])
        nr = named_residues(reason)
        rec = {
            'valid': cg is not None,
            'same_as_input': bool(cg and ci and cg == ci),
            'exact': bool(cg and cr and cg == cr),
            'tc_ref': (DataStructs.TanimotoSimilarity(fp(mg), fp(mr)) if mg and mr else None),
            'tc_input': (DataStructs.TanimotoSimilarity(fp(mg), fp(mi)) if mg and mi else None),
            'dha': (mg.GetNumHeavyAtoms() - mi.GetNumHeavyAtoms()) if mg and mi else None,
            'dha_ref': (mr.GetNumHeavyAtoms() - mi.GetNumHeavyAtoms()) if mr and mi else None,
            'names_residue': bool(nr),
            'res_named': len(nr),
            'res_in_table': len(nr & tr),
            'reason_words': len(reason.split()),
        }
        if cg:
            per_prompt[r['prompt']].add(cg)
        buckets['all'].append(rec)
        buckets['improving' if r['in_5k'] else 'non_improving'].append(rec)

    def pct(rs, k):
        n = len(rs)
        return 100.0 * sum(1 for x in rs if x[k]) / n if n else float('nan')

    def mean(rs, k):
        v = [x[k] for x in rs if x[k] is not None]
        return sum(v) / len(v) if v else float('nan')

    summary = {}
    for name, rs in buckets.items():
        if not rs:
            continue
        named = sum(x['res_named'] for x in rs)
        intab = sum(x['res_in_table'] for x in rs)
        s = {
            'n': len(rs),
            'valid_pct': round(pct(rs, 'valid'), 1),
            'identical_to_input_pct': round(pct(rs, 'same_as_input'), 1),
            'exact_match_ref_pct': round(pct(rs, 'exact'), 1),
            'mean_tc_to_ref': round(mean(rs, 'tc_ref'), 3),
            'mean_tc_to_input': round(mean(rs, 'tc_input'), 3),
            'mean_heavy_atom_delta': round(mean(rs, 'dha'), 2),
            'ref_mean_heavy_atom_delta': round(mean(rs, 'dha_ref'), 2),
            'rows_naming_a_residue_pct': round(pct(rs, 'names_residue'), 1),
            'residue_mentions': named,
            'residue_mentions_in_table_pct': (round(100.0 * intab / named, 1) if named else None),
            'mean_reason_words': round(mean(rs, 'reason_words'), 1),
        }
        summary[name] = s
    summary['distinct_molecules_per_prompt'] = (
        round(sum(len(v) for v in per_prompt.values()) / len(per_prompt), 2) if per_prompt else None)

    print()
    keys = [k for k in ('all', 'improving', 'non_improving') if k in summary]
    fields = [k for k in summary[keys[0]]]
    print('%-34s %s' % ('', ''.join('%16s' % k for k in keys)))
    for f in fields:
        print('%-34s %s' % (f, ''.join('%16s' % summary[k].get(f) for k in keys)))
    print('\ndistinct molecules per prompt: %s' % summary['distinct_molecules_per_prompt'])

    path = os.path.join(ROOT, a.out) if not os.path.isabs(a.out) else a.out
    all_scores = json.load(open(path)) if os.path.exists(path) else {}
    all_scores[a.tag] = summary
    json.dump(all_scores, open(path, 'w'), indent=1)
    print('wrote %s [%s]' % (path, ', '.join(sorted(all_scores))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
