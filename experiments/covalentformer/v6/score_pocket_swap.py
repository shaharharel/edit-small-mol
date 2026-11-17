#!/usr/bin/env python3
"""Score the mol1 pocket-swap ablation: is the pocket read, or is it decoration?

THE DECISIVE MEASURE IS CITATION PROVENANCE, not molecular novelty. Of the residues a generation
cites, how many are in the table that generation was actually shown, and how many are the TRUE
ZAP70 residues? The two sets are disjoint by construction in `swap_target` (except CYS346, which
is the covalent anchor and is held constant in every arm, so it is excluded from both counts).

    reads the table      shown_frac stays high in swap_target, true_frac collapses
    pattern-matches      true_frac stays high in swap_target, shown_frac collapses
    says nothing useful  both collapse -- check validity before concluding anything

Three secondary measures, reported but not load-bearing, because a model can read a pocket and
still propose the same chemistry:

    molecule overlap     Jaccard of the generated SMILES sets between each arm and `true`. If a
                         wrong pocket produces the same molecules, the pocket is not steering
                         chemistry even if it is steering prose.
    edit geometry        median |d_heavy| and scaffold-hop rate per arm, same definitions as
                         analyze_edit_geometry.py (hop = Murcko GENERIC skeleton changes).
    validity             parseable-SMILES rate, so a collapse is not mistaken for an effect.

WHAT WOULD MAKE THIS A NULL RESULT, stated before the numbers exist: if swap_target's true_frac is
statistically indistinguishable from true's, the model is citing ZAP70 from the SMILES and the
pocket conditioning is decorative. That is a publishable negative and it changes the paper's title.
A Fisher exact test on cited-residue counts (shown vs not-shown) between `true` and `swap_target`
is the test of record; the per-arm bootstrap CI is for the figure.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re

RES_RE = re.compile(r'\b([A-Z]{3})\s?(\d{2,4})\b')
ANCHOR = 'CYS346'      # the covalent anchor, constant in every arm, excluded from both counts


def cited_residues(text):
    """Residues named in a generated sentence, normalised to RES+NUM."""
    out = set()
    for aa, num in RES_RE.findall(text or ''):
        out.add('%s%s' % (aa, num))
    return out


def _rd():
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold as MS
    RDLogger.DisableLog('rdApp.*')
    return Chem, MS


def generic_skeleton(smi, Chem, MS):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        return Chem.MolToSmiles(MS.MakeScaffoldGeneric(MS.GetScaffoldForMol(m)))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens', required=True, help='generations jsonl from sample_programmes.py')
    ap.add_argument('--prompts', default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'mol1_pocket_swap.jsonl'))
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    Chem, MS = _rd()

    # the prompt file carries, per row, which arm it is and which residues it showed
    meta = {}
    for line in open(a.prompts):
        r = json.loads(line)
        if r.get('swap_arm') and r['swap_arm'] != 'excluded':
            meta[r['pair']] = r
    true_set = None
    for r in meta.values():
        true_set = set(r['true_table_residues']) - {ANCHOR}
        break

    per_arm = collections.defaultdict(lambda: dict(
        n=0, valid=0, cited_shown=0, cited_true=0, cited_other=0,
        gens_with_citation=0, smiles=[], dheavy=[], hops=0, hop_n=0))

    inp = None
    for line in open(a.gens):
        r = json.loads(line)
        m = meta.get(r.get('pair'))
        if m is None:
            continue
        arm = m['swap_arm']
        shown = set(m['table_residues']) - {ANCHOR}
        inp = inp or m['input_smiles']
        gens = r.get('generations') or [r]
        for g in gens:
            d = per_arm[arm]
            d['n'] += 1
            smi = g.get('gen_smiles') or g.get('smiles')
            sent = g.get('gen_sentence') or g.get('sentence') or g.get('text') or ''
            mol = Chem.MolFromSmiles(str(smi)) if smi else None
            if mol is not None:
                d['valid'] += 1
                d['smiles'].append(Chem.MolToSmiles(mol))
                mi = Chem.MolFromSmiles(inp)
                if mi is not None:
                    d['dheavy'].append(abs(mol.GetNumHeavyAtoms() - mi.GetNumHeavyAtoms()))
                    si, sg = generic_skeleton(inp, Chem, MS), generic_skeleton(smi, Chem, MS)
                    if si and sg:
                        d['hop_n'] += 1
                        d['hops'] += int(si != sg)
            cit = cited_residues(sent) - {ANCHOR}
            if cit:
                d['gens_with_citation'] += 1
            d['cited_shown'] += len(cit & shown)
            d['cited_true'] += len(cit & true_set)
            d['cited_other'] += len(cit - shown - true_set)

    # ---- summarise ---------------------------------------------------------
    ref = set(per_arm['true']['smiles'])
    summary = {}
    for arm, d in per_arm.items():
        tot = d['cited_shown'] + d['cited_true'] + d['cited_other']
        # in every arm except swap_target `shown` and `true` are the same set, so shown_frac and
        # true_frac coincide there by construction; swap_target is the arm that separates them
        summary[arm] = dict(
            n=d['n'], valid=d['valid'],
            valid_rate=round(d['valid'] / d['n'], 4) if d['n'] else None,
            citing_gens=d['gens_with_citation'],
            cited_total=tot,
            cited_shown=d['cited_shown'], cited_true=d['cited_true'],
            cited_other=d['cited_other'],
            shown_frac=round(d['cited_shown'] / tot, 4) if tot else None,
            true_frac=round(d['cited_true'] / tot, 4) if tot else None,
            n_unique_smiles=len(set(d['smiles'])),
            jaccard_to_true=(round(len(set(d['smiles']) & ref) / len(set(d['smiles']) | ref), 4)
                             if d['smiles'] and ref else None),
            median_dheavy=(sorted(d['dheavy'])[len(d['dheavy']) // 2] if d['dheavy'] else None),
            hop_frac=round(d['hops'] / d['hop_n'], 4) if d['hop_n'] else None)

    # ---- the test of record ------------------------------------------------
    fisher = None
    if 'true' in summary and 'swap_target' in summary:
        try:
            from scipy.stats import fisher_exact
            t, s = per_arm['true'], per_arm['swap_target']
            # cited-a-TRUE-residue vs cited-anything-else, true arm vs swapped arm
            table = [[t['cited_true'], t['cited_shown'] + t['cited_other'] - t['cited_true']],
                     [s['cited_true'], s['cited_shown'] + s['cited_other']]]
            odds, p = fisher_exact(table)
            fisher = dict(table=table, odds_ratio=odds, p=p)
        except Exception as e:
            fisher = dict(error=str(e))

    out = dict(summary=summary, true_residues=sorted(true_set), anchor_excluded=ANCHOR,
               fisher_true_vs_swap=fisher)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)

    print('%-16s %5s %6s %7s %10s %10s %9s %8s %7s' % (
        'arm', 'n', 'valid', 'cited', 'shown_frac', 'true_frac', 'jac_true', 'dheavy', 'hop'))
    for arm in ('true', 'swap_target', 'shuffle_residue', 'shuffle_dist', 'strip_pocket'):
        s = summary.get(arm)
        if not s:
            continue
        print('%-16s %5d %6d %7d %10s %10s %9s %8s %7s' % (
            arm, s['n'], s['valid'], s['cited_total'], s['shown_frac'], s['true_frac'],
            s['jaccard_to_true'], s['median_dheavy'], s['hop_frac']))
    if fisher and 'p' in fisher:
        print('\nFisher (true-residue citations, true vs swap_target): OR=%.3g p=%.3g'
              % (fisher['odds_ratio'], fisher['p']))
    print('\nRead it as the module docstring says: if swap_target keeps citing the TRUE residues,')
    print('the pocket is decoration and the paper cannot claim pocket-awareness.')
    print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
