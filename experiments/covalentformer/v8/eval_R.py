#!/usr/bin/env python
"""A scorecard for R checkpoints that does NOT require R to emit a molecule.

WHY THIS EXISTS. Every "R arm" number this campaign has reported was really the R->M pipeline:
R wrote a rationale, M built a molecule from it, and the MOLECULE was scored exact/series. R
itself emits no molecule, so exact% was never a measurement of R. Worse, the one metric that is
natively R's -- eval loss -- has been shown on this project to ANTI-select: within one arm the
loss-best checkpoint scored +0.003 on the downstream gap while a later checkpoint scored +0.020.
So R needs its own metrics, computable from R's text alone, before any chemist sees it.

WHAT IS AND IS NOT A METRIC HERE. Five of the six below are automatic and cheap; the sixth,
chemist rating, is the only one that measures whether a rationale is a good DESIGN IDEA, and it
is deliberately left to build_v8_panel.py. The automatic five are screens: they catch collapse,
echoing and ungroundedness, and they rank arms only on those axes. An arm that passes all five
can still be useless, which is exactly what the chemist panel is for.

  1. diversity      distinct rationales per prompt / samples per prompt. 1.0 = never repeats.
                    Catches mode collapse. v8bR measured 8.0/8 = 1.00, so collapse is NOT the
                    failure mode and this metric is a guard, not a discriminator.

  2. states_change  fraction naming a functional group the edit added or removed, direction-aware.
                    This is the CONTRACT axis, not a quality axis: v6 names the group 35.6% of the
                    time and v8 79.4%, and the campaign's goal is design intent, so LOWER is the
                    target. Reported, never summed into a score.
                    CAVEAT, measured: the group vocabulary has 28 entries, and 73.2% of the rows it
                    called "names nothing" in fact named a product group outside that list
                    ("methyl glycinate", "norleucine"). So states_change is a FLOOR on how often
                    the text gives the answer away, never a ceiling. Do not read a low value as
                    evidence of design intent.

  3. grounded       fraction of residue mentions that appear in the prompt's own contact table.
                    An R that invents residues is fabricating, and this is the one axis where a
                    high score is unambiguously good. Prior rounds measured 92.5% on sec7.

  4. specificity    the same-document null. Score each rationale against its OWN input and against
                    another input FROM THE SAME PAPER, and report the gap. A rationale that scores
                    equally on a sibling is describing the paper, not the molecule. This project
                    retracted a whole specificity claim once because the null was cross-paper, so
                    the null here is same-paper by construction.

  5. echo           fraction of rationales that are a near-copy of the prompt's own text. Cheap
                    fabrication check; MUST read ~0.

USAGE
  python eval_R.py --gens label=R.gens.jsonl [label2=...] --out scorecard.json
"""
from __future__ import annotations
import argparse
import collections
import json
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rationale_leak import COMPILED, counts            # noqa: E402
from rdkit import RDLogger                              # noqa: E402
RDLogger.DisableLog('rdApp.*')

RESIDUE = re.compile(
    r'\b(ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|TRP|TYR|VAL)\s*-?\s*(\d{1,4})\b',
    re.I)


def norm(s):
    return re.sub(r'[^a-z0-9 ]', '', re.sub(r'\s+', ' ', (s or '').strip().lower()))


def states_change(inp, ana, sentence):
    """Direction-aware: does the text name a group the edit added OR removed?"""
    ci, ca = counts(inp), counts(ana)
    s = (sentence or '').lower()
    if ci is None or ca is None or not s:
        return None
    added = [k for k in COMPILED if ca[k] > ci[k]]
    removed = [k for k in COMPILED if ca[k] < ci[k]]
    if not added and not removed:
        return None
    return bool([g for g in added + removed if any(w in s for w in COMPILED[g][1])])


def token_overlap(a, b):
    ta, tb = set(norm(a).split()), set(norm(b).split())
    return len(ta & tb) / max(1, len(ta))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens', nargs='+', required=True, help='label=path.jsonl')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    report = {}
    hdr = ('%-26s %7s %9s %9s %9s %9s %9s' %
           ('arm', 'rows', 'divers', 'states_ch', 'grounded', 'specific', 'echo'))
    print(hdr)
    print('-' * len(hdr))

    for spec in a.gens:
        label, path = spec.split('=', 1)
        rows = [json.loads(l) for l in open(path) if l.strip()]
        byprompt = collections.defaultdict(list)
        for r in rows:
            byprompt[r.get('pair')].append(r)

        # 1. diversity
        div = [len({norm(x.get('completion')) for x in v}) / max(1, len(v))
               for v in byprompt.values()]

        # 2. states_change
        sc = [states_change(x.get('input_smiles'), x.get('ref_analogue'), x.get('completion'))
              for x in rows]
        sc = [v for v in sc if v is not None]

        # 3. grounded -- residues cited that the prompt's own table contains.
        gr_num = gr_den = 0
        for x in rows:
            table = (x.get('prompt') or x.get('MODEL_INPUT') or '')
            cited = {('%s%s' % m).upper() for m in RESIDUE.findall(x.get('completion') or '')}
            if not cited or not table:
                continue
            have = {('%s%s' % m).upper() for m in RESIDUE.findall(table)}
            gr_num += len(cited & have)
            gr_den += len(cited)

        # 4. specificity against the SAME-PAPER sibling, on the reference rationale.
        bydoc = collections.defaultdict(list)
        for p, v in byprompt.items():
            bydoc[v[0].get('doc_id')].append((p, v))
        own, sib = [], []
        for doc, items in bydoc.items():
            if len(items) < 2:
                continue
            for i, (p, v) in enumerate(items):
                ref = v[0].get('ref_sentence') or ''
                alt = items[(i + 1) % len(items)][1][0].get('ref_sentence') or ''
                if not ref or not alt:
                    continue
                best = max(token_overlap(ref, x.get('completion') or '') for x in v)
                balt = max(token_overlap(alt, x.get('completion') or '') for x in v)
                own.append(best)
                sib.append(balt)

        # 5. echo
        ech = []
        for x in rows:
            src = (x.get('prompt') or x.get('MODEL_INPUT') or x.get('input_smiles') or '')
            ech.append(1.0 if src and norm(x.get('completion')) and
                       norm(x.get('completion')) in norm(src) else 0.0)

        m = {
            'rows': len(rows),
            'prompts': len(byprompt),
            'diversity': round(statistics.mean(div), 4) if div else None,
            'states_change': round(100 * sum(sc) / len(sc), 2) if sc else None,
            'grounded': round(100 * gr_num / gr_den, 2) if gr_den else None,
            'grounded_den': gr_den,
            'specificity_own': round(statistics.mean(own), 4) if own else None,
            'specificity_sib': round(statistics.mean(sib), 4) if sib else None,
            'specificity_gap': round(statistics.mean(own) - statistics.mean(sib), 4) if own else None,
            'echo': round(100 * statistics.mean(ech), 2) if ech else None,
            'words_mean': round(statistics.mean(
                [len((x.get('completion') or '').split()) for x in rows]), 1),
        }
        report[label] = m
        print('%-26s %7d %9s %9s %9s %9s %9s' % (
            label, m['rows'],
            m['diversity'], m['states_change'],
            m['grounded'] if m['grounded'] is not None else 'n/a',
            m['specificity_gap'], m['echo']))

    print('\nspecificity_gap = mean overlap with OWN reference minus with a SAME-PAPER sibling.')
    print('A gap near 0 means the rationale describes the paper, not the molecule.')
    print('states_change is a CONTRACT axis and a FLOOR (28-group vocabulary): lower is the goal,')
    print('but a low value is NOT evidence of design intent -- only a chemist panel settles that.')
    if a.out:
        json.dump(report, open(a.out, 'w'), indent=2)
        print('\nwrote %s' % a.out)


if __name__ == '__main__':
    main()
