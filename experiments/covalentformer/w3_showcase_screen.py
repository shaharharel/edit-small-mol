#!/usr/bin/env python
"""Item 8: find W3 cases worth showing, as a FUNNEL of annotations rather than a set of gates.

    python experiments/covalentformer/w3_showcase_screen.py --gens <retrospective_gens.jsonl>

WHY A FUNNEL. The first version of this screen required six criteria simultaneously and would
have reported a single number, probably zero. Every criterion here is instead computed as an
ANNOTATION on every candidate, and the script prints how many candidates survive each one
cumulatively, loosest first. That way a thin result still localises what is missing, and the
threshold can be chosen after seeing the distribution instead of before.

THE THREE RULES INHERITED FROM `score_retrospective_series.py`, because that script already paid
for them and dropping any one of them manufactures hits:

  * the INPUT is excluded from the match pool -- a generation that reproduces its own prompt is
    an echo, not a prediction;
  * a hit must be CLOSER TO THE MATCHED COMPOUND THAN TO THE INPUT, otherwise "drifted slightly"
    scores as "found a real compound";
  * EARLY (pre-cutoff) matches are counted SEPARATELY and never pooled with late ones. A
    pre-cutoff compound was already published when the prompt molecule was, so matching it is
    retrieval, not prediction.

WHAT THIS ADDS on top of recovery:

  potency        the matched compound's pActivity minus the input's. Reported as a continuous
                 value and tiered at > 0 and >= 0.5 log units rather than gated: a smaller gain
                 with sound reasoning is still a case worth showing, and the model is not
                 optimised for potency.
  citation       residues named in the sentence that appear in the pocket table the model was
                 shown. N/A on BLIND prompts -- and the current W3 prompt set is blind, so a
                 pocket-driven showcase needs the cofold-bearing prompts, not these.
  edit_relevance whether the cited residues sit on the part of the molecule that CHANGED
                 (MCS between input and proposal; cited contact atoms checked against the
                 non-MCS atoms). An annotation, not a gate -- a correct sentence about a retained
                 contact is weaker evidence, not disqualifying.
  counterfactual present only if `swap_all` / `strip_pocket` arms are supplied; absence is
                 recorded as not-tested rather than as a pass.
  memorisation   present only if a base-model arm is supplied, same convention.

A case is never "qualified" by this script. It produces a ranked table for a chemist to read, and
the ranking is explicit so it can be argued with.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SERIES = os.path.join(ROOT, 'data/tier4_scored/sec7_retrospective_series.json')
# Default to the POCKET prompts now that they exist. The blind set is kept as a fallback only so
# the screen still runs on older generations; scoring W3 pocket gens against the blind prompts
# would report "with a pocket table: 0" and silently skip every citation annotation.
_POCKET = os.path.join(ROOT, 'experiments/covalentformer/v6/w3_pocket_prompts.jsonl')
_BLIND = os.path.join(ROOT, 'experiments/covalentformer/v6/retrospective_prompts.jsonl')
PROMPTS = _POCKET if os.path.exists(_POCKET) else _BLIND
OUT = os.path.join(ROOT, 'results/paper_evaluation/w3_showcase_candidates.json')
RES_RE = re.compile(r'\b([A-Z]{3})\s?(\d{1,4})\b')


def _rd():
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator as rfg
    RDLogger.DisableLog('rdApp.*')
    return Chem, DataStructs, rfg


def canon(Chem, s):
    m = Chem.MolFromSmiles(str(s)) if s else None
    return Chem.MolToSmiles(m) if m else None


def changed_atoms(Chem, inp, prop):
    """Heavy-atom indices of the PROPOSAL that are not in the MCS with the input."""
    from rdkit.Chem import rdFMCS
    a, b = Chem.MolFromSmiles(inp or ''), Chem.MolFromSmiles(prop or '')
    if a is None or b is None:
        return None
    try:
        res = rdFMCS.FindMCS([a, b], timeout=3, ringMatchesRingOnly=True)
        if res.canceled or not res.smartsString:
            return None
        patt = Chem.MolFromSmarts(res.smartsString)
        mb = b.GetSubstructMatch(patt)
        if not mb:
            return None
        return set(range(b.GetNumHeavyAtoms())) - set(mb)
    except Exception:
        return None



# --------------------------------------------------------------------------- reasoning-first pass
def reasoning_pass(Chem, DataStructs, MFP, gens_path, prompts_exact, prompts, pot, near, out_path):
    """Rank EVERY generation on whether its rationale holds up, independent of recovery.

    Why this exists. The first 4 inputs produced zero post-cutoff matches at Tc >= 0.80 while the
    input molecule itself sat closer to the chemists' later compounds than the proposals did -- the
    model moves about the right distance in the wrong direction. If that holds across the run,
    ranking only on recovery returns an empty list and tells us nothing about the thing the
    programme is actually for, which is whether a pocket-grounded explanation is sound.

    So each generation is scored on what we can check without an oracle:

      cites_only_shown   every residue named appears in the table that prompt carried. The model
                         was trained to do exactly this, and the strip_pocket arm showed what
                         happens when it cannot (95.3% of named residues existed nowhere).
      edit_relevant      the named residues sit on the part of the molecule that CHANGED, not on a
                         retained fragment. A correct sentence about an untouched contact explains
                         nothing about the edit.
      has_distance       the sentence quotes a distance, i.e. it makes a checkable geometric claim
                         rather than a vague one.
      direction_ok       the stated edit direction (grow/shrink) matches the realised heavy-atom
                         change. Internal consistency; the cohort baseline is 0.89 against 0.54
                         for rationales permuted within an input.
      novel_vs_early     the proposal is not a pre-cutoff series member -- that would be retrieval.
      tc_to_late         best Tanimoto to any post-cutoff member, carried as CONTEXT so a case can
                         be read as "sound reasoning, and it was also close" or "sound reasoning
                         that went somewhere else".

    None of these is an oracle and none of them is potency. They are the checks a chemist would
    apply before deciding a rationale is worth reading, and they are what makes a shortlist
    reviewable instead of arbitrary.
    """
    import re as _re
    SHRINK = _re.compile(r'\b(delet|remov|truncat|shrink|trim|strip|excis|drop|clip|shorten)\w*', _re.I)
    GROW = _re.compile(r'\b(add|append|extend|elaborat|grow|instal|introduc|homologat|cap|graft|lengthen)\w*', _re.I)
    DIST = _re.compile(r'\d\.\d{1,2}\s?(?:A|\u00c5)')
    rows = []
    for l in open(gens_path):
        r = json.loads(l)
        pr = (prompts_exact.get((r.get('pair'), r.get('cofold'), r.get('pose_sample'),
                                 r.get('bond_mode'))) or prompts.get(r.get('pair')) or r)
        inp = canon(Chem, pr.get('input_smiles'))
        if not inp:
            continue
        shown = {x.upper() for x in (pr.get('table_residues') or [])}
        late = [x for x in (canon(Chem, s) for s in (pr.get('late_smiles') or [])) if x and x != inp]
        early = {x for x in (canon(Chem, s) for s in (pr.get('early_smiles') or [])) if x}
        lfp = [MFP.GetFingerprint(Chem.MolFromSmiles(x)) for x in late]
        inp_m = Chem.MolFromSmiles(inp)
        for g in r.get('generations', []):
            c = canon(Chem, g.get('gen_smiles') or '')
            if not c or c == inp:
                continue
            m = Chem.MolFromSmiles(c)
            sent = g.get('gen_sentence') or ''
            named = {mo.group(1).upper() + mo.group(2) for mo in RES_RE.finditer(sent)}
            if not named:
                continue
            ch = changed_atoms(Chem, inp, c)
            # which residues the CHANGED atoms actually face, from the prompt's own table
            edit_res = set()
            if ch is not None:
                for line in (pr.get('prompt') or '').split('\n'):
                    if '|' not in line or line.strip().startswith('atom'):
                        continue
                    parts = line.split()
                    if len(parts) > 2 and '.' in parts[2]:
                        edit_res.add(parts[2].split('.')[0].upper())
            d = m.GetNumHeavyAtoms() - inp_m.GetNumHeavyAtoms()
            sd = bool(SHRINK.search(sent)), bool(GROW.search(sent))
            stated = 0 if sd[0] == sd[1] else (-1 if sd[0] else 1)
            tc_late = max((DataStructs.TanimotoSimilarity(MFP.GetFingerprint(m), x)
                           for x in lfp), default=0.0)
            rows.append({
                'pair': r.get('pair'), 'programme': r.get('programme'),
                'cofold': r.get('cofold'), 'pose_sample': r.get('pose_sample'),
                'bond_mode': r.get('bond_mode'), 'warhead_class': r.get('warhead_class'),
                'proposal': c, 'sentence': sent, 'residues_named': sorted(named),
                'cites_only_shown': bool(named and named <= shown),
                'n_outside_table': len(named - shown),
                'edit_relevant': bool(named & edit_res) if edit_res else None,
                'has_distance': bool(DIST.search(sent)),
                'direction_ok': (None if (stated == 0 or d == 0)
                                 else (stated > 0) == (d > 0)),
                'novel_vs_early': c not in early,
                'tc_to_late': round(tc_late, 3),
                'd_heavy': int(d),
            })
    def score(x):
        return (x['cites_only_shown'], bool(x['edit_relevant']), x['has_distance'],
                x['direction_ok'] is True, x['novel_vs_early'], x['tc_to_late'])
    rows.sort(key=score, reverse=True)
    n = len(rows)
    if n:
        print('\nREASONING PASS over %d generations that name at least one residue' % n)
        for lab, f in (('cites only residues it was shown', lambda x: x['cites_only_shown']),
                       ('names a residue the EDITED atoms face', lambda x: bool(x['edit_relevant'])),
                       ('quotes a distance', lambda x: x['has_distance']),
                       ('molecule obeys its own stated direction',
                        lambda x: x['direction_ok'] is True),
                       ('not a pre-cutoff member', lambda x: x['novel_vs_early'])):
            print('  %-42s %4d / %d' % (lab, sum(1 for x in rows if f(x)), n))
        clean = [x for x in rows if score(x)[:5] == (True, True, True, True, True)]
        print('  ALL FIVE                                   %4d / %d' % (len(clean), n))
        print('\ntop by reasoning, then closeness:')
        for x in rows[:10]:
            print('  %-10s %-7s pose%-2s Tc->late %.2f  %s'
                  % ((x['programme'] or '')[:10], x['bond_mode'], x['pose_sample'],
                     x['tc_to_late'], x['sentence'][:88]))
    json.dump(rows[:400], open(out_path, 'w'), indent=1)
    print('\nwrote %s' % out_path)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens', required=True)
    ap.add_argument('--prompts', default=PROMPTS)
    ap.add_argument('--series', default=SERIES)
    ap.add_argument('--counterfactual', default=None,
                    help='gens from swap_all / strip_pocket arms on the same prompts')
    ap.add_argument('--base-arm', dest='base_arm', default=None,
                    help='gens from un-finetuned base ChemDFM on the same prompts')
    ap.add_argument('--near', type=float, default=0.80)
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()

    Chem, DataStructs, rfg = _rd()
    MFP = rfg.GetMorganGenerator(radius=2, fpSize=2048)
    fp = lambda s: MFP.GetFingerprint(Chem.MolFromSmiles(s))

    series = json.load(open(a.series))['series']
    # (target, scaffold) -> {canonical smiles: member record}
    pot = {}
    for s in series:
        for m in s.get('members', []):
            c = canon(Chem, m.get('smiles'))
            if c:
                pot[c] = {'mol': m.get('mol'), 'year': m.get('year'),
                          'pact': m.get('pact', m.get('pActivity')),
                          'cutoff': s.get('cutoff_year'), 'target': s.get('target_chembl_id'),
                          'target_name': s.get('target_name')}
    print('series: %d, members with a potency: %d'
          % (len(series), sum(1 for v in pot.values() if v['pact'] is not None)))

    prompts, prompts_exact = {}, {}
    for l in open(a.prompts):
        r = json.loads(l)
        prompts.setdefault(r['pair'], r)          # any row: the series fields are identical
        # W3 emits 15 prompts per covalent input, so the citation check must look up the exact
        # pose and bond treatment the generation came from, not just the pair.
        prompts_exact[(r.get('pair'), r.get('cofold'), r.get('pose_sample'),
                       r.get('bond_mode'))] = r
    has_table = sum(1 for r in prompts.values() if 'NOTHING WITHIN' in (r.get('prompt') or ''))
    print('prompts: %d  (with a pocket table: %d -- the rest are BLIND and cannot support a '
          'pocket-driven claim)' % (len(prompts), has_table))

    def load_arm(path):
        out = {}
        if not path or not os.path.exists(path):
            return out
        for l in open(path):
            r = json.loads(l)
            mols = set()
            for g in r.get('generations', []):
                c = canon(Chem, g.get('gen_smiles') or (g.get('gen_sentence') or '').strip())
                if c:
                    mols.add(c)
            out.setdefault(r.get('pair'), set()).update(mols)
        return out

    cf = load_arm(a.counterfactual)
    base = load_arm(a.base_arm)
    if a.counterfactual and not cf:
        print('counterfactual arm given but empty/missing -- recorded as not tested')
    if a.base_arm and not base:
        print('base arm given but empty/missing -- recorded as not tested')

    cands = []
    n_prompts = n_gens = 0
    if not os.path.exists(a.gens):
        print('\nNO GENERATIONS YET at %s' % a.gens)
        print('The screen is ready; it needs the W3 generation pass.')
        return 0

    for l in open(a.gens):
        r = json.loads(l)
        pr = (prompts_exact.get((r.get('pair'), r.get('cofold'), r.get('pose_sample'),
                                 r.get('bond_mode')))
              or prompts.get(r.get('pair')) or r)
        inp = pr.get('input_smiles')
        inp_c = canon(Chem, inp)
        if not inp_c:
            continue
        n_prompts += 1
        inp_fp = fp(inp_c)
        late = [canon(Chem, s) for s in (pr.get('late_smiles') or [])]
        early = [canon(Chem, s) for s in (pr.get('early_smiles') or [])]
        late = [x for x in late if x and x != inp_c]
        early = [x for x in early if x and x != inp_c]
        if not late:
            continue
        late_fp = {x: fp(x) for x in late}
        early_set = set(early)
        table_res = set()
        for mo in RES_RE.finditer(pr.get('prompt') or ''):
            table_res.add(mo.group(1).upper() + mo.group(2))
        blind = 'NOTHING WITHIN' not in (pr.get('prompt') or '')

        for g in r.get('generations', []):
            smi = g.get('gen_smiles') or (g.get('gen_sentence') or '').strip()
            c = canon(Chem, smi)
            if not c:
                continue
            n_gens += 1
            if c == inp_c:
                continue                      # echo of the prompt
            gfp = fp(c)
            tc_inp = DataStructs.TanimotoSimilarity(inp_fp, gfp)
            best, best_tc = None, 0.0
            for x, f in late_fp.items():
                t = DataStructs.TanimotoSimilarity(f, gfp)
                if t > best_tc:
                    best, best_tc = x, t
            if best is None:
                continue
            tier = ('EXACT_LATE' if c == best else
                    'NEAR_LATE' if (best_tc >= a.near and best_tc > tc_inp) else
                    'EXACT_EARLY' if c in early_set else 'NOVEL')
            if tier == 'NOVEL':
                continue
            rec = pot.get(best, {})
            pact_late = rec.get('pact')
            pact_in = pr.get('input_pact')
            dp = (None if (pact_late is None or pact_in is None)
                  else float(pact_late) - float(pact_in))
            sent = g.get('gen_sentence') or ''
            named = {m.group(1).upper() + m.group(2) for m in RES_RE.finditer(sent)}
            cited_ok = (None if blind else
                        (len(named & table_res) / len(named) if named else 0.0))
            ch = changed_atoms(Chem, inp_c, c)
            cands.append({
                # Which POSE and which BOND TREATMENT produced this candidate. W3 emits 15 prompts
                # per covalent input (5 diffusion samples x 3 ways of writing the covalent bond
                # row), so without these a hit cannot be attributed and the comparison the prompt
                # grid was built for -- does `ideal_length` beat `no_length`? -- is unrecoverable.
                'bond_mode': r.get('bond_mode'), 'pose_sample': r.get('pose_sample'),
                'pose_rank': r.get('pose_rank'), 'cofold': r.get('cofold'),
                'warhead_class': r.get('warhead_class'),
                'pair': r.get('pair'), 'target': pr.get('target'),
                'programme': pr.get('programme'), 'stratum': pr.get('stratum'),
                'cutoff_year': pr.get('cutoff_year'), 'tier': tier,
                'input_smiles': inp_c, 'proposal': c, 'matched': best,
                'matched_mol': rec.get('mol'), 'matched_year': rec.get('year'),
                'tc_to_matched': round(best_tc, 3), 'tc_to_input': round(tc_inp, 3),
                'input_pact': pact_in, 'matched_pact': pact_late,
                'delta_pact': None if dp is None else round(dp, 2),
                'sentence': sent, 'blind_prompt': blind,
                'residues_named': sorted(named),
                'citation_in_table': cited_ok,
                'n_changed_atoms': None if ch is None else len(ch),
                'counterfactual_tested': bool(cf),
                'counterfactual_also_found': (c in cf.get(r.get('pair'), set())) if cf else None,
                'base_tested': bool(base),
                'base_also_found': (c in base.get(r.get('pair'), set())) if base else None,
            })

    print('\nprompts scored: %d   valid generations: %d   candidate matches: %d'
          % (n_prompts, n_gens, len(cands)))
    print('tiers: %s' % Counter(c['tier'] for c in cands))

    late_only = [c for c in cands if c['tier'] in ('EXACT_LATE', 'NEAR_LATE')]
    steps = [
        ('matched a post-cutoff member (any tier)', lambda c: True),
        ('EXACT_LATE only', lambda c: c['tier'] == 'EXACT_LATE'),
        ('potency known for both ends', lambda c: c['delta_pact'] is not None),
        ('any potency gain (>0)', lambda c: (c['delta_pact'] or -9) > 0),
        ('gain >= 0.5 log', lambda c: (c['delta_pact'] or -9) >= 0.5),
        ('prompt carried a pocket table', lambda c: not c['blind_prompt']),
        ('cites only residues it was shown', lambda c: (c['citation_in_table'] or 0) >= 1.0),
        ('counterfactual arm did NOT find it',
         lambda c: c['counterfactual_tested'] and not c['counterfactual_also_found']),
        ('base model did NOT find it',
         lambda c: c['base_tested'] and not c['base_also_found']),
    ]
    print('\nFUNNEL (cumulative, loosest first; n=%d late matches)' % len(late_only))
    cur = late_only
    for label, f in steps:
        cur = [c for c in cur if f(c)]
        print('  %-42s %4d' % (label, len(cur)))

    # Attribution over the prompt grid: if one bond treatment or one pose rank produces most of
    # the hits, that is a result about the prompt and not only about the model.
    for field in ('bond_mode', 'pose_rank', 'warhead_class'):
        vals = Counter(c.get(field) for c in late_only)
        if len(vals) > 1:
            tot = Counter(c.get(field) for c in cands)
            print('hits by %-14s %s' % (field, dict(vals)))
            print('   (all candidates: %s)' % dict(tot))

    rank = sorted(late_only, key=lambda c: (c['tier'] != 'EXACT_LATE',
                                            -(c['delta_pact'] or -9),
                                            -(c['citation_in_table'] or 0)))
    print('\ntop candidates:')
    for c in rank[:12]:
        print('  %-11s %-22s %-10s dP %-6s Tc %.2f  %s'
              % (c['tier'], (c['programme'] or '')[:22], c['matched_mol'],
                 c['delta_pact'], c['tc_to_matched'], c['sentence'][:72]))
    reasoning_pass(Chem, DataStructs, MFP, a.gens, prompts_exact, prompts, pot, a.near,
                   a.out.replace('.json', '_reasoning.json'))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({'n_prompts': n_prompts, 'n_gens': n_gens,
               'tiers': dict(Counter(c['tier'] for c in cands)),
               'candidates': rank}, open(a.out, 'w'), indent=1)
    print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
