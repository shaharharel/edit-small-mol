#!/usr/bin/env python
"""W3 stages 4-5: did a generation propose a compound the series actually went on to make?

The tiers, and the three rules inherited from `score_against_known_sar.py` because that script
already paid for them:

  1. THE INPUT IS EXCLUDED FROM THE POOL. Its first version left the input in, and every one of
     its "known" hits turned out to be the model reproducing its own prompt. An echo is not a
     prediction.
  2. A HIT MUST BE CLOSER TO THE TARGET THAN TO THE INPUT. Otherwise "moved slightly away from
     the prompt" scores as "found a real compound".
  3. REPORT HIT COUNTS, NEVER A MISS RATE. A pocket admits many reasonable edits and the series
     made one of them, often for reasons the model cannot see (synthesis, patent, PK,
     selectivity). An EXACT hit is strong evidence; a miss is almost none.

What the year split adds over that script, and why it is the stronger design: each series is cut
at its own publication year, so a hit on a LATE member is a compound that did not exist in the
literature when the prompt molecule was published. The tiers separate that from the thing that
looks identical in a table but means nothing:

  EXACT_LATE   canonicalises to a post-cutoff member. The model proposed a move the series made.
  NEAR_LATE    Tc >= --near to a post-cutoff member, and closer to it than to the input.
  EXACT_EARLY  canonicalises to a PRE-cutoff member. NOT a prediction -- that compound was
               already published when the prompt was. Counted separately and loudly, because
               pooled with EXACT_LATE it would inflate the headline.
  NOVEL        none of the above.

THE CONTROLS DECIDE WHETHER ANY OF IT MEANS ANYTHING. A hit rate alone is uninterpretable: these
are congeneric series, so a molecule that merely looks like the input will sometimes land on a
late member by accident. Two baselines are therefore scored through the identical function:

  control_input   the input molecule itself, scored against the late pool. This is the "do
                  nothing" rate -- how often standing still already counts as a hit.
  control_sibling EARLY members of the same series, scored against the late pool. This is the
                  "propose a known analogue" rate, the rate a chemist gets for free by picking
                  existing series members.
  control_ceiling the BEST early sibling, i.e. the rate available to a chemist who could
                  cherry-pick perfectly. An upper bound on the free baseline, not a fair control.

THE CONTROL IS SHOT-MATCHED, and that correction mattered. A first version drew ONE random
sibling while the model was given 16 samples per prompt and scored on any-hit. Measured on this
prompt set, one random sibling hits ~0% while the best of the available siblings hits 28.7% at
Tc >= 0.85 -- so an unmatched comparison would have handed the model a ~29-point advantage that
was purely a difference in the number of attempts. control_sibling therefore draws the same
number of distinct siblings as the model produced valid generations for that prompt, and is
scored by the same any-hit rule.

Because the near-hit tier is visibly threshold-sensitive (the input itself reaches Tc >= 0.85 of
a late member in 6.7% of prompts but Tc >= 0.70 in 44.5%), the summary reports a sweep rather
than a single number. A result that exists at only one threshold is not a result.

The model earns a claim only by beating the shot-matched control, not by having a non-zero rate.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _rd():
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator as rfg
    RDLogger.DisableLog('rdApp.*')
    return Chem, DataStructs, rfg


def ladder(cand_smi, late_mols, gen, Chem, DataStructs):
    """A GRADED recovery ladder, because exact counting alone cannot carry this result.

    The published magnitudes make this unavoidable: MolGenBench (Nat. Commun. 2026) reports
    molecular hit rates around 0.12% while SCAFFOLD-level rates are more than ten times higher,
    and Handa et al. (J. Cheminform. 2023) report 1.60% / 0.64% / 0.21% at top-100 / 500 / 5,000
    on public projects and ~0% in-house. Over 61 series an exact-match count is a handful of
    events, and 3 against 1 is not a result. So every candidate is scored at five decreasing
    strictnesses and each rung is reported separately -- never summed, never collapsed.

    Rungs: stereo-insensitive InChIKey skeleton / Tanimoto >= 0.8 / >= 0.7 / same generic
    scaffold / same Murcko scaffold.
    """
    from rdkit.Chem.Scaffolds import MurckoScaffold as MS
    m = Chem.MolFromSmiles(str(cand_smi))
    if m is None or not late_mols:
        return {}
    fp = gen.GetFingerprint(m)
    ik = Chem.MolToInchiKey(m).split('-')[0] if hasattr(Chem, 'MolToInchiKey') else None
    try:
        murcko = Chem.MolToSmiles(MS.GetScaffoldForMol(m))
        generic = Chem.MolToSmiles(MS.MakeScaffoldGeneric(MS.GetScaffoldForMol(m)))
    except Exception:
        murcko = generic = None
    out = {}
    best = 0.0
    for lm in late_mols:
        t = DataStructs.TanimotoSimilarity(fp, lm['fp'])
        best = max(best, t)
        if ik and lm.get('ik') and ik == lm['ik']:
            out['inchikey_skeleton'] = 1
        if murcko and lm.get('murcko') and murcko == lm['murcko']:
            out['murcko_scaffold'] = 1
        if generic and lm.get('generic') and generic == lm['generic']:
            out['generic_scaffold'] = 1
    out['tc_080'] = int(best >= 0.80)
    out['tc_070'] = int(best >= 0.70)
    out['best_tc'] = round(best, 3)
    return out


def classify(cand_smi, input_smi, late, early, gen, near):
    """Tier one candidate against one series. `late`/`early` are {canonical: fp} dicts."""
    Chem, DataStructs, _ = _rd()
    m = Chem.MolFromSmiles(str(cand_smi))
    if m is None:
        return dict(tier='INVALID')
    c = Chem.MolToSmiles(m)
    if c == input_smi:                      # rule 1: an echo of the prompt is not a result
        return dict(tier='ECHO_INPUT')
    if c in late:
        return dict(tier='EXACT_LATE', match=c)
    if c in early:
        return dict(tier='EXACT_EARLY', match=c)

    fp = gen.GetFingerprint(m)
    mi = Chem.MolFromSmiles(input_smi)
    tc_input = DataStructs.TanimotoSimilarity(fp, gen.GetFingerprint(mi)) if mi else 0.0
    best, best_s = 0.0, None
    for s, f in late.items():
        t = DataStructs.TanimotoSimilarity(fp, f)
        if t > best:
            best, best_s = t, s
    # rule 2: must be nearer the real compound than the prompt it came from
    if best >= near and best > tc_input:
        return dict(tier='NEAR_LATE', match=best_s, tc=round(best, 3),
                    tc_to_input=round(tc_input, 3))
    return dict(tier='NOVEL', best_tc_late=round(best, 3), tc_to_input=round(tc_input, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens', required=True, help='retrospective_gens.jsonl from sample_programmes')
    ap.add_argument('--prompts', default=os.path.join(
        ROOT, 'experiments/covalentformer/v6/retrospective_prompts.jsonl'))
    ap.add_argument('--near', type=float, default=0.85)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(
        ROOT, 'results/paper_evaluation/sec7_retrospective_hits.json'))
    a = ap.parse_args()

    Chem, DataStructs, rfg = _rd()
    gen = rfg.GetMorganGenerator(radius=2, fpSize=2048)

    prompts = {}
    for line in open(a.prompts):
        r = json.loads(line)
        prompts[r['pair']] = r

    rows = [json.loads(l) for l in open(a.gens)]
    print('scoring %d prompts' % len(rows))

    def canon_map(smis):
        out = {}
        for s in smis:
            m = Chem.MolFromSmiles(str(s))
            if m:
                out[Chem.MolToSmiles(m)] = gen.GetFingerprint(m)
        return out

    per_prompt = []
    rnd = random.Random(a.seed)
    for r in rows:
        p = prompts.get(r.get('pair'))
        if p is None:
            continue
        mi = Chem.MolFromSmiles(p['input_smiles'])
        if mi is None:
            continue
        inp = Chem.MolToSmiles(mi)
        late = canon_map(p['late_smiles'])
        early = canon_map(p['early_smiles'])
        late.pop(inp, None)                  # rule 1 again, at the pool level
        early.pop(inp, None)

        # the late pool again, this time with the extra keys the graded ladder needs
        from rdkit.Chem.Scaffolds import MurckoScaffold as MS
        late_mols = []
        for s, f in late.items():
            lm = Chem.MolFromSmiles(s)
            if lm is None:
                continue
            d = dict(fp=f)
            try:
                d['ik'] = Chem.MolToInchiKey(lm).split('-')[0]
            except Exception:
                d['ik'] = None
            try:
                d['murcko'] = Chem.MolToSmiles(MS.GetScaffoldForMol(lm))
                d['generic'] = Chem.MolToSmiles(MS.MakeScaffoldGeneric(MS.GetScaffoldForMol(lm)))
            except Exception:
                d['murcko'] = d['generic'] = None
            late_mols.append(d)

        res = []
        for g in r.get('generations', []):
            smi = g.get('gen_smiles')
            if not smi:
                continue
            c = classify(smi, inp, late, early, gen, a.near)
            c['decode'] = g.get('decode')
            c['ladder'] = ladder(smi, late_mols, gen, Chem, DataStructs)
            res.append(c)

        # ---- controls, scored through the identical function -------------------
        ctl_input = classify(inp, inp, late, early, gen, a.near)
        sibs = [s for s in p['early_smiles'] if s != p['input_smiles']]
        # shot-matched: the control gets as many attempts as the model did, so any advantage
        # the model shows is not just a larger pool. See module docstring.
        k = min(len(res), len(sibs))
        picked = rnd.sample(sibs, k) if k else []
        ctl_sib = [classify(s, inp, late, early, gen, a.near) for s in picked]
        # and the cherry-picking ceiling, for reference only
        ctl_ceil = [classify(s, inp, late, early, gen, a.near) for s in sibs]

        per_prompt.append(dict(
            pair=r['pair'], programme=p['programme'], target=p['target'],
            stratum=p['stratum'], cutoff_year=p['cutoff_year'],
            n_late=len(late), n_early=len(early),
            n_generations=len(res), n_sibling_shots=k,
            generations=res,
            control_input=ctl_input, control_sibling=ctl_sib,
            control_ceiling=ctl_ceil))

    # ---- aggregate ---------------------------------------------------------
    def rate(items, tiers):
        """Fraction of PROMPTS with at least one generation in `tiers` (a pool is what a
        chemist is handed, so per-prompt any-hit is the decision-relevant unit)."""
        if not items:
            return 0.0, 0
        h = sum(1 for it in items
                if any(g['tier'] in tiers for g in it['generations']))
        return h / len(items), h

    summary = {}
    for strat in ('covalent', 'kinase', 'all'):
        items = [x for x in per_prompt if strat == 'all' or x['stratum'] == strat]
        if not items:
            continue
        HIT = {'EXACT_LATE', 'NEAR_LATE'}
        r_exact, n_exact = rate(items, {'EXACT_LATE'})
        r_any, n_any = rate(items, HIT)
        r_early, n_early = rate(items, {'EXACT_EARLY'})

        def any_hit(lst):
            lst = lst if isinstance(lst, list) else [lst]
            return any(c.get('tier') in HIT for c in lst)
        c_in = sum(1 for x in items if any_hit(x['control_input']))
        c_sib = sum(1 for x in items if any_hit(x['control_sibling']))
        c_ceil = sum(1 for x in items if any_hit(x['control_ceiling']))
        n = len(items)
        tiers = collections.Counter(g['tier'] for x in items for g in x['generations'])

        # exact matches are threshold-free; only the NEAR tier moves, so sweep it
        def near_rate(t):
            h = 0
            for x in items:
                if any(g['tier'] == 'EXACT_LATE' for g in x['generations']):
                    h += 1; continue
                if any(g['tier'] in ('NEAR_LATE', 'NOVEL')
                       and g.get('tc', g.get('best_tc_late', 0)) >= t
                       and g.get('tc', g.get('best_tc_late', 0)) > g.get('tc_to_input', 0)
                       for g in x['generations']):
                    h += 1
            return round(h / n, 4)
        sweep = {('%.2f' % t): near_rate(t) for t in (0.95, 0.90, 0.85, 0.80, 0.70, 0.60)}

        # the graded ladder, each rung as its own per-prompt any-hit rate. Reported alongside the
        # exact count because at published magnitudes the exact rung may hold too few events to
        # carry a claim, and the scaffold rungs are where prior art finds its signal.
        RUNGS = ('inchikey_skeleton', 'tc_080', 'tc_070', 'generic_scaffold', 'murcko_scaffold')
        ladder_rates = {}
        for rung in RUNGS:
            h = sum(1 for x in items
                    if any(g.get('ladder', {}).get(rung) for g in x['generations']))
            ladder_rates[rung] = dict(prompts=h, rate=round(h / n, 4))

        # recovery against the series' own cutoff year. If the fine-tune's corpus were the only
        # source of contamination this curve would be flat; a slope towards older cutoffs is the
        # signature of the BASE model having seen the compounds, which is the exposure a
        # fine-tuning-data cutoff cannot close on its own.
        by_year = collections.defaultdict(lambda: [0, 0])
        for x in items:
            hit = any(g['tier'] in HIT for g in x['generations'])
            b = by_year[x['cutoff_year']]
            b[0] += int(hit)
            b[1] += 1
        year_curve = {str(y): dict(hits=v[0], n=v[1], rate=round(v[0] / v[1], 4))
                      for y, v in sorted(by_year.items())}

        summary[strat] = dict(
            ladder=ladder_rates, year_curve=year_curve,
            n_prompts=n, n_generations=sum(len(x['generations']) for x in items),
            exact_late_prompts=n_exact, exact_late_rate=round(r_exact, 4),
            hit_prompts=n_any, hit_rate=round(r_any, 4),
            exact_early_prompts=n_early, exact_early_rate=round(r_early, 4),
            control_input_hits=c_in, control_input_rate=round(c_in / n, 4),
            control_sibling_hits=c_sib, control_sibling_rate=round(c_sib / n, 4),
            control_sibling_shots=sum(x['n_sibling_shots'] for x in items),
            control_ceiling_hits=c_ceil, control_ceiling_rate=round(c_ceil / n, 4),
            model_minus_control=round(r_any - c_sib / n, 4),
            near_threshold_sweep=sweep, tier_counts=dict(tiers))
        s = summary[strat]
        print('\n--- %s (%d prompts, %d generations) ---' % (strat, s['n_prompts'],
                                                             s['n_generations']))
        print('  EXACT_LATE                 %3d prompts  %5.1f%%   (threshold-free)' % (n_exact, 100 * r_exact))
        print('  model  EXACT+NEAR          %3d prompts  %5.1f%%' % (n_any, 100 * r_any))
        print('  control: shot-matched sibs %3d prompts  %5.1f%%   <- the bar to beat'
              % (c_sib, 100 * c_sib / n))
        print('  control: input itself      %3d prompts  %5.1f%%' % (c_in, 100 * c_in / n))
        print('  control: cherry-pick ceil  %3d prompts  %5.1f%%   (not a fair control)'
              % (c_ceil, 100 * c_ceil / n))
        print('  model - shot-matched control        %+5.1f pts' % (100 * s['model_minus_control']))
        print('  EXACT_EARLY (not a prediction) %3d prompts %5.1f%%' % (n_early, 100 * r_early))
        print('  near-threshold sweep: %s' % sweep)
        print('  recovery ladder (each rung is its own rate, never summed):')
        for rung in RUNGS:
            r = ladder_rates[rung]
            print('      %-20s %3d prompts  %5.1f%%' % (rung, r['prompts'], 100 * r['rate']))
        print('  by cutoff year (flat = clean, sloped to older = base-model leakage): %s'
              % {k: v['rate'] for k, v in year_curve.items()})
        print('  tiers: %s' % dict(tiers))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({'summary': summary, 'per_prompt': per_prompt,
               'near': a.near}, open(a.out, 'w'), indent=1)
    print('\nwrote %s' % a.out)
    print('\nRead the result the way the plan requires: the model earns a claim only by beating')
    print('the early-sibling control. A non-zero hit rate on its own is not evidence.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
