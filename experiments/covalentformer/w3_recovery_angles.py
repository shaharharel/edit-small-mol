#!/usr/bin/env python
"""W3 item-8, the wide pass: every angle from which a generation can be said to have recovered the
chemists' later work, with potency removed from the gates entirely.

    python experiments/covalentformer/w3_recovery_angles.py --gens ~/w3_pocket_gens.jsonl

WHY A SECOND SCREEN. `w3_showcase_screen.py` asks one question -- is the generated MOLECULE close
to a post-cutoff MOLECULE -- and then funnels on potency. Both halves are too narrow:

  * Potency is not the claim. On the first 145 prompts every late match the model found was a
    weaker compound, which read as a failure; it is not one. A series is a record of what a
    programme MADE, and most of what a programme makes is abandoned. Reproducing a compound the
    chemists synthesised after the cutoff is the recovery evidence whether or not that compound
    won. So nothing here gates on pact, and dP is reported as context, never as a filter.

  * Whole-molecule Tanimoto is one angle of four. A model can recover the chemists' work by
    making the same MOLECULE, by making the same EDIT on a different analogue, by finding the
    CORE the series moved to, or by introducing a SUBSTITUENT that only ever appears after the
    cutoff. The last three are invisible to a Tc threshold and are, if anything, the more
    interesting claims -- an edit match on a different analogue is the model generalising the
    medicinal chemistry rather than retrieving a structure.

THE BASELINE IS THE INPUT, NOT ZERO. The input molecule is itself a member of the series and sits
close to its own neighbours: on the first partial run the input's own best Tc to a late member was
0.608 against the model's 0.579, i.e. the do-nothing baseline was winning. Every angle here is
therefore reported against what the input alone already achieves, and the pooled statistic is
BEST-OF-POOL per prompt, because that is how the output is used -- a chemist picks from the pool,
so the mean over 8 samples answers a question nobody asks.

WARHEAD LOSS IS ANNOTATED, NOT DROPPED. A generation that converts the acrylamide to a
methanesulfonamide has left the covalent programme, and eight copies of exactly that molecule
filled the first top-candidate list. `warhead_lost` marks them so a cherry list can exclude them,
and molecules are deduplicated so one molecule occupies one row.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

SERIES = os.path.join(ROOT, 'data/tier4_scored/sec7_retrospective_series.json')
_V6 = os.path.join(ROOT, 'experiments/covalentformer/v6')
_POCKET = os.path.join(_V6, 'w3_pocket_prompts.jsonl')
_BLIND = os.path.join(_V6, 'retrospective_prompts.jsonl')
PROMPTS = _POCKET if os.path.exists(_POCKET) else _BLIND
OUT = os.path.join(ROOT, 'results/paper_evaluation/w3_recovery_angles.json')

TC_STEPS = (0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.60)


def _rd():
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator as rfg
    from rdkit.Chem import rdFMCS
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog('rdApp.*')
    return Chem, DataStructs, rfg, rdFMCS, MurckoScaffold


def canon(Chem, s):
    m = Chem.MolFromSmiles(s) if s else None
    return Chem.MolToSmiles(m) if m else None


def edit_of(Chem, rdFMCS, a, b, cache):
    """The matched-pair transformation taking molecule `a` to molecule `b`.

    Returned as (lost, gained): the canonical SMILES of the fragments unique to each side after the
    maximum common substructure is deleted. This is the same notion of an edit the corpus is built
    on, so an edit match here means the model proposed the transformation the chemists later made
    -- possibly on a different analogue, which a Tanimoto threshold would miss entirely.

    An empty side is written '[H]' rather than '': a pure addition and a pure deletion are real
    edits, and dropping them is what cost the DESRO converter a quarter of its pairs.
    """
    k = (a, b)
    if k in cache:
        return cache[k]
    out = None
    ma, mb = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
    if ma is not None and mb is not None:
        # ringMatchesRingOnly keeps the MCS from matching a ring atom onto a chain atom, which
        # otherwise produces edits that no chemist would call the same transformation. The timeout
        # is small on purpose: this runs over thousands of pairs and a degenerate MCS is worth
        # skipping, not waiting for.
        res = rdFMCS.FindMCS([ma, mb], timeout=2, ringMatchesRingOnly=True,
                             completeRingsOnly=True)
        if res and res.numAtoms:
            patt = Chem.MolFromSmarts(res.smartsString)
            if patt is not None:
                def resid(m):
                    hit = m.GetSubstructMatch(patt)
                    if not hit:
                        return None
                    em = Chem.RWMol(m)
                    for i in sorted(hit, reverse=True):
                        em.RemoveAtom(i)
                    frag = Chem.MolToSmiles(em.GetMol())
                    return frag if frag else '[H]'
                la, lb = resid(ma), resid(mb)
                if la is not None and lb is not None:
                    out = (la, lb)
    cache[k] = out
    return out


def murcko(Chem, MurckoScaffold, s, cache):
    if s in cache:
        return cache[s]
    v = None
    m = Chem.MolFromSmiles(s)
    if m is not None:
        try:
            v = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
        except Exception:
            v = None
    cache[s] = v or None
    return cache[s]


def warhead_class(s, cache):
    if s in cache:
        return cache[s]
    try:
        from src.data.utils.warheads import find_warhead
        w = find_warhead(s)
        cache[s] = w[0] if w else None
    except Exception:
        cache[s] = None
    return cache[s]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens', required=True)
    ap.add_argument('--prompts', default=PROMPTS)
    ap.add_argument('--series', default=SERIES)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--top', type=int, default=40)
    a = ap.parse_args()

    Chem, DataStructs, rfg, rdFMCS, MurckoScaffold = _rd()
    MFP = rfg.GetMorganGenerator(radius=2, fpSize=2048)
    _fpc = {}

    def fp(s):
        if s not in _fpc:
            _fpc[s] = MFP.GetFingerprint(Chem.MolFromSmiles(s))
        return _fpc[s]

    series = json.load(open(a.series))['series']
    pot = {}
    for s in series:
        for m in s.get('members', []):
            c = canon(Chem, m.get('smiles'))
            if c:
                pot[c] = {'mol': m.get('mol'), 'year': m.get('year'), 'pact': m.get('pact'),
                          'target_name': s.get('target_name')}

    prompts, prompts_exact = {}, {}
    for l in open(a.prompts):
        r = json.loads(l)
        prompts.setdefault(r['pair'], r)
        prompts_exact[(r.get('pair'), r.get('cofold'), r.get('pose_sample'),
                       r.get('bond_mode'))] = r

    ecache, scache, wcache = {}, {}, {}
    rows = []
    per_prompt = []
    n_gens = n_valid = 0

    for l in open(a.gens):
        r = json.loads(l)
        pr = (prompts_exact.get((r.get('pair'), r.get('cofold'), r.get('pose_sample'),
                                 r.get('bond_mode')))
              or prompts.get(r.get('pair')) or r)
        inp = canon(Chem, pr.get('input_smiles'))
        if not inp:
            continue
        late = [x for x in (canon(Chem, s) for s in (pr.get('late_smiles') or []))
                if x and x != inp]
        early = [x for x in (canon(Chem, s) for s in (pr.get('early_smiles') or []))
                 if x and x != inp]
        if not late:
            continue
        early_set = set(early)
        in_wh = warhead_class(inp, wcache)

        # --- what the chemists actually did, precomputed once per prompt ---------------------
        late_edits = {}
        for x in late:
            e = edit_of(Chem, rdFMCS, inp, x, ecache)
            if e:
                late_edits.setdefault(e, []).append(x)
        late_gained = {e[1]: v for e, v in late_edits.items()}
        early_scaf = {murcko(Chem, MurckoScaffold, x, scache) for x in early}
        late_scaf = {}
        for x in late:
            sc = murcko(Chem, MurckoScaffold, x, scache)
            if sc and sc not in early_scaf:
                late_scaf.setdefault(sc, []).append(x)
        # the do-nothing baseline: how close the INPUT alone already is
        tc_base = max(DataStructs.TanimotoSimilarity(fp(inp), fp(x)) for x in late)

        seen_here = set()
        pool_best = 0.0
        pool_angles = set()
        for g in r.get('generations', []):
            smi = g.get('gen_smiles') or (g.get('gen_sentence') or '').strip()
            c = canon(Chem, smi)
            n_gens += 1
            if not c:
                continue
            n_valid += 1
            if c == inp or c in seen_here:
                continue                    # echo of the prompt, or a duplicate in this pool
            seen_here.add(c)

            gfp = fp(c)
            best, best_tc = None, 0.0
            for x in late:
                t = DataStructs.TanimotoSimilarity(fp(x), gfp)
                if t > best_tc:
                    best, best_tc = x, t
            pool_best = max(pool_best, best_tc)

            angles = []
            if c in late:
                angles.append('MOLECULE')          # the exact post-cutoff compound
            if best_tc >= 0.80 and best_tc > tc_base:
                angles.append('NEAR')              # close, and closer than the input was
            ge = edit_of(Chem, rdFMCS, inp, c, ecache)
            edit_match = late_edits.get(ge, []) if ge else []
            if edit_match:
                angles.append('EDIT')              # the same transformation the chemists made
            frag_match = (late_gained.get(ge[1], []) if ge and ge[1] != '[H]' else [])
            if frag_match and 'EDIT' not in angles:
                angles.append('FRAGMENT')          # the same group introduced, placed elsewhere
            gsc = murcko(Chem, MurckoScaffold, c, scache)
            scaf_match = late_scaf.get(gsc, []) if gsc else []
            if scaf_match:
                angles.append('SCAFFOLD')          # the core the series moved to after the cutoff
            if not angles:
                continue
            pool_angles.update(angles)

            rec = pot.get(best, {})
            pact_in = pr.get('input_pact')
            dp = (None if (rec.get('pact') is None or pact_in is None)
                  else round(float(rec['pact']) - float(pact_in), 2))
            g_wh = warhead_class(c, wcache)
            rows.append({
                'pair': r.get('pair'), 'programme': r.get('programme'),
                'target_name': rec.get('target_name') or pr.get('target_name'),
                'cofold': r.get('cofold'), 'pose_sample': r.get('pose_sample'),
                'bond_mode': r.get('bond_mode'), 'decode': g.get('decode'),
                'forced_arm': r.get('forced_arm'),
                'angles': angles,
                'gen_smiles': c, 'input_smiles': inp,
                'best_late': best, 'best_late_mol': rec.get('mol'),
                'best_late_year': rec.get('year'), 'best_late_pact': rec.get('pact'),
                'tc_to_late': round(best_tc, 3), 'tc_input_to_late': round(tc_base, 3),
                'beats_input': bool(best_tc > tc_base),
                'dp_context': dp,
                'abandoned': rec.get('pact') is None,
                'edit': list(ge) if ge else None,
                'edit_matches': [pot.get(x, {}).get('mol') for x in edit_match][:4],
                'scaffold_matches': [pot.get(x, {}).get('mol') for x in scaf_match][:4],
                'in_warhead': in_wh, 'gen_warhead': g_wh,
                'warhead_lost': bool(in_wh and not g_wh),
                'is_early': c in early_set,
                'sentence': g.get('gen_sentence') or '',
            })

        per_prompt.append({'pair': r.get('pair'), 'bond_mode': r.get('bond_mode'),
                           'pose_sample': r.get('pose_sample'),
                           'forced_arm': r.get('forced_arm'),
                           'pool_best_tc': round(pool_best, 3),
                           'tc_input_to_late': round(tc_base, 3),
                           'pool_beats_input': bool(pool_best > tc_base),
                           'angles': sorted(pool_angles)})

    print('generations %d, valid %d, prompts scored %d' % (n_gens, n_valid, len(per_prompt)))
    if not per_prompt:
        print('nothing to report')
        return 0

    # ---- angle 1: closeness, best-of-pool, against the do-nothing baseline -----------------
    import statistics as st
    pb = [p['pool_best_tc'] for p in per_prompt]
    tb = [p['tc_input_to_late'] for p in per_prompt]
    print('\nANGLE 1  closeness to a post-cutoff compound (best of pool, per prompt)')
    print('  median best-of-pool Tc            %.3f' % st.median(pb))
    print('  median Tc the INPUT alone gets    %.3f   <- the do-nothing baseline' % st.median(tb))
    print('  pools that beat their own input   %d / %d'
          % (sum(1 for p in per_prompt if p['pool_beats_input']), len(per_prompt)))
    for t in TC_STEPS:
        print('    pools reaching Tc >= %.2f        %d / %d'
              % (t, sum(1 for x in pb if x >= t), len(pb)))

    # ---- angles 2-4: the three recoveries a Tc threshold cannot see ------------------------
    uniq = {}
    for x in rows:
        uniq.setdefault((x['pair'], x['gen_smiles']), x)
    u = list(uniq.values())
    live = [x for x in u if not x['warhead_lost']]
    print('\nANGLE 2-4  recovery by kind (distinct molecules, %d of them; '
          '%d still carry a warhead)' % (len(u), len(live)))
    cnt = Counter(a_ for x in u for a_ in x['angles'])
    cntl = Counter(a_ for x in live for a_ in x['angles'])
    for k in ('MOLECULE', 'NEAR', 'EDIT', 'FRAGMENT', 'SCAFFOLD'):
        print('  %-9s %4d   (warhead intact: %4d)' % (k, cnt.get(k, 0), cntl.get(k, 0)))
    print('  prompts with at least one hit of any kind   %d / %d'
          % (sum(1 for p in per_prompt if p['angles']), len(per_prompt)))

    # ---- angle 5: abandoned vs measured, reported and not gated ---------------------------
    ab = sum(1 for x in live if x['abandoned'])
    dps = [x['dp_context'] for x in live if x['dp_context'] is not None]
    print('\nANGLE 5  what the chemists did with the compound we matched (CONTEXT, not a gate)')
    print('  matched compound has no reported potency   %d / %d  (abandoned or unmeasured)'
          % (ab, len(live)))
    if dps:
        print('  where both ends are measured: n=%d, median dP %+.2f, range %+.2f..%+.2f'
              % (len(dps), st.median(dps), min(dps), max(dps)))
        print('  of those, more potent than the input      %d / %d'
              % (sum(1 for d in dps if d > 0), len(dps)))

    # ---- attribution: which pose and which way of writing the bond paid ------------------
    print('\nATTRIBUTION  hits by bond treatment and pose (distinct molecules, warhead intact)')
    bm = Counter(x['bond_mode'] for x in live)
    ps = Counter(x['pose_sample'] for x in live)
    tot_bm = Counter(p['bond_mode'] for p in per_prompt)
    tot_ps = Counter(p['pose_sample'] for p in per_prompt)
    for k in sorted(tot_bm, key=lambda z: str(z)):
        print('  %-14s %4d hits over %3d prompts  (%.2f per prompt)'
              % (k, bm.get(k, 0), tot_bm[k], bm.get(k, 0) / max(1, tot_bm[k])))
    for k in sorted(tot_ps, key=lambda z: str(z)):
        print('  pose %-9s %4d hits over %3d prompts  (%.2f per prompt)'
              % (k, ps.get(k, 0), tot_ps[k], ps.get(k, 0) / max(1, tot_ps[k])))

    # Input-side diffusion: `forced_arm` is None for the original prompt and 'rand1'/'rand2' for a
    # re-written input. Without this breakdown a diffusion pass could double the hit count and we
    # would not be able to say whether the extra hits came from re-writing the input or simply from
    # drawing more samples -- so the per-prompt rate is what decides it, not the total.
    uniq_arm = {}
    for x in rows:
        if not x['warhead_lost']:
            uniq_arm.setdefault((x['pair'], x.get('forced_arm'), x['gen_smiles']), x)
    live_arm = list(uniq_arm.values())
    fa = Counter(x.get('forced_arm') or 'original' for x in live_arm)
    tot_fa = Counter(p.get('forced_arm') or 'original' for p in per_prompt)
    if len(tot_fa) > 1:
        print('\nINPUT REWRITING  (same molecule and pocket, different SMILES traversal)')
        for k in sorted(tot_fa, key=lambda z: str(z)):
            print('  %-12s %4d hits over %3d prompts  (%.2f per prompt)'
                  % (k, fa.get(k, 0), tot_fa[k], fa.get(k, 0) / max(1, tot_fa[k])))
        # Does re-writing reach compounds the original prompt never reached? That is the claim
        # worth making; a higher count alone is just more sampling.
        orig_mols = {x['gen_smiles'] for x in live_arm if not x.get('forced_arm')}
        rw_mols = {x['gen_smiles'] for x in live_arm if x.get('forced_arm')}
        print('  distinct hit molecules: original %d, rewritten %d, found ONLY by rewriting %d'
              % (len(orig_mols), len(rw_mols), len(rw_mols - orig_mols)))

    by_prog = defaultdict(lambda: [0, 0])
    for p in per_prompt:
        by_prog[p['pair'].split('/')[0] if p.get('pair') else '?'][1] += 1
    for x in live:
        by_prog[x['pair'].split('/')[0] if x.get('pair') else '?'][0] += 1
    print('\nPER PROGRAMME  (hits / prompts)')
    for k, (h, n) in sorted(by_prog.items(), key=lambda z: -z[1][0]):
        nm = next((x['target_name'] for x in live if x.get('pair', '').startswith(k)), '')
        print('  %-14s %4d / %3d   %s' % (k, h, n, (nm or '')[:38]))

    # ---- the shortlist --------------------------------------------------------------------
    RANK = {'MOLECULE': 5, 'EDIT': 4, 'SCAFFOLD': 3, 'FRAGMENT': 2, 'NEAR': 1}

    def key(x):
        return (max(RANK.get(a_, 0) for a_ in x['angles']), x['tc_to_late'])
    live.sort(key=key, reverse=True)
    print('\nSHORTLIST  strongest kind of recovery first, then closeness '
          '(one row per distinct molecule, warhead-destroying edits excluded)')
    for x in live[:a.top]:
        print('  %-22s %-12s p%s %-28s Tc %.2f %s %s'
              % ((x['target_name'] or '')[:22], x['bond_mode'], x['pose_sample'],
                 '+'.join(x['angles']), x['tc_to_late'],
                 ('dP %+.2f' % x['dp_context']) if x['dp_context'] is not None else 'dP n/a',
                 x['sentence'][:70]))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({'per_prompt': per_prompt, 'candidates': live[:600],
               'warhead_lost': [x for x in u if x['warhead_lost']][:200]},
              open(a.out, 'w'), indent=1)
    print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
