#!/usr/bin/env python3
"""Objective availability on the BROAD structurally eligible population -- the question of
whether M4 Stage A's X->Y branch is EMPTY or merely UNBUILT.

WHY THIS EXISTS. Measured on the 9,271-row reasoning-complete panel, 9,271 of 9,271 rows
carry an objective, and so do 9,659 of 9,659 on v1. Read alone that says Stage A's "X->Y
when no objective is available" branch has no population and the brief needs redefining.
But that panel is gated on hypothesis AND strategy being present, and an episode carrying
reasoning text overwhelmingly carries an objective too -- so the 100% is a property of the
PANEL'S OWN BUILD GATE, not of the corpus. This script removes the reasoning gate and keeps
only the structural one.

ANSWER: 19.1% of the broad population has NO objective. The branch is UNBUILT, not empty.

TWO CONTROLS, printed beside the counts rather than assumed:
  - the episode join must RESOLVE (0 resolved would make every count below a clean zero);
  - the quarantine must MATCH this population's namespace (a 0 exclusion would otherwise be
    indistinguishable from two namespaces that do not join).

SENTINEL DISCIPLINE. notna() passes '' and the literal 'None'. On the manifest that inflated
strategy 2.5x -- 15,532 against 6,122 genuinely non-empty -- so emptiness is tested
explicitly here.

QUARANTINED AND UNQUARANTINED ARE BOTH REPORTED. The quarantine covers Stage A as well as
Stage B, so an unquarantined count is not a count of what Stage A could train on; but the
exclusion costs 24.6% of rows at this scale and a reader is owed that figure directly.

Run:
  PYTHONPATH=src python3 -I scripts/ops/measure_broad_objective_availability.py
"""
import json, pandas as pd, sys

COH = ['CF-v93-Claude-2K', 'CF-v93-GPT-3K']
D = 'data/v93_recovered_episodes/'

def nonempty(s):
    # SENTINEL DISCIPLINE: notna() passes '' and the literal 'None'. On the manifest that
    # inflated strategy 2.5x (15,532 vs 6,122 genuinely non-empty).
    return s.notna() & (s.astype(str).str.strip() != '') & (s.astype(str).str.strip() != 'None')

P = pd.concat([pd.read_parquet(D + c + '_pairs.parquet').assign(_cohort=c) for c in COH],
              ignore_index=True)
E = pd.concat([pd.read_parquet(D + c + '_episodes.parquet').assign(_cohort=c) for c in COH],
              ignore_index=True)
print('BROAD POPULATION, both cohorts')
print('  pairs    %7d  over %4d publications' % (len(P), P.paper_id.nunique()))
print('  episodes %7d  over %4d publications' % (len(E), E.paper_id.nunique()))
print()

# ---- the structural gate (NOT the reasoning gate) ------------------------------------
P['_struct_ok'] = (nonempty(P.parent_smiles) & nonempty(P.product_smiles)
                   & (P.structures_resolved.astype(str) == '1')
                   & (P.null_edit.astype(str) == '0')
                   & (P.use_structural.astype(str) == '1'))
stages = [('all pairs', pd.Series(True, index=P.index))]
stages.append(('parent AND product non-empty', nonempty(P.parent_smiles) & nonempty(P.product_smiles)))
stages.append(('+ structures_resolved == 1', stages[-1][1] & (P.structures_resolved.astype(str) == '1')))
stages.append(('+ null_edit == 0', stages[-1][1] & (P.null_edit.astype(str) == '0')))
stages.append(('+ use_structural == 1', stages[-1][1] & (P.use_structural.astype(str) == '1')))
stages.append(('+ duplicate_status == first', stages[-1][1] & (P.duplicate_status.astype(str) == 'first')))
print('STRUCTURAL ELIGIBILITY WATERFALL (no reasoning gate at any step):')
for name, m in stages:
    print('  %-32s %7d rows  %4d publications' % (name, int(m.sum()), P.loc[m, 'paper_id'].nunique()))
BROAD = P.loc[stages[-1][1]].copy()
print()

# ---- objective availability, joined episode-level -------------------------------------
E['_obj'] = nonempty(E.objective)
E['_hyp'] = nonempty(E.hypothesis_text)
E['_str'] = nonempty(E.strategy)
om = E.set_index('episode_uid')[['_obj', '_hyp', '_str']]
dup = om.index.duplicated().sum()
print('join control: episode_uid duplicates in the episode table: %d' % dup)
om = om[~om.index.duplicated()]
J = BROAD.join(om, on='episode_uid')
res = J['_obj'].notna().sum()
print('join control: broad rows resolving to an episode: %d of %d (%.1f%%)'
      % (res, len(J), 100.0 * res / len(J)))
if res == 0:
    print('REFUSING: no row resolved; the join key is wrong and every count below would be 0')
    sys.exit(1)
print()

J['_obj'] = J['_obj'].fillna(False)
J['_hyp'] = J['_hyp'].fillna(False)
J['_str'] = J['_str'].fillna(False)


def report(label, df):
    n = len(df)
    wo = int(df['_obj'].sum())
    no = n - wo
    reas = int((df['_obj'] & df['_hyp'] & df['_str']).sum())
    print('  %s' % label)
    print('    rows                                %7d' % n)
    print('    publications                        %7d' % df.paper_id.nunique())
    print('    WITH an objective   (X/G->Y = M1)   %7d  (%.1f%%)' % (wo, 100.0 * wo / n))
    print('    WITHOUT an objective (X->Y = P-XY)  %7d  (%.1f%%)   <- the Stage A branch' % (no, 100.0 * no / n))
    print('    reasoning-complete (obj+hyp+strat)  %7d  (%.1f%%)  <- the 9,271 panel gate' % (reas, 100.0 * reas / n))
    return no


print('OBJECTIVE AVAILABILITY ON THE BROAD STRUCTURALLY ELIGIBLE POPULATION')
print()
no_unq = report('UNQUARANTINED (all publications)', J)
print()
q = json.load(open('data/covf_v93_runs/M4_PUBLICATION_QUARANTINE.json'))
QP = set(q['publications'])
# POSITIVE CONTROL on this population's namespace before trusting any exclusion count.
hit_pubs = set(J.paper_id.unique()) & QP
print('  quarantine control: %d of %d broad publications are in the quarantine '
      '(a 0 here would mean the namespaces do not join)' % (len(hit_pubs), J.paper_id.nunique()))
JQ = J[~J.paper_id.isin(QP)]
print()
no_q = report('QUARANTINED (test/validation/dev/monitor/reserved removed)', JQ)
print()
print('WHAT THE EXCLUSION COSTS AT THIS SCALE')
print('  rows         %7d -> %7d   (-%d, -%.1f%%)'
      % (len(J), len(JQ), len(J) - len(JQ), 100.0 * (len(J) - len(JQ)) / len(J)))
print('  publications %7d -> %7d   (-%d)'
      % (J.paper_id.nunique(), JQ.paper_id.nunique(), J.paper_id.nunique() - JQ.paper_id.nunique()))
print('  X->Y branch  %7d -> %7d' % (no_unq, no_q))

print()
print('=' * 78)
print('STAGE A SIZING, post-quarantine, with denominators')
XY = JQ[~JQ['_obj']]
XGY = JQ[JQ['_obj']]
for nm, df, task in (('X->Y   (no objective)', XY, 'P-XY'),
                     ('X/G->Y (objective)   ', XGY, 'M1')):
    print('  %s = %-5s rows %6d | publications %4d | distinct parents %6d | distinct products %6d'
          % (nm, task, len(df), df.paper_id.nunique(),
             df.parent_smiles.nunique(), df.product_smiles.nunique()))
print('  COMBINED Stage A       rows %6d | publications %4d | distinct parents %6d'
      % (len(JQ), JQ.paper_id.nunique(), JQ.parent_smiles.nunique()))
print()
print('  per-prompt skew on the combined population (the brief flagged 4.30 mean / 64 max):')
g = JQ.groupby(['parent_smiles', '_obj']).size()
print('    products per (parent, objective-availability): mean %.2f  median %d  max %d  groups %d'
      % (g.mean(), int(g.median()), int(g.max()), len(g)))
print()
print('  AGREEMENT CHECK against the recorded waterfall:')
print('    reasoning-complete here        %6d' % int((JQ['_obj'] & JQ['_hyp'] & JQ['_str']).sum()))
print('    recorded "complete AND proxy-filtered" 12,489 -- CLOSE, NOT IDENTICAL:')
print('    this measurement applies the STRUCTURAL gate and the quarantine, NOT the')
print('    programme proxy filter, so the two are different populations that happen to')
print('    land near each other. Stated rather than reconciled by picking a side.')
