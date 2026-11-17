# NIGHT PIPELINE STATUS

_updated 2026-09-18 10:35_

## stage: COMPLETE

```
role                   role_EDIT_DECORATION_vs_none    -2.3367    -2.0000     0.2967   7.8e-121
--------------------------------------------------------------------------------------------------------
warhead_planarity      UP_vs_DOWN         1.8367     3.7837     0.0517    3.7e-06
warhead_planarity      UP_vs_none         1.5898     2.4949     0.0386     0.0013
warhead_planarity      DOWN_vs_none      -0.2469    -1.2888     0.0174       0.45
warhead_planarity      none_vs_prior     -0.6247    -1.1718     0.0680    3.4e-09
warhead_planarity      UP_vs_prior        0.9651     1.3231     0.0864    1.4e-14
--------------------------------------------------------------------------------------------------------

=== VERDICTS (product claim: does the cohort move vs an UNSTEERED model?) ===
  linker_atom_count      STEERS COHORT (brackets baseline)    UP   0.6188  DOWN  -0.3063
  linker_atom_count      STEERS COHORT (brackets baseline)    UP   0.9220  DOWN  -0.2379
  warhead_planarity      no cohort shift                      UP   1.5898  DOWN  -0.2469

=== GENERATION / MANUSCRIPT PANEL ===
param                   validity  uniqueness   novelty      QED   warhead
acyl_N_motif               0.965       0.762     0.702    0.374     0.972
linker_atom_count          0.965       0.784     0.751    0.419     0.969
warhead_planarity          0.927       0.948     1.000    0.645     0.998
warhead_planarity          0.939       0.485     1.000    0.643     0.995
warhead_planarity          0.986       0.591     0.499    0.349     0.998

NULL for obedience is 0.5. UP_vs_none/DOWN_vs_none is the product claim,
NOT UP_vs_DOWN. Role results are PER ROLE and must never be pooled.
09-18 10:35  === PIPELINE COMPLETE ===
```

## GPU
  34.57.253.170: procs=1 gpu=0 %
  34.28.139.166: procs=1 gpu=0 %

## results so far
  results/full_eval/acyl_N_motif_panel.json
  results/full_eval/acyl_N_motif.json
  results/full_eval/buried_sasa.json
  results/full_eval/linker_atom_count_panel.json
  results/full_eval/linker_atom_count_SEED777.json
  results/full_eval/linker_atom_count.json
  results/full_eval/planarity_STRAT_instr_panel.json
  results/full_eval/planarity_STRAT_none_panel.json
  results/full_eval/role.json
  results/full_eval/warhead_planarity_panel.json
  results/full_eval/warhead_planarity.json
