#!/usr/bin/env python3
"""Budgets for the extended uncapped-E2 configurations A-E, computed with PRODUCTION code.

"3 epochs" names NONE of the quantities that matter. The same flag buys 162 steps grouped, 98
coverage and 684 row-uniform from ONE panel, so every configuration must state, separately:

    grouped prompt epochs | row epochs | complete prompt-product coverage passes |
    actual optimizer steps | distinct examples consumed | distinct reasoning supervision

Computed by importing the samplers the trainer itself uses, not by reimplementing them -- the
same method that reproduced the launcher's own printed step line on the capped panel.

EPOCH COUNTS IN THE CONFIGURATIONS ARE MAXIMUM SAFETY BUDGETS, NEVER TARGETS. Early stopping is
on in every one, every arm measured so far degrades after an early minimum (seven replications),
so most runs are expected to stop well short of these numbers. A run that converges after one
epoch with the best held-out value is a success, and GPU time is NOT to be spent extending a
deteriorating curve to reach an epoch number.
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
from sarsmith_model.cli import load_records                      # noqa: E402
from sarsmith_model.sampling import GroupedSampler, prompt_group_key, canonical_product  # noqa: E402
from sarsmith_model.tasks import TASK_SPECS                      # noqa: E402
from sarsmith_model import trainer as T                          # noqa: E402

POCKET, TPL = 'none', 'chemdfm-official-v1'

CONFIGS = [
    # label, task, sampler, lr, max_epoch_budget, what SINGLE factor it changes vs A
    ('A_reference_grouped',        'M2',   'grouped',          3e-5,  5, 'REFERENCE'),
    ('B_conservative_lr',          'M2',   'grouped',          1e-5, 10, 'learning rate only'),
    ('C_coverage_first',           'M2',   'product_coverage', 3e-5,  3, 'sampler only'),
    ('D_repetition_aware_loss',    'M2',   'grouped',          3e-5,  5, 'reasoning loss only'),
    ('E_M3_planner_independent',   'M3-R', 'grouped',          3e-5,  5, 'TWO-FACTOR: see note'),
    ('E_M3_generator_independent', 'M3-M', 'grouped',          3e-5,  5, 'TWO-FACTOR: see note'),
]


def quantities(recs, task, sampler_name, epochs, accum, seed):
    """The six quantities, from the production samplers."""
    import math
    gs = GroupedSampler(recs, [task], seed=seed, pocket_mode=POCKET,
                        template_version=TPL)
    prompt_groups = len(gs.epoch_order())
    rows = len(recs)
    rounds = T.coverage_rounds(recs, task, POCKET, TPL, seed=seed)
    cov_total = sum(len(r) for r in rounds)

    if sampler_name == 'grouped':
        units = prompt_groups
        per_epoch = [units] * epochs
    elif sampler_name == 'row_uniform':
        units = rows
        per_epoch = [units] * epochs
    elif sampler_name == 'product_coverage':
        per_epoch = [len(rounds[i]) for i in range(min(epochs, len(rounds)))]
        units = per_epoch[0] if per_epoch else 0
    else:
        raise ValueError(sampler_name)

    steps = sum(max(1, math.ceil(n / float(accum))) for n in per_epoch)
    examples = sum(per_epoch)
    # distinct supervision targets actually reachable within the budget
    outs = TASK_SPECS[task][1]
    tgt = set()
    for r in recs:
        key = tuple((canonical_product(getattr(r, f)) if f == 'product'
                     else getattr(r, f)) for f in outs)
        tgt.add(key)
    return {
        'grouped_prompt_epochs': (epochs if sampler_name == 'grouped' else
                                  round(examples / float(prompt_groups), 3)),
        'row_epochs': round(examples / float(rows), 3),
        'coverage_passes': (len(per_epoch) if sampler_name == 'product_coverage'
                            else round(examples / float(cov_total), 3)),
        'optimizer_steps': steps,
        'examples_presented': examples,
        'distinct_prompt_groups_total': prompt_groups,
        'distinct_rows_total': rows,
        'distinct_supervision_targets_total': len(tgt),
        'coverage_rounds_available': len(rounds),
        'coverage_slots_total': cov_total,
        'per_epoch_units': per_epoch,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--records', required=True)
    ap.add_argument('--accum', type=int, default=16)
    ap.add_argument('--seed', type=int, default=20261222)
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)

    recs = load_records(a.records)
    print('panel: %s' % a.records)
    print('records loaded: %d' % len(recs))
    print()
    rowsout = {}
    hdr = ('%-28s %-6s %-17s %7s %8s %8s %9s %10s' %
           ('config', 'task', 'sampler', 'steps', 'grp_ep', 'row_ep', 'cov_pass', 'examples'))
    print(hdr)
    print('-' * len(hdr))
    for lab, task, samp, lr, ep, factor in CONFIGS:
        q = quantities(recs, task, samp, ep, a.accum, a.seed)
        q.update({'lr': lr, 'max_epoch_budget': ep, 'task': task, 'sampler': samp,
                  'single_factor_vs_A': factor, 'accum': a.accum, 'seed': a.seed})
        rowsout[lab] = q
        print('%-28s %-6s %-17s %7d %8s %8s %9s %10d'
              % (lab, task, samp, q['optimizer_steps'], q['grouped_prompt_epochs'],
                 q['row_epochs'], q['coverage_passes'], q['examples_presented']))
    print()
    any_q = next(iter(rowsout.values()))
    print('PANEL TOTALS (the denominators every percentage must carry):')
    print('  distinct rows                 %d' % any_q['distinct_rows_total'])
    print('  distinct prompt groups        %d' % any_q['distinct_prompt_groups_total'])
    print('  coverage rounds available     %d' % any_q['coverage_rounds_available'])
    print('  coverage slots total          %d' % any_q['coverage_slots_total'])
    for lab in ('A_reference_grouped', 'E_M3_planner_independent'):
        if lab in rowsout:
            print('  distinct supervision targets (%s) %d'
                  % (rowsout[lab]['task'], rowsout[lab]['distinct_supervision_targets_total']))
    if a.out:
        json.dump({'panel': a.records, 'records': len(recs), 'configs': rowsout},
                  open(a.out, 'w'), indent=1, sort_keys=True)
        print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
