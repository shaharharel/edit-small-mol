#!/usr/bin/env python3
"""Apply the peptide scope rule MECHANICALLY, and measure RENDERED-TARGET representability.

THE RULE EXISTED AND HAD NO CALLER. `preflight.peptide_scope_exclusions` is implemented,
documented and unit-tested, and nothing in production called it -- only two test references.
So 177 out-of-scope rows across 15 papers sat in the uncapped training population. A rule
nobody invokes is a rule nobody has, which is the same object as a guard whose failing branch
is unreachable.

TWO MEASUREMENTS, NOT ONE, because they answer different questions:

  SCOPE          the panel's declared limit: peptides are out of scope for a small-molecule
                 panel, at >= 10 backbone amide bonds on the product. A scope choice.
  REPRESENTABLE  whether the FULL RENDERED TARGET fits the generation budget -- the contract's
                 tags AND, for M2 and M3-R, the reasoning fields. A product that fits on its
                 own may not fit once the markup and the hypothesis and strategy are counted,
                 and that is a different failure from being out of scope: the task was not
                 EXPRESSIBLE in the budget given, which is neither "the molecules were poor"
                 nor "nothing was scored".

Both are reported for every population and NEITHER is used to justify raising a budget.
Changing a budget after seeing a truncation figure is tuning a parameter until the comparison
looks clean; the figures ship with their denominators instead.

ORIGINALS ARE PRESERVED. Nothing is deleted or rewritten: exclusions are written as sidecar
quarantine lists beside the panel, with provenance, exactly as confirmed structural mapping
defects are handled.
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

# Generation budgets per task, as the arms actually ran them.
TASK_BUDGET = {'M1': 192, 'M2': 384, 'M3-R': 256, 'M3-M': 192}


def rendered_target_tokens(rows, task, tok):
    """Token length of the FULL rendered completion: tags and reasoning included."""
    from sarsmith_model.tasks import Record, render_completion
    out = []
    for r in rows:
        try:
            rec = Record(parent_smiles=r.get('parent_smiles'), objective=r.get('objective'),
                         hypothesis=r.get('hypothesis'), strategy=r.get('strategy'),
                         product=r.get('product'), paper_id=r.get('paper_id'),
                         pair_uid=r.get('pair_uid'), plan_id=r.get('plan_id'))
            completion, _ = render_completion(rec, task)
        except Exception as exc:
            out.append({'pair_uid': r.get('pair_uid'), 'paper_id': r.get('paper_id'),
                        'tokens': None, 'error': type(exc).__name__})
            continue
        n = len(tok(completion, add_special_tokens=False)['input_ids'])
        bare = len(tok(r.get('product') or '', add_special_tokens=False)['input_ids'])
        out.append({'pair_uid': r.get('pair_uid'), 'paper_id': r.get('paper_id'),
                    'tokens': n, 'bare_product_tokens': bare,
                    'overhead_tokens': n - bare})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--panels', nargs='+', required=True,
                    help='label=path pairs, e.g. train=... monitor=... frac010=...')
    ap.add_argument('--tasks', nargs='+', default=['M1', 'M2', 'M3-R', 'M3-M'])
    ap.add_argument('--tokenizer', default=os.environ.get('SARSMITH_CHEMDFM_TOKENIZER'))
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)

    from sarsmith_model.data import preflight as pf
    tok = None
    if a.tokenizer and os.path.isdir(a.tokenizer):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    else:
        print('[warn] no tokenizer: rendered-target representability is NOT MEASURED and is '
              'reported as unavailable rather than as zero', file=sys.stderr)

    report = {'threshold': pf.PEPTIDE_BACKBONE_BOND_THRESHOLD,
              'criterion_source': 'src/sarsmith_model/data/preflight.py '
                                  '(peptide_scope_exclusions) -- the EXISTING rule, invoked '
                                  'rather than reimplemented',
              'scope_not_taken': pf.PEPTIDE_SCOPE_NOT_TAKEN,
              'task_generation_budgets': TASK_BUDGET,
              'populations': {}}

    print('%-12s %8s %8s %8s %8s   %s' % ('population', 'rows', 'caught', 'papers',
                                          'kept', 'complete_per_paper'))
    print('-' * 78)
    for spec in a.panels:
        label, path = spec.split('=', 1)
        rows = [json.loads(l) for l in open(path) if l.strip()]
        ex = pf.peptide_scope_exclusions(rows)
        n_caught = ex['rows_caught']

        # THE CATCH LIST IS NOT RETURNED BY THE RULE. `peptide_scope_exclusions` returns
        # rows_caught (a COUNT), papers, per-paper completeness and the over-budget
        # breakdown -- there is no `caught` key. My first version read
        # `ex.get('caught', [])`, took the default, and wrote an EMPTY quarantine list that
        # was structurally valid; the panel build then removed 0 peptide rows while
        # printing "0 rows across 15 papers". A defaulted return turned "the rule does not
        # expose this" into "the rule caught nothing", and only printing the row count
        # beside the paper count made the contradiction visible.
        #
        # So the catch is rebuilt from the SAME primitive the rule uses, and its size is
        # asserted against the rule's own count -- two routes to one number, rather than
        # trusting either alone.
        caught_rows = [r for r in rows
                       if (pf.peptide_backbone_bonds(r.get('product')) or -1)
                       >= pf.PEPTIDE_BACKBONE_BOND_THRESHOLD]
        caught = {r.get('pair_uid') for r in caught_rows}
        if len(caught_rows) != n_caught:
            raise SystemExit(
                'REFUSING: recomputed catch (%d rows) disagrees with the rule\'s own '
                'rows_caught (%d) on %s. One of the two readings is wrong and a '
                'quarantine list must not be written from an unreconciled count.'
                % (len(caught_rows), n_caught, label))
        kept = len(rows) - n_caught
        print('%-12s %8d %8d %8d %8d   %s'
              % (label, len(rows), n_caught, len(ex['papers']), kept,
                 ex['complete_per_paper']))

        pop = {'path': path, 'rows_before': len(rows), 'rows_caught': n_caught,
               'rows_after': kept, 'papers_implicated': ex['papers'],
               'complete_per_paper': ex['complete_per_paper'],
               'exclusions': ex}

        if tok is not None:
            pop['representability'] = {}
            keep_rows = [r for r in rows if r.get('pair_uid') not in caught]
            for task in a.tasks:
                try:
                    meas = rendered_target_tokens(keep_rows, task, tok)
                except Exception as exc:
                    pop['representability'][task] = {
                        'status': 'not_measured', 'error': '%s' % type(exc).__name__}
                    continue
                ok = [m for m in meas if m.get('tokens') is not None]
                budget = TASK_BUDGET[task]
                over = [m for m in ok if m['tokens'] > budget]
                missing = [m for m in meas if m.get('tokens') is None]
                toks = sorted(m['tokens'] for m in ok)
                pop['representability'][task] = {
                    'budget_tokens': budget,
                    'rows_measured': len(ok),
                    'rows_unmeasurable': len(missing),
                    'rows_over_budget_RENDERED': len(over),
                    'rows_over_budget_pct': round(100.0 * len(over) / max(1, len(ok)), 3),
                    'median_rendered_tokens': toks[len(toks) // 2] if toks else None,
                    'p90_rendered_tokens': toks[int(0.9 * len(toks))] if toks else None,
                    'max_rendered_tokens': toks[-1] if toks else None,
                    'median_markup_and_reasoning_overhead': (
                        sorted(m['overhead_tokens'] for m in ok)[len(ok) // 2]
                        if ok else None),
                    'papers_with_an_unrepresentable_row': sorted(
                        {m['paper_id'] for m in over}),
                    'note': ('measured on the rows KEPT after the peptide rule, so this is '
                             'representability of the in-scope population; NOT a basis for '
                             'raising a budget'),
                }
        else:
            pop['representability'] = {'status': 'unavailable_no_tokenizer'}
        report['populations'][label] = pop

        # sidecar quarantine list -- originals untouched
        side = path.replace('.jsonl', '.peptide_quarantine.json')
        with open(side, 'w') as fh:
            json.dump({'source_panel': path, 'rule': ex['criterion'],
                       'disposition': ex['disposition'],
                       'rows_caught': n_caught, 'papers': ex['papers'],
                       'caught': sorted(
                           ({'pair_uid': r.get('pair_uid'),
                             'paper_id': r.get('paper_id'),
                             'backbone_amide_bonds':
                                 pf.peptide_backbone_bonds(r.get('product')),
                             'product_chars': len(r.get('product') or '')}
                            for r in caught_rows),
                           key=lambda d: -d['backbone_amide_bonds'])},
                      fh, indent=2, sort_keys=True)
            # indent=2 and sorted keys: data/covf_v93_panels/ enforces a stable key order
            # so a rebuild diff is readable, and test_panels.py scans the directory for it.
            # An existing convention guard caught this sidecar at indent=1 -- the guard
            # fired on a NEW artifact it had never seen, which is what a convention guard
            # is for.

    with open(a.out, 'w') as fh:
        json.dump(report, fh, indent=1, sort_keys=True)
    print('\nwrote %s' % a.out)
    print('originals UNTOUCHED; exclusions written as *.peptide_quarantine.json sidecars')
    return 0


if __name__ == '__main__':
    sys.exit(main())
