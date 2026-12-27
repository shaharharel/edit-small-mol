#!/usr/bin/env python3
"""Measured readiness for the expanded M1/M2/M3 launch -- counts from the BUILT panel.

Two things live here rather than in a status message, because a message scrolls:

  PER-ARM DISTINCT TARGET COUNTS. M3-R carries 1,215 distinct supervision targets against
  M3-M's 8,666 on IDENTICAL row and prompt counts, because M3-R is supervised on
  (hypothesis, strategy) and M3-M on (product). That 7.1x asymmetry is the quantitative case
  for independent early stopping, and the two arms read as comparably sized on rows alone.

  BOTH REPRESENTABILITY COLUMNS, SIDE BY SIDE, WITH THEIR DENOMINATORS. The figure that
  misled a reader was a TRAINING TARGET scored against an INFERENCE budget. They answer
  different questions -- "can this be trained at all?" against max_len, and "can the answer
  be generated at all?" against max_new_tokens -- and neither licenses raising a budget.

Run:
  SARSMITH_CHEMDFM_TOKENIZER=<tokenizer dir> CUDA_VISIBLE_DEVICES="" PYTHONPATH=src \
    python3 -I scripts/ops/build_expanded_launch_readiness.py
"""
import argparse, hashlib, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

MAXLEN = 2048
GEN_BUDGET = {'M1': 192, 'M2': 384, 'M3-R': 256, 'M3-M': 192}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', default='data/covf_v93_panels_uncapped/pair_level/'
                                      'matched_core_train_v2_scoped.jsonl')
    ap.add_argument('--monitor', default='data/covf_v93_panels/monitor_only_v3.jsonl')
    ap.add_argument('--dev', default='data/covf_v93_panels_uncapped/pair_level/'
                                    'matched_core_dev_v1.jsonl')
    ap.add_argument('--quarantine', default='data/covf_v93_runs/'
                                           'M4_PUBLICATION_QUARANTINE.json')
    ap.add_argument('--out', default='data/covf_v93_runs/EXPANDED_LAUNCH_READINESS.json')
    ap.add_argument('--seed', type=int, default=20261222)
    ap.add_argument('--epochs', type=int, default=5)
    a = ap.parse_args(argv)

    tokdir = os.environ.get('SARSMITH_CHEMDFM_TOKENIZER')
    if not tokdir:
        raise SystemExit('REFUSING: SARSMITH_CHEMDFM_TOKENIZER is unset. Token counts from a '
                         'stand-in tokenizer are not counts of what the model will see.')
    from transformers import AutoTokenizer
    from sarsmith_model.cli import load_records, _resolve_budget, shared_episodes
    from sarsmith_model.sampling import GroupedSampler, canonical_product
    from sarsmith_model.tasks import TASK_SPECS, render_prompt_body, render_completion

    tok = AutoTokenizer.from_pretrained(tokdir, trust_remote_code=True)
    recs = load_records(a.panel)
    n_obj = sum(1 for r in recs if (r.get_field('objective') or '').strip())
    out = {'panel': {
        'path': a.panel,
        'sha256': hashlib.sha256(open(a.panel, 'rb').read()).hexdigest()[:16],
        'rows': len(recs),
        'publications': len({r.paper_id for r in recs}),
        'distinct_parents': len({r.parent_smiles for r in recs}),
        'objective_present': n_obj,
        'objective_note': (
            '%d of %d rows carry an objective, and 9659 of 9659 on v1 before scoping: the '
            'objective is a PRECONDITION OF THE BUILD, not a property of the corpus. M4 '
            "Stage A's X->Y (no objective) branch therefore has NO population on this panel."
            % (n_obj, len(recs)))}, 'arms': {}}

    for task in ('M1', 'M2', 'M3-R', 'M3-M'):
        elig = shared_episodes(recs, [task], 0, a.seed)
        gs = GroupedSampler(elig, [task], 'none', a.seed, 'chemdfm-official-v1')
        outs = TASK_SPECS[task][1]
        targets = {tuple((canonical_product(r.get_field(f)) if f == 'product'
                          else r.get_field(f)) for f in outs) for r in elig}
        ns = argparse.Namespace(epochs=a.epochs, steps=0, accum=16, sampler='grouped',
                                seed=a.seed, pocket_mode='none', warmup_frac=0.03,
                                eval_every=0, monitor='x')
        b = _resolve_budget(ns, elig, task, gs)
        ctx, comp = [], []
        for r in elig:
            try:
                pb = render_prompt_body(r, task)
                c, _ = render_completion(r, task)
            except Exception:
                continue
            npr = len(tok(pb, add_special_tokens=False)['input_ids'])
            nco = len(tok(c, add_special_tokens=False)['input_ids'])
            ctx.append(npr + nco)
            comp.append(nco)
        ctx.sort(); comp.sort()

        def cell(vals, budget, name, question):
            over = sum(1 for x in vals if x > budget)
            return {'question': question, 'budget_name': name, 'budget': budget,
                    'denominator': len(vals), 'median': vals[len(vals) // 2],
                    'p90': vals[int(0.9 * len(vals))], 'max': vals[-1],
                    'over_budget': over,
                    'over_budget_pct': round(100.0 * over / len(vals), 3)}

        out['arms'][task] = {
            'supervision_target_fields': list(outs),
            'rows': len(elig), 'prompt_groups': len(gs.groups),
            'DISTINCT_TARGETS': len(targets),
            'max_steps': b['max_steps'], 'steps_per_epoch': b['steps_per_epoch'],
            'warmup_steps': b['warmup_steps'],
            'n_trained_eval_points': b['n_trained_eval_points'],
            'stopper_max_epochs': b['stopper_max_epochs'],
            'eval_at': list(b['eval_at']),
            'TRAIN_CONTEXT_representability': cell(
                ctx, MAXLEN, 'max_len', 'can the example be TRAINED at all?'),
            'INFERENCE_BUDGET_representability': cell(
                comp, GEN_BUDGET[task], 'max_new_tokens',
                'can the answer be GENERATED at all?')}

    out['why_distinct_targets'] = (
        'M3-R carries %d distinct targets against M3-M %d on identical row and prompt counts. '
        'The quantitative case for INDEPENDENT early stopping.'
        % (out['arms']['M3-R']['DISTINCT_TARGETS'], out['arms']['M3-M']['DISTINCT_TARGETS']))
    out['why_both_columns'] = (
        'the 26-over-192 figure was a TRAINING TARGET scored against an INFERENCE budget and '
        'was read as a generation statement. Separate questions, separate budgets, separate '
        'cells, own denominators. NEITHER licenses raising a budget.')

    # QUARANTINE + ITS POSITIVE CONTROL, kept together permanently: a 0 overlap cannot be
    # told from a join that matches nothing.
    q = json.load(open(a.quarantine))
    qp = set(q['publications'])
    ctrl = {}
    for name, path in (('monitor', a.monitor), ('dev', a.dev)):
        pap = {json.loads(l)['paper_id'] for l in open(path) if l.strip()}
        ctrl[name] = {'panel_publications': len(pap),
                      'matched_by_quarantine': len(pap & qp),
                      'pass': len(pap & qp) == len(pap)}
    if not all(c['pass'] for c in ctrl.values()):
        raise SystemExit('REFUSING: the quarantine positive control FAILED. A zero overlap '
                         'from a join that cannot match is not a measurement.')
    out['quarantine'] = {
        'n_publications': len(qp), 'sources': q['sources'],
        'panel_overlap_publications': len({r.paper_id for r in recs} & qp),
        'POSITIVE_CONTROL': ctrl,
        'why_the_control': ('feeds the quarantine populations it MUST match. 24/24 and 54/54 '
                           'in the same doc_ namespace is what makes the zero a measurement. '
                           'Keep it beside the zero permanently.')}

    with open(a.out, 'w') as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    print('%-6s %-27s %7s %9s | TRAIN-CTX vs 2048   | INFERENCE vs max_new'
          % ('arm', 'target fields', 'prompts', 'TARGETS'))
    for t, v in out['arms'].items():
        tc, ib = (v['TRAIN_CONTEXT_representability'],
                  v['INFERENCE_BUDGET_representability'])
        print('%-6s %-27s %7d %9d | %3d of %4d (%.3f%%) | %3d of %4d (%.3f%%) @%d'
              % (t, ','.join(v['supervision_target_fields']), v['prompt_groups'],
                 v['DISTINCT_TARGETS'], tc['over_budget'], tc['denominator'],
                 tc['over_budget_pct'], ib['over_budget'], ib['denominator'],
                 ib['over_budget_pct'], ib['budget']))
    print('quarantine positive control: %s' % {k: '%d/%d' % (v['matched_by_quarantine'],
                                                             v['panel_publications'])
                                               for k, v in ctrl.items()})
    print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
