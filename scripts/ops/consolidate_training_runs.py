#!/usr/bin/env python3
"""Consolidate every completed SARsmith training run into one table.

READS ARTIFACTS ONLY. No GPU, no training, no host access. Everything here comes from
train_log.jsonl, early_stopping.json, resolved_config.json and the monitor re-score outputs
that were already written -- which is the point: the per-paper re-score was reported as
needing a GPU while its values had been on disk since that morning. Check the disk before
calling anything blocked on compute.

WALL TIMES ARE MEASURED, never the earlier estimates. `step_seconds` and `elapsed_s` are
recorded per step by the trainer, and `cuda_max_mem_gib` is the peak it observed. Throughput
is derived from the log's own token counts, so examples/second is a measurement of that run
rather than a figure carried over from a different architecture.

EXPOSURE IS PARSED FROM example_ids, which is what entered the optimizer, not what a replay
predicts. The id is `task|paper|pair_uid|plan_id|rowN`; `pair_uid` is unique per panel record,
so joining on it bypasses `rowN` entirely -- `rowN` indexes the ELIGIBLE list, which is
REORDERED relative to the panel, and joining it in file order silently mismatched 1,280 of
1,281 rows once while staying in range and passing a bounds check.

Records, prompts, plans, products and papers MOVE INDEPENDENTLY. M1 at half an epoch sat at
12% of records and 12% of products but 51% of prompts and 62% of plans. Quoting record
coverage alone answers none of the three questions, so all five are reported.

ABSENT IS NOT ZERO. A quantity this tool cannot reconstruct is emitted as the string
`not_reconstructable` with a reason, never as 0 or None, because a consumer cannot tell a
measured zero from a missing measurement.
"""
import argparse, json, os, sys, collections

TASK_OF = {'m1': 'M1', 'm2': 'M2', 'm3r': 'M3-R', 'm3m': 'M3-M'}
NR = 'not_reconstructable'


def _task_of(cfg, label):
    """The TRAINED task, which is NOT in the `task` field and NOT `arms[0]`.

    `task` is PRESENT AND None in every resolved_config.json -- the present-with-None case,
    where `.get('task', NR)` returns None rather than the default and a caller reading it as
    "absent" is wrong about which state it is in. And `arms` is the ADAPTER LIST, identical
    `['M1','M2','M3-R','M3-M']` in all ten runs, so `arms[0]` silently reports M1 for every
    run including the M2 and M3 ones. It is the set of adapters built, not the task trained.

    `run_dir`'s basename is the authoritative source: `m2`, `m3r`, or `M2_dataseed_20261222`.
    """
    t = cfg.get('task')
    if isinstance(t, str) and t:
        return t
    rd = (cfg.get('run_dir') or '').rstrip('/').split('/')[-1]
    if rd[:2].upper() in ('M1', 'M2', 'M3'):
        head = rd.split('_')[0]
        return TASK_OF.get(head.lower(), head.upper().replace('M3R', 'M3-R')
                           .replace('M3M', 'M3-M'))
    return TASK_OF.get(label.lower(), NR)


def read_jsonl(p):
    if not os.path.exists(p):
        return None
    return [json.loads(l) for l in open(p) if l.strip()]


def split_contaminated(log):
    """A run dir that accepted a SECOND concurrent writer holds two runs in one log.

    p4_grouped is the real case: 208 rows, with step decreasing 161 -> 0 at row 162, because
    a second dispatch started into the same directory four minutes after the first finished.
    The boundary is detectable as the first index where step[i] < step[i-1]; the log was
    NEVER edited in place, since truncating it destroys the evidence.

    Summing wall time over both runs would inflate it by the second run's 46 steps and quietly
    report a 208-step run that never happened.
    """
    if not log:
        return log, None
    for i in range(1, len(log)):
        if log[i]['step'] < log[i - 1]['step']:
            return log[:i], {'contaminated': True, 'boundary_row': i,
                             'run1_steps': '%d..%d' % (log[0]['step'], log[i - 1]['step']),
                             'run2_steps': '%d..%d' % (log[i]['step'], log[-1]['step']),
                             'rows_total': len(log), 'rows_used': i,
                             'note': 'second concurrent writer; only run 1 is used here'}
    return log, None


def read_json(p):
    return json.load(open(p)) if os.path.exists(p) else None


def parse_example_id(s):
    """`task|paper|pair_uid|plan_id|rowN` -> dict. Tolerant of extra fields."""
    parts = s.split('|')
    if len(parts) < 5:
        return None
    return {'task': parts[0], 'paper': parts[1], 'pair_uid': parts[2],
            'plan_id': parts[3], 'row': parts[4]}


def exposure(log, panel_by_uid, cutoff_step=None):
    """Distinct records/prompts/plans/products/papers consumed up to (and incl.) a step.

    CUTOFF IS EXCLUSIVE OF THE NAMED STEP'S SUCCESSOR, inclusive of the step itself: the
    console prints `[step N]` AFTER step N's update, so a snapshot at step 27 holds 27
    updates. An inclusive-of-the-next slice overstated every arm by one accumulation batch.
    """
    recs, papers, plans, prods, prompts = set(), set(), set(), set(), set()
    n_draw = 0
    for row in log:
        if cutoff_step is not None and row['step'] >= cutoff_step:
            break
        for eid in row.get('example_ids') or []:
            p = parse_example_id(eid)
            if not p:
                continue
            n_draw += 1
            recs.add(p['pair_uid']); papers.add(p['paper']); plans.add(p['plan_id'])
            rec = panel_by_uid.get(p['pair_uid'])
            if rec:
                if rec.get('_product') is not None:
                    prods.add(rec['_product'])
                prompts.add((rec.get('parent_smiles'), rec.get('objective')))
    return {'draws': n_draw, 'records': len(recs), 'papers': len(papers),
            'plans': len(plans), 'products': len(prods) or NR,
            'prompts': len(prompts) or NR,
            'unresolved_uids': sum(1 for r in recs if r not in panel_by_uid)}


def curve(es):
    """(step_or_label, value, is_min) per recorded eval point, from early_stopping.json."""
    if not es:
        return None
    out = []
    for e in es.get('history', []):
        ck = e.get('ckpt')
        label = os.path.basename(ck.rstrip('/')) if ck else 'no_snapshot'
        out.append({'ckpt': label, 'value': e['value']})
    return out


def wall(log):
    """MEASURED wall time and throughput. Not estimated."""
    if not log:
        return {k: NR for k in ('wall_s', 'steps', 'peak_gpu_gib')}
    secs = [r.get('step_seconds') for r in log if r.get('step_seconds') is not None]
    toks = [r.get('supervised_tokens') or 0 for r in log]
    ex = [r.get('n_microbatches') or 0 for r in log]
    mem = [r.get('cuda_max_mem_gib') for r in log if r.get('cuda_max_mem_gib') is not None]
    elapsed = [r.get('elapsed_s') for r in log if r.get('elapsed_s') is not None]
    total = sum(secs) if secs else None
    return {
        'steps': len(log),
        'wall_s': round(total, 1) if total else NR,
        'wall_h': round(total / 3600.0, 2) if total else NR,
        # elapsed_s is PER STEP in this schema, not cumulative; summing step_seconds is the
        # wall time of the stepping itself and EXCLUDES model load. Stated, not smoothed.
        'excludes': 'model load and panel build; stepping time only',
        's_per_step_median': round(sorted(secs)[len(secs) // 2], 2) if secs else NR,
        'supervised_tokens_total': sum(toks),
        'tokens_per_s_median': (round(sorted([r['tokens_per_s'] for r in log
                                              if r.get('tokens_per_s')])[len(secs) // 2], 1)
                                if secs else NR),
        'examples_total': sum(ex),
        'examples_per_s': (round(sum(ex) / total, 3) if total else NR),
        'peak_gpu_gib': round(max(mem), 2) if mem else NR,
        'partial_final_batches': sum(1 for r in log if r.get('is_partial_final_batch')),
        'unencodable_skipped': sum(r.get('n_unencodable_skipped') or 0 for r in log),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--artifacts', default=os.path.expanduser(
        '~/Documents/SARsmith_overnight_artifacts_20261226'))
    ap.add_argument('--panel', default='data/covf_v93_panels/fit_only_v3.jsonl')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)

    panel_by_uid = {}
    pr = read_jsonl(a.panel) or []
    try:
        sys.path.insert(0, 'src')
        from sarsmith_model.sampling import canonical_product
    except Exception:
        canonical_product = lambda s: s
    for r in pr:
        u = r.get('pair_uid')
        if u:
            r['_product'] = canonical_product(r.get('product')) if r.get('product') else None
            panel_by_uid[u] = r

    A = a.artifacts
    runs = []
    # (label, dataset/sampler note, train_log, early_stopping, resolved_config)
    specs = []
    for arm in ('m1', 'm2', 'm3r', 'm3m'):
        specs.append((arm, 'production arm', '%s/train_logs/%s.train_log.jsonl' % (A, arm),
                      '%s/train_logs/%s.early_stopping.json' % (A, arm),
                      '%s/train_logs/%s.resolved_config.json' % (A, arm)))
    for lab, d in (('p4_grouped_s1', 'grouped'), ('p4_grouped_s777', 'grouped_s777'),
                   ('p4_rowuniform_s1', 'rowuniform'), ('p4_rowuniform_s777', 'rowuniform_s777')):
        specs.append((lab, 'P4 sampler', '%s/p4/%s/train_log.jsonl' % (A, d),
                      '%s/p4/%s/early_stopping.json' % (A, d),
                      '%s/p4/%s/resolved_config.json' % (A, d)))
    specs.append(('weighting_structure_only', 'structure_weight 0.1',
                  '%s/weighting/A_train_log.jsonl' % A,
                  '%s/weighting/A_early_stopping.json' % A,
                  '%s/weighting/A_resolved_config.json' % A))
    specs.append(('weighting_balanced', 'h.5 s.5 p1.0 _st.1',
                  '%s/weighting/B_train_log.jsonl' % A,
                  '%s/weighting/B_early_stopping.json' % A,
                  '%s/weighting/B_resolved_config.json' % A))

    for label, note, lp, ep, cp in specs:
        log, es, cfg = read_jsonl(lp), read_json(ep), read_json(cp)
        log, contam = split_contaminated(log)
        if log is None and es is None:
            runs.append({'run': label, 'status': NR,
                         'reason': 'no train_log.jsonl or early_stopping.json on disk'})
            continue
        # resolved_config.json is FLAT: accum/lr/sampler/records sit at top level and there
        # is no nested 'config' key. An earlier version looked for one and silently reported
        # every field as not_reconstructable -- a defaulted lookup producing a clean,
        # uniform absence that looked like missing artifacts rather than a wrong key.
        c = cfg or {}
        if isinstance(c.get('config'), dict):
            c = {**c, **c['config']}
        sel = None
        if es:
            hist = [h for h in es.get('history', []) if h.get('ckpt')]
            if hist:
                best = min(hist, key=lambda h: h['value'])
                sel = {'ckpt': os.path.basename(best['ckpt'].rstrip('/')),
                       'value': best['value']}
        allv = [h['value'] for h in (es or {}).get('history', [])]
        row = {
            'run': label, 'note': note,
            'task': _task_of(c, label),
            'sampler': c.get('sampler', NR),
            'lr': c.get('lr', NR), 'seed': c.get('seed', NR),
            'data_seed': c.get('data_seed', c.get('seed', NR)),
            'records_path': c.get('records', NR), 'monitor_path': c.get('monitor', NR),
            'field_weights': (c.get('resolved_field_weights')
                              or c.get('field_weights') or NR),
            'structure_weight': c.get('structure_weight', NR),
            'accum': c.get('accum', NR), 'max_steps': c.get('max_steps', NR),
            'no_early_stop': c.get('no_early_stop', NR),
            'eval_every': c.get('eval_every', NR),
            'task_source': 'run_dir basename; `task` is present-and-None and `arms` is the '
                           'adapter list, identical in all runs',
            'code_sha256': c.get('code_sha256', (cfg or {}).get('code_sha256', NR)),
            'data_fingerprint': c.get('data_fingerprint',
                                      (cfg or {}).get('data_fingerprint', NR)),
            'wall': wall(log),
            'log_contamination': contam or False,
            'frozen_step0': (allv[0] if allv else NR),
            'monitor_min': (min(allv) if allv else NR),
            'monitor_final': (allv[-1] if allv else NR),
            'monitor_min_index': (allv.index(min(allv)) if allv else NR),
            'n_eval_points': len(allv),
            'selected_checkpoint': sel or NR,
            'curve': curve(es) or NR,
        }
        if log and panel_by_uid:
            row['exposure_at_stop'] = exposure(log, panel_by_uid)
            if sel and 'step_' in sel['ckpt']:
                try:
                    st = int(sel['ckpt'].split('step_')[-1])
                    row['exposure_at_selected_step'] = exposure(log, panel_by_uid, st)
                    row['exposure_cutoff_note'] = (
                        'inclusive of step %d: the console prints [step N] AFTER step N, so '
                        'the snapshot holds %d updates' % (st, st))
                except ValueError:
                    pass
        else:
            row['exposure_at_stop'] = {'status': NR,
                                       'reason': 'panel absent' if not panel_by_uid
                                       else 'no train_log'}
        runs.append(row)

    # per-field validation from the monitor re-scores
    rescore = {}
    for arm, fn in (('m1', 'MONITOR_RESCORE_M1.json'), ('m2', 'MONITOR_RESCORE_M2.json'),
                    ('m3r', 'MONITOR_RESCORE_M3R.json'), ('m3m', 'MONITOR_RESCORE_M3M.json')):
        d = read_json(os.path.join(A, 'rescore_per_paper', fn))
        if not d:
            rescore[arm] = {'status': NR, 'reason': 're-score artifact absent'}
            continue
        cks = d.get('checkpoints') or d.get('records') or []
        rescore[arm] = [{
            'ckpt': (r.get('checkpoint') or r.get('ckpt') or 'frozen').rstrip('/').split('/')[-1],
            'aggregate': r.get('value', r.get('monitor')),
            'field_values': r.get('field_values') or {},
            'n_papers': r.get('n_papers'),
            # none is an EXPLICIT THIRD STATE: steps 40/80 were never eval points, so they
            # have no recorded value to reproduce. A pass/fail scan must test `is False`,
            # or an uncontrolled checkpoint looks like one that passed.
            'control_reproduces_recorded_value': r.get('control_reproduces_recorded_value'),
        } for r in cks]

    out = {
        'generated': '2026-12-27',
        'provenance': 'artifacts only; no GPU, no host access, no new runs',
        'MONITOR_COMPARABILITY': (
            'Monitor values are comparable ACROSS THE WEIGHTING ARMS only because the monitor '
            'is PINNED at the reference field weights (monitor_is_decoupled_from_training_'
            'weights). Had it followed the training weights, each arm would have been scored '
            'by a differently weighted average of its own objective and a lower number could '
            'mean a better model OR just a different ruler.'),
        'MINIMUM_LOCATION_WARNING': (
            'The minimum LOCATION is a property of DATA ORDER, not of the arm: grouped puts it '
            'at step 52 in every arm measured, row-uniform at 26 in both seeds, while M1\'s own '
            'runs moved 26 -> 52 across seeds. Report the selected checkpoint WITH its curve.'),
        'WOBBLE_IS_NOT_UNCERTAINTY': (
            'Max-to-min trajectory wobble must NEVER be used as an uncertainty estimate or a '
            'significance bar: it mixes the systematic post-minimum rise with measurement '
            'noise. Paired paper-level differences, clustered bootstrap intervals, seed '
            'replication, best-checkpoint and matched-budget comparisons are FIVE SEPARATE '
            'quantities and are reported separately.'),
        'runs': runs,
        'per_field_validation': rescore,
    }
    json.dump(out, open(a.out, 'w'), indent=1, sort_keys=True)
    ok = [r for r in runs if r.get('status') != NR]
    print('runs consolidated: %d (%d with artifacts, %d not_reconstructable)'
          % (len(runs), len(ok), len(runs) - len(ok)))
    for r in ok:
        w = r['wall']
        print('  %-26s %-11s steps=%-4s wall=%-7s peak=%-6s ex/s=%-6s min=%-9s @idx %s'
              % (r['run'], r.get('task'), w.get('steps'), w.get('wall_h'),
                 w.get('peak_gpu_gib'), w.get('examples_per_s'),
                 (round(r['monitor_min'], 6) if isinstance(r['monitor_min'], float) else NR),
                 r['monitor_min_index']))
    print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
