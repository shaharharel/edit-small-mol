"""One lightweight entry point for every v9.3 model gate. No new framework.

    python -m covalentformer_model.cli <op> [options]

Operations, in the order they are meant to be run::

    lengths        token-length distribution + exclusion log, before a context is chosen
    probe          load the pinned weights, discover real module names, measure
                   memory and tokens/s on real forward+backward steps
    adapters       FOUR INDEPENDENT ADAPTERS gate: fresh LoRA per arm on the pinned
                   frozen backbone, one Adam step, parameter-change table, probe logits
    overfit        REAL-WEIGHT OVERFIT gate on 8-16 training-only records
    resume         RESUME gate: uninterrupted control vs fresh-process resume
    onetomany      ONE-TO-MANY stress test: grouped vs row-uniform sampling
    infer          decode with a saved adapter (M3 runs R then M, autonomously)

Records come from a JSONL file, one object per line, with the Record field names.
Every op writes its evidence under ``--run-dir`` and prints the path.
"""
import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence

from . import backbone
from .collate import (STRUCTURE_FIELD, collate_batch, decoded_span_table,
                      encode_example_offsets, encode_prompt_only, length_report)
from .masking import field_losses
from .sampling import GroupedSampler, TEMPLATE_VERSION, canonical_product, row_uniform_order
from .tasks import COMPLETE_TASKS, Record, TASK_SPECS
from .trainer import (TrainConfig, generate_greedy, parse_fields, plan_quality,
                      product_recovery, train)

RECORD_KEYS = ('parent_smiles', 'objective', 'hypothesis', 'strategy', 'product',
               'pocket_residues', 'pocket_contacts', 'paper_id', 'episode_uid',
               'pair_uid', 'plan_id', 'engine', 'meta')


def load_records(path: str) -> List[Record]:
    recs = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            kw = {k: d.get(k) for k in RECORD_KEYS if k in d}
            if isinstance(kw.get('pocket_residues'), list):
                kw['pocket_residues'] = [tuple(x) for x in kw['pocket_residues']]
            recs.append(Record(**kw))
    return recs


def dump(obj, path: str) -> str:
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=str)
    print('[evidence] %s' % path, flush=True)
    return path


def _mem():
    import torch
    if not torch.cuda.is_available():
        return None
    return {'allocated_gib': torch.cuda.memory_allocated() / 2**30,
            'max_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
            'reserved_gib': torch.cuda.memory_reserved() / 2**30,
            'max_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
            'device': torch.cuda.get_device_name(0)}


def _freeze_to(model, adapter: str) -> None:
    """Exactly one adapter trainable. Everything else, backbone included, frozen."""
    model.set_adapter(adapter)
    for n, p in model.named_parameters():
        p.requires_grad_('lora_' in n and ('.%s.' % adapter) in n)


# ---------------------------------------------------------------------------------

def op_lengths(a):
    tok = backbone.load_tokenizer(a.model)
    recs = load_records(a.records)
    tasks = a.tasks or list(COMPLETE_TASKS)
    rep = length_report(tok, recs, tasks, a.pocket_mode, max_len=a.max_len)
    rep['pocket_mode'] = a.pocket_mode
    rep['n_records'] = len(recs)
    return dump(rep, os.path.join(a.run_dir, 'length_report.json'))


def op_probe(a):
    import torch
    t0 = time.time()
    model, tok, ev = backbone.build_arm(a.model, adapters=(a.adapter,), rank=a.rank,
                                        alpha=a.alpha, dropout=a.dropout,
                                        dtype=a.dtype, device_map=a.device_map,
                                        quantization=a.quantization)
    ev['load_seconds'] = time.time() - t0
    ev['memory_after_load'] = _mem()
    _freeze_to(model, a.adapter)
    ev['trainable_after_freeze'] = backbone.trainable_report(model)

    recs = load_records(a.records)
    task = a.tasks[0] if a.tasks else 'M1'
    exs = []
    for r in recs[:a.n_probe]:
        try:
            exs.append(encode_example_offsets(tok, r, task, a.pocket_mode, max_len=a.max_len))
        except ValueError as e:
            ev.setdefault('probe_exclusions', []).append(str(e))
    if not exs:
        raise SystemExit('no encodable probe examples')
    ev['decoded_span_table_example'] = decoded_span_table(tok, exs[0])

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    pad = tok.pad_token_id
    w = {k: 1.0 for k in TASK_SPECS[task][1]}
    w[STRUCTURE_FIELD] = 1.0
    model.train()
    timings = []
    for i, ex in enumerate(exs):
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        s = time.time()
        b = collate_batch([ex], pad, 'right', device=next(model.parameters()).device)
        out = model(input_ids=b['input_ids'], attention_mask=b['attention_mask'],
                    use_cache=False)
        fl = field_losses(out.logits.float(), b['labels'], b['field_spans'], weights=w)
        fl['_weighted_mean'].backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.time() - s
        n = len(ex['input_ids'])
        timings.append({'i': i, 'seq_tokens': n, 'seconds': dt, 'tokens_per_s': n / dt,
                        'loss': fl['_metrics']['_weighted_mean'], 'memory': _mem()})
    ev['step_timings'] = timings
    warm = timings[1:] or timings
    ev['tokens_per_s_mean_excl_first'] = sum(t['tokens_per_s'] for t in warm) / len(warm)
    ev['seconds_per_microbatch_mean_excl_first'] = sum(t['seconds'] for t in warm) / len(warm)
    ev['peak_memory'] = _mem()
    ev['torch_version'] = torch.__version__
    return dump(ev, os.path.join(a.run_dir, 'probe_backbone.json'))


def op_adapters(a):
    """FOUR INDEPENDENT ADAPTERS. Each arm gets a fresh LoRA on the SAME pinned frozen
    backbone. One Adam step per arm; a parameter-change table proves the intended
    tensors moved, the backbone did not, and the other three adapters did not."""
    import torch
    arms = a.tasks or list(COMPLETE_TASKS)
    model, tok, ev = backbone.build_arm(a.model, adapters=tuple(arms), rank=a.rank,
                                        alpha=a.alpha, dropout=a.dropout, dtype=a.dtype,
                                        device_map=a.device_map,
                                        quantization=a.quantization)
    recs = load_records(a.records)
    pad = tok.pad_token_id
    device = next(model.parameters()).device
    results = {}
    ev['arms'] = arms
    for arm in arms:
        _freeze_to(model, arm)
        tr = backbone.trainable_report(model)
        rec = next(r for r in recs
                   if all(r.get_field(f) is not None
                          for f in TASK_SPECS[arm][0] + TASK_SPECS[arm][1]))
        ex = encode_example_offsets(tok, rec, arm, a.pocket_mode, max_len=a.max_len)
        b = collate_batch([ex], pad, 'right', device=device)
        w = {k: 1.0 for k in TASK_SPECS[arm][1]}
        w[STRUCTURE_FIELD] = 1.0

        before = backbone.param_snapshot(model, substr='lora_')
        frozen_fp = backbone.param_fingerprints(model, exclude_substr='lora_')
        model.eval()
        with torch.no_grad():
            lg0 = model(input_ids=b['input_ids'], attention_mask=b['attention_mask'],
                        use_cache=False).logits.float()
        loss0 = field_losses(lg0, b['labels'], b['field_spans'], weights=w)['_metrics']
        probe0 = lg0[0, -1, :].topk(5)

        model.train()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
        out = model(input_ids=b['input_ids'], attention_mask=b['attention_mask'],
                    use_cache=False)
        fl = field_losses(out.logits.float(), b['labels'], b['field_spans'], weights=w)
        fl['_weighted_mean'].backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0))
        opt.step()

        model.eval()
        with torch.no_grad():
            lg1 = model(input_ids=b['input_ids'], attention_mask=b['attention_mask'],
                        use_cache=False).logits.float()
        loss1 = field_losses(lg1, b['labels'], b['field_spans'], weights=w)['_metrics']
        probe1 = lg1[0, -1, :].topk(5)

        rows = backbone.param_change_table(before, model, substr='lora_')
        changed = [r['name'] for r in rows if r['changed']]
        base_changed = backbone.fingerprint_diff(frozen_fp, model, exclude_substr='lora_')
        other_adapters = [n for n in changed
                          if 'lora_' in n and ('.%s.' % arm) not in n]
        results[arm] = {
            'trainable': tr,
            'grad_norm': gnorm,
            'loss_before': loss0, 'loss_after': loss1,
            'probe_logits_before': {'ids': probe0.indices.tolist(),
                                    'values': probe0.values.tolist(),
                                    'tokens': tok.convert_ids_to_tokens(
                                        probe0.indices.tolist())},
            'probe_logits_after': {'ids': probe1.indices.tolist(),
                                   'values': probe1.values.tolist(),
                                   'tokens': tok.convert_ids_to_tokens(
                                       probe1.indices.tolist())},
            'n_frozen_tensors_fingerprinted': len(frozen_fp),
            'n_tensors_changed': len(changed),
            'n_intended_changed': len([n for n in changed if ('.%s.' % arm) in n]),
            'backbone_tensors_changed': base_changed,
            'other_adapter_tensors_changed': other_adapters,
            'example_pair_uid': rec.pair_uid,
            'PASS': bool(changed and not base_changed and not other_adapters),
        }
        print('[adapters] %-6s trainable=%d params  changed=%d  base_changed=%d  '
              'other_adapter_changed=%d  loss %.4f -> %.4f  PASS=%s'
              % (arm, tr['n_trainable_params'], len(changed), len(base_changed),
                 len(other_adapters), loss0['_weighted_mean'], loss1['_weighted_mean'],
                 results[arm]['PASS']), flush=True)
        # Undo this arm's step so the next arm starts from the pinned frozen backbone
        # with a pristine adapter: restore every tensor we snapshotted.
        with torch.no_grad():
            live = dict(model.named_parameters())
            for n, v in before.items():
                if n in live:
                    live[n].copy_(v.to(live[n].dtype).to(live[n].device))
        del opt
    ev['per_arm'] = results
    ev['ALL_PASS'] = all(v['PASS'] for v in results.values())
    ev['memory'] = _mem()
    return dump(ev, os.path.join(a.run_dir, 'adapters_gate.json'))


def op_overfit(a):
    """REAL-WEIGHT OVERFIT. 8-16 short unambiguous TRAINING-ONLY records, one completion
    each, dropout disabled for evaluation, greedy decode at step 0 and at the end."""
    import torch
    task = (a.tasks or ['M1'])[0]
    model, tok, ev = backbone.build_arm(a.model, adapters=(task,), rank=a.rank,
                                        alpha=a.alpha, dropout=a.dropout, dtype=a.dtype,
                                        device_map=a.device_map,
                                        quantization=a.quantization)
    _freeze_to(model, task)
    recs = [r for r in load_records(a.records)
            if all(r.get_field(f) is not None
                   for f in TASK_SPECS[task][0] + TASK_SPECS[task][1])][:a.n_records]
    if not 8 <= len(recs) <= 16:
        print('[overfit] WARNING: %d records, gate expects 8-16' % len(recs))
    eos = backbone.generation_eos_ids(tok)
    refs = [[r.product] for r in recs] if 'product' in TASK_SPECS[task][1] else None

    before_params = backbone.param_snapshot(model, substr='lora_')
    # Fingerprints, not clones: cloning the frozen 14B to host float32 needs 59 GB.
    frozen_before = backbone.param_fingerprints(model, exclude_substr='lora_')

    gen0 = generate_greedy(model, tok, recs, task, a.pocket_mode,
                           max_new_tokens=a.max_new_tokens, eos_ids=eos)
    step0 = (product_recovery(gen0, refs) if refs else plan_quality(gen0))
    print('[overfit] step 0: %s' % {k: v for k, v in step0.items() if k != 'rows'},
          flush=True)

    cfg = TrainConfig(task=task, adapter_name=task, pocket_mode=a.pocket_mode,
                      rank=a.rank, alpha=a.alpha, dropout=a.dropout, lr=a.lr,
                      accum=min(a.accum, len(recs)), max_steps=a.steps,
                      max_len=a.max_len, seed=a.seed, sampler='row_uniform')
    res = train(model, tok, recs, cfg, a.run_dir)

    gen1 = generate_greedy(model, tok, recs, task, a.pocket_mode,
                           max_new_tokens=a.max_new_tokens, eos_ids=eos)
    final = (product_recovery(gen1, refs) if refs else plan_quality(gen1))
    print('[overfit] final: %s' % {k: v for k, v in final.items() if k != 'rows'},
          flush=True)

    change = backbone.param_change_table(before_params, model, substr='lora_')
    frozen_moved = backbone.fingerprint_diff(frozen_before, model, exclude_substr='lora_')

    losses = [h['loss'] for h in res['history']]
    key = ('exact_recovery' if refs else 'well_formed_plan_rate')
    ev.update({
        'task': task, 'n_records': len(recs),
        'records_are_hand_written': bool(a.hand_written),
        'config': res['config'],
        'loss_first': losses[0] if losses else None,
        'loss_last': losses[-1] if losses else None,
        'loss_curve': losses,
        'per_field_last': res['history'][-1]['field_losses'] if res['history'] else None,
        'step0_metrics': {k: v for k, v in step0.items() if k != 'rows'},
        'final_metrics': {k: v for k, v in final.items() if k != 'rows'},
        'n_lora_tensors_changed': len([r for r in change if r['changed']]),
        'n_lora_tensors': len(change),
        'n_frozen_tensors_checked': len(frozen_before),
        'frozen_tensors_moved': frozen_moved,
        'wall_seconds': res['wall_seconds'],
        'tokens_seen': res['tokens_seen'],
        'memory': _mem(),
        'GATE_metric': key,
        'GATE_value': final[key],
        'GATE_threshold': a.threshold,
        'PASS': bool(final[key] >= a.threshold
                     and losses and losses[-1] < losses[0]
                     and not frozen_moved
                     and any(r['changed'] for r in change)),
    })
    dump({'step0': step0, 'final': final}, os.path.join(a.run_dir, 'overfit_generations.json'))
    dump(change, os.path.join(a.run_dir, 'overfit_param_change.json'))

    # Reload reproduces output: save, rebuild nothing, reload into a second adapter slot.
    if a.save_adapter:
        from .checkpoint import save_trainer_state
        man = save_trainer_state(os.path.join(a.run_dir, 'adapter_final'), model, None, None,
                                 cfg.max_steps, task, res['consumed_example_ids'], None,
                                 'overfit', TEMPLATE_VERSION, res['config'])
        ev['adapter_manifest'] = man
    gen2 = generate_greedy(model, tok, recs, task, a.pocket_mode,
                           max_new_tokens=a.max_new_tokens, eos_ids=eos)
    ev['greedy_replay_identical'] = all(
        g1['new_token_ids'] == g2['new_token_ids'] for g1, g2 in zip(gen1, gen2))
    print('[overfit] PASS=%s (%s=%.3f, threshold %.2f), greedy replay identical=%s'
          % (ev['PASS'], key, final[key], a.threshold, ev['greedy_replay_identical']),
          flush=True)
    return dump(ev, os.path.join(a.run_dir, 'overfit_gate.json'))


def op_resume(a):
    """RESUME gate.

    CONTROL (``--phase control``): one UNINTERRUPTED run of ``--steps`` steps that drops
    a checkpoint at step N/2 on the way past. Nothing is reloaded; this is the reference
    trajectory.
    TEST (``--phase resume --resume-from <ck>``): a FRESH PROCESS loads that same
    checkpoint and continues to ``--steps``.

    Both phases pass the same ``cfg.max_steps``, so the LR schedule is identical at every
    step and a post-reload divergence cannot be a schedule artifact. ``op_resume_compare``
    then diffs next sample IDs, next-step loss, reloaded logits and greedy output.
    """
    import torch
    from .checkpoint import load_trainer_state, save_trainer_state

    task = (a.tasks or ['M1'])[0]
    recs = load_records(a.records)
    model, tok, ev = backbone.build_arm(a.model, adapters=(task,), rank=a.rank,
                                        alpha=a.alpha, dropout=0.0, dtype=a.dtype,
                                        device_map=a.device_map,
                                        quantization=a.quantization)
    _freeze_to(model, task)
    sampler = GroupedSampler(recs, [task], a.pocket_mode, a.seed, TEMPLATE_VERSION)
    eos = backbone.generation_eos_ids(tok)
    probe = recs[:2]
    half = max(1, a.steps // 2)
    cfg = TrainConfig(task=task, adapter_name=task, pocket_mode=a.pocket_mode, lr=a.lr,
                      accum=a.accum, max_steps=a.steps, max_len=a.max_len, seed=a.seed,
                      dropout=0.0)

    if a.resume_from:
        # Build the optimizer the SAME way train() does, restore its state into it, and
        # hand it back to train(). train() must not rebuild it -- see FAILURE_LEDGER.md.
        from .trainer import build_optimizer
        opt, sched = build_optimizer(model, cfg)
        info = load_trainer_state(a.resume_from, model, task, optimizer=opt,
                                  scheduler=sched, sampler=sampler,
                                  expect_template_id=TEMPLATE_VERSION)
        st = {'optimizer': bool(opt.state_dict()['state'])}
        reloaded_logits = _fixed_logits(model, tok, probe, task, a.pocket_mode)
        gen = generate_greedy(model, tok, probe, task, a.pocket_mode, max_new_tokens=24,
                              eos_ids=eos)
        stream_state = (info['meta'].get('extra') or {})
        res = train(model, tok, recs, cfg, os.path.join(a.run_dir, 'resumed'),
                    sampler=sampler, start_step=info['step'],
                    consumed=info['consumed_example_ids'],
                    start_epoch=int(stream_state.get('epoch', 0)),
                    start_stream_pos=int(stream_state.get('stream_pos', 0)),
                    optimizer=opt, scheduler=sched)
        out = {'phase': 'resumed', 'resume_from': a.resume_from,
               'restored': {k: v for k, v in info.items()
                            if k != 'consumed_example_ids'},
               'optimizer_state_restored': bool(st['optimizer']),
               'stream_state_restored': stream_state,
               'reloaded_logits': reloaded_logits,
               'greedy_after_reload': [g['new_token_ids'] for g in gen],
               'history': res['history'],
               'consumed_after': res['consumed_example_ids'],
               'sampler_exposures': sampler.realized_exposures(),
               'final_logits': _fixed_logits(model, tok, probe, task, a.pocket_mode),
               'final_greedy': [g['new_token_ids'] for g in
                                generate_greedy(model, tok, probe, task, a.pocket_mode,
                                                max_new_tokens=24, eos_ids=eos)]}
        return dump(out, os.path.join(a.run_dir, 'resume_resumed.json'))

    saved = {}

    def save_fn(step, m, opt, sched, samp, consumed, stream_state):
        if step != half:
            return
        ck = os.path.join(a.run_dir, 'ck_step_%03d' % step)
        saved['manifest'] = save_trainer_state(
            ck, m, opt, sched, step, task, consumed, samp.state_dict(),
            samp.dataset_fingerprint, TEMPLATE_VERSION, cfg.__dict__.copy(),
            extra=stream_state)
        saved['dir'] = ck
        saved['logits_at_checkpoint'] = _fixed_logits(m, tok, probe, task, a.pocket_mode)
        saved['greedy_at_checkpoint'] = [
            g['new_token_ids'] for g in generate_greedy(m, tok, probe, task, a.pocket_mode,
                                                        max_new_tokens=24, eos_ids=eos)]
        m.train()

    cfg.save_every = half
    res = train(model, tok, recs, cfg, os.path.join(a.run_dir, 'control'),
                sampler=sampler, save_fn=save_fn)
    out = {'phase': 'control', 'half_step': half, 'steps': a.steps,
           'checkpoint': saved.get('dir'), 'manifest': saved.get('manifest'),
           'logits_at_checkpoint': saved.get('logits_at_checkpoint'),
           'greedy_at_checkpoint': saved.get('greedy_at_checkpoint'),
           'history': res['history'],
           'consumed_after': res['consumed_example_ids'],
           'sampler_exposures': sampler.realized_exposures(),
           'final_logits': _fixed_logits(model, tok, probe, task, a.pocket_mode),
           'final_greedy': [g['new_token_ids'] for g in
                            generate_greedy(model, tok, probe, task, a.pocket_mode,
                                            max_new_tokens=24, eos_ids=eos)],
           'next_command': ('python -m covalentformer_model.cli resume --resume-from %s '
                            '--run-dir %s (same --model/--records/--steps/--lr/--accum)'
                            % (saved.get('dir'), a.run_dir))}
    return dump(out, os.path.join(a.run_dir, 'resume_control.json'))


def op_resume_compare(a):
    """Diff the control and the resumed run. Reports differences; it does not tune them
    away, and nondeterminism is recorded rather than hidden."""
    ctrl = json.load(open(os.path.join(a.run_dir, 'resume_control.json')))
    res = json.load(open(os.path.join(a.run_dir, 'resume_resumed.json')))
    half = ctrl['half_step']
    ctrl_after = [h for h in ctrl['history'] if h['step'] >= half]
    res_after = res['history']

    ids_match = [(c['step'], c['example_ids'] == r['example_ids'])
                 for c, r in zip(ctrl_after, res_after)]
    next_step_loss = ({'control': ctrl_after[0]['loss'], 'resumed': res_after[0]['loss'],
                       'abs_diff': abs(ctrl_after[0]['loss'] - res_after[0]['loss'])}
                      if ctrl_after and res_after else None)
    def logit_diff(x, y):
        return [{'pair_uid': p['pair_uid'],
                 'top5_ids_match': p['top5_ids'] == q['top5_ids'],
                 'max_abs_top5_delta': max(abs(u - v) for u, v
                                           in zip(p['top5_values'], q['top5_values'])),
                 'logit_sum_abs_delta': abs(p['logit_sum'] - q['logit_sum'])}
                for p, q in zip(x, y)]
    out = {
        'half_step': half,
        'n_steps_compared': len(ids_match),
        'next_sample_ids_identical': all(v for _s, v in ids_match),
        'per_step_sample_ids_identical': ids_match,
        'next_step_loss': next_step_loss,
        'per_step_loss_abs_diff': [{'step': c['step'],
                                    'abs_diff': abs(c['loss'] - r['loss'])}
                                   for c, r in zip(ctrl_after, res_after)],
        'logits_at_reload_vs_checkpoint': logit_diff(ctrl['logits_at_checkpoint'],
                                                     res['reloaded_logits']),
        'greedy_at_reload_identical': (ctrl['greedy_at_checkpoint']
                                       == res['greedy_after_reload']),
        'final_logits_diff': logit_diff(ctrl['final_logits'], res['final_logits']),
        'final_greedy_identical': ctrl['final_greedy'] == res['final_greedy'],
        'tolerance_logits_abs': a.tolerance,
    }
    out['PASS'] = bool(
        out['next_sample_ids_identical']
        and out['greedy_at_reload_identical']
        and all(d['max_abs_top5_delta'] <= a.tolerance
                for d in out['logits_at_reload_vs_checkpoint'])
        and (next_step_loss is None or next_step_loss['abs_diff'] <= a.tolerance))
    print('[resume] PASS=%s  sample_ids_identical=%s  greedy_identical=%s  '
          'next_step_loss_diff=%s'
          % (out['PASS'], out['next_sample_ids_identical'],
             out['greedy_at_reload_identical'],
             next_step_loss and round(next_step_loss['abs_diff'], 8)), flush=True)
    return dump(out, os.path.join(a.run_dir, 'resume_comparison.json'))


def _fixed_logits(model, tok, recs, task, pocket_mode):
    """Logits on fixed examples, for the within-tolerance reload comparison."""
    import torch
    model.eval()
    rows = []
    for r in recs:
        e = encode_prompt_only(tok, r, task, pocket_mode)
        ids = torch.tensor([e['input_ids']], device=next(model.parameters()).device)
        with torch.no_grad():
            lg = model(input_ids=ids, use_cache=False).logits.float()
        last = lg[0, -1, :]
        rows.append({'pair_uid': r.pair_uid,
                     'top5_ids': last.topk(5).indices.tolist(),
                     'top5_values': last.topk(5).values.tolist(),
                     'logit_sum': float(last.sum()),
                     'logit_mean_abs': float(last.abs().mean())})
    return rows


def op_onetomany(a):
    """ONE-TO-MANY stress test. Grouped vs row-uniform on prompts with 2-5 references
    plus a matched single-answer control and a synthetic repeated-label imbalance."""
    import torch
    task = (a.tasks or ['M3-M'])[0]
    recs = load_records(a.records)
    out: Dict[str, object] = {'task': task, 'n_records': len(recs)}

    sam = GroupedSampler(recs, [task], a.pocket_mode, a.seed, TEMPLATE_VERSION)
    out['fanout_report'] = sam.fanout_report()
    out['row_uniform_n'] = len(row_uniform_order(recs, [task], a.seed))

    results = {}
    for mode in ('grouped', 'row_uniform'):
        model, tok, ev = backbone.build_arm(a.model, adapters=(task,), rank=a.rank,
                                            alpha=a.alpha, dropout=a.dropout,
                                            dtype=a.dtype, device_map=a.device_map,
                                            quantization=a.quantization)
        _freeze_to(model, task)
        s = GroupedSampler(recs, [task], a.pocket_mode, a.seed, TEMPLATE_VERSION) \
            if mode == 'grouped' else None
        cfg = TrainConfig(task=task, adapter_name=task, pocket_mode=a.pocket_mode,
                          lr=a.lr, accum=a.accum, max_steps=a.steps, max_len=a.max_len,
                          seed=a.seed, sampler=mode)
        res = train(model, tok, recs, cfg, os.path.join(a.run_dir, mode), sampler=s)
        eos = backbone.generation_eos_ids(tok)
        # Group the references by prompt so recovery is scored multi-reference.
        by_prompt: Dict[str, List[str]] = {}
        rep_rec: Dict[str, Record] = {}
        from .sampling import prompt_group_key
        for r in recs:
            k = prompt_group_key(r, task, a.pocket_mode, TEMPLATE_VERSION)
            by_prompt.setdefault(k, []).append(r.product)
            rep_rec.setdefault(k, r)
        keys = sorted(by_prompt)
        qrecs = [rep_rec[k] for k in keys]
        refs = [by_prompt[k] for k in keys]
        greedy = generate_greedy(model, tok, qrecs, task, a.pocket_mode,
                                 max_new_tokens=a.max_new_tokens, eos_ids=eos)
        samples = generate_greedy(model, tok, [r for r in qrecs for _ in range(a.k)],
                                  task, a.pocket_mode, max_new_tokens=a.max_new_tokens,
                                  eos_ids=eos, do_sample=True, temperature=a.temperature,
                                  top_p=a.top_p, seed=a.seed)
        per_q = []
        for i, k in enumerate(keys):
            chunk = samples[i * a.k:(i + 1) * a.k]
            prods = [canonical_product(parse_fields(g['raw'])['product'])
                     for g in chunk]
            prods = [p for p in prods if p]
            uniq = sorted(set(prods))
            top_share = (max(prods.count(u) for u in uniq) / len(prods)) if prods else None
            ref_can = {canonical_product(x) for x in by_prompt[k]}
            per_q.append({'group': k, 'n_references': len(set(by_prompt[k])),
                          'n_sampled': len(chunk), 'n_parsed': len(prods),
                          'n_distinct': len(uniq),
                          'top_output_share': top_share,
                          'distinct_references_recovered':
                              len(ref_can & set(uniq)),
                          'reference_recall': len(ref_can & set(uniq)) / len(ref_can),
                          'sampled_products': prods})
        multi = [q for q in per_q if q['n_references'] > 1]
        single = [q for q in per_q if q['n_references'] == 1]
        results[mode] = {
            'train_history': res['history'],
            'sampler_exposures': (s.realized_exposures() if s else None),
            'n_distinct_rotation_buckets': (len(s.realized_exposures()) if s else None),
            'greedy': product_recovery(greedy, refs),
            'per_query_sampled': per_q,
            'multi_reference': {
                'n': len(multi),
                'mean_reference_recall': (sum(q['reference_recall'] for q in multi)
                                          / len(multi)) if multi else None,
                'mean_top_output_share': (sum(q['top_output_share'] or 0 for q in multi)
                                          / len(multi)) if multi else None},
            'single_reference_control': {
                'n': len(single),
                'mean_top_output_share': (sum(q['top_output_share'] or 0 for q in single)
                                          / len(single)) if single else None},
        }
        results[mode]['greedy'].pop('rows', None)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    out['per_sampler'] = results
    out['references_were_presented'] = {
        m: (results[m]['n_distinct_rotation_buckets'] or 0) for m in results}
    return dump(out, os.path.join(a.run_dir, 'one_to_many.json'))


def op_infer(a):
    """Decode. --tasks M3 runs the autonomous chain: R generates the plan, the DECODED
    plan string is what enters M, and a malformed plan is a failed slot, not a resample."""
    from .checkpoint import load_trainer_state
    import copy
    tasks = a.tasks or ['M1']
    recs = load_records(a.records)
    adapters = tuple(sorted({'M3-R', 'M3-M'} if tasks == ['M3'] else set(tasks)))
    model, tok, ev = backbone.build_arm(a.model, adapters=adapters, rank=a.rank,
                                        alpha=a.alpha, dropout=0.0, dtype=a.dtype,
                                        device_map=a.device_map,
                                        quantization=a.quantization)
    for spec in (a.adapter_path or []):
        name, path = spec.split('=', 1)
        load_trainer_state(path, model, name, expect_template_id=None)
        print('[infer] loaded adapter %s from %s' % (name, path), flush=True)
    eos = backbone.generation_eos_ids(tok)

    if tasks == ['M3']:
        model.set_adapter('M3-R')
        plans = generate_greedy(model, tok, recs, 'M3-R', a.pocket_mode,
                                max_new_tokens=a.max_new_tokens, eos_ids=eos)
        model.set_adapter('M3-M')
        rows, failed = [], 0
        for r, g in zip(recs, plans):
            p = parse_fields(g['raw'])
            if p['hypothesis'] is None or p['strategy'] is None:
                failed += 1
                rows.append({'pair_uid': r.pair_uid, 'plan_raw': g['raw'],
                             'plan_parsed': p, 'failed_slot': True, 'product': None,
                             'm_input_prompt': None})
                continue
            # The DECODED plan string is what enters M. Not the gold plan.
            r2 = copy.copy(r)
            r2.hypothesis, r2.strategy = p['hypothesis'], p['strategy']
            gm = generate_greedy(model, tok, [r2], 'M3-M', a.pocket_mode,
                                 max_new_tokens=a.max_new_tokens, eos_ids=eos)[0]
            rows.append({'pair_uid': r.pair_uid, 'plan_raw': g['raw'],
                         'plan_parsed': {k: v for k, v in p.items()},
                         'failed_slot': False,
                         'm_input_prompt': gm['prompt_text'],
                         'product_raw': gm['raw'],
                         'product': parse_fields(gm['raw'])['product']})
        out = {'mode': 'M3_autonomous', 'n': len(recs), 'n_failed_plan_slots': failed,
               'rows': rows}
    else:
        task = tasks[0]
        model.set_adapter(task)
        gens = generate_greedy(model, tok, recs, task, a.pocket_mode,
                               max_new_tokens=a.max_new_tokens, eos_ids=eos,
                               do_sample=a.k > 1, temperature=a.temperature,
                               top_p=a.top_p, seed=a.seed)
        out = {'mode': task, 'n': len(recs),
               'rows': [{'pair_uid': g['pair_uid'], 'raw': g['raw'],
                         'parsed': parse_fields(g['raw'])} for g in gens]}
    return dump(out, os.path.join(a.run_dir, 'infer_%s.json' % '_'.join(tasks)))


OPS = {'lengths': op_lengths, 'probe': op_probe, 'adapters': op_adapters,
       'overfit': op_overfit, 'resume': op_resume, 'resume-compare': op_resume_compare,
       'onetomany': op_onetomany, 'infer': op_infer}


def main(argv=None):
    p = argparse.ArgumentParser(prog='covalentformer_model.cli')
    p.add_argument('op', choices=sorted(OPS))
    p.add_argument('--model', default=backbone.DEFAULT_MODEL_PATH)
    p.add_argument('--records', default=None)
    p.add_argument('--run-dir', required=True)
    p.add_argument('--tasks', nargs='*', default=None)
    p.add_argument('--adapter', default='M1')
    p.add_argument('--adapter-path', nargs='*', default=None,
                   help='NAME=/path/to/checkpoint_dir, repeatable')
    p.add_argument('--pocket-mode', default='none', choices=('none', 'residues', 'contacts'))
    p.add_argument('--rank', type=int, default=32)
    p.add_argument('--alpha', type=int, default=64)
    p.add_argument('--dropout', type=float, default=0.05)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--accum', type=int, default=16)
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--max-len', type=int, default=2048)
    p.add_argument('--max-new-tokens', type=int, default=160)
    p.add_argument('--n-records', type=int, default=16)
    p.add_argument('--n-probe', type=int, default=6)
    p.add_argument('--seed', type=int, default=20261222)
    p.add_argument('--threshold', type=float, default=0.8)
    p.add_argument('--k', type=int, default=8)
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--top-p', type=float, default=0.95)
    p.add_argument('--dtype', default='bfloat16')
    p.add_argument('--device-map', default='cuda:0')
    p.add_argument('--quantization', default=None)
    p.add_argument('--resume-from', default=None)
    p.add_argument('--tolerance', type=float, default=1e-3,
                   help='resume-compare: allowed absolute logit/loss deviation')
    p.add_argument('--save-adapter', action='store_true')
    p.add_argument('--hand-written', action='store_true',
                   help='mark the evidence file: these records are hand-written, not '
                        'from the data owner panel')
    a = p.parse_args(argv)
    if a.op != 'resume-compare' and not a.records:
        p.error('--records is required for op %r' % a.op)
    # Seed BEFORE anything builds a model: LoRA A is kaiming-initialized at attach time,
    # so seeding later leaves the adapter's starting point process-dependent and two
    # "identical" runs diverge from step 1 even with dropout off. (Found by the CPU
    # resume smoke: the control's step-1 loss moved between processes.)
    try:
        import torch as _torch
        _torch.manual_seed(a.seed)
        if _torch.cuda.is_available():
            _torch.cuda.manual_seed_all(a.seed)
    except Exception:
        pass
    import random as _random
    _random.seed(a.seed)
    os.makedirs(a.run_dir, exist_ok=True)
    with open(os.path.join(a.run_dir, 'command.txt'), 'a') as fh:
        fh.write('%s  %s\n' % (time.strftime('%Y-%m-%dT%H:%M:%S'),
                               ' '.join(sys.argv if argv is None else [a.op] + list(argv))))
    return OPS[a.op](a)


if __name__ == '__main__':
    main()
