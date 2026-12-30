"""Resume gate, on CPU with the tiny model and the real tokenizer.

These tests exist because of two failures that both looked like a passing resume:

  * FAILURE_LEDGER #3 -- `train()` rebuilt the optimizer, so the restored AdamW moments
    were discarded. The next step's gradient, loss and sample IDs all matched the
    uninterrupted control; only the WEIGHTS after that step diverged. Checking the next
    loss alone would have called that a pass, so the test compares the whole remaining
    trajectory step for step.
  * FAILURE_LEDGER #4 -- the seed was set after the adapter was attached, so two runs
    with the same seed started from different LoRA A. Step 0 matched (LoRA B is zero),
    step 1 did not. So there is a separate test that two fresh runs agree, because a
    resume comparison is meaningless without it.
"""
import json
import os

import pytest
import torch

from sarsmith_model import backbone
from sarsmith_model.checkpoint import load_trainer_state, save_trainer_state
from sarsmith_model.sampling import GroupedSampler, TEMPLATE_VERSION
from sarsmith_model.trainer import TrainConfig, build_optimizer, generate_greedy, train

from conftest import make_record


PANEL = [make_record(parent_smiles='CCOc1ccccc1', product='CCOc1ccccc1C',
                     pair_uid='p%d' % i, paper_id='pap%d' % (i % 3),
                     plan_id='pl%d' % (i % 4), objective='goal %d' % i)
         for i in range(8)]


def _build(seed=20261222, dropout=0.0):
    """Seed BEFORE building, exactly as cli.main does."""
    import random
    random.seed(seed)
    torch.manual_seed(seed)
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from conftest import TOKENIZER_DIR
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.abspath(TOKENIZER_DIR), use_fast=True)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=4096, tie_word_embeddings=True,
                      eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    base = Qwen2ForCausalLM(cfg).to(torch.float32)
    base.config.use_cache = False
    for p in base.parameters():
        p.requires_grad_(False)
    targets = sorted(backbone.discover_linear_targets(base, verbose=False)['suffixes'])
    m = backbone.add_fresh_adapter(base, 'M1', targets, rank=8, alpha=16, dropout=dropout)
    m.set_adapter('M1')
    for n, p in m.named_parameters():
        p.requires_grad_('lora_' in n and '.M1.' in n)
    return m, tok


def _cfg(steps=6):
    return TrainConfig(task='M1', adapter_name='M1', lr=5e-3, accum=2, max_steps=steps,
                       max_len=512, dropout=0.0, seed=20261222)


@pytest.mark.usefixtures('tokenizer_dir')
def test_two_runs_with_the_same_seed_are_identical(tmp_path):
    curves = []
    for i in range(2):
        m, tok = _build()
        s = GroupedSampler(PANEL, ['M1'], 'none', 20261222, TEMPLATE_VERSION)
        res = train(m, tok, PANEL, _cfg(), str(tmp_path / ('r%d' % i)), sampler=s)
        curves.append([(h['step'], h['loss'], h['grad_norm'], tuple(h['example_ids']))
                       for h in res['history']])
    assert curves[0] == curves[1], 'two same-seed runs diverged; see FAILURE_LEDGER #4'


@pytest.mark.usefixtures('tokenizer_dir')
def test_resume_matches_the_uninterrupted_control_step_for_step(tmp_path):
    steps, half = 6, 3
    ck = str(tmp_path / 'ck')

    # --- uninterrupted control, saving a checkpoint on the way past step `half` -------
    m, tok = _build()
    s = GroupedSampler(PANEL, ['M1'], 'none', 20261222, TEMPLATE_VERSION)
    cfg = _cfg(steps)
    cfg.save_every = half
    saved = {}

    def save_fn(step, mm, opt, sched, samp, consumed, stream_state):
        if step != half:
            return
        save_trainer_state(ck, mm, opt, sched, step, 'M1', consumed, samp.state_dict(),
                           samp.dataset_fingerprint, TEMPLATE_VERSION, {},
                           extra=stream_state)
        saved['greedy'] = [g['new_token_ids'] for g in generate_greedy(
            mm, tok, PANEL[:2], 'M1', max_new_tokens=8,
            eos_ids=backbone.generation_eos_ids(tok))]
        mm.train()

    control = train(m, tok, PANEL, cfg, str(tmp_path / 'control'), sampler=s,
                    save_fn=save_fn)
    assert os.path.isdir(ck)

    # --- fresh objects, restore, continue --------------------------------------------
    m2, tok2 = _build()
    s2 = GroupedSampler(PANEL, ['M1'], 'none', 20261222, TEMPLATE_VERSION)
    cfg2 = _cfg(steps)                      # SAME max_steps -> same LR schedule
    opt, sched = build_optimizer(m2, cfg2)
    info = load_trainer_state(ck, m2, 'M1', optimizer=opt, scheduler=sched, sampler=s2,
                              expect_template_id=TEMPLATE_VERSION)
    assert info['step'] == half
    assert info['sampler_restored'] and info['n_adapter_tensors'] > 0
    assert len(info['consumed_example_ids']) == half * cfg2.accum

    greedy_after_reload = [g['new_token_ids'] for g in generate_greedy(
        m2, tok2, PANEL[:2], 'M1', max_new_tokens=8,
        eos_ids=backbone.generation_eos_ids(tok2))]
    assert greedy_after_reload == saved['greedy'], 'reload changed greedy output'

    extra = info['meta']['extra'] or {}
    resumed = train(m2, tok2, PANEL, cfg2, str(tmp_path / 'resumed'), sampler=s2,
                    start_step=half, consumed=info['consumed_example_ids'],
                    start_epoch=int(extra.get('epoch', 0)),
                    start_stream_pos=int(extra.get('stream_pos', 0)),
                    optimizer=opt, scheduler=sched)

    ctrl_after = [h for h in control['history'] if h['step'] >= half]
    assert len(ctrl_after) == len(resumed['history']) == steps - half
    for c, r in zip(ctrl_after, resumed['history']):
        assert c['step'] == r['step']
        assert c['example_ids'] == r['example_ids'], (c['step'], 'sample order diverged')
        assert abs(c['loss'] - r['loss']) < 1e-6, (c['step'], c['loss'], r['loss'])
        assert abs(c['grad_norm'] - r['grad_norm']) < 1e-6, (c['step'], 'grad diverged')
        assert abs(c['lr'] - r['lr']) < 1e-12, (c['step'], 'LR schedule diverged')


@pytest.mark.usefixtures('tokenizer_dir')
def test_resume_refuses_a_different_dataset_or_template(tmp_path):
    m, tok = _build()
    s = GroupedSampler(PANEL, ['M1'], 'none', 20261222, TEMPLATE_VERSION)
    cfg = _cfg(2)
    res = train(m, tok, PANEL, cfg, str(tmp_path / 'c'), sampler=s)
    ck = str(tmp_path / 'ck')
    save_trainer_state(ck, m, res['optimizer'], res['scheduler'], 2, 'M1',
                       res['consumed_example_ids'], s.state_dict(),
                       s.dataset_fingerprint, TEMPLATE_VERSION, {})

    with pytest.raises(ValueError, match='template changed'):
        load_trainer_state(ck, m, 'M1', expect_template_id='something-else')

    other = GroupedSampler(PANEL[:3], ['M1'], 'none', 20261222, TEMPLATE_VERSION)
    assert other.dataset_fingerprint != s.dataset_fingerprint
    with pytest.raises(ValueError, match='dataset_fingerprint changed'):
        load_trainer_state(ck, m, 'M1', sampler=other,
                           expect_template_id=TEMPLATE_VERSION)


@pytest.mark.usefixtures('tokenizer_dir')
def test_checkpoint_records_everything_the_spec_asks_for(tmp_path):
    m, tok = _build()
    s = GroupedSampler(PANEL, ['M1'], 'none', 20261222, TEMPLATE_VERSION)
    res = train(m, tok, PANEL, _cfg(2), str(tmp_path / 'c'), sampler=s)
    ck = str(tmp_path / 'ck')
    man = save_trainer_state(ck, m, res['optimizer'], res['scheduler'], 2, 'M1',
                             res['consumed_example_ids'], s.state_dict(),
                             s.dataset_fingerprint, TEMPLATE_VERSION, res['config'],
                             extra={'epoch': res['epoch'],
                                    'stream_pos': res['stream_pos']})
    meta = json.load(open(os.path.join(ck, 'meta.json')))
    for key in ('step', 'adapter_name', 'template_id', 'data_fingerprint',
                'sampler_state', 'consumed_example_ids', 'config', 'extra'):
        assert key in meta, key
    assert meta['sampler_state']['format'] == 'sarsmith.sampler/2'
    assert meta['n_consumed'] == 4
    st = torch.load(os.path.join(ck, 'trainer_state.pt'), map_location='cpu',
                    weights_only=False)
    assert st['optimizer'] is not None and st['scheduler'] is not None
    for k in ('python', 'torch_cpu', 'numpy'):
        assert st['rng'][k] is not None, k
    # Every file has a SHA256 in the manifest.
    assert set(man['files']) >= {'meta.json', 'trainer_state.pt'}
    for rel, info in man['files'].items():
        assert len(info['sha256']) == 64 and info['bytes'] > 0, rel


@pytest.mark.usefixtures('tokenizer_dir')
def test_a_partial_adapter_restore_is_refused(tmp_path):
    """A silently partial restore is a silently different model."""
    m, tok = _build()
    ck = str(tmp_path / 'ck')
    save_trainer_state(ck, m, None, None, 0, 'M1', [], None, 'fp', TEMPLATE_VERSION, {})
    m2, _ = _build()
    with pytest.raises(ValueError, match='could not place'):
        load_trainer_state(ck, m2, 'WRONG-NAME')


@pytest.mark.parametrize('cap', [1, 2])
@pytest.mark.usefixtures('tokenizer_dir')
def test_capped_resume_across_partial_batch(tmp_path, cap):
    records = [make_record(hypothesis='reason %d' % (i % 5), pair_uid=str(i),
                           parent_smiles='C' * (i + 1)) for i in range(9)]
    model, tok = _build(dropout=.05)
    cfg = _cfg(8)
    cfg.task = 'P-H'
    cfg.sampler = 'reasoning_cap%d' % cap
    cfg.accum = 4
    cfg.dropout = .05
    cfg.save_every = 1
    path = str(tmp_path / 'saved')

    def save(step, m, opt, sch, sampler, consumed, stream):
        if step == 1:
            save_trainer_state(path, m, opt, sch, step, 'M1', consumed, None,
                               'row_uniform', TEMPLATE_VERSION, {}, extra=stream)

    full = train(model, tok, records, cfg, str(tmp_path / 'full'), save_fn=save)
    second, tok = _build(dropout=.05)
    opt, sch = build_optimizer(second, cfg)
    state = load_trainer_state(path, second, 'M1', optimizer=opt, scheduler=sch,
                               expect_template_id=TEMPLATE_VERSION)
    stream = state['meta']['extra']
    resumed = train(second, tok, records, cfg, str(tmp_path / 'resumed'),
                    start_step=1, consumed=state['consumed_example_ids'],
                    start_epoch=stream['epoch'], start_stream_pos=stream['stream_pos'],
                    optimizer=opt, scheduler=sch)
    assert len(resumed['history']) == 7
    for a, b in zip(full['history'][1:], resumed['history']):
        for field in ('example_ids', 'lr', 'loss', 'grad_norm', 'n_microbatches'):
            assert a[field] == b[field]
    for x, y in zip(model.parameters(), second.parameters()):
        assert torch.equal(x, y)
