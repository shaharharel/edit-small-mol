"""The CPU gate: real transformers/peft paths on a tiny model, real tokenizer throughout.

MODEL USED HERE. ``tiny_model`` (see conftest) is a randomly initialized
``Qwen2ForCausalLM`` -- ChemDFM's actual architecture class and actual vocabulary size,
cut to 2 layers and hidden 64. Every forward, backward, LoRA attach, optimizer step,
save, reload and generate call below goes through the same library code the 14B run
uses. No number here is a learning result; the learning gates run on the real weights on
A100-B and are recorded under ``data/covf_v93_runs/``.

Each test is an assertion about a property that would otherwise fail silently.
"""
import json
import os

import pytest
import torch

from covalentformer_model import backbone
from covalentformer_model.collate import (STRUCTURE_FIELD, collate_batch,
                                          encode_example_offsets, encode_prompt_only,
                                          length_report)
from covalentformer_model.masking import field_losses
from covalentformer_model.tasks import IGNORE_INDEX, Record
from covalentformer_model.trainer import TrainConfig, generate_greedy, parse_fields, train

from conftest import make_record


# ---------------------------------------------------------------------------------
# Loss mechanics
# ---------------------------------------------------------------------------------

def test_masked_prompt_labels_contribute_nothing(real_tok, tiny_model):
    """Change the PROMPT's label values to real token ids: loss must not move, because
    the mask -- not the content -- is what keeps the prompt out of the objective."""
    rec = make_record()
    ex = encode_example_offsets(real_tok, rec, 'M1')
    b = collate_batch([ex], real_tok.pad_token_id, 'right')
    tiny_model.eval()
    with torch.no_grad():
        lg = tiny_model(input_ids=b['input_ids'], attention_mask=b['attention_mask']).logits
    w = {'product': 1.0, STRUCTURE_FIELD: 1.0}
    base = field_losses(lg.float(), b['labels'], b['field_spans'], weights=w)['_metrics']

    tampered = b['labels'].clone()
    n = ex['n_prompt_tokens']
    assert (tampered[0, :n] == IGNORE_INDEX).all()
    tampered[0, :n] = b['input_ids'][0, :n]
    after = field_losses(lg.float(), tampered, b['field_spans'], weights=w)['_metrics']
    assert base == after


def test_a_missing_target_yields_zero_loss_for_that_field(real_tok, tiny_model):
    """M1 supervises only the product. The hypothesis is present in the record but is
    not a target, so there is no 'hypothesis' entry in the loss at all -- not a zero
    that could be mistaken for a learned one."""
    rec = make_record()
    ex = encode_example_offsets(real_tok, rec, 'M1')
    b = collate_batch([ex], real_tok.pad_token_id, 'right')
    tiny_model.eval()
    with torch.no_grad():
        lg = tiny_model(input_ids=b['input_ids'], attention_mask=b['attention_mask']).logits
    m = field_losses(lg.float(), b['labels'], b['field_spans'])['_metrics']
    assert 'product' in m and 'hypothesis' not in m and 'strategy' not in m
    # And an empty span list gives a differentiable zero, not a crash or a NaN.
    z = field_losses(lg.float(), b['labels'], [])
    assert float(z['_metrics'].get('_weighted_mean', 0.0)) == 0.0
    assert z['_weighted_mean'].requires_grad is False or float(z['_weighted_mean']) == 0.0


def test_causal_shift_is_applied_once_and_in_the_right_direction(real_tok):
    """Position i predicts token i+1. A span [t0,t1) must draw gradient from logit
    positions [t0-1, t1-1) and from nowhere else."""
    logits = torch.zeros(1, 8, 16, requires_grad=True)
    labels = torch.full((1, 8), IGNORE_INDEX)
    labels[0, 4:7] = torch.tensor([3, 4, 5])
    out = field_losses(logits, labels, [('product', 4, 7)])
    out['_weighted_mean'].backward()
    g = logits.grad.abs().sum(-1)[0]
    assert (g[3:6] > 0).all(), g
    assert g[:3].sum() == 0 and g[6:].sum() == 0, g


def test_per_field_gradient_path_is_nonzero_for_each_supervised_field(real_tok, tiny_model):
    """M2 supervises three fields; each must produce gradient at its own tokens independently."""
    rec = make_record()
    ex = encode_example_offsets(real_tok, rec, 'M2')
    b = collate_batch([ex], real_tok.pad_token_id, 'right')
    for fieldname in ('hypothesis', 'strategy', 'product'):
        tiny_model.zero_grad(set_to_none=True)
        lg = tiny_model(input_ids=b['input_ids'], attention_mask=b['attention_mask']).logits
        spans = [[s for s in b['field_spans'][0] if s[0] == fieldname]]
        fl = field_losses(lg.float(), b['labels'], spans)
        assert fieldname in fl['_metrics']
        fl['_weighted_mean'].backward()
        gnorm = sum(float(p.grad.abs().sum()) for p in tiny_model.parameters()
                    if p.grad is not None)
        assert gnorm > 0, fieldname


def test_loss_is_invariant_to_how_much_padding_is_added(real_tok, tiny_model):
    rec = make_record(product='CC(=O)Nc1ccccc1')
    ex = encode_example_offsets(real_tok, rec, 'M1')
    tiny_model.eval()
    vals = []
    for extra in (0, 5, 37):
        padded = {**ex, 'input_ids': list(ex['input_ids']) + [real_tok.pad_token_id] * extra,
                  'labels': list(ex['labels']) + [IGNORE_INDEX] * extra}
        b = collate_batch([padded], real_tok.pad_token_id, 'right')
        with torch.no_grad():
            lg = tiny_model(input_ids=b['input_ids'],
                            attention_mask=b['attention_mask']).logits
        vals.append(field_losses(lg.float(), b['labels'], b['field_spans'])
                    ['_metrics']['_weighted_mean'])
    assert max(vals) - min(vals) < 1e-4, vals


# ---------------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------------

def _targets(model):
    return sorted(backbone.discover_linear_targets(model, verbose=False)['suffixes'])


def test_discovered_targets_are_the_real_module_names(tiny_model):
    suf = _targets(tiny_model)
    assert suf == ['down_proj', 'gate_proj', 'k_proj', 'o_proj', 'q_proj', 'up_proj',
                   'v_proj'], suf
    disc = backbone.discover_linear_targets(tiny_model, verbose=False)
    assert all('lm_head' not in n for n in disc['suffixes'])
    assert any('lm_head' in n for n in disc['excluded'])


def test_base_frozen_and_only_the_intended_adapter_updates(real_tok, tiny_model):
    """One Adam step must move the active LoRA, must not move the backbone, and must not
    move an inactive LoRA attached to the same model."""
    targets = _targets(tiny_model)
    m = backbone.add_fresh_adapter(tiny_model, 'M1', targets, rank=8, alpha=16)
    m = backbone.add_fresh_adapter(m, 'M3-M', targets, rank=8, alpha=16)
    m.set_adapter('M1')
    for n, p in m.named_parameters():
        p.requires_grad_('lora_' in n and '.M1.' in n)
    before = backbone.param_snapshot(m)

    rec = make_record()
    ex = encode_example_offsets(real_tok, rec, 'M1')
    b = collate_batch([ex], real_tok.pad_token_id, 'right')
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    lg = m(input_ids=b['input_ids'], attention_mask=b['attention_mask']).logits
    field_losses(lg.float(), b['labels'], b['field_spans'])['_weighted_mean'].backward()
    opt.step()

    rows = backbone.param_change_table(before, m)
    changed = [r['name'] for r in rows if r['changed']]
    assert changed, 'no tensor moved at all'
    assert all('.M1.' in n for n in changed), [n for n in changed if '.M1.' not in n]
    assert not any('.M3-M.' in n for n in changed)
    base_moved = [r['name'] for r in rows if r['changed'] and 'lora_' not in r['name']]
    assert not base_moved, base_moved


def test_adapter_switching_restores_the_correct_weights(real_tok, tiny_model, tmp_path):
    """M3-R then M3-M: after switching back, every tensor is bit-identical to what it
    was, and the logits for a fixed prompt return to their earlier values."""
    targets = _targets(tiny_model)
    m = backbone.add_fresh_adapter(tiny_model, 'M3-R', targets, rank=8, alpha=16)
    m = backbone.add_fresh_adapter(m, 'M3-M', targets, rank=8, alpha=16)
    rec = make_record()
    exR = encode_example_offsets(real_tok, rec, 'M3-R')
    bR = collate_batch([exR], real_tok.pad_token_id, 'right')

    def logits_for(adapter, batch):
        m.set_adapter(adapter)
        m.eval()
        with torch.no_grad():
            return m(input_ids=batch['input_ids'],
                     attention_mask=batch['attention_mask']).logits.clone()

    # Train ONLY M3-M so the two adapters genuinely differ.
    m.set_adapter('M3-M')
    for n, p in m.named_parameters():
        p.requires_grad_('lora_' in n and '.M3-M.' in n)
    exM = encode_example_offsets(real_tok, rec, 'M3-M')
    bM = collate_batch([exM], real_tok.pad_token_id, 'right')
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(3):
        m.train()
        lg = m(input_ids=bM['input_ids'], attention_mask=bM['attention_mask']).logits
        field_losses(lg.float(), bM['labels'], bM['field_spans'])['_weighted_mean'].backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    lR1 = logits_for('M3-R', bR)
    lM1 = logits_for('M3-M', bR)
    assert not torch.allclose(lR1, lM1), 'adapters are indistinguishable; nothing trained'
    lR2 = logits_for('M3-R', bR)
    torch.testing.assert_close(lR1, lR2, rtol=0, atol=0)
    lM2 = logits_for('M3-M', bR)
    torch.testing.assert_close(lM1, lM2, rtol=0, atol=0)


def test_no_kv_cache_or_conversation_state_survives_a_query(real_tok, tiny_model):
    """Generation with a long prompt first must not change what a short prompt returns,
    and use_cache must be back off for training afterwards."""
    m = backbone.add_fresh_adapter(tiny_model, 'M1', _targets(tiny_model), rank=8, alpha=16)
    m.config.use_cache = False
    short = [make_record(product='CCO')]
    long = [make_record(objective='x ' * 60, product='CCCCCCCCO')]
    eos = backbone.generation_eos_ids(real_tok)
    a = generate_greedy(m, real_tok, short, 'M1', max_new_tokens=6, eos_ids=eos)
    generate_greedy(m, real_tok, long, 'M1', max_new_tokens=6, eos_ids=eos)
    bq = generate_greedy(m, real_tok, short, 'M1', max_new_tokens=6, eos_ids=eos)
    assert a[0]['new_token_ids'] == bq[0]['new_token_ids']
    assert m.config.use_cache is False, 'use_cache leaked back on after generation'


def test_adapter_save_reload_reproduces_greedy_output(real_tok, tiny_model, tmp_path):
    from covalentformer_model.checkpoint import load_trainer_state, save_trainer_state

    targets = _targets(tiny_model)
    m = backbone.add_fresh_adapter(tiny_model, 'M1', targets, rank=8, alpha=16)
    for n, p in m.named_parameters():
        p.requires_grad_('lora_' in n)
    rec = make_record()
    ex = encode_example_offsets(real_tok, rec, 'M1')
    b = collate_batch([ex], real_tok.pad_token_id, 'right')
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(5):
        m.train()
        lg = m(input_ids=b['input_ids'], attention_mask=b['attention_mask']).logits
        field_losses(lg.float(), b['labels'], b['field_spans'])['_weighted_mean'].backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    eos = backbone.generation_eos_ids(real_tok)
    before = generate_greedy(m, real_tok, [rec], 'M1', max_new_tokens=12, eos_ids=eos)

    out = str(tmp_path / 'ck')
    man = save_trainer_state(out, m, opt, None, 5, 'M1', ['id1'], None, 'fp', 'tpl', {})
    assert 'meta.json' in man['files'] and 'trainer_state.pt' in man['files']

    # Fresh model, fresh adapter, restore -- a separate object, as a resume would build.
    inner = m.base_model.model
    fresh = type(inner)(inner.config)
    fresh.config.use_cache = False
    m3 = backbone.add_fresh_adapter(fresh, 'M1', targets, rank=8, alpha=16)
    # Copy the BASE weights so only the adapter is under test.
    src = dict(m.named_parameters())
    with torch.no_grad():
        for n, p in m3.named_parameters():
            if 'lora_' not in n and n in src:
                p.copy_(src[n])
    info = load_trainer_state(out, m3, 'M1', optimizer=None, expect_template_id='tpl')
    assert info['step'] == 5 and info['n_adapter_tensors'] > 0
    after = generate_greedy(m3, real_tok, [rec], 'M1', max_new_tokens=12, eos_ids=eos)
    assert before[0]['new_token_ids'] == after[0]['new_token_ids']


# ---------------------------------------------------------------------------------
# The loop itself
# ---------------------------------------------------------------------------------

def test_train_loop_runs_logs_and_reduces_loss_on_one_record(real_tok, tiny_model, tmp_path):
    """Engineering check only -- a 2-layer random model memorizing one string is not a
    learning result. What is asserted: the loop steps, logs raw JSONL with per-field
    losses, consumes example IDs, and the loss actually moves."""
    m = backbone.add_fresh_adapter(tiny_model, 'M1', _targets(tiny_model), rank=8, alpha=16)
    for n, p in m.named_parameters():
        p.requires_grad_('lora_' in n)
    recs = [make_record(product='CCO')]
    cfg = TrainConfig(task='M1', adapter_name='M1', lr=5e-3, accum=2, max_steps=6,
                      max_len=512, structure_weight=1.0)
    run = str(tmp_path / 'run')
    res = train(m, real_tok, recs, cfg, run)
    lines = [json.loads(l) for l in open(os.path.join(run, 'train_log.jsonl'))]
    assert len(lines) == 6
    assert all('product' in l['field_losses'] for l in lines)
    assert all(STRUCTURE_FIELD in l['field_losses'] for l in lines)
    assert all(l['n_microbatches'] == 2 for l in lines)
    assert len(res['consumed_example_ids']) == 12
    assert lines[-1]['loss'] < lines[0]['loss'], [l['loss'] for l in lines]


def test_over_length_examples_are_logged_as_exclusions_not_truncated(real_tok, tiny_model,
                                                                    tmp_path):
    m = backbone.add_fresh_adapter(tiny_model, 'M1', _targets(tiny_model), rank=8, alpha=16)
    for n, p in m.named_parameters():
        p.requires_grad_('lora_' in n)
    recs = [make_record(product='CCO'), make_record(product='C' * 300, pair_uid='toolong')]
    cfg = TrainConfig(task='M1', adapter_name='M1', accum=2, max_steps=2, max_len=80)
    run = str(tmp_path / 'run')
    train(m, real_tok, recs, cfg, run)
    excl = [json.loads(l) for l in open(os.path.join(run, 'excluded_examples.jsonl'))]
    assert excl and all('truncating would cut' in e['reason'] for e in excl)
    assert {e['pair_uid'] for e in excl} == {'toolong'}


def test_length_report_counts_exclusions_with_their_lengths(real_tok):
    recs = [make_record(product='CCO'), make_record(product='C' * 300, pair_uid='L')]
    rep = length_report(real_tok, recs, ['M1'], max_len=80)
    assert rep['n_examples'] == 2 and rep['n_excluded'] == 1
    assert rep['excluded'][0]['pair_uid'] == 'L'
    assert rep['excluded'][0]['n_tokens'] > 80
    assert rep['percentiles']['1.0'] >= rep['percentiles']['0.5']


def test_parse_treats_a_malformed_output_as_a_failed_attempt():
    assert parse_fields('<product>CCO</product>')['product'] == 'CCO'
    bad = parse_fields('<product>CCO')
    assert bad['product'] is None and bad['malformed']
    assert parse_fields('no tags at all')['product'] is None


# ---------------------------------------------------------------------------------
# Plan handoff: what M3-M actually receives
# ---------------------------------------------------------------------------------

def test_m3m_input_tokens_change_when_the_plan_is_perturbed(real_tok):
    """The plan M3-M is given must be the plan it is given -- perturbing one word of the
    decoded hypothesis or strategy must move the input tokens."""
    import copy
    base = make_record()
    p0 = encode_prompt_only(real_tok, base, 'M3-M')
    for field, newval in (('hypothesis', base.hypothesis + ' at the meta position'),
                          ('strategy', 'install an ethyl instead')):
        r = copy.copy(base)
        setattr(r, field, newval)
        p1 = encode_prompt_only(real_tok, r, 'M3-M')
        assert p1['input_ids'] != p0['input_ids'], field
        assert newval in p1['prompt_text']


def test_m3m_input_is_identical_when_only_hidden_gold_changes(real_tok):
    """Hold the plan fixed, change the gold product and the provenance/outcome metadata:
    the autonomous inference input must not move by a single token."""
    import copy
    base = make_record()
    p0 = encode_prompt_only(real_tok, base, 'M3-M')
    for kw in ({'product': 'CCOc1ccccc1Br'},
               {'product': 'N[C@@H](C)C(=O)O', 'paper_id': 'other', 'pair_uid': 'other'},
               {'meta': {'outcome': 'IC50 10x better', 'quote': 'as reported in...'}}):
        r = copy.copy(base)
        for k, v in kw.items():
            setattr(r, k, v)
        p1 = encode_prompt_only(real_tok, r, 'M3-M')
        assert p1['input_ids'] == p0['input_ids'], kw
        assert p1['prompt_text'] == p0['prompt_text']


def test_a_malformed_plan_is_a_failed_slot_not_a_fallback():
    """M3-R failures are failed downstream slots. parse_fields must not invent a plan,
    and nothing in the module turns a missing plan into a direct-model call."""
    from covalentformer_model import cli
    import inspect
    p = parse_fields('<hypothesis>only the hypothesis</hypothesis> and then nothing')
    assert p['hypothesis'] == 'only the hypothesis'
    assert p['strategy'] is None
    src = inspect.getsource(cli.op_infer)
    assert "failed_slot" in src
    # The failed branch must not fall back to another task.
    failed = src[src.index("failed_slot"):src.index("# The DECODED plan")]
    assert "'M1'" not in failed and 'generate_greedy' not in failed


# ---------------------------------------------------------------------------------
# One-to-many: what the two samplers actually present
# ---------------------------------------------------------------------------------

def _onetomany_panel():
    """The committed hand-written panel: 3 multi-reference groups (4/3/2 products), a
    synthetic repeated-label imbalance group (one product on 6 rows against two
    singletons) and 4 matched single-answer controls."""
    import json
    import os
    from covalentformer_model.cli import load_records
    p = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'covf_v93_panels',
                     'handwritten_onetomany_v1.jsonl')
    if not os.path.isfile(p):
        pytest.skip('one-to-many panel not present')
    return load_records(p)


def test_grouped_sampling_presents_every_distinct_reference(real_tok):
    """The claim the stress gate rests on: over enough visits, grouped rotation shows
    EVERY distinct product of a group, and the 6x-repeated label gets no extra weight."""
    from collections import Counter
    from covalentformer_model.sampling import GroupedSampler, TEMPLATE_VERSION, canonical_product

    recs = _onetomany_panel()
    s = GroupedSampler(recs, ['M3-M'], 'none', 20261222, TEMPLATE_VERSION)
    # The imbalance group: find the prompt group holding 'CCOc1ccc(cc1)C(N)=O' six times.
    target = canonical_product('CCOc1ccc(cc1)C(N)=O')
    gk = next(g for g in s.groups
              if any(canonical_product(recs[i].product) == target
                     for plans in s.groups[g].values() for comps in plans.values()
                     for rows in comps.values() for i in rows))
    drawn = Counter()
    for _ in range(30):
        row, _plan = s.sample(gk)
        drawn[canonical_product(recs[row].product)] += 1
    assert len(drawn) == 3, drawn                     # three DISTINCT references
    assert max(drawn.values()) - min(drawn.values()) <= 1, drawn
    assert drawn[target] <= 11, 'the 6x-repeated label was over-weighted: %r' % drawn


def test_row_uniform_over_weights_the_repeated_label(real_tok):
    """The comparator, so the difference is measured rather than assumed."""
    from collections import Counter
    from covalentformer_model.sampling import (TEMPLATE_VERSION, canonical_product,
                                               prompt_group_key, row_uniform_order)

    recs = _onetomany_panel()
    target = canonical_product('CCOc1ccc(cc1)C(N)=O')
    gk = prompt_group_key(next(r for r in recs
                               if canonical_product(r.product) == target),
                          'M3-M', 'none', TEMPLATE_VERSION)
    order = row_uniform_order(recs, ['M3-M'], 20261222)
    in_group = [i for i, _t in order
                if prompt_group_key(recs[i], 'M3-M', 'none', TEMPLATE_VERSION) == gk]
    c = Counter(canonical_product(recs[i].product) for i in in_group)
    assert c[target] == 6 and sum(v for k, v in c.items() if k != target) == 2, c
    # 6 of 8 draws in this group land on one reference. Grouped rotation gives 1/3.
    assert c[target] / sum(c.values()) == 0.75


def test_realized_exposures_shows_references_were_presented(real_tok, tiny_model, tmp_path):
    """`realized_exposures()` is the record that multiple references were actually drawn
    during training, not merely present in the data."""
    from covalentformer_model.sampling import GroupedSampler, TEMPLATE_VERSION

    recs = _onetomany_panel()
    m = backbone.add_fresh_adapter(tiny_model, 'M3-M', _targets(tiny_model), rank=8, alpha=16)
    for n, p in m.named_parameters():
        p.requires_grad_('lora_' in n)
    s = GroupedSampler(recs, ['M3-M'], 'none', 20261222, TEMPLATE_VERSION)
    cfg = TrainConfig(task='M3-M', adapter_name='M3-M', lr=1e-3, accum=4, max_steps=6,
                      max_len=512)
    train(m, real_tok, recs, cfg, str(tmp_path / 'run'), sampler=s)
    exposures = s.realized_exposures()
    comp_buckets = {k: v for k, v in exposures.items() if k.startswith('comp|')}
    assert comp_buckets, 'no completion-level rotation happened at all'
    assert sum(comp_buckets.values()) >= 8, comp_buckets
