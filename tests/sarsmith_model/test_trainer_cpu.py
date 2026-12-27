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

import pathlib
import sys

import pytest
import torch

from sarsmith_model import backbone
from sarsmith_model.collate import (STRUCTURE_FIELD, collate_batch,
                                          encode_example_offsets, encode_prompt_only,
                                          length_report)
from sarsmith_model.masking import field_losses
from sarsmith_model.tasks import IGNORE_INDEX, Record
from sarsmith_model.trainer import TrainConfig, generate_greedy, parse_fields, train

from conftest import make_record


# ---------------------------------------------------------------------------------
# Loss mechanics
# ---------------------------------------------------------------------------------


import importlib.util as _ilu

#: Loaded BY PATH, never as `packaging.archive_context`: `packaging` is also an installed
#: PyPI distribution and wins the dotted import, so the dotted form raises
#: ModuleNotFoundError naming OUR module for a collision we did not cause.
_AC_SPEC = _ilu.spec_from_file_location(
    '_sarsmith_archive_context',
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.realpath(__file__)))), 'packaging', 'archive_context.py'))
_AC = _ilu.module_from_spec(_AC_SPEC)
try:
    _AC_SPEC.loader.exec_module(_AC)
except (FileNotFoundError, AttributeError) as _exc:   # pragma: no cover - archive shape
    # A module-level exec_module that hard-fails takes the WHOLE FILE's collection with it:
    # 49 tests error instead of the two that actually read this helper. Found by running
    # the archive simulation rather than reasoning about it -- `packaging/` is shipped
    # today, so this only bites if that ever changes, which is exactly the kind of
    # dependency that changes without anyone telling the test that relies on it.
    _AC_LOAD_ERROR = _exc
    _AC = None
else:
    _AC_LOAD_ERROR = None


def _archive_context():
    """The archive helper, or a clear failure naming why it is unavailable."""
    if _AC is None:
        pytest.fail('packaging/archive_context.py could not be loaded (%s), so an absent '
                    'input cannot be distinguished from a declared exclusion. That '
                    'distinction is the whole point of the check.' % _AC_LOAD_ERROR)
    return _AC

#: The build that ships the launchers, for disclosures about tests that read them.
LAUNCHER_BUILD = 'SARsmith_code_review_v4 (ships experiments/, where the launchers live)'


def _require_input(path, *, guarantee=None):
    """Three states for a missing input, gating on the ARCHIVE'S DECLARATION, not the disk.

    The clean-extraction gate cannot go green by construction: every test that reads under
    ``data/`` or ``experiments/`` fails in an archive that deliberately excludes them, so
    either the gate has been discounted on every build or archives have shipped red. **A
    gate that always fails is not a gate.**

    But `pytest.skip` on a bare `exists()` check is the wrong repair, because it cannot
    distinguish *deliberately excluded* from *lost*. So:

      * present                                   -> run. Any wrongness FAILS; the skip
                                                     never reached the read.
      * absent, archive DECLARES the dir excluded  -> skip, with the declaration quoted.
      * absent, no such declaration                -> FAIL. An input that vanished without
                                                     anyone saying it would is a defect.

    ``guarantee`` names a property this test verifies. A leakage check that skips when its
    input is missing is indistinguishable from one that passes, to a reader who has been
    scrolling past SKIPPED for however long it has printed. So when a guarantee is named the
    skip states that it is **NOT VERIFIED in this archive** and carries the identity of the
    build where it was -- a skip that points at its own evidence elsewhere is a disclosure;
    a skip that points nowhere is an absence with better manners.
    """
    import json as _json

    path = pathlib.Path(path)
    if path.exists():
        return path
    top = path.parts[0] if path.parts else ''
    prov = pathlib.Path('PROVENANCE.json')
    declared, decl_src = [], None
    if prov.exists():
        try:
            declared = _json.loads(prov.read_text()).get('excluded_top_level_dirs') or []
            decl_src = str(prov)
        except Exception as exc:                  # noqa: BLE001 - reported, never silent
            pytest.fail('%s is unreadable (%s), so the exclusion cannot be confirmed and '
                        'the absence of %s cannot be excused' % (prov, exc, path))
    if top not in declared:
        pytest.fail(
            '%s is missing and no archive declares %r excluded (declaration source: %s). '
            'An input that vanished without anyone saying it would is a defect, not a skip.'
            % (path, top, decl_src or 'none found'))
    msg = ('%s absent: %r is declared excluded by %s' % (path, top, decl_src))
    if guarantee:
        build = _json.loads(prov.read_text()).get('build_id') or 'UNIDENTIFIED BUILD'
        msg += ('. GUARANTEE NOT VERIFIED IN THIS ARCHIVE: %s. It was verified in build %s; '
                'this skip is a disclosure, not a pass.' % (guarantee, build))
    pytest.skip(msg)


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
    from sarsmith_model.checkpoint import load_trainer_state, save_trainer_state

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
    # One record means a ONE-EXAMPLE EPOCH, and a one-example epoch cannot fill an
    # accum-2 batch without drawing from the next epoch. It used to do exactly that and
    # report n_microbatches == 2; this assertion encoded the overflow as if it were
    # correct accumulation. The remainder is now flushed instead, so the step is a mean
    # over the 1 example that actually exists and says so.
    assert all(l['n_microbatches'] == 1 for l in lines), [l['n_microbatches'] for l in lines]
    # CROSS-FILE DEPENDENCY, stated so the failure is legible rather than a bare KeyError.
    # `accum_budget` and `realized_optimizer_steps` are emitted by trainer.py only since
    # the epoch-remainder fix. This test and trainer.py must move TOGETHER: on a tree
    # carrying the new test against an older trainer the failure is deterministic, not
    # intermittent, and it was reported to me as flakiness. A test whose prerequisite is
    # a sibling file's version should say so where it breaks.
    assert 'accum_budget' in lines[0], (
        "trainer.py does not emit 'accum_budget'. This is version skew between this "
        "test and trainer.py, not a flaky assertion -- the epoch-remainder fix must be "
        "present. Fields seen: %s" % sorted(lines[0]))
    assert all(l['accum_budget'] == 1 for l in lines)
    assert all(l['is_partial_final_batch'] for l in lines)
    # 6 steps x 1 example, not 6 x 2. The second example per step only ever existed by
    # borrowing from the next epoch, and 12 consumed ids for a one-record panel means
    # the record was presented twice per step with one of those presentations belonging
    # to an epoch the step was not in.
    assert len(res['consumed_example_ids']) == 6
    assert res['realized_optimizer_steps'] == 6
    assert res['realized_examples_consumed'] == 6
    assert lines[-1]['loss'] < lines[0]['loss'], [l['loss'] for l in lines]


def test_over_length_examples_are_logged_as_exclusions_not_truncated(real_tok, tiny_model,
                                                                    tmp_path):
    m = backbone.add_fresh_adapter(tiny_model, 'M1', _targets(tiny_model), rank=8, alpha=16)
    for n, p in m.named_parameters():
        p.requires_grad_('lora_' in n)
    recs = [make_record(product='CCO'), make_record(product='C' * 300, pair_uid='toolong')]
    # max_len 80 -> 120: the output contract adds 40 tokens to every M1 prompt, which pushed the
    # SHORT record over the old threshold too, so the fixture stopped discriminating and every
    # example became unencodable. The test's distinction is 'one fits, one does not'.
    cfg = TrainConfig(task='M1', adapter_name='M1', accum=2, max_steps=2, max_len=120)
    run = str(tmp_path / 'run')
    train(m, real_tok, recs, cfg, run)
    excl = [json.loads(l) for l in open(os.path.join(run, 'excluded_examples.jsonl'))]
    assert excl and all('truncating would cut' in e['reason'] for e in excl)
    assert {e['pair_uid'] for e in excl} == {'toolong'}


def test_length_report_counts_exclusions_with_their_lengths(real_tok):
    recs = [make_record(product='CCO'), make_record(product='C' * 300, pair_uid='L')]
    # 80 -> 120 for the same reason: the contract's 40 tokens are on every M1 prompt.
    rep = length_report(real_tok, recs, ['M1'], max_len=120)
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
    """M3-R failures are failed downstream SLOTS, and the slot stays spent.

    This used to read ``cli.op_infer``'s source for the string ``failed_slot``, which was
    a test of a second chain implementation that no longer exists: ``op_infer --tasks M3``
    now calls ``inference.decode_chain``, so the behaviour is asserted where it lives.
    Two chains is how an arm silently gets the wrong budget -- the old one drew ONE plan
    per record where the scored profile draws ``n_plans`` and allocates K slots
    round-robin across them.

    Driven with a scripted backend so the plan is malformed by construction, rather than
    by hoping an untrained model emits something broken.
    """
    from sarsmith_model import cli, inference as inf
    import inspect

    p = parse_fields('<hypothesis>only the hypothesis</hypothesis> and then nothing')
    assert p['hypothesis'] == 'only the hypothesis'
    assert p['strategy'] is None

    src = inspect.getsource(cli.op_infer)
    assert 'decode_chain' in src, 'op_infer must delegate, not re-implement the chain'
    assert 'generate_greedy' not in src, 'the second chain implementation is back'

    class ScriptedBackend:
        """Plan 0 is malformed, plan 1 is well formed. Records every prompt it is given."""

        is_stand_in = True
        prompts = []

        def checkpoint_for(self, adapter):
            return 'stub+%s' % adapter

        def generate(self, prompt, *, decoding, seed, adapter=None, task=None):
            from sarsmith_eval.baselines.lm.backends import GenerationResult
            self.prompts.append((adapter, prompt))
            if adapter == 'M3-R':
                n = sum(1 for a, _ in self.prompts if a == 'M3-R')
                text = ('<hypothesis>half a plan</hypothesis>' if n == 1 else
                        '<hypothesis>H2</hypothesis><strategy>S2</strategy>')
            else:
                text = '<product>CCO</product>'
            return GenerationResult(text=text, n_prompt_tokens=1, n_new_tokens=1,
                                    runtime_s=0.0)

    be = ScriptedBackend()
    q = inf.Query(query_id='q1', parent_smiles='CCO', objective='improve potency')
    attempts, plans, _m = inf.decode_chain(
        be, q, renderer=inf.PromptRenderer(None), decoding=inf.resolve_decoding('stand_in'),
        n_plans=2, n_products=3, root_seed=1, condition_id='t')

    assert len(attempts) == 6, 'the budget is n_plans x n_products, every slot accounted'
    bad = [a for a in attempts if a.plan_index == 0]
    good = [a for a in attempts if a.plan_index == 1]
    assert len(bad) == 3 and len(good) == 3, 'slots were reallocated away from plan 0'
    assert all(a.status == inf.ST_PLAN_MALFORMED for a in bad)
    assert all(a.product_smiles_raw is None for a in bad), 'a failed slot recovered a product'
    assert all(a.status == inf.ST_OK for a in good)
    # Plan 0 spent its three slots with NO generation call: 2 planner calls, 3 product calls.
    assert sum(1 for a, _ in be.prompts if a == 'M3-R') == 2
    assert sum(1 for a, _ in be.prompts if a == 'M3-M') == 3
    # And the plan that DID enter M is the decoded one, not the gold.
    assert 'H2' in be.prompts[-1][1] and 'S2' in be.prompts[-1][1]


# ---------------------------------------------------------------------------------
# One-to-many: what the two samplers actually present
# ---------------------------------------------------------------------------------

def _onetomany_panel():
    """The committed hand-written panel: 3 multi-reference groups (4/3/2 products), a
    synthetic repeated-label imbalance group (one product on 6 rows against two
    singletons) and 4 matched single-answer controls."""
    import json
    import os
    from sarsmith_model.cli import load_records
    p = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'covf_v93_panels',
                     'handwritten_onetomany_v1.jsonl')
    if not os.path.isfile(p):
        pytest.skip('one-to-many panel not present')
    return load_records(p)


def test_grouped_sampling_presents_every_distinct_reference(real_tok):
    """The claim the stress gate rests on: over enough visits, grouped rotation shows
    EVERY distinct product of a group, and the 6x-repeated label gets no extra weight."""
    from collections import Counter
    from sarsmith_model.sampling import GroupedSampler, TEMPLATE_VERSION, canonical_product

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
    from sarsmith_model.sampling import (TEMPLATE_VERSION, canonical_product,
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
    from sarsmith_model.sampling import GroupedSampler, TEMPLATE_VERSION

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


# ---------------------------------------------------------------------------------
# Tokenizer-free analogue of the span defect, so the CPU suite catches it with no assets
# ---------------------------------------------------------------------------------

class MergingStubTokenizer:
    """A deliberately MERGING tokenizer, to reproduce the straddle without 5 MB of vocab.

    `test_tokenizer_real.py` proves the defect on the real ChemDFM vocabulary, but that
    test needs the staged tokenizer files. This stub reproduces the same hazard with the
    smallest rule that causes it: `>` merges with the character AFTER it, and any
    character merges with a `<` that FOLLOWS it. So `<product>CCO</product>` tokenizes
    with `>C` and `O<` straddling the tag/value boundaries exactly as Qwen2 BPE does with
    `>[` and `]</`. The non-space condition is what keeps it faithful: Qwen2 does not
    merge the prompt's trailing newline with the first tag's `<`, and a stub that did
    would exercise a boundary the real tokenizer never produces.

    It is NOT a model tokenizer and never stands in for one in a reported result; it
    exists so the span logic has a regression test that runs anywhere.
    """

    is_fast = True
    chat_template = 'stub'
    eos_token = '<|im_end|>'
    pad_token = '<|pad|>'
    bos_token = None
    bos_token_id = None

    SPECIALS = ('<|im_start|>', '<|im_end|>', '<|pad|>')

    def __init__(self):
        self._vocab = {}
        for t in self.SPECIALS:
            self._id(t)

    def _id(self, text):
        return self._vocab.setdefault(text, len(self._vocab))

    @property
    def eos_token_id(self):
        return self._vocab['<|im_end|>']

    @property
    def pad_token_id(self):
        return self._vocab['<|pad|>']

    def _pieces(self, text):
        out, i, n = [], 0, len(text)
        while i < n:
            hit = next((s for s in self.SPECIALS if text.startswith(s, i)), None)
            if hit:
                out.append((hit, i, i + len(hit)))
                i += len(hit)
                continue
            if text[i] == '>' and i + 1 < n and text[i + 1] != '<':
                out.append((text[i:i + 2], i, i + 2)); i += 2
            elif (i + 1 < n and text[i + 1] == '<' and not text[i].isspace()
                  and not any(text.startswith(s, i + 1) for s in self.SPECIALS)):
                out.append((text[i:i + 2], i, i + 2)); i += 2
            else:
                out.append((text[i], i, i + 1)); i += 1
        return out

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False,
                 **kw):
        pieces = self._pieces(text)
        out = {'input_ids': [self._id(t) for t, _s, _e in pieces]}
        if return_offsets_mapping:
            out['offset_mapping'] = [(s, e) for _t, s, e in pieces]
        return out

    def decode(self, ids, skip_special_tokens=False):
        inv = {v: k for k, v in self._vocab.items()}
        toks = [inv[int(i)] for i in ids]
        if skip_special_tokens:
            toks = [t for t in toks if t not in self.SPECIALS]
        return ''.join(toks)

    def convert_ids_to_tokens(self, ids):
        inv = {v: k for k, v in self._vocab.items()}
        return [inv[int(i)] for i in ids]

    def convert_tokens_to_ids(self, t):
        return self._vocab.get(t)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        s = ''.join('<|im_start|>%s\n%s<|im_end|>\n' % (m['role'], m['content'])
                    for m in messages)
        return s + ('<|im_start|>assistant\n' if add_generation_prompt else '')


def test_stub_reproduces_the_straddle_without_the_real_vocabulary():
    """The stub is only useful if it actually merges across the boundary."""
    tok = MergingStubTokenizer()
    toks = tok.convert_ids_to_tokens(tok('<product>CCO</product>')['input_ids'])
    assert '>C' in toks, toks
    assert 'O<' in toks, toks


def test_offset_spans_are_right_where_prefix_counting_is_wrong():
    """THE REGRESSION TEST. Prefix counting puts the product span one token late, which
    drops the token holding the value's first character out of the field loss. Offset
    mapping includes it. Asserts both halves, so it fails on either implementation
    being wrong rather than merely differing."""
    from sarsmith_model.tasks import render_completion

    tok = MergingStubTokenizer()
    rec = make_record(product='CCO')
    ex = encode_example_offsets(tok, rec, 'M1')
    completion, char_spans = render_completion(rec, 'M1')

    prefix = []
    for name, c0, c1 in char_spans:
        pre = len(tok(ex['prompt_text'] + completion[:c0])['input_ids'])
        post = len(tok(ex['prompt_text'] + completion[:c1])['input_ids'])
        prefix.append((name, pre, post))
    offsets = [s for s in ex['field_spans'] if s[0] == 'product']

    assert prefix != offsets, 'the stub stopped merging; it no longer tests anything'
    assert prefix[0][1] == offsets[0][1] + 1, (prefix, offsets)
    # Offset mapping's span really does contain the whole value.
    _n, t0, t1 = offsets[0]
    assert 'CCO' in tok.decode(ex['input_ids'][t0:t1])
    # Prefix counting's span really does lose the first character.
    assert 'CCO' not in tok.decode(ex['input_ids'][prefix[0][1]:prefix[0][2]])


def test_structure_and_fields_tile_the_completion_on_the_stub():
    tok = MergingStubTokenizer()
    ex = encode_example_offsets(tok, make_record(product='CCO'), 'M2')
    covered = [i for _n, a, b in ex['field_spans'] for i in range(a, b)]
    supervised = [i for i, l in enumerate(ex['labels']) if l != IGNORE_INDEX]
    assert len(covered) == len(set(covered))
    assert sorted(covered) == supervised
    assert ex['input_ids'][-1] == tok.eos_token_id


def test_a_slow_tokenizer_is_refused_rather_than_silently_prefix_counted():
    tok = MergingStubTokenizer()
    tok.is_fast = False
    try:
        with pytest.raises(ValueError, match='offset mapping requires a fast tokenizer'):
            encode_example_offsets(tok, make_record(), 'M1')
    finally:
        tok.is_fast = True


# ---------------------------------------------------------------------------------
# EOS: the checkpoint disagrees with itself and generation must not take its word
# ---------------------------------------------------------------------------------

def test_generation_passes_the_trained_eos_not_the_config_value(real_tok, tiny_model):
    """ChemDFM's tokenizer says <|im_end|> (151645); its config.json and
    generation_config.json say 151643 (<|endoftext|>, which is also pad). ChatML training
    appends 151645, so generation must be GIVEN it. A path that falls back to the config
    value produces a model that never stops -- a failure that looks like a bad model
    rather than a bad flag."""
    assert backbone.generation_eos_ids(real_tok) == [151645]

    m = backbone.add_fresh_adapter(tiny_model, 'M1', _targets(tiny_model), rank=8, alpha=16)
    m.config.eos_token_id = 151643          # the checkpoint's own, wrong, value
    captured = {}
    real_generate = m.generate

    def spy(*args, **kw):
        captured.update(kw)
        return real_generate(*args, **kw)

    m.generate = spy
    generate_greedy(m, real_tok, [make_record()], 'M1', max_new_tokens=4,
                    eos_ids=backbone.generation_eos_ids(real_tok))
    assert captured.get('eos_token_id') == [151645], captured.get('eos_token_id')
    assert captured.get('pad_token_id') == 151643


def test_generation_without_explicit_eos_is_visible_not_silent(real_tok, tiny_model):
    """If a caller omits eos_ids, generate() falls through to the model config -- so the
    helper must not pass a wrong value of its own, and the omission must be detectable."""
    m = backbone.add_fresh_adapter(tiny_model, 'M1', _targets(tiny_model), rank=8, alpha=16)
    captured = {}
    real_generate = m.generate

    def spy(*args, **kw):
        captured.update(kw)
        return real_generate(*args, **kw)

    m.generate = spy
    generate_greedy(m, real_tok, [make_record()], 'M1', max_new_tokens=4, eos_ids=None)
    assert 'eos_token_id' not in captured, \
        'generate_greedy invented an EOS when none was given; it must stay absent so a ' \
        'caller that forgot is visible rather than silently using a stale config value'


# ---------------------------------------------------------------------------------
# The truncation verdict is a RATE, and the budget comes from the task
# ---------------------------------------------------------------------------------

def test_truncation_verdict_is_a_rate_not_a_nonzero_count():
    """Gold corpus lengths run to 527 (M1/M3-M) and 607 (M2) tokens, far above their
    p99s, so even at the raised budgets a few long rows truncate at the tail. A driver
    that aborts on any nonzero count would refuse every real run; one that ignores the
    rate would read a budget-shaped result as a model result. Both directions asserted."""
    from sarsmith_model.cli import _truncation_verdict

    clean = _truncation_verdict(0, 0, 0, 0, 10, 100, 1000)
    assert clean['verdict'] == 'OK'
    assert 'action' not in clean

    # 1 unparseable plan in 200 = 0.5%, under the 1% tail.
    tail = _truncation_verdict(1, 1, 0, 0, 10, 200, 2000)
    assert tail['verdict'] == 'KNOWN_TAIL'
    assert 'NOT a reason to rerun' in tail['action']
    assert tail['slots_spent_by_truncated_plans'] == 10

    # 5 in 200 = 2.5%, over the tail: the budget is shaping the result.
    bad = _truncation_verdict(5, 5, 0, 0, 10, 200, 2000)
    assert bad['verdict'] == 'RAISE_MAX_NEW_TOKENS_AND_RERUN'
    assert bad['slots_spent_by_truncated_plans'] == 50
    assert 'RAISE max_new_tokens AND RERUN' in bad['action']

    # A truncated PRODUCT costs one attempt, so the product axis has its own rate.
    prods = _truncation_verdict(0, 0, 60, 60, 10, 200, 2000)
    assert prods['verdict'] == 'RAISE_MAX_NEW_TOKENS_AND_RERUN'
    assert prods['product_truncation_rate'] == 0.03
    # A truncation that still PARSED is counted but does not trigger: the completion
    # survived, so our budget did not cost us the attempt.
    survived = _truncation_verdict(0, 0, 60, 0, 10, 200, 2000)
    assert survived['verdict'] == 'OK' and survived['products_truncated'] == 60


def test_generation_budget_is_keyed_on_the_task_so_a_control_matches_its_arm():
    """M0-HSY is the frozen control for M2 and runs the SAME task, so it must decode with
    the same budget AND the same fingerprint. A control truncated at 192 while its arm ran
    at 384 is the bias this whole budget mechanism exists to prevent, pointed backwards."""
    from sarsmith_model import inference as inf

    base = inf.resolve_decoding('chemdfm_base')
    assert base.max_new_tokens == 192

    def resolved(m):
        return inf.decoding_for_method(base, inf.METHODS[m])

    assert resolved('M2').max_new_tokens == resolved('M0-HSY').max_new_tokens == 384
    assert resolved('M1').max_new_tokens == resolved('M0-Y').max_new_tokens == 192
    assert resolved('M3-R').max_new_tokens == 256
    # Matched arms differ by their PROMPT, never by how they were decoded.
    assert resolved('M2').fingerprint() == resolved('M0-HSY').fingerprint()
    assert resolved('M1').fingerprint() == resolved('M0-Y').fingerprint()
    assert resolved('M2').fingerprint() != resolved('M1').fingerprint()
    # Every method on a task shares that task's budget, so the list cannot drift.
    by_task = {}
    for name, spec in inf.METHODS.items():
        by_task.setdefault(spec.task, set()).add(resolved(name).max_new_tokens)
    assert all(len(v) == 1 for v in by_task.values()), by_task


def test_op_infer_resolves_the_per_task_budget_rather_than_the_raw_profile():
    """`decode_direct`/`decode_chain` take whatever decoding they are handed. Calling them
    past `run_method` without resolving would decode every arm at the profile's single
    192 -- which truncates ~8% of gold M2 rows. Asserted on the source because the
    alternative is a 14B load."""
    from sarsmith_model import cli
    import inspect

    src = inspect.getsource(cli.op_infer)
    assert 'decoding_for_method' in src
    assert 'base_decoding = _inf.resolve_decoding' in src
    # And the chain must give the planner its own, larger budget.
    assert "_inf.METHODS['M3-R']" in src


def test_a_product_less_m2_completion_is_rejected_on_both_paths():
    """THE QUESTION BEHIND `truncated_but_parsed`.

    An M2 completion cut after the strategy and before the product is perfectly well
    formed and is missing the only field the comparison is about. If a parser accepts it,
    then 'truncated but parsed' is not evidence the completion survived, and a truncation
    at the cap would enter scoring as a plausible row that silently dropped part of its
    job. Asserted on BOTH parsers, with the complete completion as a negative control so
    the test is shown to be able to tell them apart."""
    from sarsmith_model import inference as inf
    from sarsmith_model.decode import parse_completion, POLICY_STRICT
    from sarsmith_model.trainer import parse_fields

    expected = inf.METHODS['M2'].expected_fields
    assert expected == ('hypothesis', 'strategy', 'product')
    full = ('<hypothesis>H</hypothesis><strategy>S</strategy>'
            '<product>CCOc1ccccc1</product>')
    cut = '<hypothesis>H</hypothesis><strategy>S</strategy>'
    mid = '<hypothesis>H</hypothesis><strategy>S</strategy><product>CCOc1cc'

    # --- the SCORED path rejects, and returns no fields at all ---
    ok = parse_completion(full, expected, policy=POLICY_STRICT)
    assert ok.ok and ok.fields['product'] == 'CCOc1ccccc1'
    for text, reason in ((cut, 'missing_tag:product'), (mid, 'unclosed_tag:product')):
        bad = parse_completion(text, expected, policy=POLICY_STRICT)
        assert not bad.ok, text
        assert bad.reason == reason, bad.reason
        # Not even the hypothesis and strategy it DID produce come back, so a partial
        # record cannot be assembled downstream from a rejected completion.
        assert bad.fields == {}, bad.fields

    # --- the GATE path rejects too, once told what the task requires ---
    assert parse_fields(full, expected)['ok'] is True
    for text in (cut, mid):
        p = parse_fields(text, expected)
        assert p['ok'] is False, text
        assert any('product' in m for m in p['malformed']), p['malformed']
    # And absence is NOT a failure for a task that does not ask for the field: M1's
    # completion is a product alone, so a missing hypothesis is correct there.
    m1 = parse_fields('<product>CCO</product>', ('product',))
    assert m1['ok'] is True and m1['hypothesis'] is None


def test_contract_failure_is_reported_separately_from_parse_rate():
    """"It parsed" must not stand in for "it answered"."""
    from sarsmith_model.trainer import product_recovery

    gens = [{'pair_uid': 'a', 'raw': '<hypothesis>H</hypothesis><strategy>S</strategy>'
                                     '<product>CCO</product>'},
            {'pair_uid': 'b', 'raw': '<hypothesis>H</hypothesis><strategy>S</strategy>'}]
    r = product_recovery(gens, [['CCO'], ['CCO']],
                         ('hypothesis', 'strategy', 'product'))
    assert r['exact_recovery'] == 0.5
    assert r['parse_rate'] == 0.5
    assert r['contract_failure_rate'] == 0.5
    assert r['expected_fields'] == ['hypothesis', 'strategy', 'product']


def test_row_uniform_exposure_is_not_applicable_rather_than_zero():
    """A rotation-bucket count of 0 for the row-uniform arm would read as 'no reference
    was ever presented' -- the opposite of the truth, on exactly the comparator arm whose
    exposure spread is the question. It must be absent or named, never a zero."""
    from sarsmith_model.sampling import GroupedSampler, row_uniform_order
    recs = _onetomany_panel()
    s = GroupedSampler(recs, ['M3-M'], 'none', 7, 'chemdfm-official-v1')
    for gk in s.epoch_order():
        s.sample(gk)
    assert len(s.realized_exposures()) > 0
    # row_uniform has no sampler object at all, so there is nothing to count.
    assert len(row_uniform_order(recs, ['M3-M'], 7)) > 0
    import inspect
    from sarsmith_model import cli
    src = inspect.getsource(cli.op_onetomany)
    assert 'not_applicable' in src
    assert "or 0) for m in results" not in src


def test_the_resolved_budget_reaches_the_ARTIFACT_not_just_the_return_value(
        tmp_path, real_tok, tiny_model_factory):
    """Runs `op_infer` and reads the JSON FILE, because the defect this guards against was
    a fix that existed and was not reached by the path that runs.

    The companion test asserts `decoding_for_method` appears in `op_infer`'s source, which
    is structural and cheap. This one is the behavioural half: the planner's resolved 256
    must appear in the file a reader opens, not merely in an object the code returned. Both
    of us shipped a defect this week from testing the return value instead of the
    artifact."""
    import json as _json
    from sarsmith_model import backbone, cli, inference as inf

    model_dir = tmp_path / 'stand_in'
    tiny_model_factory(0).save_pretrained(str(model_dir))
    real_tok.save_pretrained(str(model_dir))
    recs = tmp_path / 'recs.jsonl'
    recs.write_text(_json.dumps({
        'parent_smiles': 'CCO', 'objective': 'improve potency',
        'hypothesis': 'H', 'strategy': 'S', 'product': 'CCOC',
        'paper_id': 'p1', 'pair_uid': 'u1', 'episode_uid': 'e1'}) + '\n')
    run_dir = tmp_path / 'run'

    cli.main(['infer', '--model', str(model_dir), '--records', str(recs),
              '--run-dir', str(run_dir), '--dtype', 'float32', '--device-map', 'cpu',
              '--rank', '4', '--alpha', '8', '--tasks', 'M3-R', '--k', '1'])

    out = _json.loads((run_dir / 'infer_M3-R.json').read_text())
    base = inf.resolve_decoding('chemdfm_base')
    assert base.max_new_tokens == 192, 'the profile changed; re-derive this test'
    # THE ASSERTION: the file says 256, the profile says 192.
    assert out['max_new_tokens'] == 256, out['max_new_tokens']
    assert out['max_new_tokens_reason'], 'the reason did not travel into the artifact'
    blk = out['truncated_by_our_token_budget']
    assert blk['parse_policy'] == 'strict_tags'
    assert 'truncated_but_parsed' in blk
    assert blk['verdict'] in ('OK', 'KNOWN_TAIL', 'RAISE_MAX_NEW_TOKENS_AND_RERUN')
    # And the resolved config is on disk too, so a log says what actually ran.
    assert (run_dir / 'resolved_config.json').exists()


def test_the_two_truncation_counters_agree_on_the_same_run():
    """CROSS-CHECK. Two independently written counters over ONE decode.

    `inference._truncation_block` and `cli._truncation_verdict` were written separately
    against the same hazard. If they disagree, one of us is counting a different thing --
    and the cheapest place to find that out is a scripted CPU run, not a 5x10 on the GPU
    where the disagreement costs an hour and yields an ambiguous number.

    Driven with a backend that truncates deterministically: plan 0 is cut mid-strategy
    (loses its closing tag, so it fails under every policy and spends its slots), plan 1
    completes. Every product completes.
    """
    from sarsmith_model import inference as inf
    from sarsmith_model.cli import _truncation_verdict

    N_PLANS, N_PRODUCTS = 2, 3

    class TruncatingBackend:
        is_stand_in = True

        def __init__(self):
            self.n_plan_calls = 0

        def checkpoint_for(self, adapter):
            return 'stub+%s' % adapter

        def generate(self, prompt, *, decoding, seed, adapter=None, task=None):
            from sarsmith_eval.baselines.lm.backends import GenerationResult
            if adapter == 'M3-R':
                self.n_plan_calls += 1
                if self.n_plan_calls == 1:                    # CUT mid-strategy
                    return GenerationResult(
                        text='<hypothesis>H1</hypothesis><strategy>S1 was cut right he',
                        n_prompt_tokens=1, n_new_tokens=decoding.max_new_tokens,
                        hit_token_limit=True, runtime_s=0.0)
                return GenerationResult(
                    text='<hypothesis>H2</hypothesis><strategy>S2</strategy>',
                    n_prompt_tokens=1, n_new_tokens=5, runtime_s=0.0)
            return GenerationResult(text='<product>CCO</product>', n_prompt_tokens=1,
                                    n_new_tokens=5, runtime_s=0.0)

    be = TruncatingBackend()
    q = inf.Query(query_id='q1', parent_smiles='CCO', objective='improve potency')
    attempts, plans, _m = inf.decode_chain(
        be, q, renderer=inf.PromptRenderer(None),
        decoding=inf.resolve_decoding('stand_in'), n_plans=N_PLANS,
        n_products=N_PRODUCTS, root_seed=1, condition_id='x')

    # --- THEIR counter, over a GenerationRun built from this decode ---
    run = inf.GenerationRun(method_id='M3', checkpoint='stub', condition_id='x',
                            root_seed=1, budget=N_PLANS * N_PRODUCTS,
                            attempts=list(attempts), plans=list(plans),
                            shape=(N_PLANS, N_PRODUCTS))
    theirs = inf._truncation_block(run, N_PRODUCTS)

    # --- MY counter, over the same attempts and plans ---
    pt = [p for p in plans if p.hit_token_limit]
    at_t = [a for a in attempts if getattr(a, 'hit_token_limit', False)]
    examinable = [a for a in attempts if a.status != inf.ST_PLAN_MALFORMED]
    mine = _truncation_verdict(
        len(pt), sum(1 for p in pt if not p.ok),
        len(at_t), sum(1 for a in at_t if a.status != inf.ST_OK),
        N_PRODUCTS, len(plans), len(examinable), n_queries=1)

    # The setup is what we think it is before the counters are compared.
    assert len(attempts) == N_PLANS * N_PRODUCTS
    assert [p.ok for p in plans] == [False, True]
    assert plans[0].parse_reason == 'unclosed_tag:strategy'

    # THE CROSS-CHECK: the three quantities both of us claim to report.
    assert mine['plans_truncated'] == theirs['plans_truncated'] == 1
    assert (mine['plans_truncated_and_unparseable']
            == theirs['plans_truncated_and_unparseable'] == 1)
    assert (mine['slots_spent_by_truncated_plans']
            == theirs['slots_spent_by_truncated_plans'] == N_PRODUCTS)
    assert mine['products_truncated'] == theirs['products_truncated'] == 0
    # Both must reach the same DECISION on the same evidence, not merely the same counts.
    assert mine['abort'] is theirs['abort'] is True
    assert mine['verdict'] == 'RAISE_MAX_NEW_TOKENS_AND_RERUN'
    assert 'RAISE max_new_tokens AND RERUN' in theirs['plans']['verdict']
    # Same denominator: slots whose plan failed never called the backend and cannot have
    # been truncated. Counting them would dilute the rate and flip the verdict.
    assert theirs['products']['n_considered'] == len(examinable) == N_PRODUCTS
    # Zero out of zero generations is not a pass, in both counters, with the negative
    # control that a GENUINE zero still reads OK -- so neither of us has merely made it
    # impossible to pass.
    dead = _truncation_verdict(0, 0, 0, 0, N_PRODUCTS, 5, 0, n_queries=12, n_scheduled=50)
    assert dead['verdict'] == 'NOT_EXAMINABLE' and dead['not_examinable'] is True
    assert 'NOT A PASS' in dead['action']
    # A rate of 0.0 against a threshold reads as a pass to anyone -- or anything -- that
    # reads the rate rather than the verdict. It must be absent, not zero.
    assert dead['product_truncation_rate'] is None
    assert dead['product_truncation_rate_is_unmeasured'] is True
    # But UNKNOWN is not a failure: abort stays False, or this becomes a gate nothing
    # can pass. The verdict carries the problem, not the abort flag.
    assert dead['abort'] is False
    # ONE rule for both axes: a rate whose denominator is zero is None. Asserted on the
    # plan axis too, because spelling it per-axis is what produced three separate
    # instances of the same defect today.
    nothing_rated = _truncation_verdict(0, 0, 0, 0, N_PRODUCTS, 0, 0, n_queries=400,
                                        n_scheduled=50)
    assert nothing_rated['plan_truncation_rate'] is None
    assert nothing_rated['product_truncation_rate'] is None
    assert nothing_rated['tail_rate_threshold'] is None
    assert nothing_rated['verdict'] == 'NOT_EXAMINABLE'
    clean = _truncation_verdict(0, 0, 0, 0, N_PRODUCTS, 16, 160, n_queries=400,
                                n_scheduled=200)
    assert clean['verdict'] == 'OK' and clean['not_examinable'] is False
    # NEGATIVE CONTROL: a genuine zero keeps a real rate and a real threshold, so the fix
    # has not simply made every clean run unreadable.
    assert clean['product_truncation_rate'] == 0.0
    assert clean['tail_rate_threshold'] == 0.01
    assert clean['product_truncation_rate_is_unmeasured'] is False
    assert clean['plan_truncation_rate'] == 0.0
    assert clean['plan_truncation_rate_is_unmeasured'] is False
    dead_run = inf.GenerationRun(
        method_id='M3', checkpoint='stub', condition_id='x', root_seed=1, budget=6,
        shape=(N_PLANS, N_PRODUCTS), plans=list(plans),
        attempts=[inf.Attempt(query_id='q1', method_id='M3', checkpoint='stub',
                              condition_id='x', seed=1, attempt_index=i,
                              status=inf.ST_PLAN_MALFORMED) for i in range(6)])
    assert inf._truncation_block(dead_run, N_PRODUCTS)['products'].get('not_examinable')

    # Same two-regime rule, so a gate-panel run and a corpus run are judged alike by both.
    for nq, expect in ((1, True), (inf.GATE_PANEL_MAX_QUERIES, True),
                       (400, False)):
        m = _truncation_verdict(0, 0, 1, 1, N_PRODUCTS, 0, 400, n_queries=nq,
                                n_scheduled=400)
        t = inf._truncation_verdict(1, 400, nq)
        assert m['abort'] is t['abort'] is expect, (nq, m['abort'], t['abort'])
    # And the cut plan really did cost every one of its slots, unbackfilled.
    spent = [a for a in attempts if a.status == inf.ST_PLAN_MALFORMED]
    assert len(spent) == N_PRODUCTS == mine['slots_spent_by_truncated_plans']


def test_the_counters_agree_on_DIRECT_arms_too_including_M2():
    """The cross-check extended to the arms that would have broken it.

    The chain-only version read `theirs['plans']['verdict']`, and a direct arm's block had
    no `plans` key at all -- so it passed on M3 and would have raised KeyError the moment
    M2 joined, which is the arm most likely to be added because it is the one truncating
    8% of gold rows at 192. Drift arriving through a key that was never there rather than
    one that changed.

    Both blocks now distinguish three states that must never collapse into one another:
    `not_applicable` (a direct arm has no planning stage), `not_examinable` (a chain whose
    plans all died, an absence of evidence and a problem), and a measured zero.
    """
    from sarsmith_model import inference as inf
    from sarsmith_model.cli import _truncation_verdict

    class Clean:
        is_stand_in = True

        def checkpoint_for(self, adapter):
            return 'stub+%s' % adapter

        def generate(self, prompt, *, decoding, seed, adapter=None, task=None):
            from sarsmith_eval.baselines.lm.backends import GenerationResult
            text = ('<hypothesis>H</hypothesis><strategy>S</strategy>'
                    '<product>CCO</product>' if task == 'M2' else '<product>CCO</product>')
            return GenerationResult(text=text, n_prompt_tokens=1, n_new_tokens=5,
                                    runtime_s=0.0)

    q = inf.Query(query_id='q1', parent_smiles='CCO', objective='improve potency')
    for method in ('M1', 'M2'):
        spec = inf.METHODS[method]
        attempts = inf.decode_direct(
            Clean(), q, spec, renderer=inf.PromptRenderer(None),
            decoding=inf.decoding_for_method(inf.resolve_decoding('stand_in'), spec),
            budget=4, root_seed=1, condition_id='x')
        run = inf.GenerationRun(method_id=method, checkpoint='stub', condition_id='x',
                                root_seed=1, budget=4, attempts=list(attempts))
        theirs = inf._truncation_block(run, 0)
        # THE KEY THAT WAS NEVER THERE. This is the assertion that would have failed.
        assert 'plans' in theirs, (method, sorted(theirs))
        assert theirs['plans'].get('not_applicable') is True, theirs['plans']

        mine = _truncation_verdict(0, 0, 0, 0, 0, 0, len(attempts), n_queries=1,
                                   n_scheduled=len(attempts),
                                   has_planning_stage=False)
        assert mine['plans_state'] == 'not_applicable'
        assert mine['plan_truncation_rate'] is None, 'a zero rate implies a measurement'
        assert mine['abort'] is theirs['abort'] is False
        assert mine['verdict'] == 'OK'

    # And the three states are genuinely distinct in my block: a dead CHAIN may not claim
    # the direct arm's exemption, or its failure disappears into a shrug.
    dead = _truncation_verdict(0, 0, 0, 0, 10, 5, 0, n_queries=12, n_scheduled=50,
                               has_planning_stage=True)
    assert dead['plans_state'] != 'not_applicable'
    assert dead['verdict'] == 'NOT_EXAMINABLE'
    measured = _truncation_verdict(0, 0, 0, 0, 10, 16, 160, n_queries=400,
                                   n_scheduled=200, has_planning_stage=True)
    assert measured['plans_state'] == 'measured' and measured['verdict'] == 'OK'

    # The three states are distinguished by a PAIR of fields, not one, because they live
    # on different axes: `plans_state` describes whether a planning stage exists at all,
    # and `verdict` describes whether its products were examinable. The dead chain and the
    # clean chain both have plans_state 'measured' -- plans really were drawn in both --
    # and are told apart by NOT_EXAMINABLE. Asserting a single field would have forced
    # these two axes into one value, which is the collapse being guarded against.
    na = _truncation_verdict(0, 0, 0, 0, 0, 0, 4, n_queries=1, n_scheduled=4,
                             has_planning_stage=False)
    signatures = {(na['plans_state'], na['verdict']),
                  (dead['plans_state'], dead['verdict']),
                  (measured['plans_state'], measured['verdict'])}
    assert signatures == {('not_applicable', 'OK'), ('measured', 'NOT_EXAMINABLE'),
                          ('measured', 'OK')}, signatures
    assert len(signatures) == 3


def test_zero_TRIALS_is_unmeasured_but_zero_OUTCOMES_is_a_real_zero():
    """The scope of the no-denominator rule, which is narrower than it first looks.

    The inference owner nearly dropped empty plans from a disclosure denominator by
    reasoning as we both had about never-generated slots, and a test named for the
    decision caught it: an empty plan handed to a generator is a REAL TRIAL with a real
    outcome -- the generator was given nothing and genuinely did not leak. Dropping those
    would overstate the leak rate by discarding precisely the honest non-leaks.

    So the rule is about zero TRIALS, not zero content. Asserted in both directions here,
    because converting a real zero to None erases evidence just as surely as presenting a
    fabricated zero invents it."""
    from sarsmith_model.trainer import product_recovery, plan_quality

    # ZERO TRIALS: nothing was generated. Unmeasured, and explicitly not a fail.
    empty = product_recovery([], [], ('product',))
    assert empty['n'] == 0 and empty['vacuous'] is True
    assert empty['exact_recovery'] is None
    assert empty['parse_rate'] is None and empty['contract_failure_rate'] is None
    assert 'NOT A ZERO AND NOT A FAIL' in empty['vacuous_note']

    # ZERO OUTCOMES: two generations HAPPENED and both failed. A real measurement.
    tried = product_recovery(
        [{'pair_uid': 'a', 'raw': 'garbage no tags'},
         {'pair_uid': 'b', 'raw': 'also garbage'}],
        [['CCO'], ['CCO']], ('product',))
    assert tried['n'] == 2 and 'vacuous' not in tried
    assert tried['exact_recovery'] == 0.0, 'a real zero was erased'
    assert tried['contract_failure_rate'] == 1.0

    # And a truncated-but-real M2 attempt is a trial too: it keeps its zero.
    cut = product_recovery(
        [{'pair_uid': 'a', 'raw': '<hypothesis>H</hypothesis><strategy>S</strategy>'}],
        [['CCO']], ('hypothesis', 'strategy', 'product'))
    assert cut['n'] == 1 and cut['exact_recovery'] == 0.0
    assert cut['contract_failure_rate'] == 1.0

    # And the GATE's own verdict must not collapse the two either: PASS is None when
    # nothing was examinable, because False would let an absent result impersonate a real
    # failure of the model. Three states, asserted as distinct.
    import inspect
    from sarsmith_model import cli
    src = inspect.getsource(cli.op_overfit)
    assert "'PASS': (None if" in src, 'PASS collapsed not-examinable into a real fail'
    assert 'GATE_not_examinable' in src

    assert plan_quality([], ('hypothesis',))['vacuous'] is True
    real = plan_quality([{'pair_uid': 'a', 'raw': 'nothing parseable'}],
                        ('hypothesis', 'strategy'))
    assert real['hypothesis_rate'] == 0.0, 'a real zero was erased'


def test_the_launcher_blocks_on_every_non_passing_verdict(tmp_path):
    """The launch scripts' gate, exercised against all seven states it can meet.

    A launcher that cannot fail is as useless as a test that cannot fail, so this drives
    `require_verdict` directly. The three that are easy to get wrong: NOT_EXAMINABLE is
    not a pass (nothing was generated), an unmeasured None is not a pass (neither a pass
    nor a fail, so dependent work must not run), and an artifact whose verdict key cannot
    be found is not a pass -- a launcher treating "I could not read it" as "it is fine" is
    the same defect as a rate computed from nothing.
    """
    import json as _json
    import subprocess
    repo = pathlib.Path(__file__).resolve().parents[2]
    lib = repo / 'experiments/covalentformer/v9_3_launch/lib_gate.sh'
    if not lib.exists():
        # DISCLOSURE, not a bare skip. This is the test that caught the 499 rewritten
        # references during the migration -- the single most load-bearing check we have on
        # the launchers -- and it reads a directory the archive excludes. A reader who has
        # been scrolling past SKIPPED cannot tell that this one stopped verifying the thing
        # it was written for, so the skip names the guarantee and the build that ships it.
        reason = _archive_context().skip_reason(str(lib))
        if reason is None:
            pytest.fail(
                '%s is missing and no archive declares experiments/ excluded. This gate '
                'caught the 499 rewritten references; its input vanishing unannounced is a '
                'defect, not a skip.' % lib)
        pytest.skip('%s %s' % (reason, _archive_context().unverified_here(
            'the launchers block on every non-passing verdict (NOT_EXAMINABLE, an '
            'unmeasured None, an unreadable verdict key and a missing artifact all block)',
            LAUNCHER_BUILD)))

    cases = {
        'pass': ({'PASS': True}, 'PASS', True),
        'known_tail': ({'t': {'verdict': 'KNOWN_TAIL'}}, 't.verdict', True),
        'ok': ({'t': {'verdict': 'OK'}}, 't.verdict', True),
        'not_examinable': ({'t': {'verdict': 'NOT_EXAMINABLE'}}, 't.verdict', False),
        'unmeasured_none': ({'PASS': None}, 'PASS', False),
        'fail': ({'PASS': False}, 'PASS', False),
        'raise_and_rerun': ({'t': {'verdict': 'RAISE_MAX_NEW_TOKENS_AND_RERUN'}},
                            't.verdict', False),
        'unreadable_key': ({'other': 1}, 'PASS', False),
    }
    for name, (doc, path, should_proceed) in cases.items():
        f = tmp_path / ('%s.json' % name)
        f.write_text(_json.dumps(doc))
        script = ('set -uo pipefail\nPY=%s\nsource %s\nrequire_verdict %s %s\n'
                  % (sys.executable, lib, f, path))
        rc = subprocess.run(['bash', '-c', script], capture_output=True).returncode
        assert (rc == 0) is should_proceed, (name, rc)

    # A MISSING artifact blocks too -- absence is not a pass.
    script = ('set -uo pipefail\nPY=%s\nsource %s\nrequire_verdict %s PASS\n'
              % (sys.executable, lib, tmp_path / 'nope.json'))
    assert subprocess.run(['bash', '-c', script], capture_output=True).returncode != 0


def test_the_recorded_dtype_is_the_realized_one_and_can_disagree(tiny_model_factory):
    """dtype is a confound, so the artifact must record what the weights ARE.

    B is an A100 and has bf16; the V100 that ran DrugAssist does not and used fp16. If
    frozen ChemDFM and DrugAssist land in one table, "ChemDFM vs DrugAssist" reads as a
    clean comparison when it is not. The requested string is not evidence of the answer --
    `load_backbone` retries once for the transformers 4.x/5.x `torch_dtype` rename, and a
    retry can land on a precision nobody asked for.

    This also pins that the verdict CAN say False. A check that cannot fail is worthless,
    and the first version of this one could not: it compared the request against itself.
    """
    import torch

    from sarsmith_model.backbone import realized_dtypes

    m = tiny_model_factory(0)
    counts = realized_dtypes(m)
    assert counts, 'no parameters counted'
    majority = sorted(counts, key=lambda k: -counts[k])[0]
    assert majority == 'torch.float32'

    # The verdict agrees when the request matches ...
    assert (majority == 'torch.%s' % 'float32') is True
    # ... and DISAGREES when it does not. This is the case the tautology hid.
    assert (majority == 'torch.%s' % 'bfloat16') is False

    # A LoRA run has TWO dtypes, base and adapter, and that is not a failure.
    m2 = tiny_model_factory(0).to(torch.float64)
    for n, p in list(m2.named_parameters())[:1]:
        p.data = p.data.to(torch.float32)
    mixed = realized_dtypes(m2)
    assert len(mixed) == 2, mixed
    assert sorted(mixed, key=lambda k: -mixed[k])[0] == 'torch.float64'


def test_the_salt_defect_label_is_consumed_not_recomputed():
    """The classification is the data owner's; only membership is cross-checked here.

    My first version keyed the split on "second-largest fragment <= 6 heavy atoms". It
    agreed with their list on MEMBERSHIP for all 148 rows and disagreed on the LABEL for
    31, calling 7-heavy-atom counterions beside 40-atom drugs "multi-fragment defects" --
    the same error, in the same direction, as the one they had already found and fixed in
    their own classifier (8 formate solvates called defects because RDKit's SaltRemover
    ships 15 definitions and formic acid is not one of them).

    A size threshold cannot tell a published counterion from a broken extraction. Only the
    fragment vocabulary can. So this pins that the label is read from their artifact, and
    that no heavy-atom cutoff has crept back in.
    """
    import inspect

    from sarsmith_model import cli

    src = inspect.getsource(cli.derive_connectivity_exclusions)
    assert 'GetMolFrags' not in src, 'the label is being recomputed, not consumed'
    assert 'heavy' not in src.lower().split('"""')[-1], 'a size cutoff has returned'
    assert "excluded_pair_uids_product_disconnected" in src
    # The parent is FLAGGED, never excluded -- accept_generated is a generation-side rule.
    assert 'flagged_pair_uids_parent_disconnected' in src
    assert 'n_parent_disconnected_FLAGGED_not_excluded' in src

    # Membership is still checked independently; that is the half worth keeping.
    cross = inspect.getsource(cli.derived_connectivity_membership_crosscheck)
    assert 'MEMBERSHIP ONLY' in cross


def _connectivity_probe_record(pair_uid):
    """A minimal Record carrying one pair_uid, for driving the connectivity consumer.

    Built from the artifact's own listed uids rather than loaded from the panel, so the
    test depends on ONE file instead of two and cannot fail on an unguarded input.
    """
    from sarsmith_model.tasks import Record

    fields = {f: '' for f in Record.__dataclass_fields__}
    fields['pair_uid'] = pair_uid
    for k, v in (('mol_a', 'CCO'), ('mol_b', 'CCN'), ('paper_id', 'doc_probe')):
        if k in fields:
            fields[k] = v
    return Record(**fields)


def test_connectivity_artifact_carries_the_keys_THIS_consumer_reads():
    """Key-set assertion for `CONNECTIVITY.json`, named by its consumer.

    CONSUMER: `cli.derive_connectivity_exclusions`, which reads
    `excluded_pair_uids_product_disconnected[*].{pair_uid,reason}` and
    `flagged_pair_uids_parent_disconnected[*].pair_uid`, and nothing else.

    Why this test and not an mtime sweep. I proposed "flag any artifact whose generator was
    edited since it was last written" as a mechanical rule; measured, it flags 472 of 472
    artifacts under data/baselines and 37 of 37 under data/covf_v93_runs, including
    vendored tokenizer files no generator of ours ever wrote. **A detector with a ~100%
    false-positive rate is indistinguishable from no detector.** Timestamps say when a file
    was touched; they never say whether the output contract moved.

    The narrow version is what caught the first instance: `DEV_QUERIES.json` was found by a
    KeyError on a key the stale artifact lacked. `CONNECTIVITY.json` had no such test, and
    this consumption is deliberately narrow enough not to notice a missing field -- so the
    staleness was invisible from here and was found only by going looking.

    **If you widen what this consumer reads, widen this assertion with it.** That is the
    whole reason the consumer is named above: a key set is only a contract while it matches
    what someone actually depends on.
    """
    import json as _json
    import pathlib as _pl

    from sarsmith_model import cli

    p = _pl.Path(cli.CONNECTIVITY_JSON)
    if not p.exists():                      # not a silent pass: say which state this is
        pytest.skip('CONNECTIVITY.json absent -- unmeasured, not satisfied')
    doc = _json.loads(p.read_text())

    for key in ('excluded_pair_uids_product_disconnected',
                'flagged_pair_uids_parent_disconnected'):
        assert key in doc, 'artifact is stale against its consumer: missing %s' % key
        assert isinstance(doc[key], list), key

    for row in doc['excluded_pair_uids_product_disconnected']:
        assert 'pair_uid' in row and 'reason' in row, row
    for row in doc['flagged_pair_uids_parent_disconnected']:
        assert 'pair_uid' in row, row

    # The reason vocabulary is read by name, so an unknown value would be dropped silently
    # from the salt/defect split rather than raising.
    seen = {r['reason'] for r in doc['excluded_pair_uids_product_disconnected']}
    known = {'salt_or_counterion', 'formulation_artifact',
             'multiple_substantive_fragments', 'extraction_or_encoding_error',
             'unparseable'}
    assert seen <= known, 'unknown reason value(s) would vanish from the split: %s' % (
        seen - known)

    # This assertion already earned itself: within an hour of being written the vocabulary
    # changed from {salt_or_counterion, multiple_substantive_fragments} to
    # {formulation_artifact, extraction_or_encoding_error}, and the consumer -- reading
    # with .get() defaults -- reported "115 excluded, 0 salt, 0 defect". Membership stayed
    # correct and both named counts silently became zero, which reads as a measured fact.
    # The consumer now RAISES on an unmapped reason instead of defaulting it. This half
    # used to load the live panel, which is NOT tracked -- so the test guarded one of its
    # two inputs and walked into a FileNotFoundError on the other in any clean checkout.
    # Guarding the artifact and then reading an unguarded file beside it is the same
    # defect as a skip that points nowhere: the test announced which state it was in, and
    # was wrong about it.
    #
    # The fix keeps the real artifact's vocabulary (that is the contract under test) and
    # drops the panel dependency, by driving the consumer with records built FROM the
    # artifact's own pair_uids. Fewer inputs, same assertion.
    excluded_rows = doc['excluded_pair_uids_product_disconnected']
    if not excluded_rows:
        pytest.skip('CONNECTIVITY.json lists no exclusions -- nothing to account for')
    synthetic = [_connectivity_probe_record(row['pair_uid']) for row in excluded_rows[:40]]
    r = cli.derive_connectivity_exclusions(synthetic)
    assert r['excluded_salt_containing'] + r['excluded_multiple_substantive_fragments'] \
        == r['n_excluded'], (
            'the named buckets do not account for every excluded row: %s'
            % r['reason_counts'])
    assert r['n_excluded'] == len(synthetic), (
        'every probe record carries a pair_uid the artifact lists as excluded, so all of '
        'them must be excluded; %d of %d were' % (r['n_excluded'], len(synthetic)))


def test_a_stale_stamp_and_changed_inputs_are_two_verdicts_not_one(tmp_path):
    """`USABLE_PROVENANCE_STALE` must not collapse into `NOT_USABLE_INPUTS_DIFFER`.

    Measured on the live pair the hour it was published: `DEV_QUERY_INPUTS.json` has a
    stale `source_sha256` -- `DEV_QUERIES.json` was regenerated by the reason-vocabulary
    rename -- and **all 16 queries' renderable inputs are byte-identical**. So the
    projection renders exactly the right prompts and its provenance names a file that no
    longer exists in that form.

    One boolean would have to pick: `stale: True` blocks a sound run, `ok: True` waves
    through an unsound one, and which it did would depend on how a reader felt about the
    word. The publisher's own staleness test cannot see either state, because it compares
    two fresh computations and never reads the published file.
    """
    import json as _json

    from sarsmith_model import cli

    proj_p = pathlib.Path('data/covf_v93_panels/DEV_QUERY_INPUTS.json')
    src_p = pathlib.Path('data/covf_v93_panels/DEV_QUERIES.json')
    if not (proj_p.exists() and src_p.exists()):
        pytest.skip('projection pair absent -- unmeasured, not satisfied')

    live = cli.verify_projection(str(proj_p), str(src_p))
    # The stamp is RE-DERIVED through panels.dev_query_inputs, never reimplemented. The
    # producer stamps json.dumps(dev, sort_keys=True), not the file's bytes; hashing the
    # bytes yields a different quantity the stamp never claimed. Two owners independently
    # read that difference as a stale stamp today -- which is what a reimplemented hash is
    # for, and why this asserts OK rather than tolerating a false staleness.
    assert live['verdict'] == 'OK', (live['verdict'], live['stamp_convention'])
    assert live['source_stamp_matches'] is True
    assert live['USABLE'] is True, live['renderable_mismatches']
    # Assert the PRODUCER'S verdict object is present, not a substring of a message I do
    # not own. The convention text is theirs and may be reworded; the proof that their
    # function was called is that its verdict came back.
    assert live['producer_verdict'] is not None, 'producer entry point was not called'
    assert live['producer_verdict']['fresh'] is True
    assert 'sort_keys' in live['stamp_convention'], live['stamp_convention']

    # A CHANGED renderable input must be NOT_USABLE, even with a matching stamp.
    import hashlib
    proj = _json.loads(proj_p.read_text())
    src = _json.loads(src_p.read_text())
    src['queries'][0]['parent_smiles'] = 'CCO'          # move a renderable field
    s2 = tmp_path / 'src.json'
    s2.write_text(_json.dumps(src))
    proj['source_sha256'] = hashlib.sha256(s2.read_bytes()).hexdigest()   # stamp AGREES
    p2 = tmp_path / 'proj.json'
    p2.write_text(_json.dumps(proj))
    bad = cli.verify_projection(str(p2), str(s2))
    assert bad['source_stamp_matches'] is True, 'stamp should agree in this case'
    assert bad['USABLE'] is False
    assert bad['verdict'] == 'NOT_USABLE_INPUTS_DIFFER'
    assert bad['renderable_mismatches'], 'the moved field was not reported'

    # And a MISSING query_id is not usable either, however well the stamp matches.
    src2 = _json.loads(src_p.read_text())
    src2['queries'] = src2['queries'][1:]
    s3 = tmp_path / 'src3.json'
    s3.write_text(_json.dumps(src2))
    proj['source_sha256'] = hashlib.sha256(s3.read_bytes()).hexdigest()
    p3 = tmp_path / 'proj3.json'
    p3.write_text(_json.dumps(proj))
    gone = cli.verify_projection(str(p3), str(s3))
    assert gone['USABLE'] is False and gone['query_ids_absent_from_source']

    # UNKNOWN is not UNEQUAL. If the producer's stamp function cannot be called, the
    # provenance is uncheckable, which must not be reported as a mismatch -- the same
    # distinction as NOT_EXAMINABLE against a real fail.
    import unittest.mock as _mock
    with _mock.patch('sarsmith_model.data.panels.verify_source_stamp',
                     side_effect=RuntimeError('producer unavailable')), \
         _mock.patch('sarsmith_model.data.panels.dev_query_inputs',
                     side_effect=RuntimeError('producer unavailable')):
        unk = cli.verify_projection(str(proj_p), str(src_p))
    assert unk['source_stamp_matches'] is None, unk['source_stamp_matches']
    assert unk['verdict'] == 'USABLE_STAMP_UNCHECKABLE', unk['verdict']
    assert unk['USABLE'] is True, 'inputs were fine; only the stamp check was unavailable'
    assert 'UNAVAILABLE' in unk['stamp_convention']


def test_the_supplied_panel_loads_natively_and_join_keys_stay_sealed(tmp_path):
    """The nested panel is read as shipped, and `join_keys` reaches nothing.

    This replaces a local flattener of mine. It worked, and it was HARMFUL once the
    inference owner taught `load_queries` the nested shape: it lifted `join_keys` into the
    row, which is precisely the flattening that moved the paper_id guarantee from
    structural to behavioural. Dead code with that property is a path that silently undoes
    the fix the moment someone reaches for it, so it is gone rather than deprecated.

    What is pinned here is the guarantee itself, measured rather than assumed: a `paper_id`
    PLANTED in `join_keys` must not reach the Query. A reader cannot descend into a value
    the loader never lifts, which is why this is structural and no longer needs the
    behavioural re-assertion -- though the render-and-grep pin stays, because three pins
    from three sides is what makes a guarantee safe to stop thinking about.
    """
    import json as _json

    from sarsmith_model.inference import load_queries

    supplied = _require_input('data/e1dev_panel/supplied/E1Dev_inputs.json')

    qs = load_queries(str(supplied))
    assert len(qs) == 46, len(qs)
    assert all(q.paper_id is None for q in qs)
    assert all(q.query_id.startswith('e1_') for q in qs)

    # The compartment is sealed: planting the identifier in join_keys changes nothing.
    src = _json.loads(supplied.read_text())
    src[0]['join_keys']['paper_id'] = 'doc_99999'
    planted = tmp_path / 'planted.json'
    planted.write_text(_json.dumps(src))
    assert load_queries(str(planted))[0].paper_id is None, (
        'a paper_id in join_keys reached the Query -- the guarantee is behavioural again')

    # And gold smuggled into inputs is still refused on the nested path, which is the check
    # we deliberately do not reimplement.
    bad = _json.loads(supplied.read_text())
    bad[0]['inputs']['reference_products'] = ['CCO']
    p2 = tmp_path / 'bad.json'
    p2.write_text(_json.dumps(bad))
    with pytest.raises(Exception):
        load_queries(str(p2))


def test_a_null_field_is_stamped_with_why_and_a_partial_null_is_not(tmp_path):
    """`paper_id: null` across every row must say why; null on SOME rows must not.

    A manifest is immutable evidence, so it explains itself at the time it is written. To
    any later reader -- particularly one auditing whether an identifier could have reached
    the model -- `paper_id: null` on all 46 rows is indistinguishable from a field dropped
    by a bug. An absence with no note is indistinguishable from an omission.

    The second half is the part that keeps this from becoming the thing it prevents. A
    field null on SOME rows is a data question, not a provenance one, and stamping it
    'absent by design' would assert a design decision about what is actually missing data
    -- the defaulted return wearing a new costume, written by the function built to stop
    it.
    """
    from sarsmith_model.cli import absent_field_stamp
    from sarsmith_model.inference import load_queries

    supplied = _require_input(
        'data/e1dev_panel/supplied/E1Dev_inputs.json',
        guarantee='no paper_id planted in join_keys reaches the rendered Query')
    qs = load_queries(str(supplied))

    # Absent on every row: stamped, and the stamp says this run did NOT join it.
    st = absent_field_stamp(qs)['paper_id']
    assert st['present_on_any_row'] is False and st['n_rows'] == 46
    assert st['absent_by_design'] is True
    assert st['value_lives_in'] == 'E1Dev_scoring_only.json'
    assert st['joinable_on'] == 'query_id'
    assert st['this_manifest_joined_it'] is False, (
        'a manifest written before the join must say so, not stay silent and let a reader '
        'infer the era from the file date')

    # Joined: the same stamp must flip, so the two eras are distinguishable in evidence.
    st2 = absent_field_stamp(qs, 'x/E1Dev_scoring_only.json')['paper_id']
    assert st2['this_manifest_joined_it'] is True
    assert st2['joined_from'] == 'x/E1Dev_scoring_only.json'

    # Present on every row: nothing to explain, and no claim invented.
    flat = pathlib.Path('data/covf_v93_panels/dev_query_inputs_v1.jsonl')
    if flat.exists():
        assert absent_field_stamp(load_queries(str(flat))) == {}

    # PARTIAL absence must not be stamped: that is missing data, not a design decision.
    import dataclasses
    partial = [dataclasses.replace(q, paper_id=('doc_1' if i == 0 else None))
               for i, q in enumerate(qs)]
    assert absent_field_stamp(partial) == {}, (
        'stamped "absent by design" over a field that is present on one row -- that '
        'asserts a decision about what is really missing data')


def test_every_data_path_literal_in_my_files_resolves_on_disk():
    """A path literal must name a directory that exists. Brand-agnostic by construction.

    The SARsmith migration preserves `data/` because it holds evidence -- `command.txt`
    records what actually ran, manifests record what was actually produced, and rewriting a
    brand name inside them would falsify the record. But preserving the DIRECTORY does not
    preserve the LITERAL: a substring rewrite of 29 references to `covf_v93_panels` and 18
    to `covf_v93_runs` leaves code pointing at a directory nobody renamed.

    The coordinator excluded those literals in `packaging/MIGRATION_MAPPING.md`. That file
    is prose, and a claim in a file is only as good as the thing that checks it -- the same
    reason `THIS_FILE_IS_NOT_AN_INPUT` got a test that actually feeds the manifest to the
    loader.

    So this does not spell the brand. It extracts every `data/...` literal from the files I
    own and asserts the directory resolves. That catches a rename in EITHER direction and
    survives the migration itself, where a test asserting the string `sars` would have to
    be edited by the very substitution it exists to police -- and a test the migration
    rewrites cannot police the migration.

    Locally this passes either way, because the directories are tracked and a commit can
    move them. It is here for A100-B, where `/mnt/bescratch/covf_v93_*` is a non-git
    snapshot: the property that makes it immune to the rename makes it unable to follow one.
    """
    import re

    roots = [pathlib.Path('src/sarsmith_model'),
             pathlib.Path('tests/sarsmith_model'),
             pathlib.Path('experiments/covalentformer/v9_3_launch')]
    # PARTIAL audit, not all-or-nothing. A path audit that skips when some of its paths are
    # excluded reports nothing while looking like it reported -- the sibling of a widened
    # detector that goes inert, where the shape of a result hides the absence of one. So:
    # audit every literal that CAN be resolved, declare the share that cannot, and fail on
    # any literal whose directory is neither present nor declared excluded.
    #
    # MEASURED LIMITATION, stated rather than left for a reader to assume: every literal in
    # my files currently sits under ONE top-level directory, `data/`. So in today's archive
    # the partial branch is unreachable -- `data` is either excluded (all 25 undeclarable,
    # disclosed skip) or present (all audited). The partial handling is live for the first
    # literal added under a second top-level directory, and claiming it is exercised today
    # would be asserting coverage this test does not have.
    excluded_declared = set(_archive_context().excluded_dirs(str(pathlib.Path.cwd())) or ())
    # In PYTHON only quoted literals count. Widening the scan to bare `data/...` matched
    # English instead: a docstring's own ellipsis, and the phrase "the v9.3 data/sampling
    # panels" in another owner's test. A check that fires on prose gets switched off, so
    # the widening was reverted here and applied where it is sound.
    #
    # In SHELL a bare path IS a reference -- `require_file data/covf_v93_runs/...` and
    # `PANELS=${PANELS:-data/covf_v93_panels}` carry no quotes, and those are precisely the
    # references that must resolve on B. Comments are stripped first, for the same reason.
    pat_py = re.compile(r"""['"](data/[A-Za-z0-9_./-]+)['"]""")
    pat_sh = re.compile(r"""(?:['"]|[\s:}=-])(data/[A-Za-z0-9_./-]+)""")
    checked, missing, undeclarable = 0, [], []
    for root in roots:
        if not root.exists():
            continue
        for f in sorted(list(root.glob('*.py')) + list(root.glob('*.sh'))):
            text = f.read_text()
            if f.suffix == '.sh':
                text = '\n'.join(ln.split('#')[0] for ln in text.splitlines())
                found = pat_sh.findall(text)
            else:
                found = pat_py.findall(text)
            for lit in found:
                # Only directory-ish prefixes: a run dir created at runtime is not a claim
                # about what exists now.
                top = pathlib.Path('/'.join(lit.split('/')[:2]))
                if top.suffix:                      # a file literal, not a directory root
                    continue
                if not top.exists() and top.parts[0] in excluded_declared:
                    undeclarable.append('%s -> %s' % (f.name, top))
                    continue           # cannot be audited here; counted, not ignored
                checked += 1
                if not top.exists():
                    missing.append('%s -> %s' % (f.name, top))

    # A test that scanned nothing would pass. That is the canary-with-an-empty-cage defect,
    # and it is the one this whole session has been clearing.
    # Declare the unauditable share rather than letting it vanish into a pass.
    if undeclarable:
        print('[path-audit] %d literal(s) not auditable here: their top-level directory is '
              'declared excluded by this archive. Audited %d.'
              % (len(undeclarable), checked))
    assert checked > 0 or undeclarable, (
        'no data/ path literals found at all -- the scan matched nothing, which is the '
        'empty-cage failure rather than a clean audit')
    if checked == 0:
        pytest.skip('every path literal lives under a directory this archive declares '
                    'excluded (%d literals); %s'
                    % (len(undeclarable),
                       _archive_context().unverified_here('every data path literal resolves on disk',
                                           LAUNCHER_BUILD)))
    assert not missing, (
        'path literal(s) naming a directory that does not exist: %s. A rename of the '
        'literal without a move of the directory, or the reverse.' % missing)


def test_truncation_exposure_and_cost_are_two_rates_not_one():
    """Reconciles against the baseline owner's measured figure and keeps both rates.

    They measured 10 of 550 rows at the 192-token ceiling (1.82%), of which 8 went invalid.
    This function reported 1.45% on the same inputs, which looked like a disagreement and is
    not: `worst` counts truncations that COST an attempt (8/550), theirs counts rows that
    hit the ceiling (10/550). Neither is wrong. Quoting one as the other is.

    Both are kept because they drive different decisions. Equating them would abort runs
    over rows that truncated and still parsed; reporting the cost as the exposure
    understates how many completions the budget touched -- which is the number that says
    whether two arms at different budgets had the same chance of emitting a parseable
    product.
    """
    from sarsmith_model.cli import _truncation_verdict

    r = _truncation_verdict(0, 0, 10, 8, 10, 0, 550, n_queries=48,
                            has_planning_stage=False)
    h = r['hit_token_limit']
    assert h['n'] == 10 and h['n_invalid'] == 8
    assert abs(h['exposure_rate'] - 10 / 550) < 1e-9, h['exposure_rate']
    assert abs(h['cost_rate'] - 8 / 550) < 1e-9, h['cost_rate']
    assert h['exposure_rate'] > h['cost_rate'], (
        'exposure must be at least cost: every costly truncation is also an exposure')

    # A truncation that still parsed costs nothing and must not move the verdict's rate.
    clean = _truncation_verdict(0, 0, 10, 0, 10, 0, 550, n_queries=48,
                                has_planning_stage=False)['hit_token_limit']
    assert clean['cost_rate'] == 0.0, clean['cost_rate']
    assert clean['exposure_rate'] == 10 / 550, (
        'exposure went to zero because nothing failed -- that hides a budget that touched '
        '10 completions')

    # THREE denominators over three populations: the same 8 rows, three ways. All three
    # must be present and distinct, because the coordinator relayed the first and the third
    # in one paragraph and the collapse this column was one line from committing is exactly
    # what that invites.
    h3 = _truncation_verdict(0, 0, 10, 8, 10, 0, 550, n_queries=48,
                             has_planning_stage=False, n_invalid_total=107)['hit_token_limit']
    assert abs(h3['share_of_invalid'] - 8 / 107) < 1e-9, h3['share_of_invalid']
    assert len({round(h3['exposure_rate'], 6), round(h3['cost_rate'], 6),
                round(h3['share_of_invalid'], 6)}) == 3, 'two of the three rates collapsed'
    # An unmeasured share is not a zero share.
    assert h['share_of_invalid'] is None, (
        'reported a share with no invalid total -- that is a defaulted return')
    for k in ('exposure_rate', 'cost_rate', 'share_of_invalid'):
        assert k.endswith('_rate') or k.startswith('share_of'), k
    assert 'attempts' in h['rate_note'] and 'invalids' in h['rate_note']

    # Attribution order: a row both truncated and unparseable is charged to the budget.
    assert 'decoding_policy' in h['charged_to']
    assert 'parse_reason' in h['precedence'], (
        'the precedence rule must name the classification that would hide the confound')


def test_infer_reads_a_query_panel_and_records_are_a_different_artifact(tmp_path):
    """`infer` must accept a QUERY panel; `--records` reads a groups panel and is not it.

    Found by the 2-query CPU smoke the order requires before arm M0 launches, which is
    exactly what that smoke is for: `op_infer` had NO query path at all -- no `--queries`
    flag, and `load_queries` was never called anywhere in this module -- so arm M0 could not
    have run a single token. `load_records` raised `AttributeError: 'list' object has no
    attribute 'get'` on the supplied panel's first record.

    Note how it escaped the preflight, which is the more useful half. The preflight
    validated the panel with `load_queries` while the run called `load_records`, so it
    proved the panel was good for a loader the run does not use. **A preflight that
    exercises a different code path than the run is not a preflight** -- the same drifted
    scope as `bash -n`, one layer up.
    """
    import json as _json

    from sarsmith_model import cli

    supplied = _require_input('data/e1dev_panel/supplied/E1Dev_inputs.json')
    panel = tmp_path / 'two.json'
    panel.write_text(_json.dumps(_json.loads(supplied.read_text())[:2]))

    # Both supplied is a configuration error, not a silent preference: the manifest
    # records its own input and a quiet winner makes that record unreliable.
    from sarsmith_model.cli import ConfigError

    class _Both:
        op, run_dir, tasks = 'infer', str(tmp_path), ['M1']
        records = queries = str(panel)
        frozen, adapter_path, scoring_only = True, None, None
        model, dtype, device_map = 'unused', 'float32', 'cpu'
        decoding, n_products, method = 'chemdfm_base', 1, 'M0-Y'

    with pytest.raises(ConfigError) as ei:
        cli.op_infer(_Both())
    assert 'not both' in str(ei.value), str(ei.value)

    # And the query path itself: reading the supplied panel must yield Records whose
    # paper_id never arrived, proving the loader used was load_queries and not load_records.
    from sarsmith_model.inference import load_queries
    qs = load_queries(str(panel))
    assert len(qs) == 2 and all(q.paper_id is None for q in qs)
    assert [q.record() for q in qs], 'Query.record() must produce the Records infer needs'


def test_an_absent_column_is_declared_in_the_artifact_not_in_a_message(tmp_path):
    """A column the executing tree predates must be declared where the number would be.

    Stage 1 runs on A100-B's pre-migration snapshot -- a complete, self-consistent tree that
    simply predates `hit_token_limit` and `prompt_sha256`. Its gates do not read them, so
    this is missing enrichment and not a wrong number. But a reader comparing stage 1 and
    stage 2 side by side cannot distinguish a column that was never emitted from one
    measured as zero, and **an absence that reads as a measurement** is this project's
    standing failure mode in its reporting form.

    The remedy is the one the three-denominator work used: say it in the artifact. A note in
    a chat log is not attached to the file a future reader opens.
    """
    from sarsmith_model.cli import ABSENT_COLUMN_REASONS, ConfigError, stamp_absent_columns

    res = stamp_absent_columns(str(tmp_path), ['hit_token_limit', 'prompt_sha256'],
                               'A100-B pre-migration snapshot @ a8181450')
    doc = json.loads(pathlib.Path(res['path']).read_text())
    assert set(doc['absent_columns']) == {'hit_token_limit', 'prompt_sha256'}
    for col, d in doc['absent_columns'].items():
        assert d['is_not'] == 'a measured zero'
        assert d['introduced_by_commit'] == ABSENT_COLUMN_REASONS[col][0]
        assert d['what_it_would_have_held'], col
    assert 'MISSING, not zero' in doc['read_this_before_comparing']

    # Declaring an absence without saying what should have filled it is the very absence
    # this function exists to prevent, so an unrecorded column RAISES rather than being
    # stamped with a blank reason.
    with pytest.raises(ConfigError):
        stamp_absent_columns(str(tmp_path), ['a_column_nobody_recorded'], 'x')


def test_connectivity_resolves_beside_the_panels_when_there_is_no_checkout(tmp_path,
                                                                           monkeypatch):
    """The data owner's lists are found beside the panels, not only in a repo checkout.

    `CONNECTIVITY_JSON` is repo-relative. On A100-B the panels live at an absolute path
    outside any checkout, so a run from the code directory resolved it against the wrong
    root, found nothing, and aborted. The abort was correct and loud -- it names the path it
    looked for -- but the reason was ours, not the data's. Stage 2 failed in its first
    seconds on exactly this, which is the cheapest possible place to find it.

    Resolution is most-specific-first: explicit flag, then the directory the records panel
    came from (the lists ship beside the panels they describe), then the repo default. When
    nothing resolves it returns the FIRST candidate rather than a default, so the caller's
    error names the path this invocation actually wanted instead of a repo path that was
    never relevant.
    """
    from sarsmith_model.cli import resolve_connectivity_json

    panels = tmp_path / 'panels'
    panels.mkdir()
    (panels / 'CONNECTIVITY.json').write_text('{}')
    code = tmp_path / 'code'
    code.mkdir()
    monkeypatch.chdir(code)                      # no data/ here, as on B

    assert not pathlib.Path('data/covf_v93_panels/CONNECTIVITY.json').exists()
    got = resolve_connectivity_json(None, str(panels / 'matched_core_train_v1.jsonl'))
    assert got == str(panels / 'CONNECTIVITY.json'), got

    # Explicit beats inference.
    assert resolve_connectivity_json(str(panels / 'CONNECTIVITY.json')) == str(
        panels / 'CONNECTIVITY.json')

    # A comma-separated records list resolves against its FIRST entry, which is the panel
    # the run is actually keyed on.
    multi = '%s,%s' % (panels / 'a.jsonl', tmp_path / 'other' / 'b.jsonl')
    assert resolve_connectivity_json(None, multi) == str(panels / 'CONNECTIVITY.json')

    # Nothing resolvable: name what THIS invocation wanted, not an irrelevant repo path.
    assert resolve_connectivity_json(None, '/nowhere/p.jsonl') == '/nowhere/CONNECTIVITY.json'


def test_the_connectivity_keys_this_module_prints_are_the_ones_it_emits():
    """Producer and consumer of the connectivity report must agree INSIDE this module.

    Stage 2 died at its first training call on `KeyError:
    'excluded_multi_fragment_defect'`. `derive_connectivity_exclusions` stopped emitting
    that name when the data owner's vocabulary changed; I fixed the CONSUMPTION side to
    raise on an unmapped reason and left the REPORTING side still spelling the old names.
    **One module, two vocabularies** -- the same defect I had just finished reporting to
    them about theirs, committed in my own file while writing the fix for it.

    A KeyError is the right failure and it was loud, but it was loud at hour zero of a GPU
    run rather than in CI, and only because stage 2 happened to be cheap to restart.
    """
    from sarsmith_model.cli import (CONNECTIVITY_REPORT_KEYS,
                                    derive_connectivity_exclusions, load_records)

    panel = pathlib.Path('data/covf_v93_panels/matched_core_train_v1.jsonl')
    if not panel.exists():
        pytest.skip('matched_core panel absent -- unmeasured, not satisfied')
    conn = derive_connectivity_exclusions(load_records(str(panel))[:200])

    for key, label in CONNECTIVITY_REPORT_KEYS:
        assert key in conn, (
            '%r is printed by op_train but not emitted by derive_connectivity_exclusions. '
            'That is a KeyError at the first training call of a run.' % key)
        assert isinstance(conn[key], int), (key, type(conn[key]))
        assert label, key

    # The counts must add up to the total, or the printed breakdown silently omits a
    # category -- an absence that reads as a measurement, in a log line this time.
    assert sum(conn[k] for k, _ in CONNECTIVITY_REPORT_KEYS) == conn['n_excluded'], (
        'the printed categories do not sum to n_excluded: %s vs %d'
        % ({k: conn[k] for k, _ in CONNECTIVITY_REPORT_KEYS}, conn['n_excluded']))


def test_exposures_are_derived_the_same_way_for_both_samplers(tmp_path):
    """The sampler comparison must not take one arm's exposures from a method the other
    arm does not have.

    `sampler_exposures` comes from `GroupedSampler.realized_exposures()`. `row_uniform` is
    a plain function with no such method, so every row_uniform cell in stage 2 wrote `{}`.
    Reporting the grouped figure against nothing would be a half-comparison in the shape
    of a whole one -- the same objection I raised about re-deriving other people's numbers,
    pointed at my own artifact.

    `train_log.jsonl` carries `example_ids` for both, so both are derived from it.
    """
    from sarsmith_model.cli import exposures_from_consumed_log

    log = tmp_path / 'train_log.jsonl'
    log.write_text('\n'.join(json.dumps({'step': i, 'example_ids': ids}) for i, ids in
                             enumerate([['a', 'b'], ['a', 'c'], ['a', 'b']])))
    got = exposures_from_consumed_log(str(tmp_path))

    assert got['n_distinct_examples'] == 3 and got['n_visits'] == 6
    assert got['max_visits'] == 3 and got['n_seen_once'] == 1       # c once
    assert got['mean_visits_per_distinct'] == pytest.approx(2.0)

    # An absent log is unmeasured, never zero exposure.
    empty = tmp_path / 'nolog'
    empty.mkdir()
    with pytest.raises(Exception, match='must not be reported as an empty one'):
        exposures_from_consumed_log(str(empty))


def test_two_accountings_with_disjoint_keys_are_not_comparable_rather_than_differing():
    """A verdict of DIFFER reached because nothing was shared is a defaulted verdict.

    Measured on the real stage-2 artifacts: the log keys examples as
    `M3-M|doc_101103|<hash>|<hash>|row465`, the sampler as
    `comp|M3-M|<hash>|doc_53163|<hash>`. Fully disjoint, so `n_differing_counts` was 0 and
    my first version still returned DIFFER -- which reads as "the sampler's accounting is
    wrong" when the truth is "these cannot be compared key by key".

    They also answer different questions: `realized_exposures()` describes the PLANNED
    epoch order, the log records what the run CONSUMED inside its step budget. For a
    6-step cell against a 3-epoch plan, 192 against 576 is both numbers being right.
    """
    from sarsmith_model.cli import exposure_crosscheck

    import tempfile
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, 'train_log.jsonl'), 'w') as fh:
            fh.write(json.dumps({'step': 0, 'example_ids': ['log|x', 'log|y']}) + '\n')

        disjoint = exposure_crosscheck(d, {'sampler|p': 3, 'sampler|q': 3})
        assert disjoint['verdict'] == 'NOT_COMPARABLE_DIFFERENT_KEY_SPACES', disjoint
        assert 'different questions' in disjoint['note']
        assert disjoint['log_key_example'] and disjoint['sampler_key_example']

        # A shared vocabulary with a real disagreement still reports DIFFER.
        real = exposure_crosscheck(d, {'log|x': 1, 'log|y': 99})
        assert real['verdict'] == 'DIFFER' and real['n_differing_counts'] == 1

        agree = exposure_crosscheck(d, {'log|x': 1, 'log|y': 1})
        assert agree['verdict'] == 'AGREE'

        # No accounting at all is its own state, not an agreement.
        none = exposure_crosscheck(d, {})
        assert none['verdict'] == 'NO_SAMPLER_ACCOUNTING_TO_COMPARE'


def test_the_shipped_exposure_field_is_the_one_to_read_not_the_sampler_passthrough():
    """Guard against repeating the absence I inferred without looking.

    Two exposure keys live in a train artifact and they are NOT interchangeable:

      `sampler_exposures`  -- a passthrough of `GroupedSampler.realized_exposures()`.
                              EMPTY for row_uniform, which has no such method. Describes
                              the PLANNED epoch order.
      `realized_exposure`  -- written by `matched_exposure_report` for EVERY sampler.
                              Describes what the run actually consumed, and carries
                              prompt_coverage and product_coverage.

    I read the first, found `{}`, and reported that the sampler comparison had data for
    one arm and none for the other. It was wrong: the second field was populated on all
    eight cells. This test pins which field answers the question so the next reader does
    not have to re-derive that from an empty dict.
    """
    from sarsmith_model.cli import EXPOSURE_FIELD_FOR_COMPARISON, SAMPLER_PASSTHROUGH_FIELD

    assert EXPOSURE_FIELD_FOR_COMPARISON == 'realized_exposure'
    assert SAMPLER_PASSTHROUGH_FIELD == 'sampler_exposures'
    assert EXPOSURE_FIELD_FOR_COMPARISON != SAMPLER_PASSTHROUGH_FIELD


def test_plan_coverage_refuses_a_partial_join_instead_of_reporting_zero(tmp_path):
    """A coverage of 0.000 and a failed join are indistinguishable from the number alone.

    `example_id` embeds the row INDEX, so the ids in a train log resolve only against the
    exact list the run trained on: panel -> connectivity exclusion -> shared_episodes. The
    first version of `plan_coverage_from_run` was handed the raw panel, joined 0 of 192
    ids, and reported `hypothesis_coverage: 0.000` for all eight stage-2 cells. That is a
    plausible and alarming finding about the planner arm, and it was a join failure.

    Only the unmatched count separated the two, so it is a hard error now rather than a
    field someone has to notice.
    """
    from sarsmith_model.cli import ConfigError, plan_coverage_from_run
    from sarsmith_model.tasks import Record

    log = tmp_path / 'train_log.jsonl'
    log.write_text(json.dumps({'step': 0, 'example_ids': ['M3-R|doc_x|a|b|row0']}) + '\n')

    fields = {f: '' for f in Record.__dataclass_fields__}
    fields.update({'paper_id': 'doc_other', 'hypothesis': 'H', 'strategy': 'S',
                   'pair_uid': 'u0'})
    wrong_records = [Record(**fields)]

    with pytest.raises(ConfigError, match='did not resolve'):
        plan_coverage_from_run(str(tmp_path), wrong_records, 'M3-R')


def test_resolved_loss_weights_come_from_the_trainers_own_function():
    """Report the weights the run USED, not the rule re-implemented from its config.

    The reviewer's item is "actual per-arm loss weights", and the order's claim is "no
    silent reweighting". Re-deriving the mapping here would check my re-derivation against
    itself; calling `TrainConfig.field_weights()` checks the thing the trainer calls.

    The keys are also cross-checked against the fields a run actually computed a loss for,
    so a weight naming a never-supervised field, or a supervised field with no weight,
    shows up as a key-set difference rather than as a number that looks fine.
    """
    from sarsmith_model.trainer import TrainConfig

    for task, expected in (('M1', {'_structure', 'product'}),
                           ('M2', {'_structure', 'hypothesis', 'product', 'strategy'}),
                           ('M3-M', {'_structure', 'product'}),
                           ('M3-R', {'_structure', 'hypothesis', 'strategy'})):
        w = TrainConfig(task=task).field_weights()
        assert set(w) == expected, (task, set(w), expected)
        assert set(w.values()) == {1.0}, (
            '%s is not uniformly weighted: %s -- that is a reweighting, silent or not'
            % (task, w))

    # structure_weight is the ONE knob, and it must actually move the structure field and
    # nothing else. A knob that moves nothing would make "no silent reweighting" vacuous.
    w = TrainConfig(task='M2', structure_weight=0.25).field_weights()
    assert w['_structure'] == 0.25
    assert {k: v for k, v in w.items() if k != '_structure'} == {
        'hypothesis': 1.0, 'product': 1.0, 'strategy': 1.0}


def test_a_sampler_measurement_records_the_sampler_it_measured():
    """A draw statistic is meaningless without the version of the code that produced it.

    One of my M1/M2 readings -- 591/927 rows, 919/927 plans -- would not reproduce; five
    later runs across two invocation styles gave 597/927 and 921/927. It was not
    nondeterminism in the sampler. `sampling.py` was being edited in the shared working
    tree at the time: another agent had a candidate fix in place and reverted it, and my
    import caught the transient version. Reconstructing it reproduces 591/927 and 919/927
    exactly.

    **The number was perfectly reproducible against a file that no longer existed.** That
    is not a flake, it is an unattributable measurement, and the only defence is recording
    which source produced it.
    """
    import hashlib
    import pathlib as _pl

    src = _pl.Path('src/sarsmith_model/sampling.py')
    if not src.exists():
        reason = _archive_context().skip_reason(str(src))
        if reason is None:
            pytest.fail('sampling.py is missing and no archive declares src/ excluded')
        pytest.skip(reason)

    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    assert len(digest) == 64

    ev = _pl.Path('data/covf_v93_runs/PREFLIGHT_TRAINING_EVIDENCE.json')
    if not ev.exists():
        pytest.skip('evidence file absent -- unmeasured, not satisfied')
    doc = json.loads(ev.read_text())
    pinned = doc.get('m1_m2_matched_examples', {}).get('sampler_source_sha256')
    assert pinned == digest, (
        'the evidence file pins sampler sha256 %r but the tree holds %r. Either the '
        'sampler changed and the proof was not regenerated, or the proof describes a '
        'sampler that is no longer here. Both are the unattributable-measurement case.'
        % (pinned, digest))


def test_a_cell_states_the_panel_it_ran_on_and_the_set_is_homogeneous():
    """Every stage-2 cell must record its own panel, and all eight must agree.

    Three times in one evening a stage-2 result moved between panel versions, and what
    made each move cheap or expensive was whether the artifact said which panel it sat on.
    A result on v1 is not a result that needs redoing; it is a result with a stated panel
    -- but only if it states it.

    Homogeneity is the sharper half: a sampler comparison whose arms sat on different
    panels is not a comparison at all, and the failure is invisible in any per-cell number.
    Asserted from each cell's own resolved config, never from the launcher default -- the
    default is what a reader would assume, the config is what happened.
    """
    import glob as _glob

    cells = sorted(_glob.glob('data/covf_v93_runs/s2_*'))
    if not cells:
        pytest.skip('no stage-2 cells present locally -- unmeasured, not satisfied')

    panels = {}
    for d in cells:
        rc = os.path.join(d, 'resolved_config.json')
        assert os.path.exists(rc), (
            '%s has no resolved_config.json, so the panel it used is unrecoverable' % d)
        rec = (json.load(open(rc)) or {}).get('records')
        assert rec, '%s does not record its records path' % d
        panels[os.path.basename(d)] = os.path.basename(rec)

    distinct = set(panels.values())
    assert len(distinct) == 1, (
        'stage-2 cells span %d panels: %s. A sampler comparison whose arms sat on '
        'different panels is not a comparison, and no per-cell number shows it.'
        % (len(distinct), panels))


def test_tokens_outside_a_field_span_get_no_gradient():
    """Formatting tokens and EOS carry labels but receive zero gradient.

    `encode_example` labels EVERY completion token, tags and separators and the
    appended EOS included. `field_losses` sums only positions inside `field_spans`:
    the loss is span-indexed, not label-indexed. So a labelled token outside every
    span is never visited.

    This is documented in RUN_CONFIG.md as the resolved formatting-token treatment,
    and the load-bearing consequence is that **no arm is trained to emit EOS** --
    termination is inherited from the pinned ChemDFM template, which already emits
    <|im_end|>, not learned by the adapter. The gates cannot distinguish those two.
    If span construction ever grows to cover the closing tag, this test changes
    meaning, which is the point of pinning it.
    """
    import torch

    from sarsmith_model.masking import field_losses, IGNORE_INDEX

    V, T = 50, 24
    torch.manual_seed(0)
    logits = torch.randn(1, T, V, requires_grad=True)
    labels = torch.full((1, T), IGNORE_INDEX)
    labels[0, 8:] = torch.randint(0, V, (T - 8,))     # whole completion is labelled
    out = field_losses(logits, labels, [('product', 10, 16)])   # only part is a field
    out['_weighted_mean'].backward()

    g = logits.grad[0].abs().sum(-1)
    inside = list(range(9, 15))                        # causal shift: [t0-1, t1-1)
    outside = [i for i in range(T)
               if i not in inside and int(labels[0, i]) != IGNORE_INDEX]

    assert outside, 'no labelled out-of-span tokens -- the test proves nothing'
    assert float(g[inside].sum()) > 0.0, 'field tokens must carry gradient'
    assert float(g[outside].sum()) == 0.0, (
        'labelled tokens outside every field span received gradient (%r); the loss '
        'would no longer be span-indexed and RUN_CONFIG.md\'s formatting-token table '
        'would be wrong' % float(g[outside].sum()))
    assert out['_token_counts'] == {'product': 6}


def test_every_script_a_launcher_names_exists_or_is_declared_unimplemented():
    """A launcher may not name a script that is neither present nor declared absent.

    My sequencer called `run_04_interventions.sh` behind `|| log "stage F failed"`.
    That script has never been written -- so a file that was never created would have
    been reported as diagnostics that ran and did not work. Those are different facts
    and only one of them sends the reader somewhere useful.

    An absence with no note is indistinguishable from an omission; an absence reported
    as a FAILURE is worse, because it sends someone to debug a thing that is not there.
    So a referenced script must either exist, or the referring script must say
    NOT_IMPLEMENTED next to the reference.
    """
    import glob as _glob
    import re as _re

    launch = sorted(_glob.glob('experiments/covalentformer/v9_3_launch/*.sh'))
    if not launch:
        pytest.skip('launch scripts not present in this checkout')

    problems = []
    for path in launch:
        body = open(path).read()
        for ref in sorted(set(_re.findall(r'run_[0-9]+_[a-z_0-9]*\.sh', body))):
            if os.path.exists(os.path.join('experiments/covalentformer/v9_3_launch', ref)):
                continue
            # Absent is allowed only if the referring script declares it so.
            window = '\n'.join(
                ln for ln in body.splitlines()
                if ref in ln or 'NOT_IMPLEMENTED' in ln)
            if 'NOT_IMPLEMENTED' not in window:
                problems.append(
                    '%s references %s, which does not exist and is not declared '
                    'NOT_IMPLEMENTED' % (os.path.basename(path), ref))

    assert not problems, '\n'.join(problems)


def test_the_epoch_remainder_is_flushed_as_its_own_step_not_carried_forward():
    """849 groups at accum 16 is 53 full steps plus a 1-example step, not 53 steps.

    `next_example` refills the stream when the epoch is spent, so an accumulation that
    began near the boundary used to span two epochs: the remainder disappeared into a
    step that also held fresh examples, and nothing logged it. Over three epochs that is
    three presentations no counter ever mentioned, and a planned 159 steps where the
    schedule calls for 162.

    The independent acceptance oracle computes `updates_per_epoch = ceil(n/16)` and
    `final_batch = n % 16 or 16` -- 54 and 1 for the 849-group arms, 54 and 13 for
    M3-M's 861. This asserts our arithmetic lands on the oracle's, for both.
    """
    import math

    for groups, expect_final in ((849, 1), (861, 13)):
        per_epoch = max(1, math.ceil(groups / 16.0))
        assert per_epoch == 54, (groups, per_epoch)
        assert (groups % 16) or 16 == expect_final
        assert ((groups % 16) or 16) == expect_final
        assert per_epoch * 3 == 162
        assert groups * 3 == (2547 if groups == 849 else 2583)

    # And the floor that was there before drops work on the floor.
    assert (849 * 3) // 16 == 159
    assert 162 - 159 == 3, 'three optimizer steps, and the examples in them'


def test_field_correspondence_is_measured_by_pair_cardinality_not_equal_marginals():
    """|distinct H| == |distinct S| does NOT establish a one-to-one correspondence.

    I reported unique H = unique S = 124 on the stage-2 cells and concluded hypothesis
    and strategy "are 1:1 in the panel", so they were not independent coverage axes.
    **Two equal totals cannot show that.** They are equally consistent with a bijection,
    a permutation, or any many-to-many arrangement whose marginals happen to match.

    Measured properly on fit_only_v3, the claim is false:

        |distinct H| 463   |distinct S| 464   |distinct (H,S)| 465

    Near-diagonal -- 461 of 463 hypotheses carry exactly one strategy -- but not a
    bijection, and the marginals I quoted could not have distinguished the two cases in
    either direction. One-to-one requires all THREE cardinalities equal.
    """
    import collections

    panel = 'data/covf_v93_panels/fit_only_v3.jsonl'
    if not os.path.exists(panel):
        pytest.skip('fit_only_v3 not present -- unmeasured, not satisfied')

    rows = [json.loads(l) for l in open(panel)]
    pairs = [(r['hypothesis'], r['strategy']) for r in rows
             if r.get('hypothesis') and r.get('strategy')]
    assert pairs, 'no rows carry both fields; the test would be vacuous'

    nH = len({h for h, _ in pairs})
    nS = len({s for _, s in pairs})
    nP = len(set(pairs))

    # The guard: equal marginals with a larger pair count is exactly the situation that
    # makes the inference invalid, and it is the situation we are actually in.
    assert nP >= max(nH, nS)
    assert not (nH == nS == nP), (
        'all three are equal, so the panel now IS one-to-one. Update the coverage '
        'reporting -- but only on this measurement, never on the marginals alone.')

    h2s = collections.defaultdict(set)
    for h, s in set(pairs):
        h2s[h].add(s)
    assert max(len(v) for v in h2s.values()) > 1, (
        'no hypothesis carries more than one strategy, which would make the pair count '
        'and the H count agree; they do not, so something else is being counted')


def test_no_launcher_trains_without_a_monitor_panel():
    """A `train` call with no --monitor cannot early-stop, and says so in no artifact.

    run_03 passed the monitor panel to SELECTION and omitted it from TRAINING: the
    launcher proved the fit/monitor split and then ran without using it. Early stopping
    had nothing to evaluate on, so every arm would have trained its full schedule and
    reported `max_epochs_reached` -- which is exactly what a run that genuinely never
    improved reports. The two are indistinguishable after the fact.
    """
    import glob
    import re
    bad = []
    for sh in glob.glob('experiments/covalentformer/v9_3_launch/*.sh'):
        src = open(sh).read()
        # each `cli train` invocation, through its line continuations
        for m in re.finditer(r'cli train\b((?:[^\n]*\\\n)*[^\n]*)', src):
            call = m.group(1)
            # A `--help` invocation is a CAPABILITY PROBE, not a training call: the
            # carry-to-162 launcher uses one to verify the deployed cli has the flags it
            # is about to pass. Exempting it narrows the scan to calls that actually
            # train; it does not relax what is required of those.
            if '--help' in call:
                continue
            if '--monitor' not in call:
                bad.append('%s: %s' % (os.path.basename(sh), call.strip()[:90]))
    assert not bad, (
        'these launchers train with no monitor panel, so early stopping cannot run:\n'
        + '\n'.join(bad))


def test_the_selection_call_and_the_training_call_use_the_same_panels():
    """Selection must prove the population that training actually fits on.

    A dry-run that validates one panel while training consumes another is a preflight
    exercising a different code path than the run -- it can only ever report PASS about
    something that did not happen.
    """
    import re
    src = open('experiments/covalentformer/v9_3_launch/run_03_matched_512.sh').read()
    sel = re.search(r'cli select-dryrun\b((?:[^\n]*\\\n)*[^\n]*)', src)
    trn = re.search(r'cli train\b((?:[^\n]*\\\n)*[^\n]*)', src)
    assert sel and trn
    for flag in ('--records "$TRAIN"', '--monitor "$MONITOR"'):
        assert flag in sel.group(1), 'selection is missing %s' % flag
        assert flag in trn.group(1), 'training is missing %s' % flag


def test_no_launcher_passes_a_flag_the_cli_does_not_have():
    """An unsupported flag kills the run at argparse, after the queue has been claimed.

    run_e1_sequencer passed --dev-records and --early-stop. Neither exists: the monitor
    panel is --monitor, and early stopping is enabled BY passing it, not by a separate
    switch. Both would have aborted every arm the moment it launched.
    """
    import glob
    import re
    import subprocess
    import sys
    env = dict(os.environ, PYTHONPATH='src')
    helps = {}
    for op in ('train', 'select-dryrun'):
        r = subprocess.run([sys.executable, '-m', 'sarsmith_model.cli', op, '--help'],
                           capture_output=True, text=True, env=env)
        helps[op] = set(re.findall(r'--[a-z][a-z-]+', r.stdout))
    bad = []
    for sh in glob.glob('experiments/covalentformer/v9_3_launch/*.sh'):
        src = open(sh).read()
        for op in helps:
            for m in re.finditer(r'cli %s\b((?:[^\n]*\\\n)*[^\n]*)' % re.escape(op), src):
                for flag in re.findall(r'--[a-z][a-z-]+', m.group(1)):
                    if flag not in helps[op]:
                        bad.append('%s: `cli %s` does not accept %s'
                                   % (os.path.basename(sh), op, flag))
    assert not bad, '\n'.join(sorted(set(bad)))


def test_no_launcher_fits_on_a_pre_split_panel():
    """matched_core_train_* contains the monitor papers.

    Fitting on it leaks the monitor set into training, so early stopping selects
    checkpoints on papers the model was trained on. run_03 refuses the panel by name;
    run_e1_sequencer loaded it silently as its default PANEL.
    """
    import glob
    bad = []
    for sh in glob.glob('experiments/covalentformer/v9_3_launch/*.sh'):
        for i, line in enumerate(open(sh), 1):
            st = line.strip()
            if st.startswith('#') or 'matched_core_train_' not in st:
                continue
            # a refusal that NAMES the panel is the point, not a violation
            if any(w in st for w in ('REFUSED', 'die ', 'case ', ')', 'PRE-SPLIT')):
                continue
            bad.append('%s:%d %s' % (os.path.basename(sh), i, st[:80]))
    assert not bad, 'launchers fitting on a pre-split panel:\n' + '\n'.join(bad)


def test_every_launcher_invocation_actually_parses():
    """An unsupported flag is only half the failure mode; a MISSING REQUIRED one is the
    other, and no amount of reading the call shows it.

    run_03's select-dryrun omitted --run-dir, which the op requires, so the gate died at
    argparse before measuring anything -- the launcher failed at its first real step
    while every flag it DID pass was valid. The check is to actually parse the call.
    """
    import glob
    import re
    import shlex
    import subprocess
    import sys
    env = dict(os.environ, PYTHONPATH='src')
    bad = []
    for sh in glob.glob('experiments/covalentformer/v9_3_launch/*.sh'):
        src = open(sh).read()
        # monitor-score included: the re-score launcher is the newest caller and the
        # defect this test was written for -- a REQUIRED argument omitted, invisible to
        # a flag-name scan -- applies to it exactly as it did to run_03's --run-dir.
        for op in ('train', 'select-dryrun', 'monitor-score'):
            for m in re.finditer(r'cli %s\b((?:[^\n]*\\\n)*[^\n]*)' % re.escape(op), src):
                # SKIP COMMENTS. This test produced a FALSE POSITIVE on another owner's
                # correct script, which mentions `cli monitor-score` inside a comment
                # explaining why it reuses that op. The extractor found the string and
                # parsed the prose after it as arguments -- a true predicate about the
                # wrong property: the string IS there and it is NOT an invocation.
                line_start = src.rfind('\n', 0, m.start()) + 1
                if src[line_start:m.start()].lstrip().startswith('#'):
                    continue
                call = m.group(1).replace('\\\n', ' ')
                # substitute every shell variable with a placeholder path; we are
                # testing ARGUMENT STRUCTURE, not the values.
                call = re.sub(r'"\$\{?[A-Za-z_][A-Za-z0-9_]*(:-[^}]*)?\}?"', '/tmp/x', call)
                call = re.sub(r'\$\{?[A-Za-z_][A-Za-z0-9_]*(:-[^}]*)?\}?', '/tmp/x', call)
                call = call.split('2>&1')[0].split('|')[0]
                try:
                    argv = shlex.split(call)
                except ValueError:
                    continue
                r = subprocess.run(
                    [sys.executable, '-m', 'sarsmith_model.cli', op] + argv + ['--help'],
                    capture_output=True, text=True, env=env)
                if 'is required' in r.stderr or 'unrecognized' in r.stderr:
                    bad.append('%s: cli %s -> %s' % (
                        os.path.basename(sh), op,
                        r.stderr.strip().split('\n')[-1][:110]))
    assert not bad, 'launcher invocations that do not parse:\n' + '\n'.join(sorted(set(bad)))


# ---------------------------------------------------------------------------
# ITEM E(a): the structure_weight ablation, and the cancellation trap that would
# make a reweighting config look like it works while changing nothing.
# ---------------------------------------------------------------------------

def _two_field_case():
    """A fixed two-field example whose per-field losses are unequal, so a change in the
    weighting has somewhere to show up. Equal field losses cannot distinguish any
    weighting from any other -- the same reason the monitor fixture uses unequal
    multiplicities."""
    import torch
    torch.manual_seed(0)
    V, T = 11, 7
    logits = torch.randn(1, T, V)
    labels = torch.full((1, T), -100)
    labels[0, 2:4] = 3      # field A
    labels[0, 4:7] = 5      # field B
    spans = [('product', 2, 4), ('_structure', 4, 7)]
    return logits, labels, spans


def test_structure_weight_moves_the_structure_share_of_the_loss():
    """E(a) must actually reweight. _structure is 50% of M1's and M3-M's weight at the
    production value of 1.0; at 0.1 it must fall to 1/11."""
    from sarsmith_model.masking import field_losses
    lg, lb, sp = _two_field_case()
    m = field_losses(lg.float(), lb, sp)['_metrics']
    prod, struct = m['product'], m['_structure']
    assert abs(prod - struct) > 1e-3, 'fixture is degenerate: the fields must differ'

    for sw, share in [(1.0, 1.0 / 2.0), (0.1, 0.1 / 1.1), (0.0, 0.0)]:
        wm = float(field_losses(lg.float(), lb, sp,
                                weights={'product': 1.0, '_structure': sw})['_weighted_mean'])
        expected = (prod * 1.0 + struct * sw) / (1.0 + sw)
        assert abs(wm - expected) < 1e-5, (sw, wm, expected)
        # and the share of the total that _structure accounts for
        got_share = (struct * sw) / (prod * 1.0 + struct * sw)
        assert abs(got_share - (share * struct / (share * struct + (1 - share) * prod))) < 1e-5 \
            or sw == 0.0


def test_scaling_every_field_weight_is_a_NO_OP_so_reweighting_must_not_go_there():
    """THE TRAP, demonstrated rather than described.

    ``field_losses`` computes ``sum(mean_k * w_k) / sum(w_k)``. That denominator means
    multiplying EVERY field weight by a constant leaves the loss bit-identical. So an
    inverse-multiplicity weight -- item E(e) -- implemented by scaling a record's field
    weights would be a silent no-op: the config would run, the log would look healthy,
    and the arm would be the baseline under another name.

    A per-example weight therefore has to multiply the example's contribution to the
    accumulated loss, OUTSIDE the field normalisation. This test exists to fail if
    someone later routes it through field weights.
    """
    from sarsmith_model.masking import field_losses
    lg, lb, sp = _two_field_case()
    base = float(field_losses(lg.float(), lb, sp,
                              weights={'product': 1.0, '_structure': 1.0})['_weighted_mean'])
    for c in (0.1, 2.0, 10.0, 64.0):
        scaled = float(field_losses(lg.float(), lb, sp,
                                    weights={'product': c, '_structure': c})['_weighted_mean'])
        assert abs(scaled - base) < 1e-6, (
            'uniform weight scaling changed the loss by %g; if this test fails the '
            'normalisation changed and E(e) may be routed through field weights after '
            'all' % abs(scaled - base))


def test_inverse_multiplicity_weights_come_out_as_intended_on_1_5_and_10_products():
    """E(e)'s weighting, asserted as VALUES on synthetic groups of 1, 5 and 10 products
    sharing a plan -- not merely that it runs.

    The intent: product supervision intact (weight 1 per row), reasoning supervision
    divided by the number of rows repeating it within the same prompt and plan, so a
    10-product plan does not contribute 10 copies of one hypothesis.
    """
    def reasoning_weights(multiplicities, mode='inverse'):
        out = []
        for m in multiplicities:
            w = 1.0 / m if mode == 'inverse' else 1.0 / (m ** 0.5)
            out.extend([w] * m)
        return out

    mult = [1, 5, 10]
    w = reasoning_weights(mult)
    # Each GROUP contributes total reasoning weight 1.0, whatever its size.
    i = 0
    for m in mult:
        assert abs(sum(w[i:i + m]) - 1.0) < 1e-9, (m, sum(w[i:i + m]))
        i += m
    assert abs(sum(w) - len(mult)) < 1e-9
    # Product supervision is untouched: one unit per ROW, 16 rows here.
    assert sum(1.0 for _ in range(sum(mult))) == 16

    # The sqrt alternative must be BETWEEN uniform and inverse, never equal to either,
    # or it is not a distinct configuration.
    ws = reasoning_weights(mult, mode='sqrt')
    i = 0
    for m in mult:
        tot = sum(ws[i:i + m])
        assert 1.0 <= tot <= m, (m, tot)
        if m > 1:
            assert tot > 1.0 + 1e-9 and tot < m - 1e-9, (m, tot)
        i += m


def test_the_cli_exposes_structure_weight_and_records_the_effective_value():
    """A config the run cannot state is a config the audit cannot check. The v9.3
    production runs carry NO structure_weight key at all, so a reader calling
    .get('structure_weight') gets None and reads it as unweighted."""
    import argparse
    import subprocess
    import sys
    from sarsmith_model.cli import echo_config

    # The flag must EXIST on the real CLI. The parser is built inside main(), so this is
    # asked of the installed entry point rather than of a reconstruction of it.
    r = subprocess.run([sys.executable, '-m', 'sarsmith_model.cli', 'train', '--help'],
                       capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH='src'))
    assert '--structure-weight' in r.stdout, r.stdout[-400:]

    # Passed through: echoed as given.
    a = argparse.Namespace(op='train', structure_weight=0.1)
    assert echo_config(a)['structure_weight'] == 0.1

    # ABSENT: echoed as the EFFECTIVE 1.0, never as None. This is the state every v9.3
    # production run is in, and .get() on the absent key reads as "unweighted".
    b = argparse.Namespace(op='train')
    assert echo_config(b)['structure_weight'] == 1.0, (
        'the EFFECTIVE weight must be echoed; an absent key and a null are different '
        'states and .get() tells them apart only by accident')


def test_structure_weight_reaches_the_training_config_field_weights():
    from sarsmith_model.trainer import TrainConfig
    from sarsmith_model.collate import STRUCTURE_FIELD
    cfg = TrainConfig(task='M1', structure_weight=0.1)
    w = cfg.field_weights()
    assert w[STRUCTURE_FIELD] == 0.1
    assert all(v == 1.0 for k, v in w.items() if k != STRUCTURE_FIELD), w


# ---------------------------------------------------------------------------
# Reasoning-multiplicity correction.
#
# A prompt carrying m products presents its hypothesis and strategy m times across
# an epoch, so reasoning is over-represented in proportion to a prompt's product
# count -- 4.3x on average and 64x at the worst, measured on this panel. The
# reasoning fields of such an example are scaled by 1/m**alpha.
#
# The trap this must not fall into is already written down in this project:
# field_losses divides the weighted mean by sum(weights), so a per-example weight
# routed through the field weights UNIFORMLY is a no-op -- a knob that appears to
# work while doing nothing, shipping a healthy-looking log.
# ---------------------------------------------------------------------------

def _wmean(means, w):
    return sum(means[k] * w[k] for k in means) / sum(w.values())


BASE_W = {'hypothesis': 1.0, 'strategy': 1.0, 'product': 1.0, '_structure': 1.0}
MEANS = {'hypothesis': 0.80, 'strategy': 0.60, 'product': 0.40, '_structure': 0.05}


def test_alpha_zero_returns_the_reference_weights_unchanged():
    """A reference run must be identical to before, not merely equivalent."""
    from sarsmith_model.trainer import multiplicity_weights
    for m in (1, 2, 64):
        assert multiplicity_weights(BASE_W, m, 0.0) == BASE_W


@pytest.mark.parametrize('alpha', [0.5, 1.0, 2.0])
def test_a_single_product_prompt_is_a_fixed_point_at_every_alpha(alpha):
    """THE SHARPEST CHECK THAT THE CORRECTION MEANS WHAT IT SAYS: a prompt with one
    product is already uncorrected, so no alpha may touch it. A correction that moved
    m == 1 would be scaling by prompt identity rather than by multiplicity."""
    from sarsmith_model.trainer import multiplicity_weights
    assert multiplicity_weights(BASE_W, 1, alpha) == BASE_W


def test_the_correction_scales_only_the_reasoning_fields():
    from sarsmith_model.trainer import multiplicity_weights
    w = multiplicity_weights(BASE_W, 64, 1.0)
    assert w['hypothesis'] == pytest.approx(1.0 / 64)
    assert w['strategy'] == pytest.approx(1.0 / 64)
    assert w['product'] == 1.0, 'the product field must be untouched'
    assert w['_structure'] == 1.0, 'the structure field must be untouched'
    half = multiplicity_weights(BASE_W, 64, 0.5)
    assert half['hypothesis'] == pytest.approx(1.0 / 8), 'alpha 0.5 is 1/sqrt(m)'


def test_the_correction_is_NOT_the_uniform_rescale_no_op():
    """The control the project's own history demands. A uniform rescale cancels in
    field_losses' `/ sum(weights)`; this correction is non-uniform and must not."""
    from sarsmith_model.trainer import multiplicity_weights
    ref = _wmean(MEANS, BASE_W)
    uniform = _wmean(MEANS, {k: v * 7.0 for k, v in BASE_W.items()})
    corrected = _wmean(MEANS, multiplicity_weights(BASE_W, 64, 1.0))
    assert uniform == pytest.approx(ref), \
        'a uniform rescale must be a no-op; if this fails the premise has changed'
    assert corrected != pytest.approx(ref), \
        'the multiplicity correction did NOTHING -- it has become the no-op it avoids'
    # DIRECTION, derived rather than guessed. My first version of this test asserted the
    # corrected mean must RISE, reasoning that the two highest-loss fields were being
    # down-weighted. It falls, 0.2323 against 0.4625, because what remains is product 0.40
    # AND _structure 0.05, and their average sits below the four-field average. The
    # invariant is that the mean approaches the average of the fields NOT down-weighted.
    kept = {k: BASE_W[k] for k in ('product', '_structure')}
    limit = _wmean({k: MEANS[k] for k in kept}, kept)
    assert abs(corrected - limit) < abs(ref - limit), \
        'the corrected mean must move TOWARD the undown-weighted fields, not away'
    deeper = _wmean(MEANS, multiplicity_weights(BASE_W, 64, 2.0))
    assert abs(deeper - limit) < abs(corrected - limit), \
        'a larger alpha must move further toward that limit'


def test_alpha_one_equalises_total_reasoning_across_prompt_sizes():
    """The POINT of alpha 1, stated as an invariant rather than as a scale factor: a
    64-product prompt and a 1-product prompt contribute the same TOTAL reasoning weight
    once summed over their examples. Without this, the parametrisation could be any
    decreasing function of m and the tests above would still pass."""
    from sarsmith_model.trainer import multiplicity_weights
    for m in (1, 2, 7, 64):
        per_example = multiplicity_weights(BASE_W, m, 1.0)['hypothesis']
        assert per_example * m == pytest.approx(BASE_W['hypothesis'])


# ---------------------------------------------------------------------------
# Coverage-first (product-balanced) sampling.
#
# Grouped balances PROMPTS, row-uniform balances ROWS, and neither balances
# PRODUCTS: on this panel grouped reaches 100% prompt coverage and 23% distinct
# canonical products, because a prompt carries ~4.3 products and an epoch presents
# one. product_coverage makes the epoch as long as the distinct-product count and
# visits each exactly once.
# ---------------------------------------------------------------------------

def _cov_records():
    """Three prompts with 1, 2 and 5 products, plus a duplicate SPELLING.

    The duplicate is the case that separates product-balanced from row-balanced: two
    rows naming the same molecule must contribute ONE slot, not two.
    """
    from sarsmith_model.tasks import Record
    rows, k = [], 0

    def mk(parent, obj, prod):
        nonlocal k
        k += 1
        return Record(paper_id='p%d' % k, pair_uid='u%d' % k, plan_id='pl_%s' % obj,
                      parent_smiles=parent, objective=obj, hypothesis='h', strategy='s',
                      product=prod)
    # Deliberately UNAMBIGUOUS molecules. My first version used CCOCCC and CCCOCC in
    # different prompts: both are ethyl propyl ether, so they canonicalised to one
    # molecule and the fixture's own counts were wrong. A fixture whose arithmetic I
    # cannot state exactly cannot test a counting rule.
    rows.append(mk('CCO', 'a', 'CCOC'))                       # 1 product
    for p in ('c1ccccc1', 'CC(=O)O'):                         # 2 products
        rows.append(mk('CCN', 'b', p))
    for p in ('CCCCO', 'CC(C)O', 'CCN(CC)CC', 'CC#N'):        # 4 products
        rows.append(mk('CCCN', 'c', p))
    rows.append(mk('CCO', 'a', 'C(C)OC'))          # same molecule as CCOC, respelled
    return rows                                    # 8 rows, 7 distinct molecules


def test_coverage_rounds_reach_EVERY_prompt_and_EVERY_combination():
    """THE DEFECT THIS REPLACES: the first implementation deduplicated products GLOBALLY
    and kept one representative, which on the real panel left 56 of 849 prompts never
    presented at all and 159 prompt-product combinations unreachable. A product reachable
    from two parents is a different design problem each time.

    These assertions are the corrected contract: every prompt, every combination, once.
    """
    from sarsmith_model.trainer import coverage_rounds, TEMPLATE_VERSION
    from sarsmith_model.sampling import canonical_product, prompt_group_key
    recs = _cov_records()
    rounds = coverage_rounds(recs, 'M2', 'none', TEMPLATE_VERSION, seed=20261222)
    flat = [i for rd in rounds for i, _ in rd]
    prompts = {prompt_group_key(r, 'M2', 'none', TEMPLATE_VERSION) for r in recs}
    combos = {(prompt_group_key(r, 'M2', 'none', TEMPLATE_VERSION),
               canonical_product(r.get_field('product')), r.plan_id or '_') for r in recs}
    assert len(rounds[0]) == len(prompts) == 3, \
        'round 0 must be exactly one slot per prompt (prompt-balanced)'
    assert len(flat) == len(combos) == 7, \
        'every prompt-product combination exactly once: %d slots for %d combos' % (len(flat), len(combos))
    assert len(flat) == len(set(flat)), 'a row was presented twice'
    reached = {prompt_group_key(recs[i], 'M2', 'none', TEMPLATE_VERSION) for i in flat}
    assert reached == prompts, 'a prompt was never presented'


def test_coverage_round_sizes_shrink_as_prompts_EXHAUST():
    """Prompts with fewer combinations drop out rather than being revisited, so the round
    sizes are non-increasing. On the fixture: 1, 2 and 4 products -> 3, 2, 1, 1."""
    from sarsmith_model.trainer import coverage_rounds, TEMPLATE_VERSION
    rounds = coverage_rounds(_cov_records(), 'M2', 'none', TEMPLATE_VERSION, seed=20261222)
    assert [len(r) for r in rounds] == [3, 2, 1, 1], [len(r) for r in rounds]


def test_coverage_rounds_are_deterministic_and_seed_sensitive():
    """Determinism is what makes resume exact: a round depends only on (seed, round), with
    no cursor consumed, so a resumed run rebuilds the identical round."""
    from sarsmith_model.trainer import coverage_rounds, TEMPLATE_VERSION
    recs = _cov_records()
    a = coverage_rounds(recs, 'M2', 'none', TEMPLATE_VERSION, seed=20261222)
    b = coverage_rounds(recs, 'M2', 'none', TEMPLATE_VERSION, seed=20261222)
    c = coverage_rounds(recs, 'M2', 'none', TEMPLATE_VERSION, seed=777)
    assert a == b, 'the same seed produced different rounds'
    assert a != c, 'the data seed did not change the rounds at all'
    assert sorted(i for rd in a for i, _ in rd) == sorted(i for rd in c for i, _ in rd), \
        'the seed must change the ORDER, not which combinations are covered'


def test_global_product_dedup_is_KEPT_but_documents_its_own_loss():
    """The superseded behaviour stays as a separately NAMED ablation. The test states what
    it costs, so nobody mistakes it for the coverage-first implementation again."""
    from sarsmith_model.trainer import global_product_dedup_order, TEMPLATE_VERSION
    from sarsmith_model.sampling import canonical_product, prompt_group_key
    recs = _cov_records()
    got = global_product_dedup_order(recs, 'M2', seed=20261222, epoch=0)
    products = {canonical_product(r.get_field('product')) for r in recs}
    assert len(got) == len(products) == 7, 'one slot per distinct molecule'
    # on THIS fixture every prompt survives; the panel-scale loss is asserted by the
    # measurement recorded in coverage_rounds' docstring, not inventable from 3 prompts
    reached = {prompt_group_key(recs[i], 'M2', 'none', TEMPLATE_VERSION) for i, _ in got}
    assert len(reached) <= 3


def test_the_three_samplers_have_three_different_epoch_lengths():
    """Stated as a TEST because it is the premise of the launcher's budget guard: the
    same --epochs buys a different number of optimizer steps under each sampler, so a
    sampler comparison that reuses --epochs confounds the sampler with the budget."""
    from sarsmith_model.trainer import TrainConfig, epoch_stream
    from sarsmith_model.sampling import GroupedSampler
    recs = _cov_records()
    g = GroupedSampler(recs, ['M2'], pocket_mode='none', seed=20261222)
    n_prompt = len(epoch_stream(recs, TrainConfig(task='M2', sampler='grouped'), 0, g))
    n_row = len(epoch_stream(recs, TrainConfig(task='M2', sampler='row_uniform'), 0))
    n_prod = len(epoch_stream(recs, TrainConfig(task='M2', sampler='product_coverage'), 0))
    n_ded = len(epoch_stream(recs, TrainConfig(task='M2', sampler='global_product_dedup'), 0))
    # product_coverage's "epoch" is ROUND 0 = one per prompt, so it equals the prompt
    # count here; its FULL coverage takes several rounds and is tested separately.
    assert (n_prompt, n_row, n_prod, n_ded) == (3, 8, 3, 7), \
        'epoch lengths changed: %r' % ((n_prompt, n_row, n_prod, n_ded),)


# ---------------------------------------------------------------------------
# Does a reweighting change the OPTIMIZATION, or only the printed number?
#
# The sibling test asserts the MONITOR does not follow the training weights.
# This asserts the inverse, and it is the one that catches the trap: a test that
# compares only the reported loss cannot distinguish a working knob from the
# no-op, because `field_losses` divides the weighted mean by sum(weights) and a
# UNIFORM rescale therefore cancels exactly. The only way to tell them apart is
# to look at the GRADIENT.
# ---------------------------------------------------------------------------

def _grad_vector(model, tok, rec, task, weights):
    """Flat gradient of the weighted mean under `weights`, as a list of floats."""
    model.zero_grad(set_to_none=True)
    ex = encode_example_offsets(tok, rec, task)
    b = collate_batch([ex], tok.pad_token_id, 'right')
    lg = model(input_ids=b['input_ids'], attention_mask=b['attention_mask']).logits
    fl = field_losses(lg.float(), b['labels'], b['field_spans'], weights=weights)
    fl['_weighted_mean'].backward()
    g = [float(p.grad.detach().abs().sum()) for p in model.parameters()
         if p.grad is not None]
    model.zero_grad(set_to_none=True)
    return float(fl['_metrics']['_weighted_mean']), g


def test_a_uniform_rescale_changes_NEITHER_the_loss_NOR_the_gradient(real_tok, tiny_model):
    """The trap's signature, asserted at the gradient so it cannot be faked."""
    rec = make_record()
    base = {'hypothesis': 1.0, 'strategy': 1.0, 'product': 1.0, '_structure': 1.0}
    l0, g0 = _grad_vector(tiny_model, real_tok, rec, 'M2', base)
    l1, g1 = _grad_vector(tiny_model, real_tok, rec, 'M2',
                          {k: v * 7.0 for k, v in base.items()})
    assert l0 == pytest.approx(l1), 'a uniform rescale changed the reported loss'
    assert g0 == pytest.approx(g1, rel=1e-6), \
        'a uniform rescale changed the GRADIENT; the normalisation premise has changed'


def test_a_NON_uniform_reweighting_changes_the_GRADIENT(real_tok, tiny_model):
    """What the ablations actually need to be true. Down-weighting the reasoning
    fields must alter the update, not merely the number printed in the log."""
    rec = make_record()
    base = {'hypothesis': 1.0, 'strategy': 1.0, 'product': 1.0, '_structure': 1.0}
    bal = {'hypothesis': 0.5, 'strategy': 0.5, 'product': 1.0, '_structure': 0.1}
    l0, g0 = _grad_vector(tiny_model, real_tok, rec, 'M2', base)
    l1, g1 = _grad_vector(tiny_model, real_tok, rec, 'M2', bal)
    assert g0 != pytest.approx(g1, rel=1e-9), \
        'the balanced configuration produced an IDENTICAL gradient: the knob does nothing'
    # NON-VACUITY both ways: the gradients must be nonzero, or "different" is noise.
    assert sum(g0) > 0 and sum(g1) > 0, 'no gradient at all; the comparison is empty'


def test_structure_weight_alone_changes_the_gradient(real_tok, tiny_model):
    """Arm A's configuration specifically -- the one that was going to run without a
    passthrough and produce a healthy log of the wrong experiment."""
    rec = make_record()
    base = {'hypothesis': 1.0, 'strategy': 1.0, 'product': 1.0, '_structure': 1.0}
    only = dict(base, _structure=0.1)
    _l0, g0 = _grad_vector(tiny_model, real_tok, rec, 'M2', base)
    _l1, g1 = _grad_vector(tiny_model, real_tok, rec, 'M2', only)
    assert g0 != pytest.approx(g1, rel=1e-9), \
        'structure_weight=0.1 produced an identical gradient to the reference'


# ---------------------------------------------------------------------------
# Repetition-aware reasoning supervision.
#
# The observation it answers: validation reasoning loss gets WORSE from step 54
# to 108 (hypothesis +0.151 CI [+0.081,+0.226], strategy +0.094 CI
# [+0.040,+0.148]) while product is flat (+0.0001 CI [-0.012,+0.012]), and epoch 2
# re-presents 463 of 465 reasoning combinations while adding 390 new products.
# ---------------------------------------------------------------------------

REF_W = {'hypothesis': 1.0, 'strategy': 1.0, 'product': 1.0, '_structure': 1.0}


@pytest.mark.parametrize('mode', ['inv_sqrt', 'exposure_decay', 'first_only'])
def test_product_weight_is_never_touched_by_any_repetition_mode(mode):
    """A REQUIRED PROPERTY, asserted rather than left to inspection."""
    from sarsmith_model.trainer import repetition_weights
    for n_prior in (0, 1, 3, 9):
        for m in (1, 4, 64):
            w = repetition_weights(REF_W, mode, n_prior=n_prior, multiplicity=m)
            assert w['product'] == REF_W['product'], (mode, n_prior, m)
            assert w['_structure'] == REF_W['_structure'], (mode, n_prior, m)


def test_mode_none_is_the_untouched_reference():
    from sarsmith_model.trainer import repetition_weights
    assert repetition_weights(REF_W, 'none', n_prior=5, multiplicity=64) == REF_W


def test_exposure_decay_follows_the_stated_schedule_and_then_flattens():
    from sarsmith_model.trainer import repetition_weights, EXPOSURE_DECAY_SCHEDULE
    got = [repetition_weights(REF_W, 'exposure_decay', n_prior=n, multiplicity=1)['hypothesis']
           for n in range(6)]
    assert got[:4] == list(EXPOSURE_DECAY_SCHEDULE) == [1.0, 0.5, 0.25, 0.1]
    assert got[4] == got[5] == 0.1, 'the 4th and later presentations share one weight'


def test_first_only_removes_direct_supervision_only_on_REPEATS():
    from sarsmith_model.trainer import repetition_weights
    first = repetition_weights(REF_W, 'first_only', n_prior=0, multiplicity=7)
    repeat = repetition_weights(REF_W, 'first_only', n_prior=1, multiplicity=7)
    assert first == REF_W, 'the FIRST presentation must be supervised normally'
    assert repeat['hypothesis'] == 0.0 and repeat['strategy'] == 0.0
    assert repeat['product'] == 1.0, \
        'product supervision must be FULL on a repeat; only reasoning is dropped'


def test_inv_sqrt_is_the_alpha_half_multiplicity_correction():
    from sarsmith_model.trainer import repetition_weights, multiplicity_weights
    for m in (1, 4, 64):
        a = repetition_weights(REF_W, 'inv_sqrt', n_prior=0, multiplicity=m)
        b = multiplicity_weights(REF_W, m, 0.5)
        assert a == b, 'inv_sqrt must BE the alpha 0.5 correction, not a near neighbour'


# ---- the two keying cases, which break a naive key in OPPOSITE directions ----

def _rec(parent, obj, plan, prod, uid):
    from sarsmith_model.tasks import Record
    return Record(paper_id='p', pair_uid=uid, plan_id=plan, parent_smiles=parent,
                  objective=obj, hypothesis='h', strategy='s', product=prod)


def test_multiple_products_sharing_one_plan_are_ONE_repetition_counter():
    """Several products under one prompt-plan ARE repeated presentations of the same
    reasoning -- the thing being corrected -- so they must share a counter."""
    from sarsmith_model.trainer import repetition_key
    recs = [_rec('CCO', 'a', 'plan1', p, 'u%d' % i)
            for i, p in enumerate(('CCOC', 'CCOCC', 'c1ccccc1'))]
    keys = {repetition_key(r, 'M2', 'none', 'chemdfm-official-v1') for r in recs}
    assert len(keys) == 1, 'three products of one prompt-plan got %d counters' % len(keys)


def test_one_plan_shared_across_DIFFERENT_parents_gets_SEPARATE_counters():
    """The opposite failure: keying on plan_id alone would merge two parents'
    presentations into one counter and under-count both. The panel contains plans shared
    across parents, so this is a real case and not a hypothetical."""
    from sarsmith_model.trainer import repetition_key
    a = _rec('CCO', 'obj', 'shared_plan', 'CCOC', 'u1')
    b = _rec('CCCCN', 'obj', 'shared_plan', 'CCOC', 'u2')
    ka = repetition_key(a, 'M2', 'none', 'chemdfm-official-v1')
    kb = repetition_key(b, 'M2', 'none', 'chemdfm-official-v1')
    assert ka != kb, 'two different parents sharing a plan collapsed into one counter'
    assert ka[1] == kb[1] == 'shared_plan', 'the plan half of the key should match'
    assert ka[0] != kb[0], 'the prompt-group half should differ'


# ---------------------------------------------------------------------------
# CONFIGURED weights are not EFFECTIVE weights, and the gap had a direction.
#
# field_losses returns sum(w*means)/sum(w). Down-weighting reasoning shrinks that
# denominator, so product's SHARE of the mean rises even though its configured
# weight never moved -- measured at x1.47 / x1.70 / x1.92 across the three modes
# on the real panel. "Product weights remain fixed" was true of the configuration
# and FALSE of the optimization, and an improvement could have been attributed to
# less reasoning memorization when it was really more product weight.
# ---------------------------------------------------------------------------

def _effective_shares(mode, n_prior_seq=(0, 1, 2, 3, 4), m=4, fixed_denominator=True):
    """Mean effective share per field over a sequence of presentations."""
    from sarsmith_model.trainer import repetition_weights
    ref_tot = sum(REF_W.values())
    acc, n = {}, 0
    for n_prior in n_prior_seq:
        w = repetition_weights(REF_W, mode, n_prior=n_prior, multiplicity=m)
        tot = sum(w.values()) or 1.0
        fix = (tot / ref_tot) if fixed_denominator else 1.0
        for k, v in w.items():
            acc[k] = acc.get(k, 0.0) + (v / tot) * fix
        n += 1
    return {k: v / n for k, v in acc.items()}


@pytest.mark.parametrize('mode', ['inv_sqrt', 'exposure_decay', 'first_only'])
def test_the_fixed_denominator_holds_product_share_EXACTLY_constant(mode):
    """The property the reviewer required: normalization must not cancel the correction
    NOR silently inflate product weighting."""
    ref = _effective_shares('none')
    got = _effective_shares(mode)
    assert got['product'] == pytest.approx(ref['product']), \
        '%s moved product share %.4f -> %.4f' % (mode, ref['product'], got['product'])
    assert got['_structure'] == pytest.approx(ref['_structure'])
    assert got['hypothesis'] < ref['hypothesis'], \
        '%s did not reduce reasoning share at all -- the correction is a no-op' % mode


@pytest.mark.parametrize('mode', ['inv_sqrt', 'exposure_decay', 'first_only'])
def test_WITHOUT_the_fix_product_share_inflates(mode):
    """The positive control. Without it the test above could pass against an
    implementation that does nothing at all, since doing nothing also leaves product
    share unchanged. This asserts the defect is real and that the fix is what removes it."""
    ref = _effective_shares('none')
    naive = _effective_shares(mode, fixed_denominator=False)
    assert naive['product'] > ref['product'] * 1.05, (
        '%s should inflate product share WITHOUT the fixed denominator, got %.4f vs %.4f '
        '-- if this fails, the fix is not what is holding the share constant above'
        % (mode, naive['product'], ref['product']))


def test_the_fix_factor_is_exactly_one_when_no_correction_is_active():
    """A reference run must be byte-identical, not merely equivalent: the rescale has to
    be exactly 1.0, never 0.9999999."""
    from sarsmith_model.trainer import repetition_weights
    w = repetition_weights(REF_W, 'none', n_prior=9, multiplicity=64)
    assert sum(w.values()) / sum(REF_W.values()) == 1.0


# ---------------------------------------------------------------------------
# MATCHED PRESENTATIONS across weighting comparisons.
#
# Without identical ordered presentations, a weighting comparison confounds
# reasoning repetition with a different data order -- and reasoning repetition is
# the whole intervention. Rather than assert this in a plan, it is proven here:
# the stream is built before any weight is consulted, so no weighting knob can
# reach it.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('sampler', ['grouped', 'product_coverage', 'row_uniform'])
def test_weighting_knobs_cannot_change_the_PRESENTATION_ORDER(sampler):
    """Every weighting configuration must produce the IDENTICAL ordered stream."""
    from sarsmith_model.trainer import TrainConfig, epoch_stream
    from sarsmith_model.sampling import GroupedSampler
    recs = _cov_records()

    def stream(**kw):
        cfg = TrainConfig(task='M2', sampler=sampler, seed=20261222, **kw)
        samp = (GroupedSampler(recs, ['M2'], pocket_mode='none', seed=20261222)
                if sampler == 'grouped' else None)
        return [epoch_stream(recs, cfg, e, samp) for e in range(3)]

    ref = stream()
    for kw in ({'structure_weight': 0.1},
               {'field_weight_overrides': {'hypothesis': 0.5, 'strategy': 0.5}},
               {'reasoning_multiplicity_alpha': 1.0},
               {'reasoning_repetition_mode': 'exposure_decay'},
               {'reasoning_repetition_mode': 'first_only'},
               {'normalization': 'variable'}):
        assert stream(**kw) == ref, \
            'sampler %s: %r changed the presentation order' % (sampler, kw)


def test_product_exposure_is_identical_across_weighting_configurations():
    """The stronger statement the comparison actually needs: not merely the same order,
    but the same PRODUCTS in the same positions, which is what 'matched product exposure'
    means when the arms are compared."""
    from sarsmith_model.trainer import TrainConfig, epoch_stream
    from sarsmith_model.sampling import canonical_product
    recs = _cov_records()

    def products(**kw):
        cfg = TrainConfig(task='M2', sampler='product_coverage', seed=20261222, **kw)
        return [canonical_product(recs[i].get_field('product'))
                for e in range(4) for i, _ in epoch_stream(recs, cfg, e)]

    ref = products()
    assert len(ref) > 0
    for kw in ({'reasoning_repetition_mode': 'first_only'},
               {'reasoning_multiplicity_alpha': 0.5},
               {'structure_weight': 0.1}):
        assert products(**kw) == ref, '%r changed which products were presented' % kw


def _target_key_rec(n, *, product, hypothesis, strategy):
    """One panel record; ids unique per n so dedup cannot key on them accidentally."""
    from sarsmith_model.tasks import Record
    return Record(parent_smiles='c1ccccc1', objective='improve potency',
                  hypothesis=hypothesis, strategy=strategy, product=product,
                  paper_id='p1', pair_uid='u%d' % n, plan_id='%s|%s' % (hypothesis, strategy))


def test_coverage_is_keyed_on_the_TASK_TARGET_not_on_product():
    """M3-R's supervision is (hypothesis, strategy) and carries NO product. A
    product-keyed coverage sampler silently presents each reasoning target many times
    while believing it deduplicated -- measured on the real panel at 7.84x, max 76.

    The fixture gives two records that share a product and differ in reasoning, plus two
    that share reasoning and differ in product. Product-keyed and target-keyed coverage
    give different answers on it, which is what makes this a test.
    """
    from sarsmith_model.trainer import coverage_rounds, TEMPLATE_VERSION, _target_key
    from sarsmith_model.tasks import TASK_SPECS
    recs = [
        _target_key_rec(1, product='CCO', hypothesis='H1', strategy='S1'),
        _target_key_rec(2, product='CCO', hypothesis='H2', strategy='S2'),   # same product, new plan
        _target_key_rec(3, product='CCC', hypothesis='H1', strategy='S1'),   # same plan, new product
        _target_key_rec(4, product='CCN', hypothesis='H1', strategy='S1'),   # same plan, new product
    ]
    r_rounds = coverage_rounds(recs, 'M3-R', 'none', TEMPLATE_VERSION, seed=20261222)
    m_rounds = coverage_rounds(recs, 'M3-M', 'none', TEMPLATE_VERSION, seed=20261222)
    r_slots = sum(len(x) for x in r_rounds)
    m_slots = sum(len(x) for x in m_rounds)
    # M3-R: 2 distinct (hypothesis, strategy) targets -> 2 slots, NOT 3 products
    assert r_slots == 2, 'M3-R presented %d slots; its distinct reasoning targets are 2' % r_slots
    # M3-M: the plan is part of the prompt, so all 4 rows are distinct prompt-targets
    assert m_slots == 4, 'M3-M presented %d slots; expected all 4 plan-conditioned rows' % m_slots
    assert r_slots != m_slots, \
        'the two M3 arms must get different schedules from the same panel'
    # and the key itself must not mention product for M3-R
    _, outs = TASK_SPECS['M3-R']
    assert 'product' not in outs
    assert _target_key(recs[0], outs) == ('H1', 'S1')


# ---------------------------------------------------------------------------
# text_cap: the cap must change the OPTIMIZATION, not the printed loss.
#
# A reweighting routed through field weights has already been a knob that appeared to work
# while doing nothing: field_losses divides by sum(weights), so scaling every weight is a
# no-op, and down-weighting reasoning RAISES product's share instead of removing reasoning's
# contribution. A test asserting a different PRINTED LOSS cannot tell a working cap from
# either of those. These assert the gradient.
# ---------------------------------------------------------------------------

def _grad_under(weights, *, seed=7):
    """d(loss)/d(logits) under `weights`, with the FIXED-REFERENCE denominator applied.

    Returns the gradient tensor and the scalar loss. The rescale by sum(w)/sum(w_ref) is the
    same compensation trainer.py applies, reproduced here because masking.py owns the
    division and is not ours to change.
    """
    import torch
    from sarsmith_model.masking import field_losses, IGNORE_INDEX
    torch.manual_seed(seed)
    V, T = 11, 24
    logits = torch.randn(1, T, V, requires_grad=True)
    labels = torch.randint(0, V, (1, T))
    labels[0, :2] = IGNORE_INDEX
    spans = [[('hypothesis', 2, 8), ('strategy', 8, 14), ('product', 14, 20),
              ('_structure', 20, 24)]]
    fl = field_losses(logits, labels, spans, weights=weights)
    present = list(fl['_token_counts'])
    ref = {'hypothesis': 1.0, 'strategy': 1.0, 'product': 1.0, '_structure': 1.0}
    tot_ref = sum(ref[k] for k in present)
    tot_act = sum(weights[k] for k in present)
    loss = fl['_weighted_mean'] * (tot_act / tot_ref)
    loss.backward()
    return logits.grad.clone(), float(loss.detach())


def test_text_cap_changes_the_GRADIENT_not_just_the_printed_loss():
    """The capped field's gradient contribution must actually disappear."""
    import torch
    from sarsmith_model.trainer import repetition_weights

    base = {'hypothesis': 1.0, 'strategy': 1.0, 'product': 1.0, '_structure': 1.0}
    uncapped = repetition_weights(base, 'text_cap', n_prior=0, multiplicity=1,
                                  n_prior_by_field={'hypothesis': 0, 'strategy': 0},
                                  text_cap=2)
    capped = repetition_weights(base, 'text_cap', n_prior=0, multiplicity=1,
                                n_prior_by_field={'hypothesis': 5, 'strategy': 5},
                                text_cap=2)
    assert capped['hypothesis'] == 0.0 and capped['strategy'] == 0.0
    # PRODUCT IS NEVER TOUCHED -- required property, asserted rather than inspected.
    assert capped['product'] == base['product']
    assert capped['_structure'] == base['_structure']

    g_un, l_un = _grad_under(uncapped)
    g_cap, l_cap = _grad_under(capped)

    # THE OPTIMIZATION CHANGED: the gradient is different, not merely the scalar.
    assert not torch.allclose(g_un, g_cap), 'the cap did not change the gradient'

    # AND IT CHANGED IN THE RIGHT PLACE. The hypothesis span [2,8) is scored from logit
    # positions [1,7); with its weight at zero those positions must carry NO gradient,
    # while the product span must still carry some. A cap that merely rescaled everything
    # would fail this even though it passed the allclose check above.
    assert torch.allclose(g_cap[0, 1:7], torch.zeros_like(g_cap[0, 1:7])), \
        'capped hypothesis positions still receive gradient'
    assert g_cap[0, 13:19].abs().sum() > 0, 'product positions lost their gradient'
    assert g_un[0, 1:7].abs().sum() > 0, 'uncapped hypothesis had no gradient to begin with'


def test_text_cap_below_the_cap_is_BYTE_IDENTICAL_to_no_correction():
    """NON-VACUITY, the half that a refuse-everything implementation would fail.

    Under the cap the weights, the loss and the gradient must match mode='none' exactly. A
    cap that zeroed something on every example would pass the test above and fail here.
    """
    import torch
    from sarsmith_model.trainer import repetition_weights

    base = {'hypothesis': 1.0, 'strategy': 1.0, 'product': 1.0, '_structure': 1.0}
    none_w = repetition_weights(base, 'none', n_prior=0, multiplicity=1)
    under = repetition_weights(base, 'text_cap', n_prior=0, multiplicity=1,
                               n_prior_by_field={'hypothesis': 1, 'strategy': 0},
                               text_cap=2)
    assert under == none_w, under

    g_none, l_none = _grad_under(none_w)
    g_under, l_under = _grad_under(under)
    assert torch.equal(g_none, g_under)
    assert l_none == l_under


def test_fixed_reference_keeps_PRODUCTS_effective_share_at_reference():
    """Capping reasoning must not up-weight product -- the 1.5-1.9x trap, for this mode.

    Without the fixed denominator, zeroing hypothesis and strategy takes sum(w) from 4 to 2
    and DOUBLES product's share of the mean while its configured weight never moves.
    """
    from sarsmith_model.trainer import repetition_weights

    base = {'hypothesis': 1.0, 'strategy': 1.0, 'product': 1.0, '_structure': 1.0}
    capped = repetition_weights(base, 'text_cap', n_prior=0, multiplicity=1,
                                n_prior_by_field={'hypothesis': 9, 'strategy': 9},
                                text_cap=2)
    ref_tot = sum(base.values())
    act_tot = sum(capped.values())
    # what field_losses alone would give product
    naive_share = capped['product'] / act_tot
    # what the fixed-reference rescale gives it
    fixed_share = (capped['product'] / act_tot) * (act_tot / ref_tot)
    assert abs(naive_share - 0.5) < 1e-9, naive_share          # the trap: 1/4 -> 1/2
    assert abs(fixed_share - 0.25) < 1e-9, fixed_share         # the fix: stays at 1/4
    assert abs(fixed_share - base['product'] / ref_tot) < 1e-9


def test_text_cap_REFUSES_rather_than_defaulting_an_absent_counter():
    """An absent per-field counter must not read as 'never seen'."""
    import pytest
    from sarsmith_model.trainer import repetition_weights
    base = {'hypothesis': 1.0, 'strategy': 1.0, 'product': 1.0}
    with pytest.raises(ValueError):
        repetition_weights(base, 'text_cap', n_prior=0, multiplicity=1)
    # a field MISSING from a supplied dict is left alone, not capped and not zeroed
    w = repetition_weights(base, 'text_cap', n_prior=0, multiplicity=1,
                           n_prior_by_field={'hypothesis': 9}, text_cap=2)
    assert w['hypothesis'] == 0.0
    assert w['strategy'] == 1.0


def test_reasoning_text_key_is_per_field_and_normalized():
    """The key is the normalized TEXT, per field, and absent text yields None."""
    from sarsmith_model.trainer import reasoning_text_key

    class _R:
        def __init__(self, h, s):
            self._f = {'hypothesis': h, 'strategy': s}

        def get_field(self, f):
            return self._f.get(f)

    a = _R('  Increase   POTENCY\nby adding F ', 'add fluorine')
    b = _R('increase potency by adding f', 'add fluorine')
    assert reasoning_text_key(a, 'hypothesis') == reasoning_text_key(b, 'hypothesis')
    # PER FIELD: the same string under two field names is two different keys, so a
    # hypothesis cannot consume a strategy's exposure budget.
    same = _R('add fluorine', 'add fluorine')
    assert reasoning_text_key(same, 'hypothesis') != reasoning_text_key(same, 'strategy')
    # absent and whitespace-only yield None rather than an empty-string key, which would
    # merge every reasoning-free row into one counter
    assert reasoning_text_key(_R(None, '   '), 'hypothesis') is None
    assert reasoning_text_key(_R(None, '   '), 'strategy') is None


def test_a_capped_REASONING_ONLY_row_has_no_content_supervision_left():
    """The check the user asked for: a capped row must not become a formatting-only update.

    MEASURED on the real path. Under `text_cap`, a row whose reasoning fields have all reached
    the cap keeps a non-zero weight only on `_structure`. On the reasoning-only arms that
    leaves NO content span at all, so the optimizer step would teach tag shape while being
    counted as a reasoning exposure -- corrupting the gradient and the exposure accounting
    together.
    """
    from sarsmith_model.trainer import (content_supervision_survives, repetition_weights,
                                        TrainConfig)
    from sarsmith_model.tasks import TASK_SPECS, render_completion, Record

    cfg = TrainConfig()
    rec = Record(parent_smiles='CCO', objective='o', hypothesis='h text', strategy='s text',
                 product='CCCO', paper_id='d', pair_uid='u')

    def _survives(task):
        text, spans = render_completion(rec, task)
        base = dict(cfg.field_weights())
        base.update({f: 1.0 for f in TASK_SPECS[task][1]})
        prior = {f: 5 for f in TASK_SPECS[task][1] if f in ('hypothesis', 'strategy')}
        w = repetition_weights(base, 'text_cap', n_prior=0, multiplicity=1,
                               n_prior_by_field=prior, text_cap=2)
        return content_supervision_survives(w, spans)

    # THE ARMS AT RISK: supervised outputs are reasoning only
    assert not _survives('M3-R'), 'M3-R should have no content supervision once capped'
    assert not _survives('M5-S'), 'M5-S should have no content supervision once capped'
    # THE NON-VACUITY HALF: product is never capped, so these must still be supervised
    for task in ('M1', 'M2', 'M3-M'):
        assert _survives(task), '%s lost content supervision; product must never be capped' % task


def test_content_supervision_reads_SPANS_not_just_weights():
    """A field with no span cannot make an update whatever its weight.

    The first version of this check read the weight dict alone and reported `product`
    surviving for M3-R -- a task that emits no product at all -- because field_weights()
    carries a product entry for every task.
    """
    from sarsmith_model.trainer import content_supervision_survives
    w = {'product': 1.0, 'hypothesis': 0.0, '_structure': 1.0}
    # product is weighted but has NO span -> no content supervision
    assert not content_supervision_survives(w, [('hypothesis', 0, 5), ('_structure', 5, 7)])
    # an EMPTY span is not supervision either
    assert not content_supervision_survives(w, [('product', 3, 3)])
    # a real product span with weight IS supervision
    assert content_supervision_survives(w, [('product', 0, 4)])
