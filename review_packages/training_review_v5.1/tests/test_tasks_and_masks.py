"""Tiny CPU tests for every path. No model loads, no generation.

The tokenizer is a stub with one property that matters: it is CHARACTER-LEVEL, so a
prompt boundary that is off by one token is off by one character and the span
assertions catch it. A stub that tokenized on whitespace would hide exactly the
boundary drift these tests exist to find.
"""
import pytest

from sarsmith_model.tasks import (COMPLETE_TASKS, PARTIAL_TASKS, TASK_SPECS,
                                        FieldMissing, Record, eligible_tasks,
                                        render_completion, render_pocket, render_prompt_body)
from sarsmith_model.masking import assert_round_trip, encode_example
from sarsmith_model.sampling import GroupedSampler, prompt_group_key, row_uniform_order


class CharTok:
    """Character-level stub. eos is a sentinel id outside the character range."""
    eos_token_id = 1114112

    def __call__(self, text, add_special_tokens=False):
        return {'input_ids': [ord(c) for c in text]}

    def decode(self, ids, skip_special_tokens=True):
        return ''.join(chr(i) for i in ids if i != self.eos_token_id)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        s = ''.join('<|%s|>%s' % (m['role'], m['content']) for m in messages)
        return s + ('<|assistant|>' if add_generation_prompt else '')


def _rec(**kw):
    base = dict(parent_smiles='CCOc1ccccc1', objective='improve metabolic stability',
                hypothesis='the ethyl ether is the site of oxidative clearance',
                strategy='replace it with a metabolically blocked group and measure HLM t1/2',
                product='CC(C)Oc1ccccc1', paper_id='doc_1', episode_uid='ep_1')
    base.update(kw)
    return Record(**base)


# --- serialization ------------------------------------------------------------------

@pytest.mark.parametrize('task', COMPLETE_TASKS)
def test_every_complete_path_serializes_and_masks(task):
    tok, rec = CharTok(), _rec()
    enc = encode_example(tok, rec, task)
    n_prompt = enc['n_prompt_tokens']
    assert all(l == -100 for l in enc['labels'][:n_prompt]), 'prompt tokens must be masked'
    assert any(l != -100 for l in enc['labels'][n_prompt:]), 'completion must be supervised'
    # Exactly the fields this task supervises, in emission order.
    assert [f for f, _, _ in enc['field_spans']] == list(TASK_SPECS[task][1])


def test_no_product_bytes_in_any_prompt():
    rec = _rec()
    for task in COMPLETE_TASKS + PARTIAL_TASKS:
        try:
            body = render_prompt_body(rec, task)
        except FieldMissing:
            continue
        assert rec.product not in body, '%s leaked the product into the prompt' % task


def test_m3m_prompt_carries_the_plan_and_m3r_does_not():
    rec = _rec()
    assert rec.hypothesis in render_prompt_body(rec, 'M3-M')
    assert rec.hypothesis not in render_prompt_body(rec, 'M3-R')


# --- missing fields never become targets ---------------------------------------------

def test_absent_supervised_field_raises_rather_than_emitting_an_empty_tag():
    rec = _rec(product=None)
    with pytest.raises(FieldMissing):
        render_completion(rec, 'M1')
    assert '<product></product>' not in render_completion(_rec(), 'M1')[0]


def test_whitespace_only_field_counts_as_absent():
    assert _rec(hypothesis='   \n ').get_field('hypothesis') is None
    with pytest.raises(FieldMissing):
        render_prompt_body(_rec(hypothesis='  '), 'M3-M')


def test_eligible_tasks_excludes_partials_by_default():
    rec = _rec(strategy=None)
    assert eligible_tasks(rec) == ['M1']           # M2, M3-R, M3-M all need the strategy
    assert 'P-MH' in eligible_tasks(rec, include_partial=True)


# --- the boundary -------------------------------------------------------------------

def test_prompt_tokenization_must_be_a_prefix_of_the_whole():
    class BoundaryBreaker(CharTok):
        def __call__(self, text, add_special_tokens=False):
            ids = [ord(c) for c in text]
            # Trigger on a string the COMPLETION carries and the prompt does not. This used to
            # key on '<product>', which worked only while the tags appeared solely in the
            # completion. The output contract now states the required format in the PROMPT, so
            # that trigger fired on both sides, corrupted both identically, and the prefix held
            # -- the test stopped testing anything and passed by not raising. The record's
            # product VALUE is the thing only a completion can contain.
            if _rec().product in text:
                ids[0] = 999999      # a completion that rewrites a prompt token
            return {'input_ids': ids}
    with pytest.raises(ValueError, match='not a prefix'):
        encode_example(BoundaryBreaker(), _rec(), 'M2')


def test_over_length_example_is_refused_not_truncated():
    with pytest.raises(ValueError, match='truncating would cut the target'):
        encode_example(CharTok(), _rec(), 'M2', max_len=10)


def test_round_trip_catches_a_mangled_smiles():
    class Mangler(CharTok):
        def decode(self, ids, skip_special_tokens=True):
            return ''.join(chr(i) for i in ids if i != self.eos_token_id).replace('/', '\\')
    assert_round_trip(CharTok(), 'C/C=C/[C@@H](F)c1cc[nH]c1')      # clean
    with pytest.raises(ValueError, match='round-trip'):
        assert_round_trip(Mangler(), 'C/C=C/[C@@H](F)c1cc[nH]c1')  # slash direction flipped


# --- pocket modes --------------------------------------------------------------------

def test_pocket_modes_are_a_condition_not_three_paths():
    rec = _rec(pocket_residues=[('ALA410', 3.33), ('HIS372', 3.56)],
               pocket_contacts='C1    C  ALA410.CB       A       3.33     - | hydrophobic contact')
    assert render_pocket(rec, 'none') == ''
    assert 'POCKET RESIDUES WITHIN 5.0 A' in render_pocket(rec, 'residues')
    assert 'MEASURED POCKET CONTACTS' in render_pocket(rec, 'contacts')
    # contacts is the expensive one; residues is the cheap one. Keep the gap visible.
    assert len(render_pocket(rec, 'contacts')) > len(render_pocket(rec, 'residues'))
    with pytest.raises(ValueError):
        render_pocket(rec, 'pocket')


def test_pocket_mode_changes_the_prompt_group():
    rec = _rec(pocket_residues=[('ALA410', 3.33)])
    assert prompt_group_key(rec, 'M1', 'none') != prompt_group_key(rec, 'M1', 'residues')


# --- grouped sampling ----------------------------------------------------------------

def test_two_products_for_one_plan_rotate_without_replacement():
    """The case the brief names: one plan, two products. Both must be presented."""
    recs = [_rec(product='CC(C)Oc1ccccc1', pair_uid='a'),
            _rec(product='FC(F)(F)Oc1ccccc1', pair_uid='b')]
    s = GroupedSampler(recs, ['M3-M'])
    gk = s.epoch_order()[0]
    assert len(s.groups) == 1, 'identical prompts must collapse to ONE group'
    drawn = [s.sample(gk)[0] for _ in range(2)]
    assert sorted(drawn) == [0, 1], 'both products must appear before either repeats'


def test_a_plan_with_many_products_gets_one_unit_for_R():
    recs = [_rec(product='C%d' % i, pair_uid=str(i)) for i in range(10)] + \
           [_rec(hypothesis='a different idea', strategy='a different test',
                 product='CCl', pair_uid='x')]
    s = GroupedSampler(recs, ['M3-R'])
    gk = [g for g in s.groups if g[0] == 'M3-R'][0]
    plans = [s.sample(gk)[1] for _ in range(4)]
    # Two distinct plans, alternating -- the 10-product plan is not 10x more likely.
    assert len(set(plans)) == 2
    assert plans[0] != plans[1]


def test_sampler_state_round_trips_for_resume():
    recs = [_rec(product='CC(C)Oc1ccccc1', pair_uid='a'),
            _rec(product='FC(F)(F)Oc1ccccc1', pair_uid='b')]
    s = GroupedSampler(recs, ['M3-M'])
    gk = s.epoch_order()[0]
    first = s.sample(gk)[0]
    st = s.state_dict()
    s2 = GroupedSampler(recs, ['M3-M'])
    s2.load_state_dict(st)
    assert s2.sample(gk)[0] == s.sample(gk)[0] != first


def test_fanout_report_counts_groups_not_rows():
    recs = [_rec(product='C%d' % i, pair_uid=str(i)) for i in range(4)]
    rep = GroupedSampler(recs, ['M3-M']).fanout_report()['M3-M']
    assert rep['n_groups'] == 1 and rep['max_fanout'] == 4
    assert rep['fanout_fractions']['4-9'] == 1.0
    # The comparator sees four rows where the sampler sees one group. That difference
    # IS the thing being controlled for.
    assert len(row_uniform_order(recs, ['M3-M'])) == 4


# --- per-field loss, real tensors, CPU ------------------------------------------------

def test_field_loss_is_zero_where_the_model_is_certain_and_masks_the_prompt():
    """Real torch, tiny tensors. Checks the causal shift is applied once and that a
    masked prompt contributes nothing -- the two ways a mask silently goes wrong."""
    torch = pytest.importorskip('torch')
    from sarsmith_model.masking import field_losses
    V, T = 7, 6
    labels = torch.tensor([[-100, -100, 3, 4, 5, 6]])     # first two are prompt
    logits = torch.full((1, T, V), -10.0)
    for t in range(T - 1):                                  # position t predicts t+1
        nxt = labels[0, t + 1].item()
        if nxt != -100:
            logits[0, t, nxt] = 20.0
    out = field_losses(logits, labels, [('product', 2, 6)])
    assert out['product'] < 1e-3, 'confident correct predictions must give ~0 loss'
    # Shifting the wrong way would score the prompt positions and blow this up.
    bad = field_losses(logits.roll(1, dims=1), labels, [('product', 2, 6)])
    assert bad['product'] > out['product']


# --- X->Y, the objective-free warm-up -------------------------------------------------

def test_xy_warmup_carries_no_objective_and_stays_disabled_by_default():
    """P-XY is the one task with no objective. Its prompt must not mention one, and a
    record with no objective at all must still serialize -- that is the point of it."""
    rec = _rec(objective=None)
    body = render_prompt_body(rec, 'P-XY')
    assert 'OBJECTIVE' not in body and rec.parent_smiles in body
    assert rec.product not in body
    enc = encode_example(CharTok(), rec, 'P-XY')
    assert [f for f, _, _ in enc['field_spans']] == ['product']
    assert all(l == -100 for l in enc['labels'][:enc['n_prompt_tokens']])
    # Disabled by default, and its instruction is its own -- reusing M1's would imply a
    # goal the record does not carry.
    assert eligible_tasks(rec) == [] and eligible_tasks(rec, include_partial=True) == ['P-XY']
    from sarsmith_model.tasks import INSTRUCTIONS
    assert INSTRUCTIONS['P-XY'] != INSTRUCTIONS['M1']
