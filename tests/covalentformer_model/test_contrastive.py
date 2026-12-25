"""Tests for the OPTIONAL, DISABLED plan-product contrastive term.

The five cases the spec names -- label swaps, length normalization, gradient
direction, shared-positive exclusion, and zero loss with no eligible negatives -- plus
the two this file exists to guarantee:

* the default configuration cannot touch the matched M1/M2/M3 comparison
  (``test_disabled_is_bit_identical``, checked by OBJECT IDENTITY);
* the two scores are taken over the SAME product tokens
  (``test_same_target_tokens_enforced``), because two scores over different token sets
  make the margin's sign meaningless and nothing downstream would notice.

``test_no_eligible_negatives_gives_exact_zero`` is the case that silently NaNs or
silently trains on nothing, so it asserts on the exact float and on ``n_terms``.
"""
import math

import pytest

torch = pytest.importorskip('torch')
rdkit = pytest.importorskip('rdkit')

from covalentformer_model.contrastive import (ContrastiveConfig, ContrastCandidate,
                                              EXCLUSION_REASONS, apply_aux,
                                              assert_no_product_in_prompt,
                                              contrastive_aux_loss, contrastive_loss,
                                              contrastive_term, find_eligible_contrasts,
                                              paraphrase_plan, plan_conditions,
                                              plan_preference_report,
                                              plan_product_score, score_plan_pair,
                                              screen_contrast, strategy_similarity,
                                              symmetric_contrastive_term)
from covalentformer_model.tasks import Record


# ---------------------------------------------------------------------------
# 1. DISABLED BY DEFAULT -- the governing constraint.
# ---------------------------------------------------------------------------

def test_default_config_is_disabled():
    assert ContrastiveConfig().enabled is False
    assert ContrastiveConfig().weight == 0.1
    assert ContrastiveConfig().temperature == 1.0


def test_disabled_is_bit_identical():
    """Identity, not equality: nothing is added, so nothing can round differently."""
    cfg = ContrastiveConfig()
    # A NON-LEAF total, so grad_fn is a real node and the identity check below is not
    # trivially None-is-None.
    total = (torch.tensor(2.7182, requires_grad=True) * 2)
    assert total.grad_fn is not None
    pairs = [(torch.tensor(-1.0, requires_grad=True), torch.tensor(-0.5))]
    aux = contrastive_aux_loss(cfg, pairs)
    assert aux is None, 'a disabled term must return None, not a zero tensor'
    out = apply_aux(total, cfg, aux)
    assert out is total, 'apply_aux must return the SAME object while the term is off'
    assert out.grad_fn is total.grad_fn


def test_enabled_actually_adds_a_term():
    cfg = ContrastiveConfig(enabled=True)
    total = torch.tensor(1.0, requires_grad=True)
    pairs = [(torch.tensor(-2.0, requires_grad=True), torch.tensor(-0.1))]
    aux = contrastive_aux_loss(cfg, pairs)
    assert aux is not None
    out = apply_aux(total, cfg, aux)
    assert out is not total
    assert float(out.detach()) > 1.0


def test_enabled_but_no_pairs_still_returns_none():
    """Enabled with nothing eligible must not inject a constant into the loss."""
    cfg = ContrastiveConfig(enabled=True)
    total = torch.tensor(1.0, requires_grad=True)
    assert contrastive_aux_loss(cfg, []) is None
    assert apply_aux(total, cfg, contrastive_aux_loss(cfg, [])) is total


def test_bad_temperature_refused():
    with pytest.raises(ValueError):
        ContrastiveConfig(temperature=0.0)
    with pytest.raises(ValueError):
        contrastive_term(torch.tensor(0.0), torch.tensor(0.0), temperature=-1.0)


# ---------------------------------------------------------------------------
# 2. The loss term: label swaps, gradient direction, zero case.
# ---------------------------------------------------------------------------

def test_label_swap_flips_the_loss():
    """Swapping which plan is called 'right' must move the loss the other way."""
    s_good, s_bad = torch.tensor(-0.5), torch.tensor(-3.0)
    correct = contrastive_term(s_good, s_bad)       # right scores higher -> small
    swapped = contrastive_term(s_bad, s_good)       # labels swapped       -> large
    assert float(correct) < float(swapped)
    # softplus is symmetric about the margin: f(x) - f(-x) == x
    assert float(swapped) - float(correct) == pytest.approx(2.5, abs=1e-5)


def test_label_swap_in_the_screen_is_a_different_comparison():
    """The screen is ORDERED: (A right, B wrong) and (B right, A wrong) are two rows."""
    a = _episode('ep_a', 'c1ccccc1CCO', 'raise potency', 'add a fluorine ortho to the ring',
                 ['c1ccccc1CCF'])
    b = _episode('ep_b', 'c1ccccc1CCO', 'raise potency',
                 'extend the linker with a basic amine tail', ['c1ccccc1CCNCCN'])
    out = find_eligible_contrasts([a, b])
    assert out['report']['n_comparisons_screened'] == 2


def test_gradient_direction():
    """The gradient must push the RIGHT plan's score up and the WRONG plan's down."""
    s_right = torch.tensor(-2.0, requires_grad=True)
    s_wrong = torch.tensor(-1.0, requires_grad=True)
    loss = contrastive_term(s_right, s_wrong, temperature=1.0)
    loss.backward()
    assert s_right.grad is not None and s_wrong.grad is not None
    assert float(s_right.grad) < 0, 'lowering the loss must RAISE s(right, Y)'
    assert float(s_wrong.grad) > 0, 'lowering the loss must LOWER s(wrong, Y)'
    assert float(s_right.grad) == pytest.approx(-float(s_wrong.grad), abs=1e-6)


def test_temperature_scales_the_gradient():
    def grad_at(T):
        r = torch.tensor(-2.0, requires_grad=True)
        w = torch.tensor(-1.0)
        contrastive_term(r, w, temperature=T).backward()
        return abs(float(r.grad))
    assert grad_at(0.5) > grad_at(1.0) > grad_at(4.0)


def test_no_eligible_negatives_gives_exact_zero():
    """The case that silently NaNs or silently trains on nothing."""
    out = contrastive_loss([], ContrastiveConfig())
    assert out['n_terms'] == 0
    assert float(out['loss']) == 0.0
    assert not torch.isnan(out['loss'])
    assert torch.isfinite(out['loss'])
    # And it does not poison a sum it is added into.
    total = torch.tensor(3.0)
    assert float(total + out['loss']) == 3.0


def test_symmetric_term_needs_both_directions():
    """One direction alone is satisfiable by a model that simply likes plan A."""
    # Plan A wins on product A, but plan B loses on product B.
    # Each argument is the (s_right, s_wrong) PAIR for that product.
    one_sided = symmetric_contrastive_term((torch.tensor(-0.1), torch.tensor(-3.0)),
                                           (torch.tensor(-3.0), torch.tensor(-0.1)))
    both = symmetric_contrastive_term((torch.tensor(-0.1), torch.tensor(-3.0)),
                                      (torch.tensor(-0.1), torch.tensor(-3.0)))
    assert float(both) < float(one_sided)


def test_contrastive_loss_counts_right_preferences():
    pairs = [(torch.tensor(-0.1), torch.tensor(-2.0)),
             (torch.tensor(-2.0), torch.tensor(-0.1))]
    out = contrastive_loss(pairs, ContrastiveConfig())
    assert out['n_terms'] == 2
    assert out['n_right_preferred'] == 1


# ---------------------------------------------------------------------------
# 3. Scoring: product tokens only, mean not sum, same tokens both sides.
# ---------------------------------------------------------------------------

_ALPHABET = 96


class TinyTok:
    """Fast character-level stub with real offset mapping and a chat template.

    Character-level on purpose: a span error of one token is an error of one
    character, so the product-span assertions below can actually see it.
    """
    is_fast = True
    eos_token_id = 0

    def _id(self, c):
        return 1 + (ord(c) % _ALPHABET)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        out = {'input_ids': [self._id(c) for c in text]}
        if return_offsets_mapping:
            out['offset_mapping'] = [(i, i + 1) for i in range(len(text))]
        return out

    def decode(self, ids, skip_special_tokens=False):
        return ''.join(chr(i - 1) for i in ids if i != self.eos_token_id)

    def convert_ids_to_tokens(self, ids):
        return [str(i) for i in ids]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        s = ''.join('<|%s|>%s' % (m['role'], m['content']) for m in messages)
        return s + ('<|assistant|>' if add_generation_prompt else '')


class _Out:
    def __init__(self, logits):
        self.logits = logits


class ConstLM(torch.nn.Module):
    """Logits identical at every position, so per-token log probability depends only on
    the token id.  Exactly what a length-normalization test needs."""

    def __init__(self, vocab=_ALPHABET + 2):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(vocab))

    def forward(self, input_ids=None, **kw):
        B, T = input_ids.shape
        return _Out(self.bias.view(1, 1, -1).expand(B, T, -1))


class ContextLM(torch.nn.Module):
    """A causal bag-of-prefix model: position t sees the mean embedding of 0..t.
    Crude, but genuinely plan-dependent, which is what the pair tests need."""

    def __init__(self, vocab=_ALPHABET + 2, d=16):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, d)
        self.out = torch.nn.Linear(d, vocab)

    def forward(self, input_ids=None, **kw):
        h = self.emb(input_ids)
        denom = torch.arange(1, h.size(1) + 1, dtype=h.dtype).view(1, -1, 1)
        return _Out(self.out(h.cumsum(1) / denom))


def _rec(product='CCO', hypothesis='the ring is too lipophilic',
         strategy='add a polar group at the para position'):
    return Record(parent_smiles='c1ccccc1CCO', objective='raise aqueous solubility',
                  hypothesis=hypothesis, strategy=strategy, product=product)


def test_score_is_length_normalized():
    """MEAN, not sum: a longer product of identical tokens scores the same."""
    torch.manual_seed(0)
    model, tok = ConstLM(), TinyTok()
    short = plan_product_score(model, tok, _rec(product='CC'))
    long_ = plan_product_score(model, tok, _rec(product='CCCC'))
    assert float(short) == pytest.approx(float(long_), abs=1e-6)
    assert float(short) < 0.0


def test_score_covers_product_tokens_only():
    """Changing the product changes the score; changing only the HYPOTHESIS text
    changes it too (the plan is in the prompt), but the token COUNT follows the
    product, not the prompt."""
    model, tok = ConstLM(), TinyTok()
    _, ids_short = plan_product_score(model, tok, _rec(product='CC'), return_tokens=True)
    _, ids_long = plan_product_score(model, tok, _rec(product='CCCC'), return_tokens=True)
    assert len(ids_short) == 2 and len(ids_long) == 4
    _, ids_other_plan = plan_product_score(
        model, tok, _rec(product='CC', strategy='swap the amide for a sulfonamide'),
        return_tokens=True)
    assert ids_other_plan == ids_short, 'the scored tokens are the PRODUCT, not the plan'


def test_same_target_tokens_enforced():
    """Two scores over different token sets make the margin meaningless."""
    model, tok = ContextLM(), TinyTok()
    right = _rec(product='CCO', strategy='add a morpholine at the benzylic carbon')
    wrong = _rec(product='CCO', strategy='replace the ring with a pyridine')
    s_r, s_w, ids = score_plan_pair(model, tok, right, wrong)
    assert len(ids) == 3
    assert float(s_r.detach()) != float(s_w.detach()), \
        'the fake model must at least be plan-dependent'
    # Now break it on purpose: a different product on one side.
    with pytest.raises(ValueError, match='different product tokens'):
        score_plan_pair(model, tok, right, _rec(product='CCN',
                                                strategy='replace the ring with a pyridine'))


def test_score_pair_is_differentiable_end_to_end():
    """The loss path must keep its graph: score_plan_pair defaults to no_grad=False."""
    torch.manual_seed(0)
    model, tok = ContextLM(), TinyTok()
    right = _rec(product='CCO', strategy='add a morpholine at the benzylic carbon')
    wrong = _rec(product='CCO', strategy='replace the ring with a pyridine')
    s_r, s_w, _ = score_plan_pair(model, tok, right, wrong)
    loss = contrastive_term(s_r, s_w)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, 'no gradient reached the model'
    assert all(torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0


class EchoLM(torch.nn.Module):
    """At position i, all the probability mass sits on the token AT position i.

    This is the model shape that can detect an off-by-one in the causal shift, and
    ConstLM cannot: ConstLM's logits are position-independent, so `logprobs[t0:t1]`
    (unshifted) and `logprobs[t0-1:t1-1]` (correct) are identical and an off-by-one
    passes silently. Here the UNSHIFTED reading scores every target perfectly, because
    position t holds exactly the token being predicted at t, while the CORRECT reading
    scores a target only when it equals its predecessor. The two answers differ by a
    wide margin that no rounding can close.
    """

    def __init__(self, vocab=_ALPHABET + 2):
        super().__init__()
        self.vocab = vocab
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, input_ids=None, **kw):
        B, T = input_ids.shape
        lg = torch.full((B, T, self.vocab), -10.0)
        lg.scatter_(-1, input_ids.unsqueeze(-1), 10.0)
        return _Out(lg * self.scale)


def test_causal_shift_is_off_by_none():
    """Position i predicts token i+1, so target span [t0, t1) reads logits [t0-1, t1-1).

    With EchoLM the unshifted indexing is a perfect copy oracle and the shifted one is
    not, so the two differ enormously; the test first asserts the fixture CAN tell them
    apart, then that plan_product_score matches the shifted one.
    """
    tok, model = TinyTok(), EchoLM()
    rec = _rec(product='CCO')
    from covalentformer_model.collate import encode_example_offsets
    ex = encode_example_offsets(tok, rec, 'M3-M', pocket_mode='none')
    t0, t1 = [(a, b) for n, a, b in ex['field_spans'] if n == 'product'][0]
    ids = ex['input_ids']

    logits = model(input_ids=torch.tensor([ids])).logits
    lp = torch.log_softmax(logits.float(), dim=-1).detach()
    tgt = torch.tensor(ids[t0:t1])
    shifted = float(lp[0, t0 - 1:t1 - 1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean())
    unshifted = float(lp[0, t0:t1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean())
    assert unshifted > shifted + 1.0, (
        'the fixture cannot distinguish the two indexings, so it proves nothing')

    got = float(plan_product_score(model, tok, rec).detach())
    assert got == pytest.approx(shifted, abs=1e-4), (
        'plan_product_score is reading the WRONG logit positions')
    assert got != pytest.approx(unshifted, abs=1e-3)


def test_product_identity_never_in_the_prompt():
    assert_no_product_in_prompt('INPUT SMILES: c1ccccc1CCO\nOBJECTIVE: x', ['CCN'])
    with pytest.raises(AssertionError, match='leaked'):
        assert_no_product_in_prompt('INPUT SMILES: c1ccccc1CCO', ['c1ccccc1CCO'])


def test_scoring_refuses_a_task_without_a_product():
    """M3-R supervises no product, so there is nothing to score."""
    model, tok = ConstLM(), TinyTok()
    with pytest.raises(ValueError, match='exactly one product span'):
        plan_product_score(model, tok, _rec(), task='M3-R')


# ---------------------------------------------------------------------------
# 4. Eligibility.  Counted before anything is spent.
# ---------------------------------------------------------------------------

def _episode(uid, parent, objective, strategy, products, **flags):
    d = {'episode_uid': uid, 'paper_id': uid.split('_')[0], 'parent_smiles': parent,
         'objective': objective, 'hypothesis': 'h for ' + uid, 'strategy': strategy,
         'products': products}
    d.update(flags)
    return d


_A = _episode('pA_1', 'c1ccccc1CCO', 'raise potency',
              'add a fluorine ortho to the ring', ['c1ccccc1CCF'])
_B = _episode('pB_1', 'c1ccccc1CCO', 'raise potency',
              'extend the linker with a basic amine tail', ['c1ccccc1CCNCCN'])


def test_structural_criteria_reach_candidate_status():
    out = find_eligible_contrasts([_A, _B])
    rep = out['report']
    assert rep['n_comparisons_screened'] == 2
    assert rep['n_candidates_unverified'] == 2
    assert rep['n_eligible'] == 0, (
        'without an adjudicated source nothing is eligible; a different observed '
        'pairing is not automatically a negative')
    assert rep['status_counts']['incompatibility_unverified'] == 2
    assert rep['curated_source_supplied'] is False


def test_curated_source_promotes_a_candidate():
    curated = {frozenset(('pA_1', 'pB_1'))}
    out = find_eligible_contrasts([_A, _B], curated_incompatible=curated)
    assert out['report']['n_eligible'] == 2
    assert out['report']['curated_source_supplied'] is True
    assert all(c.eligible for c in out['eligible'])


def test_curated_callable_is_accepted():
    out = find_eligible_contrasts([_A, _B], curated_incompatible=lambda r, w: True)
    assert out['report']['n_eligible'] == 2


def test_shared_positive_exclusion():
    """Two plans that reach the SAME product: neither is wrong for it."""
    a = _episode('pA_1', 'c1ccccc1CCO', 'raise potency',
                 'fluorinate the ring ortho to the hydroxyl', ['c1ccccc1CCF'])
    b = _episode('pB_1', 'c1ccccc1CCO', 'raise potency',
                 'halogenate the benzylic carbon instead', ['c1ccccc1CCF'])
    c = screen_contrast(a, b, curated_incompatible=lambda *_: True)
    assert c.status == 'shared_product'
    assert not c.eligible
    rep = find_eligible_contrasts([a, b], curated_incompatible=lambda *_: True)['report']
    assert rep['n_eligible'] == 0
    assert rep['status_counts']['shared_product'] == 2


def test_partial_product_overlap_is_still_shared():
    a = _episode('pA_1', 'CCO', 'g', 'fluorinate the aromatic ring', ['CCF', 'CCN'])
    b = _episode('pB_1', 'CCO', 'g', 'lengthen the alkyl linker', ['CCN', 'CCBr'])
    assert screen_contrast(a, b, curated_incompatible=lambda *_: True).status == 'shared_product'


def test_paraphrase_exclusion():
    a = _episode('pA_1', 'CCO', 'g', 'introduce a polar morpholine substituent', ['CCF'])
    b = _episode('pB_1', 'CCO', 'g', 'add a polar morpholine substituent group', ['CCN'])
    c = screen_contrast(a, b, curated_incompatible=lambda *_: True)
    assert c.status == 'paraphrase_strategy'
    assert c.provenance['strategy_jaccard'] >= ContrastiveConfig().paraphrase_jaccard


def test_identical_strategy_exclusion():
    a = _episode('pA_1', 'CCO', 'g', 'add a polar morpholine ring', ['CCF'])
    b = _episode('pB_1', 'CCO', 'g', 'Add a polar morpholine ring.', ['CCN'])
    assert screen_contrast(a, b, curated_incompatible=lambda *_: True).status \
        == 'identical_strategy'


@pytest.mark.parametrize('flags,expected', [
    ({'retrospective': True}, 'retrospective'),
    ({'uncertain_scope': True}, 'uncertain_scope'),
    ({'series_intent': True}, 'uncertain_scope'),
])
def test_flag_exclusions(flags, expected):
    b = dict(_B)
    b.update(flags)
    assert screen_contrast(_A, b, curated_incompatible=lambda *_: True).status == expected


def test_different_parent_excluded():
    other = _episode('pC_1', 'c1ccccc1CCN', 'raise potency', 'a different tactic here',
                     ['c1ccccc1CCNC'])
    assert screen_contrast(_A, other, curated_incompatible=lambda *_: True).status \
        == 'different_parent'


def test_hold_g_fixed_is_the_default():
    other = _episode('pC_1', 'c1ccccc1CCO', 'improve metabolic stability',
                     'block the site of oxidation with fluorine', ['c1ccccc1CCBr'])
    assert screen_contrast(_A, other, curated_incompatible=lambda *_: True).status \
        == 'different_objective'
    loose = ContrastiveConfig(hold_g_fixed=False)
    assert screen_contrast(_A, other, loose, curated_incompatible=lambda *_: True).status \
        == 'eligible'


def test_same_paper_campaign_is_excluded_by_default():
    """Two episodes of one publication are two branches of one SAR campaign.

    Measured on D5K: ALL 186 comparisons that met every other criterion were
    same-paper, and reading them shows complementary exploration of one site, not two
    incompatible claims.  See the measured block in contrastive.py's docstring.
    """
    a = _episode('pA_1', 'c1ccccc1CCO', 'raise potency',
                 'fluorinate the aromatic ring', ['c1ccccc1CCF'])
    b = _episode('pA_2', 'c1ccccc1CCO', 'raise potency',
                 'lengthen the alkyl linker', ['c1ccccc1CCNCCN'])
    b['paper_id'] = a['paper_id'] = 'doc_14339'
    assert ContrastiveConfig().exclude_same_paper is True
    assert screen_contrast(a, b, curated_incompatible=lambda *_: True).status \
        == 'same_paper_campaign'
    loose = ContrastiveConfig(exclude_same_paper=False)
    assert screen_contrast(a, b, loose, curated_incompatible=lambda *_: True).status \
        == 'eligible'


def test_survey_does_not_overstate_the_count():
    """Ordered comparisons double-count; the survey says how many really there are."""
    out = find_eligible_contrasts([_A, _B], curated_incompatible=lambda *_: True)
    rep = out['report']
    assert rep['n_eligible'] == 2
    assert rep['eligible_survey']['n_distinct_episode_pairs'] == 1
    assert rep['eligible_survey']['n_distinct_papers'] == 2
    assert rep['eligible_survey']['n_same_paper'] == 0


def test_same_episode_is_not_a_contrast():
    a2 = dict(_B)
    a2['episode_uid'] = _A['episode_uid']
    assert screen_contrast(_A, a2, curated_incompatible=lambda *_: True).status \
        == 'same_episode'


def test_parent_is_canonicalized_before_grouping():
    a = _episode('pA_1', 'OCCc1ccccc1', 'g', 'fluorinate the aromatic ring', ['CCF'])
    b = _episode('pB_1', 'c1ccccc1CCO', 'g', 'lengthen the alkyl linker', ['CCN'])
    assert screen_contrast(a, b, curated_incompatible=lambda *_: True).status == 'eligible'


def test_report_prints_every_denominator():
    out = find_eligible_contrasts([_A, _B, _episode('pC_1', 'CCCCO', 'g', 'something else',
                                                    ['CCCCN'])])
    rep = out['report']
    for key in ('n_episodes', 'n_parent_groups', 'n_parent_groups_with_2plus',
                'n_comparisons_screened', 'n_eligible', 'n_candidates_unverified'):
        assert key in rep
    assert rep['n_episodes'] == 3
    assert rep['n_parent_groups'] == 2
    assert rep['n_parent_groups_with_2plus'] == 1


def test_empty_input_is_zero_not_a_crash():
    rep = find_eligible_contrasts([])['report']
    assert rep['n_eligible'] == 0 and rep['n_comparisons_screened'] == 0


def test_no_synthetic_negatives_are_manufactured():
    """find_eligible_contrasts only ever filters: nothing it returns was invented."""
    out = find_eligible_contrasts([_A, _B], curated_incompatible=lambda *_: True)
    uids = {_A['episode_uid'], _B['episode_uid']}
    for c in out['eligible']:
        assert c.provenance['right_episode_uid'] in uids
        assert c.provenance['wrong_episode_uid'] in uids
        assert c.products_right and c.products_wrong


def test_similarity_is_only_used_to_exclude():
    assert strategy_similarity('add a fluorine', 'add a fluorine') == 1.0
    assert strategy_similarity('add a fluorine', '') == 0.0
    assert 0.0 <= strategy_similarity('add a polar morpholine group',
                                      'extend the basic amine linker') < 0.5


def test_every_exclusion_reason_is_reachable():
    """One screened candidate proves nothing about the other twelve names."""
    base = dict(_A)
    seen = set()
    cases = [
        ('unparseable_parent', dict(parent_smiles='NOT_A_SMILES')),
        ('different_parent', dict(parent_smiles='CCCCCCCCO')),
        ('missing_objective', dict(objective=None)),
        ('missing_strategy', dict(strategy=None)),
        ('strategy_too_short', dict(strategy='add F')),
        ('identical_strategy', dict(strategy=_A['strategy'])),
        ('paraphrase_strategy', dict(strategy='add a fluorine ortho to the rings')),
        ('missing_product', dict(products=[])),
        ('shared_product', dict(products=list(_A['products']))),
        ('retrospective', dict(retrospective=True)),
        ('uncertain_scope', dict(uncertain_scope=True)),
        ('different_objective', dict(objective='improve metabolic stability')),
    ]
    for expected, override in cases:
        wrong = dict(_B)
        wrong.update(override)
        got = screen_contrast(base, wrong, curated_incompatible=lambda *_: True).status
        assert got == expected, '%s override produced %s' % (expected, got)
        seen.add(got)
    # The two remaining names have their own dedicated tests above.
    seen |= {'same_episode', 'same_paper_campaign', 'incompatibility_unverified'}
    assert seen == set(EXCLUSION_REASONS), 'unreachable: %r' % (
        sorted(set(EXCLUSION_REASONS) - seen),)


def test_contrastive_loss_accepts_a_generator():
    """A generator is natural when scores are produced lazily; iterating it twice would
    leave the loss right and n_right_preferred silently 0."""
    gen = ((torch.tensor(-0.1), torch.tensor(-2.0)) for _ in range(3))
    out = contrastive_loss(gen, ContrastiveConfig())
    assert out['n_terms'] == 3
    assert out['n_right_preferred'] == 3
    assert contrastive_aux_loss(ContrastiveConfig(enabled=True), (x for x in [])) is None


def test_oversized_parent_groups_are_skipped_not_clipped():
    """pairs[:cap] is i-major, so clipping keeps only comparisons whose RIGHT side is an
    early episode and biases the histogram behind a full denominator."""
    group = [_episode('p%d_1' % k, 'c1ccccc1CCO', 'raise potency',
                      'strategy number %d about distinct things' % k, ['c1ccccc1CC%s' % s])
             for k, s in enumerate(['F', 'Cl', 'Br', 'I'])]
    rep = find_eligible_contrasts(group, max_pairs_per_parent=4)['report']
    assert rep['n_skipped_oversized_groups'] == 1, '12 ordered pairs exceed the cap of 4'
    assert rep['n_comparisons_screened'] == 0, 'a skipped group contributes no rows'
    assert rep['skipped_oversized_group_sizes'] == [4]
    assert rep['n_episodes_in_skipped_groups'] == 4
    full = find_eligible_contrasts(group, max_pairs_per_parent=64)['report']
    assert full['n_comparisons_screened'] == 12
    assert full['n_skipped_oversized_groups'] == 0


# ---------------------------------------------------------------------------
# 5. Evaluation design.
# ---------------------------------------------------------------------------

def test_plan_conditions_omitted_is_none_not_empty():
    """An empty tag is a supervised value; a missing field must stay missing."""
    conds = plan_conditions('potency is limited by desolvation',
                            'introduce a polar group at C4',
                            crossed_strategy='a crossed strategy')
    assert conds['omitted'] is None
    assert conds['original'] == ('potency is limited by desolvation',
                                 'introduce a polar group at C4')
    assert conds['crossed'][1] == 'a crossed strategy'
    assert conds['paraphrased'] != conds['original']


def test_paraphrase_is_deterministic_and_content_preserving():
    a = paraphrase_plan('increase potency', 'introduce a polar group')
    b = paraphrase_plan('increase potency', 'introduce a polar group')
    assert a == b
    assert a == ('raise activity', 'add a polar group')


def test_plan_preference_report_denominators_and_caveat():
    rep = plan_preference_report(
        {'original': [-1.0, -1.2], 'crossed': [-2.0, -0.5], 'omitted': [-3.0, -3.1]},
        intended_edit_hits={'original': [True, False], 'crossed': [False, False]},
        crossed_redirects=[True, False, False])
    assert rep['conditions']['original']['n'] == 2
    assert rep['conditions']['crossed']['original_preferred_over_this'] == 0.5
    assert rep['conditions']['crossed']['original_preferred_denominator'] == 2
    assert rep['conditions']['original']['intended_edit_rate'] == 0.5
    assert rep['conditions']['omitted']['original_preferred_over_this'] == 1.0
    assert rep['crossed_plan_redirects_chemistry'] == pytest.approx(1 / 3)
    assert rep['crossed_plan_denominator'] == 3
    assert 'does not by itself establish scientific reasoning' in rep['interpretation_limit']


def test_plan_preference_report_handles_empty():
    rep = plan_preference_report({'original': []})
    assert rep['conditions']['original']['mean_score'] is None
    assert rep['conditions']['original']['n'] == 0


def test_disabled_changes_nothing_a_trainer_can_observe():
    """Integration-level version of the off-switch claim, for the contrastive term
    ALONE -- not combined with E, which the handoff defers.

    The RNG check matters as much as the loss check: a term that merely adds zero would
    still have drawn from the generator and desynchronised every later sample from the
    control arm, which no loss curve would show.
    """
    def step(use_feature):
        torch.manual_seed(1234)
        w = torch.nn.Parameter(torch.randn(8))
        total = (w ** 2).mean()
        if use_feature:
            cfg = ContrastiveConfig()                     # DEFAULT, i.e. disabled
            s_r = torch.tensor(-2.0, requires_grad=True)
            aux = contrastive_aux_loss(cfg, [(s_r, torch.tensor(-0.5))])
            total = apply_aux(total, cfg, aux)
            total.backward()
            return float(total.detach()), w.grad.clone(), torch.rand(3), s_r.grad
        total.backward()
        return float(total.detach()), w.grad.clone(), torch.rand(3), None

    with_f, without = step(True), step(False)
    assert with_f[0] == without[0]
    assert torch.equal(with_f[1], without[1])
    assert torch.equal(with_f[2], without[2]), 'the RNG stream diverged'
    assert with_f[3] is None, 'the disabled term produced a gradient'


def test_unparseable_parent_gets_its_own_reason():
    """Two identical unreadable parents are a data defect, not a mismatch; counting
    them as 'different_parent' would hide one as the other."""
    a = _episode('pA_1', 'NOT_A_SMILES', 'g', 'fluorinate the aromatic ring', ['CCF'])
    b = _episode('pB_1', 'NOT_A_SMILES', 'g', 'lengthen the alkyl linker', ['CCN'])
    assert screen_contrast(a, b, curated_incompatible=lambda *_: True).status \
        == 'unparseable_parent'
    good = _episode('pC_1', 'CCO', 'g', 'fluorinate the aromatic ring', ['CCF'])
    assert screen_contrast(a, good, curated_incompatible=lambda *_: True).status \
        == 'unparseable_parent'


# ---------------------------------------------------------------------------
# 6. Missing values arriving from pandas.
# ---------------------------------------------------------------------------

def test_present_normalizes_every_flavour_of_missing():
    import pandas as pd
    from covalentformer_model.contrastive import present
    for v in (None, float('nan'), pd.NA, '', '   ', '\t\n'):
        assert present(v) is None, repr(v)
    assert present('  CCO ') == 'CCO'
    assert present(42) == '42'
    with pytest.raises(TypeError):
        present(['CCO'])
    with pytest.raises(TypeError):
        present(True)


def test_nan_strategy_is_missing_not_present():
    """nan is TRUTHY, so `if not strategy` passed it straight through the missing check
    and nan.lower() raised three calls later.  Every caller loads from pandas."""
    a = _episode('pA_1', 'CCO', 'raise potency', float('nan'), ['CCF'])
    b = _episode('pB_1', 'CCO', 'raise potency', 'lengthen the alkyl linker', ['CCN'])
    assert screen_contrast(a, b, curated_incompatible=lambda *_: True).status \
        == 'missing_strategy'


def test_two_missing_objectives_do_not_count_as_the_same_objective():
    """The near miss that mattered more than the crash.

    With `or ''` both sides normalised to '' and compared EQUAL, so two rows with no
    objective at all would have sailed past a filter whose entire purpose is that the
    objective is held fixed.  With nan they compare UNEQUAL to each other -- including
    to themselves -- and land in `different_objective`, inflating the one bucket the
    headline result rests on.  Neither is right: an absent objective is not a
    comparable context.
    """
    for missing in (None, float('nan')):
        a = _episode('pA_1', 'CCO', missing, 'fluorinate the aromatic ring', ['CCF'])
        b = _episode('pB_1', 'CCO', missing, 'lengthen the alkyl linker', ['CCN'])
        got = screen_contrast(a, b, curated_incompatible=lambda *_: True).status
        assert got == 'missing_objective', '%r gave %s' % (missing, got)


def test_nan_fields_never_reach_a_text_routine():
    from covalentformer_model.contrastive import _norm_text, _tokens
    nan = float('nan')
    assert _norm_text(nan) is None
    assert _tokens(nan) == set()
    assert strategy_similarity(nan, 'add a polar morpholine ring') == 0.0


def test_nan_parent_is_unparseable_not_a_mismatch():
    a = _episode('pA_1', float('nan'), 'g', 'fluorinate the aromatic ring', ['CCF'])
    b = _episode('pB_1', 'CCO', 'g', 'lengthen the alkyl linker', ['CCN'])
    assert screen_contrast(a, b, curated_incompatible=lambda *_: True).status \
        == 'unparseable_parent'


def test_nan_products_are_dropped_not_stringified():
    a = _episode('pA_1', 'CCO', 'g', 'fluorinate the aromatic ring', [float('nan')])
    b = _episode('pB_1', 'CCO', 'g', 'lengthen the alkyl linker', ['CCN'])
    assert screen_contrast(a, b, curated_incompatible=lambda *_: True).status \
        == 'missing_product'
