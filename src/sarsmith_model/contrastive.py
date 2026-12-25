"""Plan-product contrastive alignment -- OPTIONAL, DISABLED BY DEFAULT.

STATUS: off.  ``ContrastiveConfig.enabled`` defaults to False and
``contrastive_aux_loss`` returns ``None`` in that state.  ``apply_aux`` returns the
*same tensor object* it was given, so a trainer that opts in with::

    aux = contrastive_aux_loss(cfg, ...)      # None while disabled
    total = apply_aux(total, cfg, aux)        # returns `total` unchanged

is bit-identical to a trainer that has never heard of this file.  That identity is
what ``test_contrastive.py::test_disabled_is_bit_identical`` asserts, by object
identity rather than by numeric comparison.

ELIGIBILITY FIRST, TRAINING SECOND
----------------------------------
A negative here is a claim that a particular plan is the WRONG plan for a particular
product.  The corpus does not contain that claim.  It contains observed pairings, and
two papers pursuing the same parent with different strategies are usually BOTH right --
different valid routes, or the same route described twice.  So:

* A different observed pairing is NOT automatically a negative.
* Alternative valid strategies, paraphrases, shared products, retrospective
  descriptions and uncertain scope are all EXCLUDED, each with its own counter.
* Mutual incompatibility cannot be established from text similarity.  The automatic
  screen therefore produces CANDIDATES, and a candidate becomes eligible only when a
  curated source marks that specific comparison mutually incompatible
  (``ContrastiveConfig.require_curated_incompatibility``, default True).  With no
  curated source the eligible count is zero, and zero is the honest answer, not a bug
  to work around.
* NO SYNTHETIC RELABELLING TO INFLATE n.  There is no code path in this file that
  manufactures a negative; ``find_eligible_contrasts`` only ever filters.

``find_eligible_contrasts`` prints the denominator beside every count, because a
broken join and a genuinely empty result look identical from a single rate.

COUNT BEFORE SPENDING.  Call ``find_eligible_contrasts`` and read
``report['n_eligible']`` before committing any training resource.  If it is too small,
this objective is retained as an EVALUATION only -- see ``plan_preference_report``,
which needs no training at all.

MEASURED ON THE FULL COMBINED D5K, 2026-12-25.  THAT COUNT IS ZERO.
--------------------------------------------------------------------
Counted twice: once on the Claude ingest alone, then again on the whole corpus after
the panels landed, because the scarce ingredient here is a CROSS-PAPER, SAME-PARENT
comparison and the chance of two different papers sharing a parent rises with the
number of papers.  A zero measured on one arm would not have been a property of D5K.

Population follows RECONCILIATION.json exactly: primary-passing readings, GPT all
papers + Claude FRESH papers only (the shared 300 carried on the GPT side).  That
reproduces the reconciled headline, 4,886 publications / 139,360 pair rows, so this
funnel and the data owner's counts stand on the same denominator.  Run over the RAW
tables rather than the panel views, because the panels have the program holdouts
already removed and this question is about the corpus, not about a modelling split.

                                   Claude arm     COMBINED D5K
    publications                        2,297            4,886
    (episode, parent) rows              7,079            7,909
    distinct canonical parents          6,004            6,826
    parents with 2+ episodes              784              787
    ordered comparisons screened        3,086            3,116
    of those, CROSS-PAPER                 212              326
    ELIGIBLE                                0                0

The ingredient did grow, and more than either arm alone explains: GPT contributes 38
cross-paper comparisons and Claude-fresh 168, but the combined corpus has 326, so 120
exist ONLY because the two arms were merged.  Doubling the pool still did not make the
zero move, and the reason it did not is a property of the literature rather than of
this screen: only 81 of 6,826 parent molecules (1.19%) appear in more than one paper
at all.  Papers explore disjoint chemical series.  The 326 are not 326 independent
objects either -- they reduce to 160 distinct unordered episode pairs over 102 paper
pairs.  ``n_skipped_oversized_groups`` is 0, so these are complete denominators.

THE OBJECTIVE FILTER IS THE BINDING CONSTRAINT, AND IT IS NOT A STRING ARTEFACT.
All 326 cross-paper comparisons die on ``different_objective``, and a filter that
rejects 326 out of 326 should be assumed broken until shown otherwise: objectives are
free text, so a byte-identical match across two papers is nearly impossible by
construction, which would make the zero definitional rather than scientific.  So the
objective test was relaxed from equality to content-word Jaccard and re-run::

    max similarity over all 326    0.364      <- the single closest pair in all of D5K
    median                         0.000
    >= 0.5                             0
    >= 0.3                             8  -> and all 8 then fail uncertain_scope

Nothing survives at any threshold a reader would accept, so the exclusion is real: the
objectives genuinely differ.  The closest pair is worth keeping, because it shows what
would happen if the gate were dropped.  Two adenosine-receptor papers, both probing the
sugar-binding subdomain, are the most similar objectives in the corpus -- and their
strategies are "put a small alkyl substituent on one sugar position of agonists already
selective for each subtype" versus "make the sugar-ring change on ligands whose N6
substitution already gives high A1 potency".  Those are COMPLEMENTARY, not mutually
incompatible.  Training on that pair would teach the model that a correct plan is
wrong.  The best candidate D5K has is a false negative.

Dropping ``hold_g_fixed`` admits 146 of the 326 (160 still fail uncertain_scope, 10
shared_product, 10 retrospective), and clearing the scope flags as well admits 306.
That is the honest sensitivity of the result and it is reported here rather than
buried: the zero rests on the spec's "comparable target context" requirement, and the
numbers above are why that requirement is correct rather than conservative.

The same-paper finding from the first count stands unchanged.  186 same-paper
comparisons met every other structural criterion.  Reading four of them settles what
they are: one paper's objective "optimise potency further, beyond the first round of
Topliss analogues" against the strategies "replace the whole benzyl with fused and
heteroaromatic ring systems" and "replace the benzyl with a plain short alkyl, then
saturated rings of increasing size".  Two branches of one campaign, deliberately run
in sequence by the same chemists -- textbook "alternative valid strategies", which the
spec excludes.  Calling either the WRONG plan for the other's product would be false.
Hence ``exclude_same_paper=True``, counted as its own named exclusion rather than
folded into the total.

Conclusion, recorded here so it is not re-derived: on this corpus the contrastive
objective is an EVALUATION, not a training signal.  No GPU time, no training resource,
no adapter.  Reviving it as a loss requires an adjudicated contrast set that does not
exist, and building one is a reader task, not a code change.

Reproduce with ``find_eligible_contrasts`` over one row per (episode_uid,
parent_smiles); the flag mapping used was
``retrospective <- hypothesis_role == 'post_hoc_explanation'`` and
``uncertain_scope <- intent_class != 'author_stated_intent' or hypothesis_role in
{unclear, background_only, missing} or basis == 'unclear'``.

THE TWO SCORES MUST SHARE THEIR TARGET TOKENS
---------------------------------------------
``s(plan, Y)`` is the mean conditional log probability over PRODUCT TOKENS ONLY.  If
the right-plan and wrong-plan scores were taken over different token sets the
comparison would be between two different quantities and the sign of the loss would be
meaningless.  ``score_plan_pair`` therefore asserts the two product token-id lists are
identical and raises if they are not.

NEVER EXPOSE PRODUCT IDENTITY THROUGH PROMPT TEXT.  ``assert_no_product_in_prompt``
is called on every prompt this module builds.

WHAT THIS CAN AND CANNOT SHOW
-----------------------------
``plan_preference_report`` measures whether the model's likelihood prefers the plan
that was actually paired with a product, and whether a crossed plan redirects the
generated chemistry.  A MODEL RESPONDING TO A CHANGED PROMPT DOES NOT BY ITSELF
ESTABLISH SCIENTIFIC REASONING.  Sensitivity to the plan text is a necessary condition
and nothing more: a model that keyed on one vocabulary item would pass it.  Any
scientific claim needs the human check, not this report.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field as _field
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Configuration.  DISABLED.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContrastiveConfig:
    """Off by default.  Temperature 1 and weight 0.1 are the spec's starting values;
    both are tuned on dev only."""
    enabled: bool = False
    weight: float = 0.1
    temperature: float = 1.0
    # Eligibility.
    hold_g_fixed: bool = True          # isolate plan use by keeping the objective fixed
    # >= this content-word Jaccard means the two strategies are treated as a paraphrase
    # and the comparison is dropped.  0.5 rather than something higher because the two
    # error directions are not symmetric: a false paraphrase call costs recall, while
    # letting a real paraphrase through manufactures a negative out of two descriptions
    # of the same idea, which is the failure this whole screen exists to prevent.
    paraphrase_jaccard: float = 0.5
    require_curated_incompatibility: bool = True
    min_strategy_tokens: int = 3
    symmetric_when_two_products: bool = True
    # Two episodes of ONE publication are two branches of one SAR campaign, not two
    # competing claims: "replace the benzyl with fused heteroaromatics" and "replace the
    # benzyl with short alkyls" are both things the same chemists did, on purpose, in
    # sequence.  That is the spec's "alternative valid strategies" exclusion, and on
    # D5K it is not a corner case -- see the measured block in this module's docstring.
    exclude_same_paper: bool = True

    def __post_init__(self) -> None:
        if self.temperature <= 0:
            raise ValueError('temperature must be positive, got %r' % (self.temperature,))
        if not 0.0 < self.paraphrase_jaccard <= 1.0:
            raise ValueError('paraphrase_jaccard must be in (0, 1]')


EXCLUSION_REASONS = (
    'unparseable_parent',
    'different_parent',
    'missing_objective',
    'different_objective',
    'missing_strategy',
    'strategy_too_short',
    'identical_strategy',
    'paraphrase_strategy',
    'missing_product',
    'shared_product',
    'retrospective',
    'uncertain_scope',
    'same_episode',
    'same_paper_campaign',
    'incompatibility_unverified',
)


@dataclass(frozen=True)
class ContrastCandidate:
    """One (right plan, wrong plan, product) comparison, eligible or not.

    ``status`` is 'eligible' or one of ``EXCLUSION_REASONS``.  A candidate that failed
    only ``incompatibility_unverified`` met every structural criterion and awaits
    adjudication -- it is reported separately and is NOT trained on.
    """
    parent_smiles: str
    objective: str
    plan_right: Tuple[str, str]        # (hypothesis, strategy)
    plan_wrong: Tuple[str, str]
    products_right: FrozenSet[str]
    products_wrong: FrozenSet[str]
    status: str
    provenance: Dict[str, object] = _field(default_factory=dict)

    @property
    def eligible(self) -> bool:
        return self.status == 'eligible'


# ---------------------------------------------------------------------------
# Eligibility screen.
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP = frozenset("""a an the of to in on for by with and or as at is are was were be
been being this that these those it its from into than then so such we our their his
her they them he she you i not no nor but if when which who whom whose while during
about after before between through over under against within without because since
where what how there here upon toward towards across along among around
via using used use can could may might will would should shall do does did done has
have had having more most less least very much many few other another same different
both each any all some one two three new novel also further thus therefore however""".split())


def present(value) -> Optional[str]:
    """A present, stripped string, or None.  THE ONLY WAY A FIELD ENTERS THIS MODULE.

    Every caller of this screen loads from pandas, where a missing cell is ``nan`` --
    and ``nan`` is TRUTHY.  Before this existed, ``if not strategy`` passed a missing
    strategy straight through the missing-field check and ``nan.lower()`` then raised
    an AttributeError three calls later; a missing objective raised in the same way.
    Worse than the crash was the near miss: ``nan`` reaching an equality comparison
    compares unequal to everything including itself, so a missing objective on both
    sides would have read as "different objectives" and been excluded for the wrong
    reason, inflating one bucket of the histogram the whole result rests on.

    Mirrors ``tasks.Record.get_field``: None, NaN, pandas.NA and whitespace-only are all
    ABSENT, and a container is a structural error in the caller rather than a value.
    """
    if value is None:
        return None
    if isinstance(value, (list, dict, tuple, set)):
        raise TypeError('a field value must be a string or a missing scalar, never %s'
                        % type(value).__name__)
    if isinstance(value, bool):
        raise TypeError('a text field must not carry a flag')
    if not isinstance(value, str):
        try:
            if value != value:                   # NaN is the only value unequal to itself
                return None
        except (TypeError, ValueError):
            return None                          # pandas.NA raises on comparison
        try:
            import pandas as _pd
            if _pd.isna(value):
                return None
        except Exception:
            pass
        value = str(value)
    value = value.strip()
    return value or None


def _tokens(text) -> Set[str]:
    text = present(text)
    if not text:
        return set()
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOP and len(w) > 2}


def strategy_similarity(a, b) -> float:
    """Jaccard over content words.  A crude paraphrase detector ON PURPOSE.

    It is used only to EXCLUDE: a high score means "too similar to risk calling these
    different strategies".  It never promotes a pair to eligible, so its false
    positives cost recall, not correctness.
    """
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _norm_smiles(s) -> Optional[str]:
    s = present(s)
    if s is None:
        return None
    try:
        from rdkit import Chem
        m = Chem.MolFromSmiles(s)
        if m is None:
            return None
        return Chem.MolToSmiles(m)
    except Exception:
        return s


def _norm_text(s) -> Optional[str]:
    """Lowercase content characters only, for exact-equality checks on free text.

    Returns None for an absent value, NEVER ''.  Two missing objectives must not
    compare equal and so must not pass a "same objective" test by both being blank.
    """
    s = present(s)
    if s is None:
        return None
    return ' '.join(_WORD_RE.findall(s.lower()))


def screen_contrast(right: dict, wrong: dict, cfg: Optional[ContrastiveConfig] = None,
                    curated_incompatible=None) -> ContrastCandidate:
    """Screen one ordered comparison.  Returns the candidate with its ``status``.

    ``right`` / ``wrong`` -- dicts with ``parent_smiles``, ``objective``,
    ``hypothesis``, ``strategy``, ``products`` (iterable of SMILES) and optional flags
    ``retrospective``, ``uncertain_scope``, ``series_intent``, ``episode_uid``.

    ``curated_incompatible`` -- a set of frozensets of episode_uid pairs, or a callable
    ``(right, wrong) -> bool``, from an adjudicated source.  Nothing in this file
    creates one.
    """
    cfg = cfg or ContrastiveConfig()

    pr = _norm_smiles(right.get('parent_smiles'))
    pw = _norm_smiles(wrong.get('parent_smiles'))
    prod_r = frozenset(x for x in (_norm_smiles(s) for s in right.get('products') or ()) if x)
    prod_w = frozenset(x for x in (_norm_smiles(s) for s in wrong.get('products') or ()) if x)
    obj_r, obj_w = present(right.get('objective')), present(wrong.get('objective'))
    sr, sw = present(right.get('strategy')), present(wrong.get('strategy'))
    cand = dict(parent_smiles=pr or '', objective=obj_r or '',
                plan_right=(present(right.get('hypothesis')) or '', sr or ''),
                plan_wrong=(present(wrong.get('hypothesis')) or '', sw or ''),
                products_right=prod_r, products_wrong=prod_w,
                provenance={'right_episode_uid': right.get('episode_uid'),
                            'wrong_episode_uid': wrong.get('episode_uid'),
                            'right_paper_id': right.get('paper_id'),
                            'wrong_paper_id': wrong.get('paper_id'),
                            'strategy_jaccard': None})

    def out(status: str) -> ContrastCandidate:
        return ContrastCandidate(status=status, **cand)

    # Start on the SAME PARENT.  An unparseable parent gets its own reason rather than
    # being counted as "different": two identical unreadable strings are not a
    # mismatch, and a histogram that conflates them hides a data defect as a
    # scientific one.
    if pr is None or pw is None:
        return out('unparseable_parent')
    if pr != pw:
        return out('different_parent')
    if (right.get('episode_uid') is not None
            and right.get('episode_uid') == wrong.get('episode_uid')):
        # One episode's own two descriptions are not two competing strategies.
        return out('same_episode')
    if (cfg.exclude_same_paper and right.get('paper_id') is not None
            and right.get('paper_id') == wrong.get('paper_id')):
        return out('same_paper_campaign')
    # Prefer holding G fixed, to isolate plan use rather than objective use.
    if cfg.hold_g_fixed:
        # None != None is False in Python, so two MISSING objectives would compare equal
        # and silently pass a filter whose whole point is that the objective is held
        # fixed. An absent objective is not a comparable context.
        if obj_r is None or obj_w is None:
            return out('missing_objective')
        if _norm_text(obj_r) != _norm_text(obj_w):
            return out('different_objective')
    if not sr or not sw:
        return out('missing_strategy')
    if len(_tokens(sr)) < cfg.min_strategy_tokens or len(_tokens(sw)) < cfg.min_strategy_tokens:
        return out('strategy_too_short')
    if _norm_text(sr) == _norm_text(sw):
        return out('identical_strategy')
    j = strategy_similarity(sr, sw)
    cand['provenance']['strategy_jaccard'] = round(j, 4)
    if j >= cfg.paraphrase_jaccard:
        return out('paraphrase_strategy')
    if not prod_r or not prod_w:
        return out('missing_product')
    # Non-overlapping valid products.  A shared product means the two plans reach the
    # same place, so neither is wrong for it.
    if prod_r & prod_w:
        return out('shared_product')
    # Retrospective descriptions and uncertain scope.
    if right.get('retrospective') or wrong.get('retrospective'):
        return out('retrospective')
    if (right.get('uncertain_scope') or wrong.get('uncertain_scope')
            or right.get('series_intent') or wrong.get('series_intent')):
        return out('uncertain_scope')
    # Mutual incompatibility -- the one criterion text cannot settle.
    if cfg.require_curated_incompatibility:
        ok = False
        if callable(curated_incompatible):
            ok = bool(curated_incompatible(right, wrong))
        elif curated_incompatible:
            key = frozenset((right.get('episode_uid'), wrong.get('episode_uid')))
            ok = key in curated_incompatible
        if not ok:
            return out('incompatibility_unverified')
    return out('eligible')


def find_eligible_contrasts(episodes: Sequence[dict],
                            cfg: Optional[ContrastiveConfig] = None,
                            curated_incompatible=None,
                            max_pairs_per_parent: int = 64) -> dict:
    """Screen every ordered comparison within each parent group.  COUNT BEFORE SPENDING.

    Returns ``{'report': ..., 'eligible': [...], 'candidates_unverified': [...]}``.
    The report gives ``n_eligible`` next to its denominator ``n_comparisons_screened``
    and the full exclusion histogram, so a zero can be read as either "the screen is
    strict" or "the join is broken" rather than guessed at.
    """
    cfg = cfg or ContrastiveConfig()

    by_parent: Dict[str, List[dict]] = {}
    n_no_parent = 0
    for ep in episodes:
        key = _norm_smiles(ep.get('parent_smiles'))
        if key is None:
            n_no_parent += 1
            continue
        by_parent.setdefault(key, []).append(ep)

    counts: Dict[str, int] = {}
    eligible: List[ContrastCandidate] = []
    unverified: List[ContrastCandidate] = []
    n_screened = 0
    n_truncated_groups = 0
    skipped_group_sizes: List[int] = []
    for key, group in by_parent.items():
        if len(group) < 2:
            continue
        pairs = [(i, j) for i in range(len(group)) for j in range(len(group)) if i != j]
        if len(pairs) > max_pairs_per_parent:
            # SKIP the group, do not clip it. `pairs[:cap]` is i-major, so clipping keeps
            # only comparisons whose RIGHT side is one of the first few episodes and the
            # exclusion histogram inherits that bias while reporting a full denominator.
            # A counted omission is honest; a silently biased histogram is not.
            n_truncated_groups += 1
            skipped_group_sizes.append(len(group))
            continue
        for i, j in pairs:
            c = screen_contrast(group[i], group[j], cfg, curated_incompatible)
            n_screened += 1
            counts[c.status] = counts.get(c.status, 0) + 1
            if c.eligible:
                eligible.append(c)
            elif c.status == 'incompatibility_unverified':
                unverified.append(c)

    def _survey(cands):
        return {
            'n': len(cands),
            'n_distinct_episode_pairs': len({
                frozenset((c.provenance['right_episode_uid'],
                           c.provenance['wrong_episode_uid'])) for c in cands}),
            'n_distinct_papers': len(({c.provenance['right_paper_id'] for c in cands}
                                      | {c.provenance['wrong_paper_id'] for c in cands})
                                     - {None}),
            'n_same_paper': sum(1 for c in cands
                                if c.provenance['right_paper_id'] is not None
                                and c.provenance['right_paper_id']
                                == c.provenance['wrong_paper_id']),
        }

    report = {
        'n_episodes': len(episodes),
        'n_episodes_without_parent': n_no_parent,
        'n_parent_groups': len(by_parent),
        'n_parent_groups_with_2plus': sum(1 for g in by_parent.values() if len(g) >= 2),
        'n_comparisons_screened': n_screened,
        'n_eligible': len(eligible),
        'n_candidates_unverified': len(unverified),
        # Ordered comparisons double-count, and a handful of papers can supply all of
        # them.  Without these three numbers a count like "186" reads as 186 independent
        # comparisons when it is 62 episode pairs from 31 papers.
        'eligible_survey': _survey(eligible),
        'unverified_survey': _survey(unverified),
        'status_counts': counts,
        'n_skipped_oversized_groups': n_truncated_groups,
        'skipped_oversized_group_sizes': sorted(skipped_group_sizes, reverse=True)[:20],
        'n_episodes_in_skipped_groups': sum(skipped_group_sizes),
        'curated_source_supplied': curated_incompatible is not None,
        'config': {'hold_g_fixed': cfg.hold_g_fixed,
                   'paraphrase_jaccard': cfg.paraphrase_jaccard,
                   'require_curated_incompatibility': cfg.require_curated_incompatibility,
                   'exclude_same_paper': cfg.exclude_same_paper},
        'note': ('n_eligible is 0 whenever require_curated_incompatibility is set and no '
                 'adjudicated source is supplied. That is the intended behaviour: a '
                 'different observed pairing is not a negative. Read '
                 'n_candidates_unverified as the size of the adjudication queue, never '
                 'as a training set.'),
    }
    return {'report': report, 'eligible': eligible, 'candidates_unverified': unverified}


# ---------------------------------------------------------------------------
# Scoring:  s(plan, Y) = mean log P(product tokens | prompt).
# ---------------------------------------------------------------------------


def assert_no_product_in_prompt(prompt_text: str, products, allowed_values=()) -> None:
    """Product identity must never reach the prompt.  Checked, not trusted.

    The contrastive term compares two prompts against one product; if either prompt
    contained the product the comparison would reduce to a copy test.

    ``allowed_values`` are the field values the prompt is SUPPOSED to carry (the parent
    SMILES, the objective, the supplied plan, the pocket block).  They are blanked out
    before the search, because a short product is routinely a substring of its own
    parent -- ``CCO`` sits inside ``c1ccccc1CCO`` -- and a plain substring test would
    fire on every such pair and teach the caller to ignore it.
    """
    if isinstance(products, str):
        products = [products]
    haystack = prompt_text
    for v in allowed_values:
        if v and isinstance(v, str) and v.strip():
            haystack = haystack.replace(v.strip(), ' ')
    hits = [p for p in products if p and isinstance(p, str) and p.strip()
            and p.strip() in haystack]
    if hits:
        raise AssertionError('product identity leaked into the prompt: %r' % (hits[:3],))


def _encode(tok, rec, task: str, pocket_mode: str):
    """Encode through the shared collate path.  Imported lazily and called with a
    minimal signature so a concurrent change to collate.py cannot break this file
    silently -- an incompatible signature raises here instead."""
    from .collate import encode_example_offsets
    return encode_example_offsets(tok, rec, task, pocket_mode=pocket_mode)


def plan_product_score(model, tok, rec, task: str = 'M3-M', pocket_mode: str = 'none',
                       return_tokens: bool = False, no_grad: bool = True):
    """``s(plan, Y)``: MEAN conditional log probability over PRODUCT TOKENS ONLY.

    Mean, not sum, so the score does not reward a shorter product -- length
    normalization is the difference between an alignment objective and a brevity
    objective.  Tag tokens, prompt tokens and EOS are excluded: only the value span of
    the ``product`` field is scored.

    ``no_grad`` defaults to True because the usual caller is the EVALUATION path and a
    retained graph over a 14B forward is a memory fault waiting to happen.  The loss
    path must pass ``no_grad=False`` -- ``score_plan_pair`` does, and
    ``test_contrastive.py::test_gradient_direction`` would fail if it stopped.
    """
    import torch
    from contextlib import nullcontext

    ex = _encode(tok, rec, task, pocket_mode)
    span = [(a, b) for name, a, b in ex['field_spans'] if name == 'product']
    if len(span) != 1:
        raise ValueError('expected exactly one product span, found %d' % len(span))
    t0, t1 = span[0]
    if t0 < 1:
        raise ValueError('product span starts at token 0; with the causal shift there '
                         'is no logit position that predicts it, and a Python negative '
                         'index would silently read from the end of the sequence')
    assert_no_product_in_prompt(
        ex['prompt_text'], [rec.get_field('product')],
        allowed_values=[rec.get_field(f) for f in
                        ('parent_smiles', 'objective', 'hypothesis', 'strategy')]
                       + [getattr(rec, 'pocket_contacts', None)])

    ids = torch.tensor([ex['input_ids']], dtype=torch.long)
    device = None
    try:
        device = next(model.parameters()).device
    except (AttributeError, StopIteration):
        device = None
    if device is not None:
        ids = ids.to(device)
    with (torch.no_grad() if no_grad else nullcontext()):
        logits = model(input_ids=ids).logits
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        # Causal shift: position i predicts token i+1, so target span [t0, t1) is read
        # from logit positions [t0-1, t1-1).
        tgt = ids[0, t0:t1]
        lp = logprobs[0, t0 - 1:t1 - 1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        score = lp.mean()
    if return_tokens:
        return score, [int(x) for x in tgt.tolist()]
    return score


def score_plan_pair(model, tok, rec_right, rec_wrong, task: str = 'M3-M',
                    pocket_mode: str = 'none', no_grad: bool = False):
    """Both scores over THE SAME TARGET TOKENS.  Asserted, not assumed.

    ``rec_right`` and ``rec_wrong`` must differ only in the supplied plan; the product
    must be byte-identical.  If the two product token-id lists differ the two scores
    are not comparable and this raises rather than returning a meaningless margin.

    ``no_grad`` defaults to False: this function exists to feed the loss.
    """
    s_r, ids_r = plan_product_score(model, tok, rec_right, task, pocket_mode,
                                    return_tokens=True, no_grad=no_grad)
    s_w, ids_w = plan_product_score(model, tok, rec_wrong, task, pocket_mode,
                                    return_tokens=True, no_grad=no_grad)
    if ids_r != ids_w:
        raise ValueError(
            'the right-plan and wrong-plan scores cover different product tokens '
            '(%d vs %d ids, first difference at %r). The contrastive margin would be a '
            'comparison between two different quantities.'
            % (len(ids_r), len(ids_w),
               next((k for k, (a, b) in enumerate(zip(ids_r, ids_w)) if a != b), None)))
    return s_r, s_w, ids_r


# ---------------------------------------------------------------------------
# The loss term.
# ---------------------------------------------------------------------------


def contrastive_term(s_right, s_wrong, temperature: float = 1.0):
    """``softplus((s_wrong - s_right) / temperature)``, IN ADDITION to completion loss.

    Zero-ish when the right plan already scores higher, growing when the wrong plan
    does.  softplus rather than a hinge so the gradient never vanishes exactly at the
    margin.
    """
    import torch
    import torch.nn.functional as F

    if temperature <= 0:
        raise ValueError('temperature must be positive')
    if not torch.is_tensor(s_right):
        s_right = torch.as_tensor(s_right, dtype=torch.float32)
    if not torch.is_tensor(s_wrong):
        s_wrong = torch.as_tensor(s_wrong, dtype=torch.float32)
    return F.softplus((s_wrong - s_right) / temperature)


def symmetric_contrastive_term(on_product_a, on_product_b, temperature: float = 1.0):
    """Both directions, for two valid matched products.

    Plan A should beat plan B on product A AND plan B should beat plan A on product B.
    One direction alone is satisfiable by a model that simply likes plan A.

    Each argument is the PAIR ``(s_right, s_wrong)`` for that product, in the same order
    `contrastive_term` takes.  Two pairs rather than four scalars on purpose: a flat
    four-scalar signature invites ``(r_a, w_a, r_b, w_b)``, which silently inverts the
    second direction's sign and returns a plausible finite number.
    """
    s_right_a, s_wrong_a = on_product_a
    s_right_b, s_wrong_b = on_product_b
    return 0.5 * (contrastive_term(s_right_a, s_wrong_a, temperature)
                  + contrastive_term(s_right_b, s_wrong_b, temperature))


def contrastive_loss(pairs, cfg: Optional[ContrastiveConfig] = None):
    """Mean contrastive term over a list of ``(s_right, s_wrong)`` score pairs.

    ZERO WHEN THERE ARE NO ELIGIBLE NEGATIVES.  An empty list returns an exact 0.0
    tensor with ``n_terms = 0``; it does not divide by zero, does not return NaN and
    does not quietly train on nothing.  That case is the normal one while the eligible
    count is zero, so it has to be the well-behaved one.
    """
    import torch

    cfg = cfg or ContrastiveConfig()
    # Materialize: `pairs` is iterated twice (terms, then n_right_preferred), and a
    # generator would be exhausted by the first pass. The loss would still be right
    # while n_right_preferred silently reported 0 -- i.e. "the model never prefers the
    # right plan", which is exactly the signal a reader would act on.
    pairs = list(pairs)
    terms = [contrastive_term(a, b, cfg.temperature) for a, b in pairs]
    if not terms:
        return {'loss': torch.zeros((), dtype=torch.float32), 'n_terms': 0,
                'n_right_preferred': 0}
    stacked = torch.stack([t.reshape(()) for t in terms])
    n_right = int(sum(1 for a, b in pairs
                      if float(a if not hasattr(a, 'item') else a.item())
                      > float(b if not hasattr(b, 'item') else b.item())))
    return {'loss': stacked.mean(), 'n_terms': len(terms), 'n_right_preferred': n_right}


def contrastive_aux_loss(cfg: ContrastiveConfig, pairs=None):
    """Returns ``None`` while disabled -- not 0.0, and not a zero tensor."""
    if not cfg.enabled:
        return None
    if pairs is None:
        return None
    pairs = list(pairs)          # `not pairs` is always False for a generator
    if not pairs:
        return None
    out = contrastive_loss(pairs, cfg)
    if out['n_terms'] == 0:
        return None
    return out['loss'] * cfg.weight


def apply_aux(total_loss, cfg: ContrastiveConfig, aux):
    """``total_loss`` unchanged, BY OBJECT IDENTITY, while the term is disabled."""
    if not cfg.enabled or aux is None:
        return total_loss
    return total_loss + aux


# ---------------------------------------------------------------------------
# Evaluation.  Implemented now; runs when real adapters exist.
# ---------------------------------------------------------------------------

PLAN_CONDITIONS = ('original', 'omitted', 'paraphrased', 'crossed')


def paraphrase_plan(hypothesis: str, strategy: str) -> Tuple[str, str]:
    """A deliberately shallow, deterministic reword.

    The paraphrase condition tests sensitivity to WORDING at fixed content.  A model
    whose preference collapses under a reword was keying on surface form.  Shallow and
    rule-based on purpose: an LLM paraphrase would introduce content changes and no
    large LLM judging is permitted here.
    """
    subs = [('increase', 'raise'), ('decrease', 'reduce'), ('improve', 'enhance'),
            ('potency', 'activity'), ('introduce', 'add'), ('replace', 'swap'),
            ('selectivity', 'discrimination'), ('reduce', 'lower'),
            ('affinity', 'binding strength'), ('metabolic stability', 'metabolic half-life')]
    def rw(t: str) -> str:
        out = t or ''
        for a, b in subs:
            out = re.sub(a, b, out, flags=re.IGNORECASE)
        return out
    return rw(hypothesis), rw(strategy)


def plan_conditions(hypothesis: str, strategy: str,
                    crossed_hypothesis: Optional[str] = None,
                    crossed_strategy: Optional[str] = None) -> Dict[str, Optional[Tuple[str, str]]]:
    """The four conditions.  ``omitted`` is None, meaning the plan is not supplied at
    all -- it is NOT an empty string, because an empty tag is a supervised value and a
    missing field must stay missing (see tasks.Record.get_field)."""
    out: Dict[str, Optional[Tuple[str, str]]] = {
        'original': (hypothesis, strategy),
        'omitted': None,
        'paraphrased': paraphrase_plan(hypothesis, strategy),
    }
    if crossed_hypothesis is not None or crossed_strategy is not None:
        out['crossed'] = (crossed_hypothesis or hypothesis, crossed_strategy or strategy)
    return out


def plan_preference_report(scores_by_condition: Dict[str, Sequence[float]],
                           intended_edit_hits: Optional[Dict[str, Sequence[bool]]] = None,
                           crossed_redirects: Optional[Sequence[bool]] = None) -> dict:
    """Likelihood preference against actual direction-specific product changes.

    ``scores_by_condition`` -- ``s(plan, Y)`` per query, one list per condition.
    ``intended_edit_hits`` -- per query and condition, whether the generated product
    actually made the edit the plan called for.  Likelihood preference without this is
    a statement about the model's own probabilities, not about chemistry.
    ``crossed_redirects`` -- per query, whether a crossed plan changed the chemistry in
    the direction the crossed plan asked for.

    Reports every denominator.  Reports no composite score.
    """
    rep: Dict[str, object] = {'conditions': {}}
    base = scores_by_condition.get('original')
    for cond, vals in scores_by_condition.items():
        vals = list(vals)
        row: Dict[str, object] = {'n': len(vals),
                                  'mean_score': (sum(vals) / len(vals)) if vals else None}
        if base is not None and cond != 'original' and len(vals) == len(base):
            wins = sum(1 for o, v in zip(base, vals) if o > v)
            row['original_preferred_over_this'] = wins / len(vals) if vals else None
            row['original_preferred_denominator'] = len(vals)
        if intended_edit_hits and cond in intended_edit_hits:
            hits = list(intended_edit_hits[cond])
            row['intended_edit_rate'] = (sum(1 for h in hits if h) / len(hits)) if hits else None
            row['intended_edit_denominator'] = len(hits)
        rep['conditions'][cond] = row
    if crossed_redirects is not None:
        cr = list(crossed_redirects)
        rep['crossed_plan_redirects_chemistry'] = (sum(1 for x in cr if x) / len(cr)) if cr else None
        rep['crossed_plan_denominator'] = len(cr)
    rep['interpretation_limit'] = (
        'A response to a changed prompt does not by itself establish scientific '
        'reasoning. Plan sensitivity is necessary and not sufficient; a model keyed on '
        'a single vocabulary item would pass every row of this table. Scientific claims '
        'require the human check, not this report.')
    return rep


__all__ = [
    'ContrastiveConfig', 'ContrastCandidate', 'EXCLUSION_REASONS',
    'present', 'strategy_similarity', 'screen_contrast', 'find_eligible_contrasts',
    'assert_no_product_in_prompt', 'plan_product_score', 'score_plan_pair',
    'contrastive_term', 'symmetric_contrastive_term', 'contrastive_loss',
    'contrastive_aux_loss', 'apply_aux',
    'PLAN_CONDITIONS', 'paraphrase_plan', 'plan_conditions', 'plan_preference_report',
]
