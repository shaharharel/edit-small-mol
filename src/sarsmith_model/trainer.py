"""The training loop: grouped sampling -> encode -> microbatch -> field loss -> AdamW.

WHAT THIS LOOP REFUSES TO DO
  * It never truncates a target. ``collate.encode_example_offsets`` raises past
    ``max_len`` and the loop records the exclusion with its length; it does not clip.
  * It never teacher-forces at inference. ``generate_greedy`` is given the prompt only,
    built by ``encode_prompt_only`` from the same renderer, and the held-out fields are
    not in the tensor at all.
  * It never trains the backbone. ``requires_grad`` is set once, in ``backbone``, and
    the gate asserts the frozen parameter set did not move.
  * It never averages a field loss over markup. Spans come from offset mapping and the
    tags/EOS are scored exactly once under ``_structure``.

LOGGING is raw JSONL, one record per optimizer step, carrying per-field unweighted
losses, token counts, grad norm, LR, wall time, memory and the example IDs consumed by
that step. A curve is reconstructed from the log, never written by hand.
"""
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field as _field
from typing import Dict, List, Optional, Sequence, Tuple

from .collate import (STRUCTURE_FIELD, collate_batch, encode_example_offsets,
                      encode_prompt_only)
from .early_stopping import TrainingFault
from .masking import field_losses
from .sampling import GroupedSampler, TEMPLATE_VERSION, canonical_product, row_uniform_order
from .tasks import TASK_SPECS, Record


#: eval_fn returns this to ask the loop to stop. A sentinel object rather than True,
#: so that a callback which forgets to return cannot accidentally mean "stop" -- None
#: and False and 0 all mean continue, and only this one value means stop.
STOP = object()


@dataclass
class TrainConfig:
    task: str = 'M1'
    adapter_name: str = 'M1'
    pocket_mode: str = 'none'
    rank: int = 32
    alpha: int = 64
    dropout: float = 0.05
    lr: float = 1e-4
    warmup_frac: float = 0.03
    lr_decay_steps: int = 0      # 0 = cosine spans the whole run, the pre-existing behaviour
    lr_floor_frac: float = 0.0   # 0.0 = cosine to zero, the pre-existing behaviour
    clip: float = 1.0
    microbatch: int = 1
    accum: int = 16
    max_steps: int = 50
    max_len: Optional[int] = 2048
    seed: int = 20261222
    weight_decay: float = 0.0
    structure_weight: float = 1.0
    # DATA ORDER IS A SEPARATE SEED FROM WEIGHT INIT. None means "use seed", so every
    # existing run reproduces byte-identically; set, it re-orders the data only.
    data_seed: Optional[int] = None
    # PER-FIELD WEIGHT OVERRIDES for the weighting ablations. Empty means "reference".
    # Applied AFTER structure_weight, so an explicit _structure override wins over it.
    field_weight_overrides: Dict[str, float] = _field(default_factory=dict)
    # REASONING-MULTIPLICITY CORRECTION. 0.0 = off (the reference). A prompt carrying m
    # products presents its hypothesis and strategy m times across an epoch, so reasoning
    # is over-represented in proportion to a prompt's product count -- 64x at the worst.
    # The reasoning fields of such an example are scaled by 1/m**alpha: alpha 1 makes
    # every prompt's TOTAL reasoning contribution equal, alpha 0.5 corrects halfway.
    reasoning_multiplicity_alpha: float = 0.0
    # REPETITION-AWARE REASONING SUPERVISION. Three INDEPENDENT configurations, never
    # combined, because each is a different hypothesis about the same observation:
    # validation reasoning loss gets WORSE from step 54 to 108 (hypothesis +0.151 CI
    # [+0.081,+0.226], strategy +0.094 CI [+0.040,+0.148]) while product is flat (+0.0001
    # CI [-0.012,+0.012]) -- and epoch 2 re-presents 463 of 465 reasoning combinations
    # while adding 390 new products. Repeated reasoning is being memorized.
    #   'none'            the reference
    #   'inv_sqrt'        1/sqrt(m) frequency correction (alpha 0.5 on multiplicity)
    #   'exposure_decay'  1.0 / 0.5 / 0.25 / 0.1 by presentation count of a prompt-plan
    #   'first_only'      direct reasoning supervision on the FIRST presentation only
    reasoning_repetition_mode: str = 'none'
    #: 'text_cap' keeps this many supervised exposures of one normalized
    #: reasoning text, then zeroes that field's weight. Product supervision is
    #: never touched by any mode.
    reasoning_text_cap: int = 2
    # FIXED-REFERENCE normalization is the default and is REQUIRED for the comparisons:
    # with variable normalization, reducing reasoning coefficients implicitly RAISES
    # product's share (measured x1.47 to x1.92 across the three modes). The variable
    # variant is retained as a named alternative so the difference can be measured rather
    # than argued about.
    normalization: str = 'fixed_reference'
    sampler: str = 'grouped'          # 'grouped' | 'row_uniform' | 'product_coverage'
                                      # | 'global_product_dedup' | 'reasoning_cap1'
    log_every: int = 1
    save_every: int = 0               # 0 = only at the end
    eval_at: Sequence[int] = _field(default_factory=tuple)

    def field_weights(self) -> Dict[str, float]:
        _, outs = TASK_SPECS[self.task]
        w = {k: 1.0 for k in outs}
        w[STRUCTURE_FIELD] = float(self.structure_weight)
        for k, v in (self.field_weight_overrides or {}).items():
            if k not in w:
                # AN OVERRIDE FOR A FIELD THIS TASK DOES NOT HAVE IS A TYPO, AND SILENTLY
                # IGNORING IT WOULD SHIP A RUN THAT LOOKS REWEIGHTED AND IS NOT -- a clean
                # number answering nothing, which is this project's signature failure.
                raise ValueError(
                    'field weight override %r is not a field of task %s; this task has %s'
                    % (k, self.task, sorted(w)))
            w[k] = float(v)
        return w


REASONING_FIELDS = ('hypothesis', 'strategy')

# 1st, 2nd, 3rd, 4th-and-later presentation of one prompt-plan combination.
EXPOSURE_DECAY_SCHEDULE = (1.0, 0.5, 0.25, 0.1)

REPETITION_MODES = ('none', 'inv_sqrt', 'exposure_decay', 'first_only', 'text_cap')

_REASONING_WS = __import__('re').compile(r'\s+')


def reasoning_text_key(rec: Record, field: str) -> Optional[Tuple[str, str]]:
    """The NORMALIZED REASONING TEXT itself, per field -- the 'text_cap' key.

    WHY THIS IS A DIFFERENT KEY FROM ``repetition_key`` AND NOT A REFINEMENT OF IT.
    ``repetition_key`` is (prompt_group, plan_id) and its docstring is right that both
    halves are load-bearing for PROMPT-PLAN repetition. But "how often is this prompt-plan
    combination presented" and "how often has the model been shown this hypothesis text"
    are different quantities, and on this panel they come apart by a factor of two:

        hypothesis, normalized      1,196 distinct texts over 9,271 rows
                                    mean 7.75 presentations, median 5, MAX 106
        (prompt_group, plan_id)     2,346 distinct keys
                                    mean 3.95, median 1
        440 of 1,196 texts appear under MORE THAN ONE PARENT, max 24 parents
        -> 3,739 rows (40.3%) carry text the prompt-plan key does NOT correct as a repeat

    Repetition here is ENTIRELY WITHIN PAPER, ACROSS PARENTS: 0 hypothesis texts and 1
    strategy text appear under more than one paper. One hypothesis is attached to many
    parents of the same publication, and the prompt-plan key hands each (parent, plan) a
    fresh counter, so a text repeated across 24 parents counts as 24 first presentations.

    PER FIELD, NOT ONE KEY FOR BOTH. A hypothesis may recur while its strategy does not:
    440 hypothesis texts span parents against 443 strategy texts, and they are not the same
    rows. One shared counter would cap a field that had not repeated.

    NORMALIZATION, stated because a presence count carries its pattern: casefold, collapse
    whitespace runs, strip. Nothing else -- no punctuation stripping, no stemming. A
    stricter rule would merge MORE text and cap MORE rows, so this is the CONSERVATIVE
    choice and the measured repetition is a lower bound.

    Returns None when the field is absent, so an absent field is never counted as an
    exposure of the empty string -- that would merge every reasoning-free row into one key.
    """
    raw = rec.get_field(field)
    if raw is None:
        return None
    norm = _REASONING_WS.sub(' ', str(raw)).strip().casefold()
    return (field, norm) if norm else None


def repetition_key(rec: Record, task: str, pocket_mode: str,
                   template_version: str) -> Tuple[str, str]:
    """The (prompt_group, plan) pair whose REPETITION is being corrected.

    Both halves are load-bearing and the panel breaks a naive key in BOTH directions:

      * MULTIPLE PRODUCTS SHARE ONE PLAN. Keying on plan_id alone would count a prompt's
        4.3 products as 4.3 presentations of the same reasoning -- which is exactly the
        thing to correct, so the plan must be IN the key.
      * PLANS ARE SHARED ACROSS DIFFERENT PARENTS. Keying on plan_id alone would also
        merge two different parents' presentations into one counter and under-count both,
        so the prompt group must be in the key too.

    Keyed on prompt_group_key, the sampler's own grouping, so "presented once per epoch"
    and "presented n times" describe the same partition.
    """
    from .sampling import prompt_group_key
    return (prompt_group_key(rec, task, pocket_mode, template_version),
            rec.plan_id or '_')


def exposure_decay_weight(n_prior: int) -> float:
    """Weight for a prompt-plan seen ``n_prior`` times before this one."""
    idx = min(int(n_prior), len(EXPOSURE_DECAY_SCHEDULE) - 1)
    return EXPOSURE_DECAY_SCHEDULE[idx]


def repetition_weights(base: Dict[str, float], mode: str, *, n_prior: int,
                       multiplicity: int,
                       n_prior_by_field: Optional[Dict[str, int]] = None,
                       text_cap: int = 2) -> Dict[str, float]:
    """`base` with the REASONING fields scaled per the repetition mode. Never mutates.

    PRODUCT WEIGHTS ARE NEVER TOUCHED by any mode -- a required property, and asserted in
    the tests rather than left to inspection.

    'first_only' returns 0.0 for the reasoning fields on a repeat presentation. That
    removes direct reasoning SUPERVISION while the reasoning text remains in the sequence
    as context and the output contract is unchanged: reasoning stays a compulsory
    generated output at inference.

    'text_cap' keeps `text_cap` supervised exposures of each normalized reasoning TEXT and
    zeroes that field afterwards, PER FIELD, from `n_prior_by_field`. A field missing from
    that dict is left ALONE rather than defaulted to 0 priors: a default would read "never
    seen" for a field whose counter simply was not supplied, which is the absent-as-a-
    measurement failure in the one place it would silently un-cap supervision.
    """
    if mode == 'none' or mode not in REPETITION_MODES:
        return dict(base)
    out = dict(base)
    if mode == 'inv_sqrt':
        if multiplicity > 1:
            scale = 1.0 / (float(multiplicity) ** 0.5)
            for f in REASONING_FIELDS:
                if f in out:
                    out[f] = out[f] * scale
    elif mode == 'exposure_decay':
        scale = exposure_decay_weight(n_prior)
        for f in REASONING_FIELDS:
            if f in out:
                out[f] = out[f] * scale
    elif mode == 'first_only':
        if n_prior > 0:
            for f in REASONING_FIELDS:
                if f in out:
                    out[f] = 0.0
    elif mode == 'text_cap':
        if n_prior_by_field is None:
            raise ValueError("mode 'text_cap' requires n_prior_by_field; defaulting it "
                             "would un-cap supervision for every field silently")
        for f in REASONING_FIELDS:
            if f in out and f in n_prior_by_field:
                if n_prior_by_field[f] >= int(text_cap):
                    out[f] = 0.0
    return out


def _stable_hash(key: str, seed: int) -> str:
    import hashlib
    return hashlib.sha256(('%s|%d' % (key, seed)).encode()).hexdigest()


def _target_key(rec: Record, outs: Sequence[str]) -> Optional[tuple]:
    """The SUPERVISED TARGET of one record, as the coverage unit.

    Keyed on the task's OWN output fields rather than on `product`. The first version
    hardcoded the canonical product, which is right for M1/M2/M3-M and WRONG for M3-R,
    whose target is (hypothesis, strategy) and which carries no product in its supervision
    at all. Measured on fit_only_v3, the two M3 arms are opposites:

        M3-R   3,647 rows ->   465 distinct targets   mean 7.84 rows/target, max 76
        M3-M   3,647 rows -> 3,467 distinct targets   mean 1.05 rows/target, max  4

    So a product-keyed coverage sampler would have presented M3-R's 465 reasoning targets
    an average of 7.84 times each while believing it was deduplicating.

    The product field is still canonicalized, because two SMILES strings for one molecule
    are one target; other fields compare as text, since a hypothesis is its wording.
    """
    vals = []
    for f in outs:
        v = rec.get_field(f)
        if v is None:
            return None
        if f == 'product':
            v = canonical_product(v)
            if v is None:
                return None
        vals.append(str(v))
    return tuple(vals)


def coverage_rounds(records: Sequence[Record], task: str, pocket_mode: str,
                    template_version: str, *, seed: int = 20261222
                    ) -> List[List[Tuple[int, str]]]:
    """Prompt-balanced rounds over PROMPT-PRODUCT COMBINATIONS.

    CORRECTS A REAL DEFECT. The first version deduplicated products GLOBALLY and kept one
    representative row each, which permanently excluded legitimate design contexts --
    measured on fit_only_v3 at 3,647 eligible rows:

        distinct prompts                   849
        distinct (prompt, product)       3,626
        global dedup reached     793 prompts, 3,467 combinations   seed 20261222
        global dedup reached     786 prompts, 3,467 combinations   seed 777
        PROMPTS NEVER PRESENTED AT ALL    56

    A product reachable from two different parents is A DIFFERENT DESIGN PROBLEM each
    time, and keeping one representative throws the other away for the whole run.

    Round r presents the r-th uncovered combination of every prompt that still has one, so
    round 0 is one per prompt (prompt-balanced), and prompts EXHAUST and drop out rather
    than being revisited. Summed over rounds, every prompt-product combination appears
    exactly once.

    DETERMINISTIC RESUME: round index comes from the epoch counter the trainer already
    checkpoints, and the per-round contents depend only on (seed, round). Nothing is
    consumed from a cursor, so a resumed run rebuilds the identical round.

    On this panel (prompt, product) and (prompt, product, plan) are BOTH 3,626, so
    covering the former preserves every reasoning-plan alternative here. The key keeps the
    plan anyway, because that equality is a property of today's panel and not a guarantee.
    """
    ins, outs = TASK_SPECS[task]
    from .sampling import prompt_group_key
    per_prompt: Dict[str, Dict[tuple, int]] = {}
    for i, rec in enumerate(records):
        if not all(rec.get_field(f) is not None for f in ins + outs):
            continue
        combo_key = _target_key(rec, outs)
        if combo_key is None:
            continue
        gk = prompt_group_key(rec, task, pocket_mode, template_version)
        combos = per_prompt.setdefault(gk, {})
        if combo_key not in combos:
            combos[combo_key] = i                      # first row wins, deterministically
    if not per_prompt:
        return []
    width = max(len(v) for v in per_prompt.values())
    rounds: List[List[Tuple[int, str]]] = []
    for r in range(width):
        slots = []
        for gk in sorted(per_prompt):
            combos = per_prompt[gk]
            ordered = sorted(combos, key=lambda ck: _stable_hash('%s|%s' % (gk, '|'.join(ck)), seed))
            if r < len(ordered):
                slots.append((combos[ordered[r]], task))
        slots.sort(key=lambda it: _stable_hash('%s|%d' % (records[it[0]].pair_uid or it[0], r), seed))
        rounds.append(slots)
    return rounds


def product_coverage_order(records: Sequence[Record], task: str, *,
                           pocket_mode: str = 'none',
                           template_version: str = TEMPLATE_VERSION,
                           seed: int = 20261222, epoch: int = 0) -> List[Tuple[int, str]]:
    """One prompt-balanced coverage ROUND, selected by epoch. See coverage_rounds."""
    rounds = coverage_rounds(records, task, pocket_mode, template_version, seed=seed)
    if not rounds:
        return []
    return rounds[epoch % len(rounds)]


def reasoning_cap1_order(records: Sequence[Record], task: str, *,
                         seed: int = 20261222, epoch: int = 0) -> List[Tuple[int, str]]:
    """ONE ROW PER DISTINCT NORMALIZED REASONING TEXT PER EPOCH, rotating the parent.

    WHY NEITHER EXISTING MECHANISM IS THIS.

    `--reasoning-repetition-mode text_cap` is a LOSS WEIGHT: it zeroes a field's weight after N
    exposures, so the row is still drawn, still encoded and still consumes a slot in the batch.
    Cap-1 is a SAMPLER -- the repeated rows are never presented at all.

    `product_coverage` is NOT cap-1 either, and this is the part that would otherwise be reached
    for. coverage_rounds keys on (prompt, output-fields) and its round 0 is one per PROMPT. For a
    task whose output is the hypothesis, a text shared by many parents therefore appears once per
    PARENT in round 0 -- measured on the m5h safe panel, P-H eligible: 1,004 of 2,977 hypotheses
    (33.7%) sit under more than one parent, up to 52 of them, and 8,021 rows (42.3% of the panel)
    carry such a text. That is precisely the repetition cap-1 removes, presented as coverage.

    So the key here is the NORMALIZED OUTPUT TEXT, not the prompt and not the prompt-output pair.

    PARENT ROTATION, and why it is index arithmetic rather than a cursor. Row i of a text's own
    row list is chosen as (epoch + salt) % len(rows), so consecutive epochs exhaust the available
    parents before any is reused, and the choice depends only on (seed, epoch) -- nothing is
    consumed from a cursor, so a resumed run rebuilds the identical epoch. The per-text salt
    stops every text from rotating in lockstep, which would otherwise make epoch k a systematic
    slice (always the k-th parent of everything) rather than a rotation.

    THE EPOCH IS A DIFFERENT SIZE FROM GROUPED'S AND THE DIRECTION IS TASK-DEPENDENT -- measure it,
    never assume it. Cap-1 presents one row per DISTINCT OUTPUT TEXT; grouped presents one per
    PROMPT GROUP, and which is larger depends on whether a task's prompt distinguishes rows that
    its output does not. On the m5h safe panel, P-H eligible:

        GROUPED  5,475 prompt groups   -> 343 steps/epoch -> 1,715 steps at --epochs 5
        CAP-1    2,977 distinct texts  -> 187 steps/epoch ->   935 steps at --epochs 5
        cap-1 / grouped = 0.544x -- cap-1's epoch is SMALLER, not larger

    A first version of this docstring said 1.58x LARGER, from comparing cap-1's 2,977 against
    1,874. That 1,874 is M5-S's prompt-group count on its own 7,344-row subset -- a DIFFERENT TASK
    on a DIFFERENT row set, because M5-S's prompt carries the hypothesis and P-H's does not. The
    figures were each correct and the comparison was between two tasks.

    So `--epochs 5` gives cap-1 a 0.54x SMALLER budget here, and a cap-1-versus-grouped comparison
    must be reported at matched OPTIMIZER STEPS as well as matched epochs. At matched steps cap-1
    runs MORE epochs, hence more re-presentation of its 2,977 texts -- which is the quantity cap-1
    exists to control, so the matched-step row is not a free second view of the same experiment.
    This is the `--epochs` trap in a new sampler, with the sign measured rather than guessed.

    Every distinct text is presented exactly once per epoch, so all of them are preserved and none
    is presented twice before every other has been presented once -- which is the ordering
    requirement, and it is satisfied by construction rather than by the shuffle.
    """
    import hashlib as _hl
    import random as _rnd

    outs = TASK_SPECS[task][1]
    by_text: dict = {}
    for i, r in enumerate(records):
        if not all(r.get_field(f) is not None for f in TASK_SPECS[task][0] + outs):
            continue
        # reasoning_text_key is PER FIELD, and that is right rather than inconvenient: a
        # hypothesis may recur while its strategy does not. For a multi-output task the identity
        # is the TUPLE of its output-field keys, so two rows collapse only when EVERY supervised
        # text matches -- M3-R's (hypothesis, strategy) pair, not either field alone. A single
        # shared key would cap a field that had not repeated.
        key = tuple(reasoning_text_key(r, f) for f in outs)
        if any(k is None for k in key):
            continue
        by_text.setdefault(key, []).append(i)
    if not by_text:
        return []
    keys = sorted(by_text)
    _rnd.Random('%s|cap1|%d' % (seed, epoch)).shuffle(keys)
    out: List[Tuple[int, str]] = []
    for k in keys:
        rows = by_text[k]
        # A per-text salt from (seed, text), NOT from its position: position changes with the
        # shuffle, so a position-based salt would make the rotation depend on the ordering.
        salt = int(_hl.sha256(('%s|%r' % (seed, k)).encode('utf-8')).hexdigest()[:8], 16)
        out.append((rows[(epoch + salt) % len(rows)], task))
    return out


def global_product_dedup_order(records: Sequence[Record], task: str, *,
                               seed: int = 20261222, epoch: int = 0
                               ) -> List[Tuple[int, str]]:
    """THE SUPERSEDED BEHAVIOUR, kept as a separately NAMED ablation.

    One representative row per distinct canonical product, globally. Retained because it
    is a legitimate thing to measure -- "does presenting each molecule once suffice?" -- but
    it must never again be the coverage-first implementation: it drops 56 prompts and 159
    prompt-product combinations on this panel, and the loss is permanent rather than
    deferred to a later round.
    """
    ins, outs = TASK_SPECS[task]
    by_product: Dict[str, List[int]] = {}
    for i, rec in enumerate(records):
        if not all(rec.get_field(f) is not None for f in ins + outs):
            continue
        cp = canonical_product(rec.get_field('product'))
        if cp is None:
            continue
        by_product.setdefault(cp, []).append(i)
    out = []
    for cp, idxs in by_product.items():
        rep = min(idxs, key=lambda i: _stable_hash('%s|%s' % (cp, records[i].pair_uid or i), seed))
        out.append((rep, task))
    out.sort(key=lambda it: _stable_hash('%s|%d' % (records[it[0]].pair_uid or it[0], epoch), seed))
    return out


def product_multiplicity(records: Sequence[Record], task: str, pocket_mode: str,
                         template_version: str) -> Dict[str, int]:
    """Distinct products per PROMPT-PLAN -- the m in the 1/m**alpha correction.

    KEYED AT THE PROMPT-PLAN LEVEL, not the prompt level. The reasoning being repeated is
    a (hypothesis, strategy) pair, which is what plan_id identifies; a prompt carrying two
    DIFFERENT plans repeats neither of them as often as a prompt-level count implies, so
    prompt-level keying over-corrects it. This is the same key the repetition counters
    use, so multiplicity and exposure describe one partition rather than two.

    Keyed on the same prompt_group_key the sampler groups by, so "one epoch presents one
    product per prompt" and "this prompt has m products" are statements about the same
    partition. Deriving m from any other grouping would correct a multiplicity the
    sampler does not actually produce.

    DISTINCT products, not rows: two rows carrying the same product string do not present
    the reasoning twice in any sense that matters, and counting rows would over-correct
    exactly the prompts with duplicate products.
    """
    seen: Dict[Tuple[str, str], set] = {}
    for rec in records:
        prod = canonical_product(rec.get_field('product'))
        if prod is None:
            continue
        seen.setdefault(repetition_key(rec, task, pocket_mode, template_version),
                        set()).add(prod)
    return {k: len(v) for k, v in seen.items()}


def multiplicity_weights(base: Dict[str, float], m: int, alpha: float) -> Dict[str, float]:
    """`base` with the REASONING fields scaled by 1/m**alpha. Never mutates `base`.

    WHY THIS IS NOT THE NO-OP THE PROJECT ALREADY DOCUMENTED: field_losses divides the
    weighted mean by sum(weights), so scaling EVERY field by a constant cancels. This
    scales only hypothesis and strategy and leaves product alone, which is non-uniform and
    therefore changes the ratio -- the thing that actually matters. A per-example weight on
    the WHOLE example would have to multiply outside the normalisation instead; that is a
    different correction and is not what this is.

    m == 1 is a fixed point at EVERY alpha, which is the sharpest available check that the
    correction is doing what it claims: a single-product prompt is already uncorrected and
    must be untouched.
    """
    if alpha <= 0.0 or m <= 1:
        return dict(base)
    scale = 1.0 / (float(m) ** float(alpha))
    out = dict(base)
    for f in REASONING_FIELDS:
        if f in out:
            out[f] = out[f] * scale
    return out


def content_supervision_survives(weights: Dict[str, float],
                                 spans: Sequence[Tuple[str, int, int]]) -> bool:
    """Does this example still supervise any CONTENT field, or only formatting?

    MEASURED, NOT ASSUMED, AND IT IS A REAL DEFECT ON THE REASONING-ONLY ARMS. Under
    `text_cap`, a row whose reasoning fields have all reached the cap keeps a non-zero weight
    only on `_structure`. For M1, M2 and M3-M that is harmless -- `product` is never capped,
    so a content span always survives. For the tasks whose supervised outputs are REASONING
    ONLY it is not:

        M3-R  spans ('hypothesis', 'strategy')  -> live content spans NONE
        M5-S  spans ('strategy',)               -> live content spans NONE

    Such an update is a FORMATTING-ONLY optimizer step wearing a reasoning example's name: it
    teaches tag shape while being counted as a reasoning exposure, which corrupts both the
    gradient and the exposure accounting at once. The caller SKIPS these rather than presenting
    them, because presenting one is strictly worse than omitting it.

    A field with no SPAN cannot make an update whatever its weight, which is why this reads the
    spans rather than the weight dict -- a first version of this check read the weights alone
    and reported `product` surviving for M3-R, a task that emits no product at all.
    """
    for field, start, end in spans:
        if field.startswith('_'):
            continue
        if end > start and weights.get(field, 0.0) > 0.0:
            return True
    return False


def assert_task_inputs_present(rec: Record, task: str) -> None:
    """Refuse an example whose task requires an input field the record does not have.

    WHY THIS EXISTS, measured rather than supposed. `render_prompt_body(rec, 'M1')` on an
    objective-free record emits

        OBJECTIVE: None

    -- the literal string. Nothing raises and the prompt is well formed.

    CORRECTED SEVERITY, measured after the first version of this docstring overstated it.
    `sampling.py` line 106 skips a record for any task whose required OR output fields it
    lacks, so an objective-free record is ALREADY excluded from M1 by the sampler and cannot
    reach training through that path. Verified on a Stage-A-shaped mix: 0 objective-free
    records reachable under M1, all 20 of 20 reachable under P-XY. So the claim that "19,758
    rows would have trained on the word None" was wrong -- those rows would have been
    DROPPED from M1, not mis-prompted.

    This guard is therefore DEFENCE IN DEPTH for direct callers and for any future path that
    assembles examples without the sampler's eligibility filter, plus documentation of a
    renderer that returns a plausible string where it should refuse. It is not the fix for a
    live training defect, and the error pointed toward a bigger finding than the evidence
    supported.

    This is the absent-value-presenting-as-a-measurement failure IN THE PROMPT, which is the
    one place it cannot be caught downstream: a prompt is not a count, so no denominator
    discipline reaches it, and `tasks.py` already records for P-XY that "an absent objective
    must not be read as a blank one".

    The correct routing is P-XY for objective-free rows and M1 for objective-bearing ones.
    This refuses the mis-route rather than repairing it, because repairing it silently would
    move a row between branches and change what each branch measures.
    """
    missing = [f for f in TASK_SPECS[task][0] if rec.get_field(f) is None]
    if missing:
        raise ValueError(
            'task %s requires input field(s) %s which this record does not carry '
            '(pair_uid=%s). An absent input renders as the literal string "None" in the '
            'prompt rather than raising, so it must be refused here. An objective-free '
            'record belongs in the P-XY branch, not %s.'
            % (task, ','.join(missing), rec.pair_uid, task))


def route_stage_a(recs, *, objective_task: str = 'M1',
                  objective_free_task: str = 'P-XY'):
    """Partition a Stage A population into its two branches by objective PRESENCE.

    Returns (pairs, counts) where pairs is [(record, task)]. Both branches train the SAME
    adapter; the task decides only what enters the prompt and what is supervised.

    The partition is on `get_field('objective') is None`, which normalizes NaN, pandas.NA
    and None to absent -- so a float('nan') objective is routed to the objective-FREE
    branch rather than becoming the supervised string 'nan'.
    """
    pairs = []
    n_obj = n_free = 0
    for r in recs:
        if r.get_field('objective') is None:
            pairs.append((r, objective_free_task))
            n_free += 1
        else:
            pairs.append((r, objective_task))
            n_obj += 1
    for r, t in pairs:                       # the routing must satisfy its own guard
        assert_task_inputs_present(r, t)
    return pairs, {'objective_bearing': n_obj, 'objective_free': n_free,
                   'objective_bearing_task': objective_task,
                   'objective_free_task': objective_free_task}


def example_id(rec: Record, task: str, row: int) -> str:
    """Stable per-example identity for the consumed list. Full IDs, never a prefix."""
    return '%s|%s|%s|%s|row%d' % (task, rec.paper_id or '_', rec.pair_uid or '_',
                                  rec.plan_id or '_', row)


def build_optimizer(model, cfg: TrainConfig):
    import torch
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError('no trainable parameters; the adapter is not attached or the '
                           'backbone freeze also froze the LoRA')
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay,
                            betas=(0.9, 0.999), eps=1e-8)
    # OPTIMIZER-LEVEL VERIFICATION. A config value and what the optimizer HOLDS are
    # different facts, and only the second governs the update. Checked after
    # construction and before the first step, because every LR defect in this
    # campaign was found by a human reading an artifact rather than by a guard.
    _bad = [g.get('lr') for g in opt.param_groups if float(g.get('lr', -1)) != float(cfg.lr)]
    if _bad:
        raise ValueError(
            'optimizer param_groups carry lr %r, not the configured %r -- refusing '
            'before the first step' % (_bad, cfg.lr))
    total = max(cfg.max_steps, 1)
    warm = max(1, int(round(cfg.warmup_frac * total)))
    # DECAY HORIZON AND FLOOR, both decoupled from max_steps.
    #
    # The only schedule that existed was warmup -> cosine from peak to ZERO over max_steps. A
    # schedule that "reaches 10% of peak after one epoch and then holds a low tail" was therefore
    # NOT EXPRESSIBLE: the decay always spanned the whole run and always ended at zero. Running it
    # anyway would have reproduced the reference arm under a different arm's name -- a clean log of
    # the wrong experiment, which is the shape that has already cost this campaign a weighting
    # ablation and three arms.
    #
    # decay_steps: the step at which the cosine reaches its floor, counted from the END of warmup.
    #   Default 0 means "span the whole run", so every completed arm's schedule is unchanged.
    # floor_frac: the multiplier the cosine decays TO, and holds thereafter. Default 0.0 is the
    #   existing cosine-to-zero, so this is additive rather than a change to the reference.
    decay = int(getattr(cfg, 'lr_decay_steps', 0) or 0)
    floor = float(getattr(cfg, 'lr_floor_frac', 0.0) or 0.0)
    if not 0.0 <= floor <= 1.0:
        raise ValueError('lr_floor_frac must be in [0, 1], got %r' % floor)
    if decay < 0:
        raise ValueError('lr_decay_steps must be >= 0, got %r' % decay)
    span = (decay if decay > 0 else max(1, total - warm))

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        prog = (step - warm) / max(1, span)
        cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        return floor + (1.0 - floor) * cos

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    return opt, sched


def epoch_stream(records: Sequence[Record], cfg: TrainConfig, epoch: int,
                 sampler: Optional[GroupedSampler] = None) -> List[object]:
    """The ORDER for one pass -- group keys, not drawn rows.

    Drawing is deliberately LAZY. ``GroupedSampler.sample`` advances a rotation cursor,
    so pre-drawing a whole epoch and then resuming part-way through would either
    re-advance the cursors (if the stream is rebuilt) or lose them (if it is not). The
    trainer therefore stores (epoch, stream_pos) in the checkpoint and draws each group
    only at the moment it is consumed, which makes the resumed sample order identical to
    the uninterrupted one.
    """
    _ds = cfg.data_seed if cfg.data_seed is not None else cfg.seed
    if cfg.sampler == 'product_coverage':
        return list(product_coverage_order(
            records, cfg.task, pocket_mode=cfg.pocket_mode,
            template_version=TEMPLATE_VERSION, seed=_ds, epoch=epoch))
    if cfg.sampler == 'reasoning_cap1':
        return list(reasoning_cap1_order(records, cfg.task, seed=_ds, epoch=epoch))
    if cfg.sampler == 'global_product_dedup':
        return list(global_product_dedup_order(records, cfg.task, seed=_ds, epoch=epoch))
    if cfg.sampler == 'row_uniform':
        # THE DATA SEED MUST REACH THIS PATH TOO. It previously read cfg.seed, so
        # --data-seed re-ordered the GROUPED stream and silently did nothing for
        # row-uniform -- two arms that differ in sampler would then also differ in
        # whether their second seed had any effect at all, which is not a comparison.
        return list(row_uniform_order(records, [cfg.task],
                                      seed=(cfg.data_seed if cfg.data_seed is not None
                                            else cfg.seed)))
    sampler.epoch = epoch
    return [gk for gk in sampler.epoch_order() if gk[0] == cfg.task]


def train(model, tok, records: Sequence[Record], cfg: TrainConfig, run_dir: str,
          sampler: Optional[GroupedSampler] = None, start_step: int = 0,
          consumed: Optional[List[str]] = None, eval_fn=None,
          save_fn=None, stop_after: Optional[int] = None,
          start_epoch: int = 0, start_stream_pos: int = 0,
          optimizer=None, scheduler=None) -> dict:
    """Run optimizer steps from ``start_step`` to ``stop_after or cfg.max_steps``.

    ``cfg.max_steps`` always defines the LR SCHEDULE, and ``stop_after`` only decides
    where this process stops. Keeping those separate is what makes the resume gate
    honest: a run that stopped at step N/2 and one that trained straight through see the
    same learning rate at every step, so a divergence after the reload is the reload's
    doing and not a different schedule.
    """
    import math
    import torch

    realized_steps = 0
    stopped_early = None
    nonfinite_events = []

    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, 'train_log.jsonl')
    excl_path = os.path.join(run_dir, 'excluded_examples.jsonl')
    device = next(model.parameters()).device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    weights = cfg.field_weights()
    _needs_multiplicity = (cfg.reasoning_multiplicity_alpha > 0
                           or cfg.reasoning_repetition_mode in ('inv_sqrt',))
    # TRAINING DATA ONLY: `records` is the fit panel. The monitor panel is never consulted
    # for a correction, so no held-out information can reach the objective.
    _multiplicity = (product_multiplicity(records, cfg.task, cfg.pocket_mode,
                                          TEMPLATE_VERSION)
                     if _needs_multiplicity else {})
    consumed = list(consumed or [])

    if sampler is None and cfg.sampler == 'grouped':
        sampler = GroupedSampler(records, [cfg.task], cfg.pocket_mode, cfg.seed,
                                 TEMPLATE_VERSION)

    if optimizer is not None:
        # A RESUMED run must keep the restored AdamW moments and the restored scheduler.
        # Building a fresh optimizer here is exactly the defect the CPU resume smoke
        # caught: step N+1's gradient and sample IDs matched the uninterrupted control
        # while the WEIGHTS after the update did not, because Adam's exp_avg had been
        # thrown away. See FAILURE_LEDGER.md 2026-12-25 "resume rebuilt the optimizer".
        opt = optimizer
        sched = scheduler if scheduler is not None else build_optimizer(model, cfg)[1]
    else:
        opt, sched = build_optimizer(model, cfg)
        for _ in range(start_step):
            sched.step()

    epoch = start_epoch
    stream: List[object] = epoch_stream(records, cfg, epoch, sampler)
    stream_pos = start_stream_pos
    if not stream:
        raise RuntimeError('no eligible examples for task %r' % cfg.task)

    def remaining_in_epoch():
        """Examples left in the CURRENT epoch, refilling first if it is spent."""
        nonlocal stream, stream_pos, epoch
        if stream_pos >= len(stream):
            epoch += 1
            stream = epoch_stream(records, cfg, epoch, sampler)
            stream_pos = 0
            if not stream:
                raise RuntimeError('no eligible examples for task %r' % cfg.task)
        return len(stream) - stream_pos

    def next_example():
        nonlocal stream, stream_pos, epoch
        if stream_pos >= len(stream):
            epoch += 1
            stream = epoch_stream(records, cfg, epoch, sampler)
            stream_pos = 0
            if not stream:
                raise RuntimeError('no eligible examples for task %r' % cfg.task)
        item = stream[stream_pos]
        stream_pos += 1
        # INVERTED FROM A HARDCODED ALLOW-LIST. This read
        #   if cfg.sampler in ('row_uniform', 'product_coverage', 'global_product_dedup')
        # and `reasoning_cap1` was not in it, so a cap-1 run reached `sampler.sample(item)` with
        # sampler=None and died at step 0 AFTER loading a 28 GB backbone. The list is the same
        # shape as the launcher's hardcoded `--sampler grouped`: a new sampler must be added to it
        # and nothing says so.
        #
        # ONLY `grouped` yields GROUP KEYS that need drawing; epoch_stream returns (row_index,
        # task) tuples for every other mode. Keying on that invariant means a new row-index
        # sampler works here without this line being touched.
        if cfg.sampler != 'grouped':
            return item[0], item[1]
        row, _plan = sampler.sample(item)        # drawn only when consumed
        return row, cfg.task

    model.train()
    t_start = time.time()
    tokens_seen = 0
    # UNIQUE PRODUCT AND REASONING EXPOSURE, not row counts.
    #
    # This is the finding that survived every correction in E1: prompt coverage reaches
    # 100% while distinct canonical products reach 23%, because a prompt carries ~4.3
    # products and grouped sampling presents ONE of them per epoch. Row coverage and
    # product coverage are different questions, and quoting the first answers neither.
    #
    # Reported LIVE rather than only reconstructed afterwards, because the offline
    # reconstruction depends on joining `rowN` against a rebuilt eligible list -- the
    # exact join that was wrong for a whole investigation and whose three "independent"
    # confirmations all shared the defect. A counter maintained at the draw site cannot
    # have a join bug: it sees the Record itself.
    #
    # Keys match the offline analysis EXACTLY (`product` field, `plan_id`), so the live
    # number and the reconstructed one are comparable rather than merely similar. Note
    # the products are the panel's own strings: NOT RDKit-canonicalised here, which is
    # why the field says product_strings.
    _elig = [r for r in records
             if all(r.get_field(f) is not None
                    for f in TASK_SPECS[cfg.task][0] + TASK_SPECS[cfg.task][1])]
    # Canonicalised ONCE per record, not per draw: canonical_product shells out to RDKit
    # and the same record is drawn repeatedly across epochs. Keyed on pair_uid, which is
    # unique per panel record (3,647 distinct for 3,647).
    _canon = {}
    for _r in _elig:
        _cp = canonical_product(_r.get_field('product'))
        if _r.pair_uid and _cp is not None:
            _canon[_r.pair_uid] = _cp
    exposure_totals = {
        'records': len(_elig),
        'canonical_products': len(set(_canon.values())),
        'plans': len({r.plan_id for r in _elig if r.plan_id}),
        'papers': len({r.paper_id for r in _elig if r.paper_id}),
    }
    seen_products, seen_plans, seen_papers, seen_pairs = set(), set(), set(), set()

    # ---- repetition-aware supervision state -------------------------------------
    # THE COUNTERS ARE DERIVED FROM `consumed`, WHICH IS ALREADY CHECKPOINTED.
    # A counter reset on resume would silently revert to uncorrected supervision mid-run,
    # so the requirement is that it survive a restore. Deriving it from the consumed list
    # makes that true BY CONSTRUCTION rather than by remembering to serialise a new field:
    # there is no second copy of the state to fall out of step with the first.
    _by_pair = {r.pair_uid: r for r in records if r.pair_uid}
    _exposure: Dict[Tuple[str, str], int] = {}
    # SEPARATE, PER-FIELD counters for the text key. Kept beside the prompt-plan counters
    # rather than replacing them, so 'text_cap' can be compared against exposure_decay on
    # the same run state instead of against a differently-counted one.
    _text_exposure: Dict[Tuple[str, str], int] = {}

    def _bump(rec) -> int:
        """Record one presentation; return how many came BEFORE it."""
        k = repetition_key(rec, cfg.task, cfg.pocket_mode, TEMPLATE_VERSION)
        n_prior = _exposure.get(k, 0)
        _exposure[k] = n_prior + 1
        return n_prior

    def _bump_text(rec) -> Dict[str, int]:
        """Record one presentation of each reasoning TEXT; return priors PER FIELD.

        A field whose text is absent is OMITTED from the returned dict rather than given
        0, so repetition_weights leaves it alone instead of reading an absence as "never
        seen". Both halves of that are deliberate.
        """
        out: Dict[str, int] = {}
        for f in REASONING_FIELDS:
            k = reasoning_text_key(rec, f)
            if k is None:
                continue
            n_prior = _text_exposure.get(k, 0)
            _text_exposure[k] = n_prior + 1
            out[f] = n_prior
        return out

    _repetition_on = cfg.reasoning_repetition_mode != 'none'
    _replayed = 0
    if _repetition_on and consumed:
        # Replay the consumed ids through the SAME _bump path a live step uses, so a
        # resumed run cannot take a different code route to its counter than a fresh one.
        for _eid in consumed:
            _parts = _eid.split('|')
            if len(_parts) != 5:
                continue
            _rec = _by_pair.get(_parts[2])
            if _rec is not None:
                _bump(_rec)
                # THE TEXT COUNTERS MUST BE REPLAYED TOO. Replaying only the prompt-plan
                # counters would leave a resumed text_cap run with empty text counters,
                # silently restoring full reasoning supervision mid-run -- the exact
                # failure the derive-from-consumed design exists to prevent, reintroduced
                # by adding a second counter and not replaying it.
                _bump_text(_rec)
                _replayed += 1
        print('[repetition] mode=%s, replayed %d of %d consumed ids into the exposure '
              'counters (%d distinct prompt-plan combinations, %d distinct reasoning '
              'texts)'
              % (cfg.reasoning_repetition_mode, _replayed, len(consumed), len(_exposure),
                 len(_text_exposure)),
              flush=True)

    # CUMULATIVE EFFECTIVE WEIGHTS, which are NOT the configured ones.
    # field_losses divides by sum(weights), so down-weighting reasoning RAISES product's
    # share of the mean by construction -- the no-op trap wearing its opposite face. The
    # configured weight says what was asked for; this says what each field actually got.
    _eff_sum: Dict[str, float] = {}
    _eff_n = 0
    _skipped_no_content = 0   # rows skipped: the cap left no CONTENT supervision
    _ref_tot = sum(weights.values())

    def _example_weights(rec):
        """Field weights for ONE example: multiplicity and/or repetition corrected.

        With both corrections off this returns the shared reference dict unchanged, so a
        reference run is byte-identical to before rather than merely equivalent.
        """
        nonlocal _eff_n
        w = weights
        if cfg.reasoning_multiplicity_alpha > 0 or _repetition_on:
            m = _multiplicity.get(
                repetition_key(rec, cfg.task, cfg.pocket_mode, TEMPLATE_VERSION), 1)
            if cfg.reasoning_multiplicity_alpha > 0:
                w = multiplicity_weights(w, m, cfg.reasoning_multiplicity_alpha)
            if _repetition_on:
                _np_field = _bump_text(rec) if cfg.reasoning_repetition_mode == 'text_cap' \
                    else None
                w = repetition_weights(w, cfg.reasoning_repetition_mode,
                                       n_prior=_bump(rec), multiplicity=m,
                                       n_prior_by_field=_np_field,
                                       text_cap=cfg.reasoning_text_cap)
        # THE FIXED-DENOMINATOR CORRECTION, and it is not cosmetic.
        #
        # field_losses returns sum(w*means)/sum(w). Down-weighting reasoning shrinks that
        # denominator, so PRODUCT'S SHARE OF THE MEAN RISES even though its configured
        # weight never moved. Measured on this panel over 3 passes:
        #
        #     mode             hypothesis  product   product inflation
        #     none                 0.2500   0.2500   --
        #     inv_sqrt             0.1321   0.3679   x1.47
        #     exposure_decay       0.0754   0.4246   x1.70
        #     first_only           0.0197   0.4803   x1.92
        #
        # So each mode was ALSO a 1.5-1.9x product up-weighting, and an improvement could
        # be attributed to less reasoning memorization when it was really more product
        # weight. "Product weights remain fixed" was true of the configuration and false
        # of the optimization.
        #
        # Rescaling by sum(w)/sum(w_reference) converts the mean back to a FIXED
        # denominator: the loss becomes sum(w*means)/sum(w_ref), so removing reasoning
        # weight REMOVES that contribution instead of redistributing it, and product's
        # effective share stays exactly at its reference value. masking.py owns the
        # division and is not mine to change, so the compensation is applied here, which
        # is exactly equivalent.
        _tot = sum(w.values()) or 1.0
        _fix = (_tot / _ref_tot if (_ref_tot and cfg.normalization == 'fixed_reference')
                else 1.0)
        for _k, _v in w.items():
            _eff_sum[_k] = _eff_sum.get(_k, 0.0) + (_v / _tot) * _fix
        _eff_n += 1
        return w, _fix
    history: List[dict] = []
    logf = open(log_path, 'a')
    exclf = open(excl_path, 'a')
    try:
        stop = cfg.max_steps if stop_after is None else min(stop_after, cfg.max_steps)
        for step in range(start_step, stop):
            opt.zero_grad(set_to_none=True)
            step_losses: Dict[str, List[float]] = {}
            step_tokens = 0
            step_ids: List[str] = []
            step_recs: List[Record] = []
            t0 = time.time()
            got = 0
            tries = 0
            # THE EPOCH REMAINDER IS FLUSHED, NOT CARRIED.
            # next_example() rolls into the next epoch when the stream is spent, so an
            # accumulation that started near the boundary used to SPAN two epochs: the
            # remainder vanished into a step that also held fresh examples, unlogged.
            # With 849 groups and accum 16 that is 53 full steps and 1 example left over
            # per epoch -- 3 examples a run that no counter ever mentioned, and a step
            # count of 159 where the schedule calls for 162.
            #
            # The budget is therefore capped at what remains in THIS epoch, and the loss
            # is divided by that budget rather than by cfg.accum, so a 1-example step is
            # a mean over 1 and not a sixteenth of one.
            budget = min(cfg.accum, remaining_in_epoch())
            while got < budget:
                tries += 1
                if tries > budget * 20 + 20:
                    # TWO CAUSES, NAMED SEPARATELY. A row skipped by the content-supervision
                    # guard ENCODED FINE -- calling it "unencodable" would send the next reader
                    # after a tokenizer problem that does not exist. The abort itself is the
                    # right behaviour: if no content-bearing example can be assembled, the
                    # alternative is a step that teaches tag shape while being counted as a
                    # reasoning exposure, which is the clean-log-of-the-wrong-experiment case
                    # this guard exists to prevent. Loud beats quiet here.
                    raise RuntimeError(
                        'could not assemble %d microbatches for step %d after %d tries: '
                        '%d row(s) skipped because the repetition cap left NO CONTENT '
                        'supervision (they encoded fine), the remainder unencodable. If the '
                        'first number dominates, the cap is too tight for this population '
                        'rather than the data being malformed.'
                        % (budget, step, tries, _skipped_no_content))
                row, task = next_example()
                rec = records[row]
                try:
                    ex = encode_example_offsets(tok, rec, task, cfg.pocket_mode,
                                                max_len=cfg.max_len)
                except ValueError as err:
                    exclf.write(json.dumps({'step': step, 'row': row, 'task': task,
                                            'reason': str(err),
                                            'pair_uid': rec.pair_uid,
                                            'paper_id': rec.paper_id}) + '\n')
                    exclf.flush()
                    continue
                batch = collate_batch([ex], pad_id, 'right', device=device)
                # Weights are resolved AFTER the example survived encoding: _example_weights
                # advances the repetition counter, and an example excluded for being
                # unencodable was never presented to the model, so counting it would
                # down-weight the next genuine presentation of that prompt-plan.
                _ex_w, _ex_fix = _example_weights(rec)
                # ---- CONTENT-SUPERVISION GUARD: the caller `content_supervision_survives`
                # documents and which did not exist until now. On a reasoning-only task the
                # supervised spans are ('hypothesis','strategy'), so a fully-capped row keeps
                # non-zero weight ONLY on `_structure` -- a formatting-only optimizer step
                # wearing a reasoning example's name, corrupting the gradient and the exposure
                # accounting at once, and producing a clean log of the wrong experiment.
                #
                # The counter has already advanced, and that is correct rather than tolerated:
                # once a normalized text is at cap, every later row carrying it is also at cap,
                # so skipping without un-bumping leaves the counter state unchanged in effect.
                _spans = batch['field_spans']
                _flat = []
                for _s in (_spans if isinstance(_spans, (list, tuple)) else [_spans]):
                    if isinstance(_s, (list, tuple)) and _s and isinstance(_s[0], str):
                        _flat.append(tuple(_s))
                    elif isinstance(_s, (list, tuple)):
                        _flat.extend(tuple(x) for x in _s
                                     if isinstance(x, (list, tuple)) and len(x) >= 3)
                if _flat and not content_supervision_survives(_ex_w, _flat):
                    _skipped_no_content += 1
                    exclf.write(json.dumps(
                        {'step': step, 'row': row, 'task': task,
                         'reason': 'no_content_supervision_survives_repetition_cap',
                         'pair_uid': rec.pair_uid, 'paper_id': rec.paper_id}) + '\n')
                    exclf.flush()
                    continue
                out = model(input_ids=batch['input_ids'],
                            attention_mask=batch['attention_mask'], use_cache=False)
                fl = field_losses(out.logits.float(), batch['labels'],
                                  batch['field_spans'],
                                  weights=_ex_w)
                # _ex_fix restores the FIXED reference denominator; it is exactly 1.0
                # whenever no correction is active, so a reference run is unchanged.
                loss = fl['_weighted_mean'] * _ex_fix / budget
                loss.backward()
                for k, v in fl['_metrics'].items():
                    step_losses.setdefault(k, []).append(v)
                step_tokens += sum(fl.get('_token_counts', {}).values())
                step_ids.append(example_id(rec, task, row))
                step_recs.append(rec)
                got += 1

            # A step that encoded NOTHING must not reach the optimizer. Stepping on an
            # empty accumulation applies whatever gradient happened to be lying around
            # and advances the LR schedule for work that did not happen.
            if got == 0:
                nonfinite_events.append({'step': step, 'kind': 'empty_accumulation',
                                         'tries': tries})
                opt.zero_grad(set_to_none=True)
                continue

            # NONFINITE REJECTION, BEFORE THE UPDATE.
            # Checked on the GRADIENTS as well as the losses, and checked here rather
            # than after opt.step(), because a NaN that has already been written into the
            # weights cannot be un-applied: every later number in the run is downstream
            # of it and the history still looks orderly.
            bad_loss = [v for v in step_losses.get('_weighted_mean', [])
                        if not math.isfinite(v)]
            trainable = [p for p in model.parameters() if p.requires_grad]
            bad_grad = [n for n, p in zip(range(len(trainable)), trainable)
                        if p.grad is not None and not bool(torch.isfinite(p.grad).all())]
            if bad_loss or bad_grad:
                opt.zero_grad(set_to_none=True)
                raise TrainingFault(
                    'nonfinite at step %d BEFORE any optimizer update: %d nonfinite '
                    'loss value(s), %d parameter(s) with nonfinite grad. The update was '
                    'not applied and the weights are untouched; a nonfinite that reaches '
                    'the weights cannot be undone and every later number is downstream '
                    'of it.' % (step, len(bad_loss), len(bad_grad)))

            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, cfg.clip))
            if not math.isfinite(gnorm):
                opt.zero_grad(set_to_none=True)
                raise TrainingFault(
                    'grad norm is %r at step %d; refusing the update' % (gnorm, step))
            opt.step()
            sched.step()
            realized_steps += 1
            consumed.extend(step_ids)
            # AFTER the update, never before: a step that raised a TrainingFault applied
            # nothing, and counting its examples as exposure would overstate what the
            # weights have actually seen.
            for _r in step_recs:
                _p = _canon.get(_r.pair_uid)
                if _p is not None:
                    seen_products.add(_p)
                if _r.plan_id:
                    seen_plans.add(_r.plan_id)
                if _r.paper_id:
                    seen_papers.add(_r.paper_id)
                if _r.pair_uid:
                    seen_pairs.add(_r.pair_uid)
            tokens_seen += step_tokens
            dt = time.time() - t0

            rec_log = {'step': step,
                       'loss': sum(step_losses.get('_weighted_mean', [0.0])) / max(1, got),
                       'field_losses': {k: sum(v) / len(v) for k, v in step_losses.items()
                                        if k != '_weighted_mean'},
                       'grad_norm': gnorm,
                       'lr': sched.get_last_lr()[0],
                       'n_microbatches': got,
                       'accum_budget': budget,
                       'is_partial_final_batch': budget < cfg.accum,
                       'n_unencodable_skipped': tries - got,
                       'supervised_tokens': step_tokens,
                       'tokens_per_s': step_tokens / dt if dt else None,
                       'step_seconds': dt,
                       'elapsed_s': time.time() - t_start,
                       'cuda_max_mem_gib': (torch.cuda.max_memory_allocated() / 2**30
                                            if torch.cuda.is_available() else None),
                       'example_ids': step_ids,
                       'exposure': {
                           'distinct_records': len(seen_pairs),
                           'distinct_canonical_products': len(seen_products),
                           'distinct_plans': len(seen_plans),
                           'distinct_papers': len(seen_papers),
                           'totals': exposure_totals,
                           'frac_products': (len(seen_products)
                                             / exposure_totals['canonical_products']
                                             if exposure_totals['canonical_products'] else None),
                           'frac_plans': (len(seen_plans) / exposure_totals['plans']
                                          if exposure_totals['plans'] else None)},
                       'effective_field_weights': (
                           {k: v / _eff_n for k, v in _eff_sum.items()} if _eff_n else {}),
                       'effective_weight_examples': _eff_n,
                       'repetition_mode': cfg.reasoning_repetition_mode,
                       'distinct_prompt_plan_seen': len(_exposure)}
            history.append(rec_log)
            if step % max(1, cfg.log_every) == 0:
                logf.write(json.dumps(rec_log) + '\n')
                logf.flush()
                _ex = rec_log['exposure']
                print('[step %d] loss=%.4f gnorm=%.3f lr=%.2e tok/s=%.1f mem=%.1fGiB '
                      'prod=%d/%d plans=%d/%d'
                      % (step, rec_log['loss'], gnorm, rec_log['lr'],
                         rec_log['tokens_per_s'] or 0.0,
                         rec_log['cuda_max_mem_gib'] or 0.0,
                         _ex['distinct_canonical_products'],
                         _ex['totals']['canonical_products'],
                         _ex['distinct_plans'], _ex['totals']['plans']), flush=True)

            # THE EVALUATION HOOK, AND THE STOP IT CAN REQUEST.
            # Until this returned value was honoured, eval_fn could observe but never
            # act: cfg.eval_at stayed empty, op_train passed no eval_fn, and
            # early_stopping.py passed its own tests while production ran fixed
            # max_steps. A module that passes its tests and is never called is an empty
            # cage at the scale of the whole experiment.
            if eval_fn is not None and (step + 1) in tuple(cfg.eval_at):
                verdict = eval_fn(step + 1, model)
                if verdict == STOP:
                    stopped_early = {'at_step': step + 1,
                                     'planned_max_steps': cfg.max_steps,
                                     'reason': 'eval_fn requested STOP'}
                    print('[train] early stop requested at step %d of %d'
                          % (step + 1, cfg.max_steps), flush=True)
                    break
            if save_fn is not None and cfg.save_every and (step + 1) % cfg.save_every == 0:
                save_fn(step + 1, model, opt, sched, sampler, consumed,
                        {'epoch': epoch, 'stream_pos': stream_pos})
    finally:
        logf.close()
        exclf.close()

    return {'history': history, 'consumed_example_ids': consumed,
            'optimizer': opt, 'scheduler': sched, 'sampler': sampler,
            'final_step': stop,
            # REALIZED, not planned. cfg.max_steps is what was scheduled; these are what
            # happened. A planned count reported as a realized one is the budget_k defect
            # -- a default reading back as a measurement -- so both are carried and named.
            'realized_optimizer_steps': realized_steps,
            'planned_optimizer_steps': cfg.max_steps,
            'realized_examples_consumed': len(consumed),
            'planned_examples_consumed': cfg.max_steps * cfg.accum,
            'stopped_early': stopped_early,
            'nonfinite_events': nonfinite_events,
            'tokens_seen': tokens_seen,
            'epoch': epoch, 'stream_pos': stream_pos,
            'wall_seconds': time.time() - t_start,
            'config': asdict(cfg)}


# ---------------------------------------------------------------------------------
# Inference. Prompt only -- the supervised fields never enter the tensor.
# ---------------------------------------------------------------------------------

def generate_greedy(model, tok, recs: Sequence[Record], task: str, pocket_mode: str = 'none',
                    max_new_tokens: int = 160, eos_ids: Optional[Sequence[int]] = None,
                    batch_size: int = 1, do_sample: bool = False,
                    temperature: float = 1.0, top_p: float = 1.0,
                    seed: Optional[int] = None) -> List[dict]:
    """Decode with the adapter currently active. Returns raw text per record.

    Dropout is disabled (``model.eval()``) so a greedy replay is deterministic, and the
    KV cache is enabled only inside this call and turned back off afterwards, so no
    cache survives into the next query or the next adapter.
    """
    import torch

    was_training = model.training
    prev_cache = model.config.use_cache
    model.eval()
    model.config.use_cache = True
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    out: List[dict] = []
    try:
        for i in range(0, len(recs), batch_size):
            chunk = recs[i:i + batch_size]
            encs = [encode_prompt_only(tok, r, task, pocket_mode) for r in chunk]
            n = max(len(e['input_ids']) for e in encs)
            ids, attn = [], []
            for e in encs:                                   # LEFT pad for generation
                p = n - len(e['input_ids'])
                ids.append([pad_id] * p + list(e['input_ids']))
                attn.append([0] * p + [1] * len(e['input_ids']))
            device = next(model.parameters()).device
            ids_t = torch.tensor(ids, device=device)
            attn_t = torch.tensor(attn, device=device)
            gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=do_sample,
                              pad_token_id=pad_id, use_cache=True)
            if eos_ids:
                gen_kwargs['eos_token_id'] = list(eos_ids)
            if do_sample:
                gen_kwargs.update(temperature=temperature, top_p=top_p)
            gcfg = None
            if seed is not None:
                gcfg = torch.Generator(device='cpu')
                torch.manual_seed(seed + i)
            with torch.no_grad():
                y = model.generate(input_ids=ids_t, attention_mask=attn_t, **gen_kwargs)
            for j, r in enumerate(chunk):
                new = y[j][ids_t.shape[1]:]
                out.append({'prompt_text': encs[j]['prompt_text'],
                            'n_prompt_tokens': len(encs[j]['input_ids']),
                            'raw': tok.decode(new, skip_special_tokens=False),
                            'text': tok.decode(new, skip_special_tokens=True),
                            'new_token_ids': [int(t) for t in new],
                            'pair_uid': r.pair_uid, 'paper_id': r.paper_id})
    finally:
        model.config.use_cache = prev_cache
        if was_training:
            model.train()
    return out


def parse_fields(raw: str, expected: Optional[Sequence[str]] = None) -> dict:
    """Strict parse of the completion contract. A malformed output is a FAILED ATTEMPT,
    reported as such -- there is no fallback to a direct model and no repair pass.

    ``expected`` is the TASK's completion fields. Without it this function can only judge
    well-formedness of whatever tags appeared, which is not the same question: an M2
    completion truncated after the strategy and before the product is perfectly well
    formed and is missing the only field the comparison is about. Absence is correct for
    M1 (which has no hypothesis) and a failure for M2, and nothing in the raw text says
    which. So a caller that knows the task passes it, and a required field that is absent
    is recorded in ``malformed`` rather than returned as a clean partial record.

    The scored path does not rely on this: ``decode.parse_completion`` is given
    ``expected_fields`` and already returns ``ok=False, reason='missing_tag:product'``
    with an EMPTY field dict for that completion, so a product-less M2 cannot reach
    scoring as a parsed row. This closes the same hole on the gate path, where the
    partial record was previously returned with ``malformed: []`` -- which would have made
    a truncated M2 look clean in the gate's parse rate.
    """
    import re
    out = {'hypothesis': None, 'strategy': None, 'product': None, 'malformed': []}
    for name in ('hypothesis', 'strategy', 'product'):
        m = re.search(r'<%s>(.*?)</%s>' % (name, name), raw, re.S)
        if m:
            out[name] = m.group(1).strip()
        elif '<%s>' % name in raw:
            out['malformed'].append('%s: opening tag with no close' % name)
    for name in (expected or ()):
        if name in out and out[name] is None and not any(
                mm.startswith('%s:' % name) for mm in out['malformed']):
            out['malformed'].append('%s: required by the task and absent' % name)
    out['ok'] = not out['malformed']
    return out


def product_recovery(gens: Sequence[dict], refs: Sequence[Sequence[str]],
                     expected: Optional[Sequence[str]] = None) -> dict:
    """Greedy exact product recovery against a MULTI-REFERENCE set per query.

    A single arbitrary reference is never treated as the sole correct answer: a hit is
    an exact canonical match to ANY supported reference for that prompt.
    """
    # ZERO TRIALS, not zero content. `max(1, len(gens))` silently fabricates a
    # denominator: with no generations at all this returned exact_recovery 0.0, and
    # exact_recovery IS the overfit gate's pass/fail metric -- so an empty run read as
    # "the model recovered nothing" rather than "nothing was generated", sending the next
    # reader to look at the model instead of at the empty input.
    #
    # The distinction matters and is narrow: a generation that HAPPENED and produced a
    # malformed or wrong completion is a real trial with a real outcome, and its 0.0 is an
    # honest measurement that must be kept. Only an empty input has no trials.
    if not gens:
        return {'n': 0, 'parse_rate': None, 'valid_rate': None, 'exact_recovery': None,
                'contract_failure_rate': None, 'expected_fields': list(expected or ()),
                'vacuous': True,
                'vacuous_note': ('no generations were produced, so recovery cannot be '
                                 'measured. THIS IS NOT A ZERO AND NOT A FAIL -- a gate '
                                 'reading exact_recovery against a threshold must treat '
                                 'it as unmeasured.'),
                'rows': []}
    n_hit = n_parse = n_valid = n_contract_fail = 0
    rows = []
    for g, ref in zip(gens, refs):
        p = parse_fields(g['raw'], expected)
        got = p['product']
        can = canonical_product(got) if got else None
        ref_can = [canonical_product(r) for r in ref]
        hit = bool(can is not None and can in ref_can)
        parsed = got is not None
        n_contract_fail += bool(p['malformed'])
        valid = False
        if got:
            try:
                from rdkit import Chem, RDLogger
                RDLogger.DisableLog('rdApp.*')
                valid = Chem.MolFromSmiles(got) is not None
            except Exception:
                valid = False
        n_hit += hit
        n_parse += parsed
        n_valid += valid
        rows.append({'pair_uid': g.get('pair_uid'), 'parsed': parsed, 'valid': valid,
                     'hit': hit, 'product': got, 'product_canonical': can,
                     'references_canonical': ref_can, 'malformed': p['malformed'],
                     'raw': g['raw']})
    n = len(gens)
    return {'n': len(gens), 'parse_rate': n_parse / n, 'valid_rate': n_valid / n,
            'exact_recovery': n_hit / n,
            # A completion can be well formed and still break the task's contract -- an
            # M2 output truncated after the strategy has no product at all. Reported
            # separately from parse_rate so "it parsed" cannot stand in for "it answered".
            'contract_failure_rate': n_contract_fail / n,
            'expected_fields': list(expected or ()), 'rows': rows}


def plan_quality(gens: Sequence[dict],
                 expected: Optional[Sequence[str]] = None) -> dict:
    """For M3-R: plan tokens and parseability, NOT exact free-text wording."""
    # Same rule: an empty input has no trials. A plan that was generated and came back
    # unparseable is a real trial and keeps its honest zero.
    if not gens:
        return {'n': 0, 'hypothesis_rate': None, 'strategy_rate': None,
                'well_formed_plan_rate': None, 'vacuous': True,
                'vacuous_note': 'no plans were generated, so plan quality is unmeasured',
                'rows': []}
    rows = []
    n_both = n_h = n_s = 0
    for g in gens:
        p = parse_fields(g['raw'], expected)
        h, s = p['hypothesis'], p['strategy']
        n_h += h is not None
        n_s += s is not None
        n_both += (h is not None and s is not None)
        rows.append({'pair_uid': g.get('pair_uid'),
                     'has_hypothesis': h is not None, 'has_strategy': s is not None,
                     'hypothesis_words': len(h.split()) if h else 0,
                     'strategy_words': len(s.split()) if s else 0,
                     'leaks_product_tag': '<product>' in g['raw'],
                     'malformed': p['malformed'], 'raw': g['raw']})
    n = len(gens)
    return {'n': len(gens), 'hypothesis_rate': n_h / n, 'strategy_rate': n_s / n,
            'well_formed_plan_rate': n_both / n, 'rows': rows}
