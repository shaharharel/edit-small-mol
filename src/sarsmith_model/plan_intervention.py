"""Matched-seed plan intervention: the generation-side mechanism for M3's causal test.

M3's plan-conditioned clustering shows that products from the SAME reasoning plan are more
similar to each other than to products from different plans (+0.0301, 95% CI [+0.0219,
+0.0390], 41 of 46 queries positive, shuffled null centred on zero). That establishes the plan
changes WHICH molecules appear. It does not establish the plan changes them CORRECTLY -- a plan
that merely perturbs the sampling trajectory would produce the same clustering. Substituting the
plan while holding the sampling seed and every decoding setting FIXED is what separates them.

WHAT THIS MODULE DOES NOT TOUCH, BY CONSTRUCTION. It assigns and applies plan text. It has no
field for temperature, top-p, max_new_tokens, the sampling seed or the budget, so it cannot vary
them; `intervention_seed` is named so it can never be read as a sampling seed. Decoding is held
fixed by the caller passing the same settings to every arm, and this layer is structurally
unable to interfere.

THE FAILURE MODE THIS IS BUILT AGAINST IS A SILENT NO-OP. A swap that never reaches the model's
input yields a clean null, and a clean null reads as "the reasoning does nothing" -- the single
most expensive false negative available, because it is the answer a sceptic already expects and
so would not be checked. Two structural guards:

  - `intervened_prompt` renders the REAL prompt body, so a test can assert the substituted text
    is in the model's input rather than merely in a config.
  - A task that does not carry the plan as an INPUT is REFUSED. Per TASK_SPECS only M3-M (and the
    disabled partials P-MH, P-MS) put hypothesis and strategy in the prompt; M1, M2 and M3-R
    carry only the SMILES and the objective. Intervening on those is vacuous BY CONSTRUCTION --
    it would run, cost GPU hours, and return the clean null above.

`shuffled` is a DERANGEMENT, not a resample: a permutation with fixed points would leave some
records holding their own plan while being reported as the null, diluting the null toward the
real condition and shrinking the very effect the null exists to bound.
"""
import random
from dataclasses import dataclass
from typing import List, Sequence

from .tasks import TASK_SPECS, Record, render_prompt_body

__all__ = ['MODES', 'PLAN_FIELDS', 'PlanAssignment', 'assign_plans', 'apply_assignment',
           'intervened_prompt', 'task_accepts_plan']

MODES = ('real', 'cross_parent', 'shuffled')
PLAN_FIELDS = ('hypothesis', 'strategy')


def task_accepts_plan(task: str) -> bool:
    """True only where hypothesis AND strategy are INPUTS, so a swap can reach the prompt."""
    if task not in TASK_SPECS:
        raise ValueError('unknown task %r' % task)
    required, _outputs = TASK_SPECS[task]
    return all(f in required for f in PLAN_FIELDS)


@dataclass(frozen=True)
class PlanAssignment:
    mode: str
    target_index: int
    source_index: int
    hypothesis: str
    strategy: str
    source_plan_id: str
    original_plan_id: str
    plan_text_changed: bool
    intervention_seed: int

    def as_dict(self) -> dict:
        return {'mode': self.mode, 'target_index': self.target_index,
                'source_index': self.source_index, 'hypothesis': self.hypothesis,
                'strategy': self.strategy, 'source_plan_id': self.source_plan_id,
                'original_plan_id': self.original_plan_id,
                'plan_text_changed': self.plan_text_changed,
                'intervention_seed': self.intervention_seed}


def _derangement(n: int, rng: random.Random, forbid=None) -> List[int]:
    """A permutation with no fixed point, and none of `forbid`'s pairs.

    Rejection sampling with a bounded attempt count, then a repair pass: for n up to a few
    thousand the acceptance rate of a random permutation being a derangement is ~1/e, so this
    terminates quickly, and the repair keeps it correct rather than approximately correct.
    """
    if n < 2:
        raise ValueError('a derangement needs at least 2 records; got %d' % n)
    forbid = forbid or (lambda t, s: False)
    for _ in range(200):
        p = list(range(n))
        rng.shuffle(p)
        bad = [i for i in range(n) if p[i] == i or forbid(i, p[i])]
        if not bad:
            return p
        # repair by swapping each offending position with a random other one, then re-check
        for i in bad:
            for _try in range(50):
                j = rng.randrange(n)
                if j == i:
                    continue
                p[i], p[j] = p[j], p[i]
                if (p[i] != i and p[j] != j
                        and not forbid(i, p[i]) and not forbid(j, p[j])):
                    break
                p[i], p[j] = p[j], p[i]
        if all(p[i] != i and not forbid(i, p[i]) for i in range(n)):
            return p
    raise ValueError('could not build a valid assignment: no record has a different parent '
                     'to borrow a plan from, or the constraint is unsatisfiable')


def assign_plans(records: Sequence[Record], mode: str, *, seed: int) -> List[PlanAssignment]:
    """Which plan each record is given, deterministically in `seed`.

    `real` is the identity (the matched condition), `cross_parent` borrows from a record with a
    DIFFERENT parent, `shuffled` is the permutation null.
    """
    if mode not in MODES:
        raise ValueError('unknown mode %r; expected one of %s' % (mode, ', '.join(MODES)))
    n = len(records)
    if n == 0:
        raise ValueError('no records to intervene on')
    rng = random.Random(seed)

    if mode == 'real':
        src = list(range(n))
    elif mode == 'shuffled':
        src = _derangement(n, rng)
    else:  # cross_parent
        parents = [r.parent_smiles for r in records]
        if len(set(parents)) < 2:
            raise ValueError('cross_parent needs at least two distinct parents: every record '
                             'here shares one parent, so no plan from a different parent '
                             'exists and the control would silently be the identity')
        src = _derangement(n, rng, forbid=lambda t, s: parents[s] == parents[t])

    out = []
    for i, rec in enumerate(records):
        s = records[src[i]]
        h, st = s.hypothesis, s.strategy
        if h is None or st is None:
            raise ValueError('record %d carries no plan to donate (hypothesis=%r strategy=%r); '
                             'an absent plan must not be substituted as an empty one'
                             % (src[i], h, st))
        out.append(PlanAssignment(
            mode=mode, target_index=i, source_index=src[i], hypothesis=h, strategy=st,
            source_plan_id=s.plan_id, original_plan_id=rec.plan_id,
            plan_text_changed=bool(src[i] != i), intervention_seed=seed))
    return out


def apply_assignment(rec: Record, a: PlanAssignment) -> Record:
    """A NEW record carrying the substituted plan. The original is never mutated -- it is the
    matched condition and must survive to be generated from."""
    from dataclasses import replace
    return replace(rec, hypothesis=a.hypothesis, strategy=a.strategy)


def intervened_prompt(rec: Record, task: str, a: PlanAssignment,
                      pocket_mode: str = 'none') -> str:
    """The prompt body the model will actually receive under this intervention.

    Refuses a task whose inputs do not include the plan, because the substitution could not
    reach the prompt and the arm would return a clean, believable null.
    """
    if not task_accepts_plan(task):
        required, _ = TASK_SPECS[task]
        raise ValueError('task %s does not take the plan as INPUT (inputs: %s), so a plan '
                         'substitution cannot reach the model and would produce a null that '
                         'looks like "reasoning does nothing"' % (task, ', '.join(required)))
    return render_prompt_body(apply_assignment(rec, a), task, pocket_mode)
