"""Grouped sampling: task -> publication -> episode/parent -> one plan -> one product.

THE PROBLEM THIS SOLVES. One prompt legitimately has many right answers. Row-uniform
sampling gives a plan with ten products ten times the weight of a plan with one, so
the model learns which plans were WRITTEN ABOUT MOST, not which are good. And the
most repeated target becomes the de facto gold answer without anyone choosing it.

Grouping is by the actual allowed input AFTER normalization and serialization, plus
task, pocket condition and template version -- not by an id. Two records whose
rendered prompts are byte-identical ARE one prompt, whatever their provenance says,
and hidden ids are never added to tell them apart.

For R, a plan gets ONE supervision unit however many products it has.
For M and joint, products rotate WITHOUT REPLACEMENT within a group across visits,
so every reference is actually presented rather than sampled-with-replacement into
an effective subset.
"""
import hashlib
import random
from collections import OrderedDict, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .tasks import Record, TASK_SPECS, render_prompt_body

TEMPLATE_VERSION = 'chemdfm-official-v1'


def prompt_group_key(rec: Record, task: str, pocket_mode: str = 'none',
                     template_version: str = TEMPLATE_VERSION) -> str:
    """Input equivalence from the rendered prompt, not from identifiers."""
    body = render_prompt_body(rec, task, pocket_mode)
    h = hashlib.sha256(('%s\x00%s\x00%s\x00%s' % (task, pocket_mode, template_version, body))
                       .encode('utf-8')).hexdigest()
    return h[:32]


def plan_key(rec: Record) -> str:
    """A plan is its hypothesis+strategy TEXT, not its episode id.

    Distinct wording is not proof of a different scientific idea, and this key does
    not claim otherwise -- it is an exact-text key, and the fanout report is what
    exposes near-duplicate plans.
    """
    h = (rec.get_field('hypothesis') or '')
    s = (rec.get_field('strategy') or '')
    return hashlib.sha256(('%s\x00%s' % (h, s)).encode('utf-8')).hexdigest()[:32]


class GroupedSampler:
    """Deterministic, resumable, rotation-based sampler over prompt groups."""

    def __init__(self, records: Sequence[Record], tasks: Sequence[str],
                 pocket_mode: str = 'none', seed: int = 20261222,
                 template_version: str = TEMPLATE_VERSION):
        self.seed = seed
        self.pocket_mode = pocket_mode
        self.template_version = template_version
        # group -> paper -> plan -> [record indices]
        self.groups: Dict[Tuple[str, str], Dict[str, Dict[str, List[int]]]] = OrderedDict()
        self.tasks = list(tasks)
        for i, rec in enumerate(records):
            for task in tasks:
                required, outputs = TASK_SPECS[task]
                if not all(rec.get_field(f) is not None for f in required + outputs):
                    continue
                gk = (task, prompt_group_key(rec, task, pocket_mode, template_version))
                paper = rec.paper_id or '_nopaper'
                self.groups.setdefault(gk, OrderedDict()).setdefault(paper, OrderedDict()) \
                    .setdefault(plan_key(rec), []).append(i)
        self._cursor: Dict[tuple, int] = defaultdict(int)
        self.epoch = 0
        self.seen_groups: set = set()

    # --- rotation without replacement -------------------------------------------------
    def _rotate(self, bucket_key: tuple, items: Sequence) -> object:
        """Return the next item for this bucket, cycling in a deterministically
        permuted order. Without replacement WITHIN a pass, so every reference is
        presented before any is repeated."""
        n = len(items)
        c = self._cursor[bucket_key]
        pass_i, off = divmod(c, n)
        rng = random.Random('%s|%s|%d' % (self.seed, bucket_key, pass_i))
        order = list(range(n))
        rng.shuffle(order)
        self._cursor[bucket_key] = c + 1
        return items[order[off]]

    def sample(self, group_key: Tuple[str, str]) -> Tuple[int, str]:
        """One draw from one group: pick a paper, a plan, then a product.

        R tasks stop at the plan -- which is what makes a 10-product plan weigh the
        same as a 1-product plan.
        """
        task = group_key[0]
        papers = list(self.groups[group_key].keys())
        paper = self._rotate(('paper', group_key), papers)
        plans = list(self.groups[group_key][paper].keys())
        plan = self._rotate(('plan', group_key, paper), plans)
        rows = self.groups[group_key][paper][plan]
        _, outputs = TASK_SPECS[task]
        if 'product' not in outputs:
            idx = rows[0]              # plan-level: one unit per distinct plan
        else:
            idx = self._rotate(('prod', group_key, paper, plan), rows)
        self.seen_groups.add(group_key)
        return idx, plan

    def epoch_order(self) -> List[Tuple[str, str]]:
        """Groups in a deterministic per-epoch permutation. One visit per group per
        epoch, so group coverage is exactly the group count and adjacent draws are
        unlikely to repeat an input within an effective batch."""
        keys = list(self.groups.keys())
        random.Random('%s|epoch|%d' % (self.seed, self.epoch)).shuffle(keys)
        return keys

    # --- reporting and resume --------------------------------------------------------
    def fanout_report(self) -> dict:
        """Fractions of prompts with 1, 2-3, 4-9, 10+ distinct completions, plus plans
        per prompt and products per plan. Reported BEFORE training, by task."""
        out = {}
        for task in self.tasks:
            gks = [g for g in self.groups if g[0] == task]
            buckets = {'1': 0, '2-3': 0, '4-9': 0, '10+': 0}
            plans_per_prompt, prods_per_plan, max_fanout = [], [], 0
            for g in gks:
                n_rows = sum(len(r) for p in self.groups[g].values() for r in p.values())
                n_plans = sum(len(p) for p in self.groups[g].values())
                plans_per_prompt.append(n_plans)
                for p in self.groups[g].values():
                    prods_per_plan.extend(len(r) for r in p.values())
                max_fanout = max(max_fanout, n_rows)
                buckets['1' if n_rows == 1 else '2-3' if n_rows <= 3 else
                        '4-9' if n_rows <= 9 else '10+'] += 1
            n = len(gks) or 1
            out[task] = {'n_groups': len(gks),
                         'fanout_fractions': {k: v / n for k, v in buckets.items()},
                         'max_fanout': max_fanout,
                         'mean_plans_per_prompt': sum(plans_per_prompt) / n,
                         'mean_products_per_plan': (sum(prods_per_plan) / len(prods_per_plan))
                                                   if prods_per_plan else 0.0}
        return out

    def state_dict(self) -> dict:
        return {'seed': self.seed, 'epoch': self.epoch,
                'cursor': {repr(k): v for k, v in self._cursor.items()},
                'seen_groups': sorted('%s|%s' % g for g in self.seen_groups)}

    def load_state_dict(self, st: dict) -> None:
        self.seed = st['seed']
        self.epoch = st['epoch']
        self._cursor = defaultdict(int)
        for k, v in st['cursor'].items():
            self._cursor[eval(k)] = v  # keys are tuples of str/int written by repr
        self.seen_groups = {tuple(s.split('|', 1)) for s in st.get('seen_groups', [])}


def row_uniform_order(records: Sequence[Record], tasks: Sequence[str],
                      seed: int = 20261222) -> List[Tuple[int, str]]:
    """The comparator the roadmap asks to keep: every eligible ROW once, no grouping.
    Kept so the grouped/row-uniform difference is measurable rather than assumed."""
    out = [(i, t) for i, rec in enumerate(records) for t in tasks
           if all(rec.get_field(f) is not None
                  for f in TASK_SPECS[t][0] + TASK_SPECS[t][1])]
    random.Random('%s|rowuniform' % seed).shuffle(out)
    return out
