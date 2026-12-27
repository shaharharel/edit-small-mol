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

from .tasks import Record, TASK_SPECS, render_completion, render_prompt_body


def canonical_product(smiles: Optional[str]) -> Optional[str]:
    """Canonical form for dedup, so two spellings of one molecule are one reference.

    Falls back to the raw string when RDKit cannot parse it -- an unparseable product is
    still a distinct reference and must not be silently merged with another.
    """
    if not smiles:
        return smiles
    try:
        from rdkit import Chem
        from rdkit import RDLogger
        RDLogger.DisableLog('rdApp.*')
        m = Chem.MolFromSmiles(smiles)
        if m is not None:
            return Chem.MolToSmiles(m)
    except Exception:
        pass
    return smiles


def completion_key(rec: Record, task: str) -> str:
    """The SUPERVISED COMPLETION of this task, canonicalized -- what the model is asked
    to produce, not what the row happens to contain.

    This is the fix for a real defect: fanout used to count ROWS, so one plan with the
    products [A, A, B] reported a fanout of three for the PLANNER too, even though the
    planner's completion is the plan and there is exactly one of it. Counting rows
    overstates planner supervision and hides that A is a duplicate reference.
    """
    _, outputs = TASK_SPECS[task]
    parts = []
    for name in outputs:
        v = rec.get_field(name)
        parts.append(canonical_product(v) if name == 'product' else v)
    return hashlib.sha256('\x00'.join(p or '' for p in parts).encode('utf-8')).hexdigest()[:32]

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
    """Deterministic, resumable, rotation-based sampler over prompt groups.

    Nesting is group -> paper -> plan -> DISTINCT COMPLETION -> [raw row indices].
    The last level preserves raw-to-canonical lineage: duplicate spellings of one
    product collapse into one reference for sampling and counting, while every original
    row remains reachable for provenance.
    """

    def __init__(self, records: Sequence[Record], tasks: Sequence[str],
                 pocket_mode: str = 'none', seed: int = 20261222,
                 template_version: str = TEMPLATE_VERSION):
        self.seed = seed
        self.pocket_mode = pocket_mode
        self.template_version = template_version
        self.tasks = list(tasks)
        self.groups: Dict[Tuple[str, str], Dict[str, Dict[str, Dict[str, List[int]]]]] = OrderedDict()
        for i, rec in enumerate(records):
            for task in tasks:
                required, outputs = TASK_SPECS[task]
                if not all(rec.get_field(f) is not None for f in required + outputs):
                    continue
                gk = (task, prompt_group_key(rec, task, pocket_mode, template_version))
                paper = rec.paper_id or '_nopaper'
                self.groups.setdefault(gk, OrderedDict()).setdefault(paper, OrderedDict()) \
                    .setdefault(plan_key(rec), OrderedDict()) \
                    .setdefault(completion_key(rec, task), []).append(i)
        # A TASK-INDEPENDENT identity for each group, used to seed every draw below.
        #
        # The order requires M1 and M2 to consume matched underlying examples: "share the
        # underlying row-ID schedule before rendering task-specific inputs". The draws used to
        # be seeded on group_key[1], which IS prompt_group_key(rec, task, ...) -- a hash of the
        # task and of the task-RENDERED prompt body. So the schedule was derived from the
        # rendered input, the one thing that cannot be shared, and M1 and M2 drew a different
        # row on 315 of 890 matched steps.
        #
        # Measured: the two arms' GROUPINGS are already identical -- 890 of 890 groups have
        # identical membership and all 3,889 rows are reachable by both. Only the seed differed.
        # So the fix is a shared identity, not a reorganisation: the sorted member row ids,
        # which by that measurement are the same for an arm's group and its counterpart.
        self.shared_group_id: Dict[Tuple[str, str], str] = {}
        for gk, g in self.groups.items():
            ids = sorted(i for p in g for pl in g[p] for ck in g[p][pl] for i in g[p][pl][ck])
            self.shared_group_id[gk] = hashlib.sha256(
                (','.join(map(str, ids))).encode('utf-8')).hexdigest()[:32]
        self._cursor: Dict[str, int] = {}
        self.epoch = 0
        self.seen_groups: set = set()
        self.dataset_fingerprint = self._fingerprint()

    # --- identity, so a resume cannot land on a different dataset ----------------------
    def _fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(('%s|%s|%s' % (self.template_version, self.pocket_mode,
                                ','.join(self.tasks))).encode('utf-8'))
        for gk in self.groups:                      # insertion order IS group ordering
            h.update(('%s|%s' % gk).encode('utf-8'))
            for paper, plans in self.groups[gk].items():
                h.update(paper.encode('utf-8'))
                for pk, comps in plans.items():
                    h.update(pk.encode('utf-8'))
                    for ck in comps:
                        h.update(ck.encode('utf-8'))
        return h.hexdigest()[:32]

    # --- rotation without replacement -------------------------------------------------
    @staticmethod
    def _bucket(parts: Sequence[str]) -> str:
        return '|'.join(parts)

    def _rotate(self, bucket: str, items: Sequence) -> object:
        """Next item for this bucket, cycling in a deterministically permuted order.
        Without replacement WITHIN a pass, so every distinct reference is presented
        before any is repeated."""
        n = len(items)
        c = self._cursor.get(bucket, 0)
        pass_i, off = divmod(c, n)
        rng = random.Random('%s|%s|%d' % (self.seed, bucket, pass_i))
        order = list(range(n))
        rng.shuffle(order)
        self._cursor[bucket] = c + 1
        return items[order[off]]

    def sample(self, group_key: Tuple[str, str]) -> Tuple[int, str]:
        """One draw: paper, then plan, then -- for product tasks -- one DISTINCT
        completion, then a raw row carrying it.

        R tasks stop at the plan, which is what makes a ten-product plan weigh the same
        as a one-product plan.
        """
        task = group_key[0]
        g = self.groups[group_key]
        sid = self.shared_group_id[group_key]        # task-independent; see __init__
        papers = list(g.keys())
        paper = self._rotate(self._bucket(['paper', sid]), papers)
        plans = list(g[paper].keys())
        plan = self._rotate(self._bucket(['plan', sid, paper]), plans)
        comps = g[paper][plan]
        _, outputs = TASK_SPECS[task]
        if 'product' not in outputs:
            idx = next(iter(comps.values()))[0]      # plan-level: one unit per plan
        else:
            ck = self._rotate(self._bucket(['comp', sid, paper, plan]), list(comps.keys()))
            rows = comps[ck]
            idx = rows[0] if len(rows) == 1 else self._rotate(
                self._bucket(['raw', sid, paper, plan, str(sorted(rows))]), rows)
        self.seen_groups.add(group_key)
        return idx, plan

    def epoch_order(self) -> List[Tuple[str, str]]:
        keys = list(self.groups.keys())
        random.Random('%s|epoch|%d' % (self.seed, self.epoch)).shuffle(keys)
        return keys

    # --- reporting --------------------------------------------------------------------
    def fanout_report(self) -> dict:
        """Fractions of prompts with 1, 2-3, 4-9, 10+ DISTINCT TASK COMPLETIONS.

        Counted over distinct completions, never over rows -- see completion_key. Also
        reports realized exposures so the plan written about most cannot quietly become
        the gold answer.
        """
        out = {}
        for task in self.tasks:
            gks = [g for g in self.groups if g[0] == task]
            buckets = {'1': 0, '2-3': 0, '4-9': 0, '10+': 0}
            plans_pp, comps_pplan, raw_dupes, max_fanout = [], [], 0, 0
            for g in gks:
                n_comp = sum(len(c) for p in self.groups[g].values() for c in p.values())
                n_plans = sum(len(p) for p in self.groups[g].values())
                n_rows = sum(len(r) for p in self.groups[g].values()
                             for c in p.values() for r in c.values())
                raw_dupes += n_rows - n_comp
                plans_pp.append(n_plans)
                for p in self.groups[g].values():
                    comps_pplan.extend(len(c) for c in p.values())
                max_fanout = max(max_fanout, n_comp)
                buckets['1' if n_comp == 1 else '2-3' if n_comp <= 3 else
                        '4-9' if n_comp <= 9 else '10+'] += 1
            n = len(gks) or 1
            out[task] = {'n_groups': len(gks),
                         'fanout_fractions': {k: v / n for k, v in buckets.items()},
                         'max_fanout': max_fanout,
                         'duplicate_raw_rows_collapsed': raw_dupes,
                         'mean_plans_per_prompt': sum(plans_pp) / n,
                         'mean_completions_per_plan': (sum(comps_pplan) / len(comps_pplan))
                                                      if comps_pplan else 0.0}
        return out

    def realized_exposures(self) -> Dict[str, int]:
        """How many times each rotation bucket has actually been drawn. The check that
        multiple references were PRESENTED, not merely present in the data."""
        return dict(self._cursor)

    # --- resume: structured JSON, no eval() -------------------------------------------
    def state_dict(self) -> dict:
        """JSON-safe state. The previous version stored tuple keys with repr() and
        restored them with eval(), which executes whatever the file contains -- a
        deserialization hazard in a checkpoint that travels between machines."""
        return {'format': 'sarsmith.sampler/2',
                'seed': self.seed,
                'epoch': self.epoch,
                'tasks': list(self.tasks),
                'pocket_mode': self.pocket_mode,
                'template_version': self.template_version,
                'dataset_fingerprint': self.dataset_fingerprint,
                'cursor': {str(k): int(v) for k, v in sorted(self._cursor.items())},
                'seen_groups': sorted('%s|%s' % g for g in self.seen_groups),
                'python_rng_state': None}

    def load_state_dict(self, st: dict, strict: bool = True) -> None:
        if not isinstance(st, dict) or st.get('format') != 'sarsmith.sampler/2':
            raise ValueError('unrecognized sampler state format %r; refusing to restore'
                             % (st.get('format') if isinstance(st, dict) else type(st)))
        for key, mine in (('template_version', self.template_version),
                          ('pocket_mode', self.pocket_mode),
                          ('dataset_fingerprint', self.dataset_fingerprint)):
            theirs = st.get(key)
            if strict and theirs is not None and theirs != mine:
                raise ValueError(
                    'refusing to resume: %s changed (%r -> %r). The sampler cursor '
                    'indexes positions in a specific dataset, template and group '
                    'ordering; replaying it against a different one silently samples '
                    'the wrong records.' % (key, theirs, mine))
        if strict and list(st.get('tasks') or []) != list(self.tasks):
            raise ValueError('refusing to resume: task list changed (%r -> %r)'
                             % (st.get('tasks'), self.tasks))
        self.seed = st['seed']
        self.epoch = st['epoch']
        self._cursor = {str(k): int(v) for k, v in (st.get('cursor') or {}).items()}
        self.seen_groups = {tuple(x.split('|', 1)) for x in (st.get('seen_groups') or [])}


def row_uniform_order(records: Sequence[Record], tasks: Sequence[str],
                      seed: int = 20261222) -> List[Tuple[int, str]]:
    """The comparator the roadmap asks to keep: every eligible ROW once, no grouping.
    Kept so the grouped/row-uniform difference is measurable rather than assumed."""
    out = [(i, t) for i, rec in enumerate(records) for t in tasks
           if all(rec.get_field(f) is not None
                  for f in TASK_SPECS[t][0] + TASK_SPECS[t][1])]
    random.Random('%s|rowuniform' % seed).shuffle(out)
    return out
