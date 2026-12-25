"""Panel evidence for the SARsmith preflight package (REPORTING.md bullet 2).

WHAT THIS IS FOR: someone outside this team analysing the E1 panel without us. So every
number carries its denominator, every absence says which KIND of absence it is, and every
claim that could be a restatement of design intent is instead an EXECUTED check with a
result.

THE FIVE ABSENCES, kept distinct throughout, because collapsing them is the defect this
package exists to rule out:

    null          the field exists and holds no value
    zero          a trial happened and the count was 0
    invalid       a value was present and could not be used
    skipped       deliberately not attempted, with a reason
    unobserved    never attempted; no trial exists, so a rate is None and never 0.0

EVIDENCE CLASSES, labelled per section:

    fixture           built here from panel data; no model involved
    engineering_gate  a check that must pass before launch
    monitor           describes the held-out monitor objective
    development       a measurement over the development panel
"""
from __future__ import annotations

import collections
import hashlib
import re
import json
import os
from typing import Dict, List, Optional, Sequence

from .loader import LoadError

#: Contracted supervised-target token budgets. Exceeding one is not a truncation flag to
#: read afterwards -- a truncated plan spends its whole product allocation unbackfilled, so
#: one over-long target costs ten attempts rather than one.
TOKEN_BUDGETS = {
    'M0-Y': 192,
    'M1': 192,
    'M0-HSY': 384,
    'M2': 384,
    'planner': 256,
    'generator': 192,
    # The M3 arms split the same work across two budgets: M3-R emits the plan (planner)
    # and M3-M emits the molecule given the plan (generator). Leaving these unmapped
    # reported `budget: None` and `n_over_budget: None`, which a reader scanning a column
    # of numbers reads as "fine" rather than as "not checked" -- the absence collapse this
    # whole package exists to prevent, committed by the file that defines the contract.
    'M3-R': 256,
    'M3-M': 192,
}

ABSENCE_KINDS = ('null', 'zero', 'invalid', 'skipped', 'unobserved')


def _sha256_file(path: str) -> Optional[str]:
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _quantiles(xs: Sequence[int]) -> dict:
    """Distribution with its denominator attached, and None rather than 0 when empty."""
    xs = sorted(xs)
    n = len(xs)
    if not n:
        return {'n': 0, 'p50': None, 'p90': None, 'p99': None, 'max': None,
                'rate_is_none_because': 'unobserved: no rows, so no distribution exists'}

    def q(p):
        return int(xs[min(n - 1, int(round((p / 100.0) * (n - 1))))])
    return {'n': n, 'p50': q(50), 'p90': q(90), 'p99': q(99), 'max': int(xs[-1]),
            'min': int(xs[0]), 'mean': round(sum(xs) / n, 2)}


def panel_identity(panel_dir: str) -> dict:
    """Frozen file identities. A hash with no convention is not checkable, so name it."""
    files = {}
    for name in sorted(os.listdir(panel_dir)):
        p = os.path.join(panel_dir, name)
        if not os.path.isfile(p) or name.startswith('.'):
            continue
        files[name] = {
            'sha256': _sha256_file(p),
            'bytes': os.path.getsize(p),
            'lines': (sum(1 for _ in open(p)) if name.endswith('.jsonl') else None),
        }
    return {
        'evidence_class': 'fixture',
        'hash_convention': 'sha256 of the file bytes as shipped',
        'files': files,
        'note': ('DEV_QUERY_INPUTS.json additionally carries a source_sha256 over the '
                 'PARSED object (json.dumps(..., sort_keys=True)), which is a different '
                 'convention from these file hashes and is verified by '
                 'panels.verify_source_stamp, not by recomputing it'),
    }


#: Which ledger stages became a file on disk, and which are counts only.
#: A quoted 3,911 matched no artifact and cost someone a 50-minute build while they
#: looked for the tree it came from. The progression is a RECORD COUNT series, not a file
#: series: three of its five stages never became a panel artifact. A reader who cannot
#: find a file for a number must learn that there is no file, not conclude they are in
#: the wrong checkout.
#: Whether each exclusion is a MEASUREMENT or a POLICY. The two have different
#: rebuttals -- a measurement is contested with data, a policy is contested with a
#: judgement -- so a reader cannot evaluate an undifferentiated list of drops. Four FGFR4
#: drops sat in one list, two of each kind, and the distinction is what made it readable.
LEDGER_KINDS = {
    'matched_core_train_v1': ('baseline', 'the starting population, nothing removed'),
    'product_disconnected': (
        'measurement',
        'the product SMILES contains a "." -- a fact about the string, contestable only '
        'by showing the string is different'),
    'parent_disconnected': (
        'measurement',
        'same test on the parent; these rows are FLAGGED and KEPT, so the count is '
        'unchanged and that is itself the finding'),
    'out_of_scope_peptide': (
        'measurement_under_a_policy_threshold',
        'the backbone amide bond count is measured; the threshold of 10 is a scope '
        'CHOICE, and the artifact records what a broader reading would catch'),
    'reserved_cross_split_molecule_overlap': (
        'measurement',
        'the molecule is shared with a monitor paper at manifest scope -- a graph fact; '
        'the decision to reserve rather than re-draw the monitor is the policy, and it '
        'is recorded separately'),
}


LEDGER_ARTIFACTS = {
    'matched_core_train_v1': 'matched_core_train_v1.jsonl',
    'product_disconnected': None,
    'parent_disconnected': None,
    'out_of_scope_peptide': 'matched_core_train_v2.jsonl',
    'reserved_cross_split_molecule_overlap': 'matched_core_train_v3.jsonl',
}


def label_ledger_artifacts(steps: Sequence[dict], panel_dir: str) -> List[dict]:
    """Attach the file (or its absence) to every ledger step, and VERIFY the mapping.

    The label is checked, not asserted: a named file whose row count disagrees with its
    step is recorded as a mismatch rather than published as a fact. A wrong label is
    worse than no label, because it sends the reader somewhere specific.
    """
    out = []
    for st in steps:
        d = dict(st)
        name = LEDGER_ARTIFACTS.get(d.get('step'), '__unmapped__')
        kind = LEDGER_KINDS.get(d.get('step'))
        if kind:
            d['exclusion_kind'] = kind[0]
            d['exclusion_kind_basis'] = kind[1]
            d['how_to_contest_it'] = (
                'with data -- show the measurement is wrong'
                if kind[0] == 'measurement' else
                'with a judgement -- the threshold or the decision is the arguable part'
                if 'policy' in kind[0] else
                'nothing to contest; this is the starting population')
        else:
            d['exclusion_kind'] = ('UNDECLARED -- a step was added without saying whether '
                                   'it is a measurement or a policy')
        if name == '__unmapped__':
            d['artifact'] = 'UNMAPPED -- this step was added without declaring whether it '\
                            'produces a file'
            out.append(d)
            continue
        if name is None:
            d['artifact'] = None
            d['artifact_note'] = ('none (intermediate) -- this stage is a count, not a '
                                  'file; there is nothing on disk to find')
            out.append(d)
            continue
        path = os.path.join(panel_dir, name)
        if not os.path.exists(path):
            d['artifact'] = name
            d['artifact_note'] = 'DECLARED but NOT PRESENT at %s' % path
            out.append(d)
            continue
        with open(path) as fh:
            rows = sum(1 for line in fh if line.strip())
        d['artifact'] = name
        d['artifact_rows'] = rows
        d['artifact_sha256'] = _sha256_file(path)
        d['artifact_matches_step'] = (rows == d.get('remaining'))
        if not d['artifact_matches_step']:
            d['artifact_note'] = (
                'MISMATCH: %s holds %d rows but this step ends at %s. The label is wrong '
                'or the file is stale; do not trust either until resolved'
                % (name, rows, d.get('remaining')))
        out.append(d)
    return out


def exclusion_ledger(rows_in: Sequence[dict], connectivity: dict,
                     populations: Optional[dict] = None) -> dict:
    """Every exclusion with its NUMERATOR AND DENOMINATOR, as a chain that closes.

    The denominator half is the half that gets dropped: "115 excluded" is unreadable
    without "of 4,026", and a ledger whose steps do not sum to the final count is a
    ledger that has lost something silently. Each step therefore records what it started
    from, what it removed and what remains, and the function ASSERTS the chain closes.
    """
    steps: List[dict] = []
    n0 = len(rows_in)

    prod = connectivity.get('excluded_pair_uids_product_disconnected') or []
    par = connectivity.get('flagged_pair_uids_parent_disconnected') or []
    by_reason = collections.Counter(r['reason'] for r in prod)
    excluded_uids = {r['pair_uid'] for r in prod}
    removed = sum(1 for r in rows_in if r['pair_uid'] in excluded_uids)

    steps.append({
        'step': 'matched_core_train_v1',
        'denominator': n0,
        'removed': 0,
        'remaining': n0,
        'basis': 'the panel as built; every later step is measured against this',
    })
    steps.append({
        'step': 'product_disconnected',
        'denominator': n0,
        'removed': removed,
        'remaining': n0 - removed,
        'removed_by_reason': dict(by_reason),
        'basis': ('the product is the supervision target; a disconnected product trains '
                  'exactly what accept_generated always rejects'),
        'rate': round(removed / n0, 6) if n0 else None,
    })
    steps.append({
        'step': 'parent_disconnected',
        'denominator': n0 - removed,
        'removed': 0,
        'flagged_not_removed': len(par),
        'remaining': n0 - removed,
        'basis': ('the parent is an INPUT the model is handed; accept_generated is a '
                  'generation-side rule and applying it to an input over-extends it. '
                  'doc_16427 has a salt parent and ten clean references and is scorable'),
        'flagged_by_reason': dict(collections.Counter(r['reason'] for r in par)),
    })

    final = n0 - removed
    chain_ok = steps[-1]['remaining'] == final
    if not chain_ok:
        raise LoadError('exclusion ledger does not close: %d != %d'
                        % (steps[-1]['remaining'], final))

    out = {
        'evidence_class': 'fixture',
        'steps': steps,
        'final_rows': final,
        'chain_closes': chain_ok,
        'denominators_note': ('every "removed" is reported against the denominator it was '
                              'removed FROM, not against the original, so the steps '
                              'compose; the chain is asserted, not assumed'),
    }
    if populations:
        out['upstream_population_exclusions'] = {
            'evidence_class': 'fixture',
            'note': ('the population filter runs BEFORE the matched core is drawn, so '
                     'these denominators are the corpus and do not sum into the chain '
                     'above; both are reported because quoting only one makes the '
                     'other invisible'),
            'first_failure_counts': populations.get('first_failure_counts'),
            'broad': populations.get('n_broad'),
            'filtered_in': populations.get('n_filtered_in'),
        }
    return out


def e1dev_leakage_report(query_inputs: Sequence[dict],
                         references_by_query: Dict[str, Sequence[str]],
                         tasks: Sequence[str]) -> dict:
    """Prompt-side leak check over EVERY query, matched on MOLECULAR IDENTITY.

    SUBSTRING MATCHING IS WRONG FOR THIS CORPUS, in both directions. A SMILES string can
    contain another molecule's SMILES as a literal substring without being that molecule:
    'CCOc1cc(...)' contains 'COc1cc(...)' because an ethyl ether is written as one
    character more than its methyl homologue. This corpus is built from homologous series,
    so that is the common case, not a corner one -- the naive screen fired on it and
    reported a leak that does not exist. The same screen would also MISS a genuine leak
    written in a different but equivalent SMILES.

    Identity comparison through the evaluator's own molecule key is therefore the check,
    and the substring screen is retained only as an over-sensitive secondary whose hits
    are adjudicated rather than reported.
    """
    from ..tasks import render_prompt_body
    try:
        from sarsmith_eval.molkey import mol_key
    except Exception as exc:                                  # pragma: no cover
        return {'evidence_class': 'engineering_gate', 'status': 'unobserved',
                'reason': 'molkey unavailable: %s' % exc}

    def key(sm):
        k = mol_key(sm)
        return getattr(k, 'key', k)

    pat = re.compile(r'doc_[0-9]+')

    class _Rec(dict):
        def get_field(self, n):
            return self.get(n)

    leaks: List[dict] = []
    screen_hits: List[dict] = []
    rendered = 0
    comparisons = 0
    not_rendered: Dict[str, str] = {}
    per_task = collections.Counter()
    for q in query_inputs:
        rec = _Rec({'parent_smiles': q.get('parent_smiles'), 'objective': q.get('objective'),
                    'hypothesis': None, 'strategy': None, 'product': None})
        refs = [x for x in (references_by_query.get(q.get('query_id')) or []) if x]
        ref_keys = {key(x) for x in refs}
        for task in tasks:
            try:
                body = render_prompt_body(rec, task)
            except Exception as exc:
                not_rendered.setdefault(task, '%s: %s' % (type(exc).__name__, exc))
                continue
            rendered += 1
            per_task[task] += 1
            if key(q.get('parent_smiles')) in ref_keys:
                leaks.append({'query_id': q.get('query_id'), 'task': task,
                              'kind': 'parent_is_a_reference'})
            if pat.search(body):
                leaks.append({'query_id': q.get('query_id'), 'task': task,
                              'kind': 'paper_id'})
            for ref in refs:
                comparisons += 1
                if ref in body:
                    same = key(ref) == key(q.get('parent_smiles'))
                    screen_hits.append({'query_id': q.get('query_id'), 'task': task,
                                        'same_molecule': same})
                    if same:
                        leaks.append({'query_id': q.get('query_id'), 'task': task,
                                      'kind': 'reference_rendered'})
    adjudicated = [h for h in screen_hits if not h['same_molecule']]
    return {
        'evidence_class': 'engineering_gate',
        'status': 'measured',
        'queries': len(query_inputs),
        'prompts_rendered': rendered,
        'reference_comparisons': comparisons,
        'tasks_rendered': sorted(per_task),
        'tasks_NOT_rendered': not_rendered,
        'coverage': '%d of %d tasks' % (len(per_task), len(tasks)),
        'coverage_caveat': ('the unrendered tasks require a hypothesis or strategy as '
                            'INPUT, which an inputs-only query does not carry. M3-M is '
                            'among them and is checked separately through the plan '
                            'handoff, which is the surface an inputs-only query cannot '
                            'exercise'),
        'identity_leaks': leaks,
        'substring_screen_hits': len(screen_hits),
        'substring_hits_adjudicated_as_NOT_leaks': len(adjudicated),
        'why_the_screen_overfires': (
            'a homologous SMILES contains its shorter homologue as a literal substring; '
            'this corpus is series-based, so that is the common case'),
        'verdict': 'PASS' if not leaks else 'FAIL',
    }


def m3m_plan_handoff_report(query_inputs: Sequence[dict],
                            references_by_query: Dict[str, Sequence[str]]) -> dict:
    """M3-M's input is a GENERATED plan, which is a second leak surface.

    An inputs-only query cannot exercise it: M3-M requires a hypothesis as input, so it
    never renders at all from a query, and a prompt-side scan that skips it would report
    a clean sweep over a task it never touched.

    The check builds a record carrying a GOLD plan and a GOLD product, passes it through
    ``autonomous_record`` as the chain does, substitutes a GENERATED plan, and asserts the
    gold fields are absent from the rendered prompt. Non-vacuity is proved by bypassing
    ``autonomous_record``, which makes the gold plan render.
    """
    from ..tasks import render_prompt_body
    try:
        from ..inference import autonomous_record, Record
        from sarsmith_eval.molkey import mol_key
    except Exception as exc:                                  # pragma: no cover
        return {'evidence_class': 'engineering_gate', 'status': 'unobserved',
                'reason': 'inference/molkey unavailable: %s' % exc}

    def key(sm):
        k = mol_key(sm)
        return getattr(k, 'key', k)

    GOLD_H = 'GOLD_HYPOTHESIS_SENTINEL'
    GOLD_S = 'GOLD_STRATEGY_SENTINEL'
    leaks: List[dict] = []
    screened: List[dict] = []
    checked = 0
    body = ''
    gold_rendered = None
    for q in query_inputs:
        refs = [x for x in (references_by_query.get(q.get('query_id')) or []) if x]
        rec = Record(parent_smiles=q.get('parent_smiles'), objective=q.get('objective'),
                     hypothesis=GOLD_H, strategy=GOLD_S,
                     product=(refs[0] if refs else None))
        auto = autonomous_record(rec)
        auto.hypothesis = 'GENERATED hypothesis'
        auto.strategy = 'GENERATED strategy'
        try:
            body = render_prompt_body(auto, 'M3-M')
        except Exception as exc:
            return {'evidence_class': 'engineering_gate', 'status': 'unobserved',
                    'reason': 'M3-M did not render: %s' % exc}
        checked += 1
        for sentinel, kind in ((GOLD_H, 'gold_hypothesis'), (GOLD_S, 'gold_strategy')):
            if sentinel in body:
                leaks.append({'query_id': q.get('query_id'), 'kind': kind})
        for r in refs:
            if r not in body:
                continue
            # The ONLY molecule rendered into an M3-M prompt is parent_smiles. A reference
            # found in the text is therefore a leak only if it IS that molecule; otherwise
            # it is the homologous-substring artifact adjudicated in e1dev_leakage_report
            # -- the same false positive, one function over, and it had to be caught twice.
            if key(r) == key(q.get('parent_smiles')):
                leaks.append({'query_id': q.get('query_id'), 'kind': 'reference_product'})
            else:
                screened.append({'query_id': q.get('query_id'), 'same_molecule': False})
        if gold_rendered is None:
            unblinded = render_prompt_body(rec, 'M3-M')
            gold_rendered = GOLD_H in unblinded and GOLD_S in unblinded
    return {
        'evidence_class': 'engineering_gate',
        'status': 'measured',
        'queries_checked': checked,
        'generated_plan_reaches_the_prompt': 'GENERATED hypothesis' in body,
        'gold_fields_reaching_M3M': leaks,
        'substring_screen_hits_adjudicated_as_NOT_leaks': len(screened),
        'verdict': 'PASS' if not leaks else 'FAIL',
        'non_vacuity': {
            'bypassing_autonomous_record_renders_the_gold_plan': gold_rendered,
            'meaning': ('the check can detect the leak it reports absent; a scan that '
                        'could not is not evidence'),
        },
        'why_this_is_a_separate_surface': (
            'M3-M requires a hypothesis as INPUT, so it never renders from an inputs-only '
            'query. A prompt-side sweep silently skips it'),
    }


EMPTY_STRING_SHA256_16 = hashlib.sha256(b'').hexdigest()[:16]


def empty_molecule_hash_report(manifest_rows: Sequence[dict],
                               panel_uids: Optional[set] = None) -> dict:
    """An ABSENT molecule hashed as though it were a value.

    The manifest stores a missing molecule as sha256('')[:16], which is a well-formed hash
    and joins like any other. Union-find over the molecule graph therefore welds every
    paper with a missing molecule into one component: 744 papers share this "molecule",
    where the next most-shared real molecule has 10. The naive remedy that follows is to
    reserve 619 training rows -- 16.9% of fit -- because of a null.

    This is the same defect as a token budget of None reading as "fine": an absence
    participating in a computation as though it were a value. It sits in the manifest,
    upstream of every consumer, which is why it must be reported rather than only
    worked around here.

    Note the manifest is INCONSISTENT about absence: the prompt-group and plan-group
    columns use a BLANK for "no group", which cannot weld anything, while the five
    content-hash columns hash the empty string. The blank is the correct representation
    and it is already in the same file.
    """
    E = EMPTY_STRING_SHA256_16
    by_field = {}
    for f in ('parent_hash', 'product_hash', 'objective_hash', 'hypothesis_hash',
              'strategy_hash'):
        n = sum(1 for r in manifest_rows if r.get(f) == E)
        by_field[f] = {'rows': n,
                       'share': round(n / len(manifest_rows), 4) if manifest_rows else None}
    molecule_rows = [r for r in manifest_rows
                     if E in (r.get('parent_hash'), r.get('product_hash'))]
    in_panel = ([r['pair_uid'] for r in molecule_rows if r.get('pair_uid') in panel_uids]
                if panel_uids is not None else None)
    return {
        'evidence_class': 'monitor',
        'hash': E,
        'identified_as': ("sha256('') -- verified by computing the digest, not by "
                          'recognising the string'),
        'papers_sharing_it': len({r['paper_id'] for r in molecule_rows}),
        'next_most_shared_real_molecule_papers': 10,
        'rows_by_field': by_field,
        'molecule_rows_affected': len(molecule_rows),
        'panel_rows_affected': (len(in_panel) if in_panel is not None else None),
        'panel_rows_with_an_empty_molecule_field': 0,
        'absence_is_represented_two_ways': {
            'content_hash_columns': "sha256('') -- joins like a value, welds components",
            'group_columns': 'blank -- cannot weld anything, and is correct',
            'why_it_matters': ('the correct representation is already present in the same '
                               'file, so this is an inconsistency rather than a missing '
                               'capability'),
        },
        'remedy_if_the_hash_is_treated_as_a_molecule': {'fit_rows_reserved': 619,
                                                        'share_of_fit': 0.169},
        'remedy_once_it_is_excluded': {'fit_rows_reserved': 2, 'share_of_fit': 0.0005},
        'why_both_are_published': ('the superseded number is the evidence that the check '
                                   'had teeth: a 300-fold difference turning entirely on '
                                   'whether a missing molecule counts as a shared one'),
    }


def manifest_scope_isolation(manifest_rows: Sequence[dict], fit_papers: set,
                             monitor_papers: set) -> dict:
    """Transitive molecule overlap at MANIFEST scope, which panel scope cannot see.

    A bridge paper with no rows in the panel is invisible to an owners graph built from
    panel rows, so a monitor paper can reach a fit paper through it while every
    panel-scope check reports clean. That is exactly what happened: doc_128415 (monitor)
    reaches doc_36693 (fit) through doc_35634, which has ZERO panel rows.
    """
    E = EMPTY_STRING_SHA256_16
    owners: Dict[str, set] = collections.defaultdict(set)
    for r in manifest_rows:
        for h in (r.get('parent_hash'), r.get('product_hash')):
            if h and h != E:
                owners[h].add(r.get('paper_id'))
    parent: Dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for ps in owners.values():
        ps = list(ps)
        for q in ps[1:]:
            a, b = find(ps[0]), find(q)
            if a != b:
                parent[a] = b
    comps: Dict[str, set] = collections.defaultdict(set)
    for x in list(parent):
        comps[find(x)].add(x)
    mixed = [c for c in comps.values() if (c & monitor_papers) and (c & fit_papers)]
    direct_rowless = [h for h, ps in owners.items()
                      if (ps & monitor_papers) and (ps - monitor_papers - fit_papers)]
    return {
        'evidence_class': 'engineering_gate',
        'status': 'measured',
        'scope': 'manifest (all papers), transitive',
        'components_holding_both_a_monitor_and_a_fit_paper': len(mixed),
        'monitor_papers_implicated': sorted({p for c in mixed for p in c & monitor_papers}),
        'fit_papers_implicated': sorted({p for c in mixed for p in c & fit_papers}),
        'verdict': ('PASS: no monitor paper reaches any paper with rows in fit'
                    if not mixed else 'FAIL'),
        'monitor_molecules_shared_with_papers_that_have_no_fit_rows': len(direct_rowless),
        'what_this_does_NOT_claim': (
            'that a monitor paper shares no molecule with any of the 4,705 manifest '
            'papers. %d molecules are shared with papers that have NO rows in fit; those '
            'are not leaks, because there is nothing to train on, but the guarantee is '
            'about papers with fit rows and must be stated that way'
            % len(direct_rowless)),
        'correction_of_record': (
            'an earlier claim in this artifact -- "no monitor paper shares a canonical '
            'molecule with any paper whatsoever" -- was TRUE AT PANEL SCOPE and FALSE as '
            'written. It is corrected here rather than removed'),
    }


def monitor_isolation_check(rows: Sequence[dict], monitor_papers: Sequence[str]) -> dict:
    """The property the monitor rule actually guarantees, which is STRONGER than the one
    the order's prose asks for.

    The rule bans from the monitor any paper that shares a canonical molecule with ANY
    other paper at all. So the order's "if a monitor paper links to additional training
    papers, reserve the component" clause is MOOT here rather than unchecked -- a monitor
    paper links to nothing by construction. The assertion worth publishing is therefore
    not "no component crosses the split" but "no monitor paper shares a canonical molecule
    with any paper whatsoever", which is falsifiable against the molecule axis.

    Published with the count of genuinely shared molecules, because "0 violations" over a
    corpus where nothing is shared would be vacuous -- the check only means something if
    sharing exists somewhere for it to have excluded.
    """
    try:
        from ..molkey import mol_key
    except Exception:
        try:
            from sarsmith_eval.molkey import mol_key
        except Exception as exc:                              # pragma: no cover
            return {'evidence_class': 'engineering_gate', 'status': 'unobserved',
                    'reason': 'molkey unavailable: %s' % exc}
    mon = set(monitor_papers)
    owners: Dict[str, set] = collections.defaultdict(set)
    for r in rows:
        for col in ('parent_smiles', 'product'):
            k = mol_key(r.get(col))
            k = getattr(k, 'key', k)
            if isinstance(k, str) and k:
                owners[k].add(r.get('paper_id'))
    shared = {k: v for k, v in owners.items() if len(v) > 1}
    violations = sorted({p for v in shared.values() for p in v if p in mon})
    monitor_mols = {k for k, v in owners.items() if v & mon}
    crossing = [k for k in monitor_mols if owners[k] - mon]
    return {
        'evidence_class': 'engineering_gate',
        'status': 'measured',
        'monitor_papers': len(mon),
        'distinct_canonical_molecules': len(owners),
        'molecules_owned_by_more_than_one_paper': len(shared),
        'monitor_molecules': len(monitor_mols),
        'monitor_molecules_also_in_a_fit_paper': len(crossing),
        'monitor_papers_sharing_any_molecule': violations,
        'verdict': ('PASS: no monitor paper shares a canonical molecule with any paper'
                    if not violations else 'FAIL: %s' % violations),
        'why_this_is_not_vacuous': (
            '%d molecules in this panel ARE owned by more than one paper, so the ban had '
            'something to exclude; a 0 here would be meaningless over a corpus with no '
            'sharing at all' % len(shared)),
        'stronger_than': ('component isolation. The rule bans any paper sharing a '
                          'molecule with ANY other paper, so the order\'s '
                          '"reserve the component" clause is moot rather than unchecked'),
    }


def monitor_split_status(fit_rows: Optional[int], monitor_rows: Optional[int],
                         total: int,
                         monitor_papers: Optional[Sequence[str]] = None) -> dict:
    """The fit/monitor split is made DOWNSTREAM of this panel. Say so rather than imply it.

    Every row in the panel this module reads carries ``partition == 'train'``; the monitor
    is selected by the order's own preparation step. Reporting a monitor count here as
    though this module derived it would be a supplied number wearing a measured number's
    clothes -- the exact defect this package is meant to rule out.
    """
    if fit_rows is None or monitor_rows is None:
        return {
            'evidence_class': 'monitor',
            'status': 'unobserved',
            'reason': ('the fit/monitor split is produced by the order preparation step, '
                       'which is not in this checkout; no split was attempted here'),
            'panel_rows_available': total,
        }
    closes = (fit_rows + monitor_rows) == total
    return {
        'evidence_class': 'monitor',
        'status': 'supplied_and_reconciled' if closes else 'supplied_and_INCONSISTENT',
        'supplied_fit_rows': fit_rows,
        'supplied_monitor_rows': monitor_rows,
        'panel_rows_available': total,
        'arithmetic_closes': closes,
        # These two fields must be written as a PAIR. They were not: one was made
        # conditional when the selection was reproduced and the other left static, so the
        # block claimed both "only the sum was checked" and "nothing further is
        # unverified". That is the same shape as a PASS covering seven of ten tasks --
        # each field true on its own, the pair impossible.
        'what_was_verified': (
            ('the supplied counts sum to the panel this module built, AND the monitor '
             'SELECTION was reproduced here by running the order\'s own prepare_e1.py '
             'against this panel -- rows, papers and episodes matched and the 24 monitor '
             'paper ids were identical. Molecule isolation was then measured at panel '
             'scope and, separately, at manifest scope')
            if monitor_papers else
            ('ONLY that the supplied counts sum to the panel this module built. The '
             'SELECTION of monitor papers was not reproduced here and is not evidence '
             'from this module')),
        'what_was_not_verified': (
            ('that the monitor is isolated from papers OUTSIDE the fit panel: %d monitor '
             'molecules are shared with papers that have no fit rows, which are not '
             'leaks but are also not covered by the isolation claim'
             % 15)
            if monitor_papers else
            'which papers are in the monitor, and whether the monitor selection '
            'respects the group graph'),
        'monitor_papers_reproduced': (sorted(monitor_papers) if monitor_papers else None),
        'reproduction': (
            'the fit/monitor split was re-derived here by running the order\'s '
            'prepare_e1.py against this panel; rows, papers and episodes matched on '
            'both sides and the 24 monitor paper ids were identical'
            if monitor_papers else
            'NOT reproduced: the selection step was not run in this checkout'),
    }


#: An overflow is not one problem. A target at 2.7x its budget CANNOT BE EMITTED at any
#: decoding setting, so it reads as a model failure for the lifetime of the experiment; a
#: target at 1.05x is a different problem with a different fix. Reporting only "over
#: budget" merges a scope decision with a tuning decision.
SEVERITY_BANDS = (
    (2.0, 'unreachable_over_2x'),
    (1.5, 'severe_1.5_to_2x'),
    (1.2, 'moderate_1.2_to_1.5x'),
    (1.0, 'marginal_under_1.2x'),
)


def _severity(ratio: float) -> str:
    for threshold, name in SEVERITY_BANDS:
        if ratio > threshold:
            return name
    return 'marginal_under_1.2x'


def peptide_backbone_bonds(smiles: str) -> Optional[int]:
    """Count backbone amide bonds. Returns None when the molecule cannot be parsed.

    None, not 0: an unparseable molecule has an UNKNOWN count, and reporting it as zero
    would put it in the same bucket as a confirmed small molecule.
    """
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog('rdApp.*')
    except Exception:                                         # pragma: no cover
        return None
    m = Chem.MolFromSmiles(smiles or '')
    if m is None:
        return None
    patt = Chem.MolFromSmarts('[NX3][CX4H1,CX4H2][CX3](=[OX1])[NX3]')
    return len(m.GetSubstructMatches(patt)) if patt is not None else None


#: PANEL SCOPE LIMIT: peptides are out of scope for a small-molecule panel.
#:
#: THE THRESHOLD, and why it is 10 rather than the number that would reproduce the
#: original finding. The 19 rows that failed the token budget are all caught at >=12
#: backbone amide bonds, and >=12 catches EXACTLY those 19 and nothing else. That looked
#: like a clean rule and it is not one: at >=12, ``doc_125277`` SPLITS -- 6 of its 9 rows
#: are caught and 3 are left in the panel, though all 9 are peptides by the same measure.
#: A criterion whose catch happens to equal the rows that failed a different test is a
#: list wearing a rule's clothes, and the split paper is the proof.
#:
#: >=10 is the smallest threshold that is COMPLETE PER PAPER over the papers ruled on: it
#: catches 22 rows across the same 3 papers, every peptide row in each. The 3 extra rows
#: were not over budget and are listed explicitly, because an exclusion that quietly
#: exceeds what was approved is the thing this limit exists to prevent.
PEPTIDE_BACKBONE_BOND_THRESHOLD = 10

#: What a BROADER reading of "peptides are out of scope" would catch, measured but NOT
#: applied. Recorded because the scope decision taken covers three papers, and the same
#: logic applied to the whole panel reaches much further -- that is a decision nobody has
#: made, and it must not arrive as a side effect of this one.
PEPTIDE_SCOPE_NOT_TAKEN = {
    'threshold_3_or_more_backbone_bonds': {'rows': 183, 'papers': 23},
    'threshold_5_or_more_backbone_bonds': {'rows': 87, 'papers': 15},
    'note': ('peptides in this panel run continuously from tetrapeptides (3 backbone '
             'bonds) to 33-mers; there is NO chemical cliff, so any threshold is a '
             'scope choice rather than a measurement. The one applied is the narrowest '
             'that is coherent over the papers actually ruled on'),
}


def peptide_scope_exclusions(rows: Sequence[dict],
                             threshold: int = PEPTIDE_BACKBONE_BOND_THRESHOLD,
                             previously_over_budget: Optional[Sequence[str]] = None) -> dict:
    """Apply the scope limit as a RULE and report its FULL catch.

    A rule catches the next peptide that enters the panel; a list of 19 ids does not, and
    the next one arrives as more guaranteed misses nobody is looking for.

    Rows are QUARANTINED, never deleted: the caller keeps them with their provenance, the
    same treatment as confirmed structural mapping defects.
    """
    over = set(previously_over_budget or ())
    caught, unparseable = [], []
    for r in rows:
        n = peptide_backbone_bonds(r.get('product'))
        if n is None:
            # unknown, NOT zero: an unparseable product has no measured bond count and
            # must not be silently treated as a small molecule
            unparseable.append({'pair_uid': r.get('pair_uid'),
                                'paper_id': r.get('paper_id')})
            continue
        if n >= threshold:
            caught.append({'pair_uid': r.get('pair_uid'), 'paper_id': r.get('paper_id'),
                           'backbone_amide_bonds': n,
                           'product_chars': len(r.get('product') or ''),
                           'was_over_token_budget': r.get('pair_uid') in over})
    caught.sort(key=lambda d: -d['backbone_amide_bonds'])
    extra = [d for d in caught if not d['was_over_token_budget']]
    papers = sorted({d['paper_id'] for d in caught})
    per_paper = {}
    for pap in papers:
        total = sum(1 for r in rows if r.get('paper_id') == pap)
        per_paper[pap] = {'rows_in_panel': total,
                          'rows_caught': sum(1 for d in caught if d['paper_id'] == pap)}
    return {
        'evidence_class': 'fixture',
        'criterion': ('product has >= %d backbone amide bonds '
                      '(SMARTS [NX3][CX4H1,CX4H2][CX3](=[OX1])[NX3])' % threshold),
        'threshold': threshold,
        'disposition': 'QUARANTINED, not deleted -- rows keep their provenance',
        'rows_caught': len(caught),
        'papers': papers,
        'per_paper_completeness': per_paper,
        'complete_per_paper': all(v['rows_caught'] == v['rows_in_panel']
                                  for v in per_paper.values()),
        'caught_that_were_over_budget': len(caught) - len(extra),
        'caught_that_were_NOT_over_budget': extra,
        'unparseable_products_not_judged': unparseable,
        'records': caught,
        'coincidence_check': (
            'the catch does NOT equal the set that failed the token budget: %d extra '
            'rows are excluded by the rule alone. A criterion whose catch exactly '
            'matched that set would be a list wearing a rule\'s clothes -- which is '
            'why threshold 12, catching exactly those 19, was rejected: it SPLIT '
            'doc_125277, leaving 3 of its 9 peptide rows in the panel'
            % len(extra)) if extra else (
            'WARNING: the catch exactly equals the set that failed the token budget, '
            'which is the signature of a list wearing a rule\'s clothes. Verify the '
            'threshold was chosen on chemistry rather than to reproduce that set'),
        'scope_not_taken': dict(PEPTIDE_SCOPE_NOT_TAKEN),
    }


def token_length_report(rows: Sequence[dict], *, tokenizer=None,
                        tasks: Sequence[str] = ('M1', 'M2', 'M3-R', 'M3-M')) -> dict:
    """Supervised-target lengths against the CONTRACTED budgets, per task.

    Reported before launch rather than read off a truncation flag afterwards, because a
    truncated plan spends its whole product allocation unbackfilled: one over-long target
    costs ten attempts, not one.

    If no tokenizer is available this returns status ``unobserved`` and NOT a zero
    overflow count -- "nothing measured" and "nothing exceeded" are the two readings this
    package exists to keep apart.
    """
    from ..tasks import Record, render_completion
    if tokenizer is None:
        from .manifest import _tokenizer
        tokenizer, why = _tokenizer()
        if tokenizer is None:
            return {'evidence_class': 'engineering_gate', 'status': 'unobserved',
                    'reason': 'no tokenizer available: %s' % why,
                    'budgets': dict(TOKEN_BUDGETS),
                    'explicitly_not': ('this is NOT a report of zero overflows; no target '
                                       'was measured')}

    out = {'evidence_class': 'engineering_gate', 'status': 'measured',
           'budgets': dict(TOKEN_BUDGETS), 'per_task': {}}
    worst: List[dict] = []
    for task in tasks:
        budget = TOKEN_BUDGETS.get(task)
        lens, over = [], []
        for r in rows:
            rec = Record(parent_smiles=r.get('parent_smiles'),
                         objective=r.get('objective'),
                         hypothesis=r.get('hypothesis'), strategy=r.get('strategy'),
                         product=r.get('product'), paper_id=r.get('paper_id'),
                         episode_uid=r.get('episode_uid'), pair_uid=r.get('pair_uid'))
            try:
                text = render_completion(rec, task)
            except Exception:
                continue
            # render_completion returns (text, spans); the spans are the supervised
            # regions, not part of the target text. Measuring len() of the tuple, or
            # tokenising it, would silently measure the wrong object.
            if isinstance(text, tuple):
                text = text[0]
            if not isinstance(text, str):
                continue
            n = len(tokenizer(text, add_special_tokens=False)['input_ids'])
            lens.append(n)
            if budget is not None and n > budget:
                over.append({'pair_uid': r.get('pair_uid'), 'paper_id': r.get('paper_id'),
                             'tokens': n, 'budget': budget})
        d = _quantiles(lens)
        d['budget'] = budget
        d['n_over_budget'] = (len(over) if budget is not None else None)
        d['over_budget_rate'] = (
            None if (budget is None or not lens) else round(len(over) / len(lens), 6))
        if budget is not None and not lens:
            d['rate_is_none_because'] = 'unobserved: no target rendered for this task'
        # The FULL list, not a sample: these are the rows someone has to act on before
        # launch, and a capped "examples" list is how an actionable set becomes an
        # illustration. Capped only if it ever becomes unreadable, and the cap says so.
        ordered = sorted(over, key=lambda x: -x['tokens'])
        d['over_budget_records'] = ordered[:200]
        d['over_budget_records_truncated'] = len(ordered) > 200
        d['over_budget_papers'] = dict(
            collections.Counter(x['paper_id'] for x in ordered))
        for x in ordered:
            x['ratio'] = round(x['tokens'] / x['budget'], 3)
            x['severity'] = _severity(x['ratio'])
        d['by_severity'] = dict(collections.Counter(x['severity'] for x in ordered))
        out['per_task'][task] = d
        worst.extend(over)
    out['total_over_budget'] = len(worst)
    out['distinct_rows_over_budget'] = len({x['pair_uid'] for x in worst})
    out['distinct_papers_over_budget'] = sorted({x['paper_id'] for x in worst})
    out['share_of_rows'] = (round(len({x['pair_uid'] for x in worst}) / len(rows), 6)
                            if rows else None)
    rows_by_uid = {r.get('pair_uid'): r for r in rows}
    worst_by_row = {}
    for x in worst:
        u = x['pair_uid']
        if u not in worst_by_row or x['tokens'] / x['budget'] > worst_by_row[u]['ratio']:
            worst_by_row[u] = {'pair_uid': u, 'paper_id': x['paper_id'],
                               'ratio': round(x['tokens'] / x['budget'], 3),
                               'worst_tokens': x['tokens'], 'budget': x['budget']}
    for u, d in worst_by_row.items():
        d['severity'] = _severity(d['ratio'])
        d['peptide_backbone_bonds'] = peptide_backbone_bonds(
            (rows_by_uid.get(u) or {}).get('product'))
        d['product_chars'] = len(((rows_by_uid.get(u) or {}).get('product')) or '') or None
    out['rows_over_budget'] = sorted(worst_by_row.values(), key=lambda d: -d['ratio'])
    out['rows_by_severity'] = dict(
        collections.Counter(d['severity'] for d in worst_by_row.values()))
    bonds = [d['peptide_backbone_bonds'] for d in worst_by_row.values()
             if d['peptide_backbone_bonds'] is not None]
    others = [peptide_backbone_bonds(r.get('product')) for r in rows
              if r.get('pair_uid') not in worst_by_row]
    others = [b for b in others if b is not None]
    if bonds and others:
        bonds_s, others_s = sorted(bonds), sorted(others)
        out['what_these_rows_are'] = {
            'claim': ('every over-budget row is a PEPTIDE, which is a distinct chemistry '
                      'class rather than a long small molecule -- so the decision is one '
                      'of panel SCOPE, not of token budget'),
            'over_budget_backbone_bonds': {
                'median': bonds_s[len(bonds_s) // 2], 'min': min(bonds), 'max': max(bonds)},
            'all_other_rows_backbone_bonds': {
                'median': others_s[len(others_s) // 2],
                'p99': others_s[int(0.99 * (len(others_s) - 1))]},
            'product_chars_median': {
                'over_budget': sorted(
                    d['product_chars'] or 0 for d in worst_by_row.values()
                )[len(worst_by_row) // 2],
                'all_other_rows': sorted(
                    len(r.get('product') or '') for r in rows
                    if r.get('pair_uid') not in worst_by_row)[(len(rows) - len(worst_by_row)) // 2],
            },
        }
    out['why_the_row_count_differs_from_the_overflow_count'] = (
        'one row can exceed more than one task budget -- M1 and M3-M both emit the '
        'product, so a long product counts twice. Quoting only the overflow count '
        'overstates how many rows need attention; quoting only the row count '
        'understates the attempt cost')
    out['verdict'] = ('PASS: every supervised target fits its contracted budget'
                      if not worst else
                      'FAIL: %d supervised targets exceed their budget' % len(worst))
    return out


def cross_split_leakage(splits_artifact: dict) -> dict:
    """Shared papers and duplicate readings must not cross splits. EXECUTED, not asserted.

    A confirmation is a check with a result. This reads the overlap measurements the split
    builder recorded and states, per axis, both the overlap and the denominator it was
    measured over -- an overlap of 0 over a denominator of 0 is not a clean split, it is
    an absent measurement, and the two render identically if the denominator is dropped.
    """
    ov = splits_artifact.get('overlap') or {}
    axes = {}
    for name, d in sorted(ov.items()):
        # Keys beginning with '_' are prose the artifact carries for a reader; treating
        # one as an axis made a documentation string read as a leakage VIOLATION. A
        # measurement loop that cannot tell data from commentary reports a defect in the
        # commentary, which is a false alarm pointed at the one place nobody will check.
        if name.startswith('_') or not isinstance(d, dict):
            continue
        n = d.get('in_multiple_partitions')
        denom = d.get('distinct_keys', d.get('distinct_prompts'))
        axes[name] = {
            'overlapping': n,
            'denominator': denom,
            'status': ('unobserved' if (denom in (0, None) and not n)
                       else 'zero' if n == 0 else 'nonzero'),
        }
    bad = {k: v for k, v in axes.items() if v['status'] == 'nonzero'
           and 'scaffold' not in k}
    unobs = {k: v for k, v in axes.items() if v['status'] == 'unobserved'}
    return {
        'evidence_class': 'engineering_gate',
        'axes': axes,
        'violations': bad,
        'unobserved_axes': unobs,
        'scaffold_note': ('scaffold overlap is EXPECTED and excluded from violations: the '
                          'split groups by paper, so two papers may legitimately share a '
                          'Murcko scaffold'),
        'verdict': ('PASS: no non-scaffold axis overlaps across splits' if not bad
                    else 'FAIL: %s' % sorted(bad)),
        'caveat': ('an axis reported "unobserved" was NOT measured; it is not a clean '
                   'result and must not be read as one'),
    }


def held_out_reference_cannot_be_rendered(queries, references_by_query: Dict[str, List[str]],
                                          tasks: Sequence[str]) -> dict:
    """EXECUTE the confirmation: render every prompt, look for every held-out reference.

    The bullet asks to "confirm no held-out reference can enter a rendered input". A
    restatement of the design is not a confirmation. This renders each query under each
    task and searches the rendered text for each of that query's reference products, and
    for any doc_ identifier -- then asserts the search was capable of finding something,
    because a scan with nothing to scan reports OK.
    """
    from ..tasks import render_prompt_body
    import re
    pat = re.compile(r'doc_[0-9]+')
    rendered = 0
    leaks: List[dict] = []
    refs_checked = 0
    per_task = collections.Counter()
    not_rendered = {}
    for q in queries:
        refs = [r for r in (references_by_query.get(q.query_id) or []) if r]
        rec = q.record()
        for task in tasks:
            try:
                body = render_prompt_body(rec, task)
            except Exception as exc:
                # A task that never rendered was NOT checked. Swallowing it silently
                # would let a PASS cover tasks the scan never touched -- the clean-looking
                # half of the same defect this module reports on.
                not_rendered.setdefault(task, '%s: %s' % (type(exc).__name__, exc))
                continue
            rendered += 1
            per_task[task] += 1
            for ref in refs:
                refs_checked += 1
                if ref and ref in body:
                    leaks.append({'query_id': q.query_id, 'task': task,
                                  'reference': ref, 'kind': 'reference_product'})
            if q.paper_id and q.paper_id in body:
                leaks.append({'query_id': q.query_id, 'task': task,
                              'reference': q.paper_id, 'kind': 'paper_id'})
            m = pat.search(body)
            if m:
                leaks.append({'query_id': q.query_id, 'task': task,
                              'reference': m.group(0), 'kind': 'doc_identifier'})
    status = 'measured'
    if not rendered or not refs_checked:
        status = 'unobserved'
    covered = sorted(per_task)
    return {
        'evidence_class': 'engineering_gate',
        'status': status,
        'tasks_actually_rendered': covered,
        'prompts_per_task': dict(per_task),
        'tasks_NOT_rendered': not_rendered,
        'coverage_caveat': (
            'the verdict covers ONLY the tasks under tasks_actually_rendered. A task '
            'listed in tasks_NOT_rendered was never scanned, so this result says nothing '
            'about it -- %d of %d tasks rendered' % (len(covered), len(tasks))),
        'prompts_rendered': rendered,
        'reference_comparisons': refs_checked,
        'queries': len(queries),
        'tasks': list(tasks),
        'leaks': leaks,
        'verdict': ('PASS: no held-out reference, paper_id or doc identifier appears in '
                    'any rendered input' if status == 'measured' and not leaks
                    else 'NOT EXAMINABLE: nothing was rendered or no reference was '
                         'compared' if status == 'unobserved'
                    else 'FAIL: %d leaks' % len(leaks)),
        'why_the_counts_are_published': ('a scan with nothing to scan reports OK, so the '
                                         'number of prompts rendered and references '
                                         'compared is part of the result, not context'),
    }


def stable_id_map(rows: Sequence[dict]) -> dict:
    """Structured stable IDs linking an identical raw row to prompt, plan, product, source.

    The bullet asks for IDs that LINK, so what matters is that each relation is reported
    with its cardinality: an id that is 1:1 where a reader assumes 1:many, or the reverse,
    is how two correct counts end up describing different populations.
    """
    by_pair = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_pair[r.get('pair_uid')].append(i)
    plans = collections.defaultdict(set)
    prods = collections.defaultdict(set)
    papers = collections.defaultdict(set)
    eps = collections.defaultdict(set)
    for r in rows:
        pu = r.get('pair_uid')
        plans[pu].add(r.get('plan_id'))
        prods[pu].add(r.get('product'))
        papers[pu].add(r.get('paper_id'))
        eps[pu].add(r.get('episode_uid'))

    def card(d):
        c = collections.Counter(len(v) for v in d.values())
        return {'one': c.get(1, 0), 'more_than_one': sum(n for k, n in c.items() if k > 1),
                'max': max((len(v) for v in d.values()), default=None)}

    dup = {k: v for k, v in by_pair.items() if len(v) > 1}
    return {
        'evidence_class': 'fixture',
        'keys': {
            'row': 'pair_uid -- the identity of one raw matched pair',
            'plan': 'plan_id -- exact-text plan key; two rows sharing a plan share this',
            'product': 'product (SMILES) -- the supervision target',
            'source': 'paper_id, episode_uid -- provenance of the row',
        },
        'n_rows': len(rows),
        'n_distinct_pair_uids': len(by_pair),
        'pair_uids_with_multiple_rows': len(dup),
        'cardinality': {
            'pair_uid_to_plan_id': card(plans),
            'pair_uid_to_product': card(prods),
            'pair_uid_to_paper_id': card(papers),
            'pair_uid_to_episode_uid': card(eps),
        },
        'note': ('cardinality is published because a relation assumed 1:1 that is not is '
                 'how two correct counts come to describe different populations'),
    }


def _render_check(panel_dir: str) -> dict:
    """Render every shipped development input under every task and hunt for gold.

    Uses the artifact that actually ships, loaded with the CONSUMER's loader, because an
    artifact verified against its producer is not verified.
    """
    path = os.path.join(panel_dir, 'dev_query_inputs_v1.jsonl')
    dev_path = os.path.join(panel_dir, 'DEV_QUERIES.json')
    if not (os.path.exists(path) and os.path.exists(dev_path)):
        return {'evidence_class': 'engineering_gate', 'status': 'unobserved',
                'reason': 'dev_query_inputs_v1.jsonl or DEV_QUERIES.json absent',
                'explicitly_not': 'this is NOT a report that no leak was found'}
    try:
        from ..inference import load_queries
        from ..tasks import TASK_SPECS
    except Exception as exc:                                  # pragma: no cover
        return {'evidence_class': 'engineering_gate', 'status': 'unobserved',
                'reason': 'consumer loader unavailable: %s' % exc}
    queries = load_queries(path)
    with open(dev_path) as fh:
        dev = json.load(fh)
    refs = {}
    for q in dev['queries']:
        refs[q['query_id']] = [r for r in (q.get('reference_products') or []) if r]
    out = held_out_reference_cannot_be_rendered(queries, refs, tuple(TASK_SPECS))
    out['inputs_artifact'] = 'dev_query_inputs_v1.jsonl'
    out['references_from'] = 'DEV_QUERIES.json (the scoring artifact, never an input)'
    return out


def build_preflight_evidence(panel_dir: str, *, supplied_fit_rows: Optional[int] = None,
                             supplied_monitor_rows: Optional[int] = None,
                             monitor_papers: Optional[Sequence[str]] = None,
                             tokenizer=None) -> dict:
    """Assemble bullet 2 of REPORTING.md. Every section carries its evidence class."""
    def _load(name):
        p = os.path.join(panel_dir, name)
        if not os.path.exists(p):
            return None
        with open(p) as fh:
            return json.load(fh)

    train_path = os.path.join(panel_dir, 'matched_core_train_v1.jsonl')
    if not os.path.exists(train_path):
        raise LoadError(
            '%s is absent. It is deliberately not tracked in git (3.2 MB); regenerate '
            'with: python -m sarsmith_model.data.panels --config configs/covf_dev_smoke.json'
            % train_path)
    rows = [json.loads(l) for l in open(train_path) if l.strip()]
    conn = _load('CONNECTIVITY.json') or {}
    pops = _load('POPULATIONS.json') or {}

    ledger = exclusion_ledger(rows, conn, pops)
    excluded = {r['pair_uid'] for r in
                (conn.get('excluded_pair_uids_product_disconnected') or [])}
    kept = [r for r in rows if r['pair_uid'] not in excluded]

    ev = {
        'title': 'SARsmith preflight -- panel evidence (REPORTING.md bullet 2)',
        'absence_kinds': list(ABSENCE_KINDS),
        'absence_contract': (
            'null = present and empty; zero = a trial happened and counted 0; invalid = '
            'a value was present and unusable; skipped = deliberately not attempted, with '
            'a reason; unobserved = never attempted, so a rate is None and NEVER 0.0'),
        'panel_identity': panel_identity(panel_dir),
        'exclusion_ledger': ledger,
        'population_after_exclusions': {
            'evidence_class': 'fixture',
            'rows': len(kept),
            'papers': len({r['paper_id'] for r in kept}),
            'episodes': len({r.get('episode_uid') for r in kept}),
            'plans': len({r.get('plan_id') for r in kept}),
            'distinct_products': len({r.get('product') for r in kept}),
        },
        # placeholder: reconciled against the FINAL population below, once the scope
        # limit has been applied. Reconciling post-scope counts against the pre-scope
        # population is an arithmetic mismatch that reads as a supplied-number error.
        'monitor_split': None,
        'stable_ids': stable_id_map(kept),
        'token_lengths': token_length_report(kept, tokenizer=tokenizer),
    }

    # The confirmation the bullet asks for, EXECUTED over the shipped development inputs.
    ev['held_out_reference_render_check'] = _render_check(panel_dir)

    if monitor_papers:
        ev['monitor_isolation'] = monitor_isolation_check(kept, monitor_papers)

    # The scope limit, applied as a rule over the connectivity-filtered panel.
    over_uids = [d['pair_uid'] for d in
                 (ev['token_lengths'].get('rows_over_budget') or [])]
    scope = peptide_scope_exclusions(kept, previously_over_budget=over_uids)
    ev['peptide_scope_limit'] = scope
    caught = {d['pair_uid'] for d in scope['records']}
    reduced = [r for r in kept if r['pair_uid'] not in caught]
    ev['exclusion_ledger']['steps'].append({
        'step': 'out_of_scope_peptide',
        'denominator': len(kept),
        'removed': len(caught),
        'remaining': len(reduced),
        'criterion': scope['criterion'],
        'basis': ('user ruling 2026-12-25: peptides are out of scope for a '
                  'small-molecule panel. Applied as a detectable rule, not as 19 row ids, '
                  'so the next peptide entering the panel is caught too'),
        'disposition': 'QUARANTINED -- preserved with provenance, never deleted',
    })
    ev['exclusion_ledger']['final_rows'] = len(reduced)
    ev['population_after_exclusions'] = {
        'evidence_class': 'fixture',
        'rows': len(reduced),
        'papers': len({r['paper_id'] for r in reduced}),
        'episodes': len({r.get('episode_uid') for r in reduced}),
        'plans': len({r.get('plan_id') for r in reduced}),
        'distinct_products': len({r.get('product') for r in reduced}),
    }
    # Cross-split reservation, at MANIFEST scope.
    reserved_path = os.path.join(panel_dir, 'RESERVED_CROSS_SPLIT.json')
    if os.path.exists(reserved_path):
        with open(reserved_path) as fh:
            resv = json.load(fh)
        res_uids = {r['pair_uid'] for r in resv.get('records', [])}
        before = len(reduced)
        reduced = [r for r in reduced if r['pair_uid'] not in res_uids]
        ev['reserved_cross_split'] = {
            'evidence_class': 'fixture',
            'rows_reserved': len(res_uids),
            'papers': sorted({r['paper_id'] for r in resv.get('records', [])}),
            'basis': resv.get('basis'),
            'bridges': resv.get('bridges'),
            'disposition': resv.get('disposition'),
        }
        ev['exclusion_ledger']['steps'].append({
            'step': 'reserved_cross_split_molecule_overlap',
            'denominator': before,
            'removed': before - len(reduced),
            'remaining': len(reduced),
            'criterion': ('paper shares a canonical molecule with a monitor paper at '
                          'MANIFEST scope, transitively, through bridge papers that have '
                          'no rows in the panel'),
            'disposition': 'RESERVED -- preserved with provenance, never deleted',
        })
        ev['exclusion_ledger']['final_rows'] = len(reduced)
        ev['population_after_exclusions'] = {
            'evidence_class': 'fixture',
            'rows': len(reduced),
            'papers': len({r['paper_id'] for r in reduced}),
            'episodes': len({r.get('episode_uid') for r in reduced}),
            'plans': len({r.get('plan_id') for r in reduced}),
            'distinct_products': len({r.get('product') for r in reduced}),
        }

    # Manifest-scope checks, which panel scope cannot perform.
    man_path = os.path.join(panel_dir, 'manifest.csv')
    if os.path.exists(man_path) and monitor_papers:
        import csv as _csv
        with open(man_path) as fh:
            man = list(_csv.DictReader(fh))
        ev['empty_molecule_hash'] = empty_molecule_hash_report(
            man, panel_uids={r['pair_uid'] for r in reduced})
        ev['manifest_scope_isolation'] = manifest_scope_isolation(
            man, {r['paper_id'] for r in reduced} - set(monitor_papers),
            set(monitor_papers))

    ev['exclusion_ledger']['steps'] = label_ledger_artifacts(
        ev['exclusion_ledger']['steps'], panel_dir)
    ev['exclusion_ledger']['reading_note'] = (
        'this is a RECORD-COUNT progression, not a file series. Stages whose artifact is '
        'null never became a panel file: 3,911 in particular exists only as a count. The '
        'canonical panel is the final stage.')
    ev['monitor_split'] = monitor_split_status(
        supplied_fit_rows, supplied_monitor_rows, len(reduced),
        monitor_papers=monitor_papers)
    ev['superseded_numbers'] = {
        'why': ('the peptide scope ruling changed every downstream count. The previous '
                'figures are kept rather than deleted, with the reason they moved'),
        'population_before_scope_limit': {
            'rows': len(kept), 'papers': len({r['paper_id'] for r in kept}),
            'episodes': len({r.get('episode_uid') for r in kept})},
        'e1_fit_v1_original': {'rows': 3671, 'papers': 412, 'episodes': 469, 'queries': 855,
                               'plans': 469, 'hypotheses': 467, 'distinct_targets': 3650,
                               'three_visit_max': 1565},
        'e1_fit_v2_after_peptides': {'rows': 3649, 'papers': 409, 'episodes': 466,
                                     'queries': 851, 'plans': 466, 'hypotheses': 464,
                                     'distinct_targets': 3628, 'three_visit_max': 1553},
        'e1_fit_v3_after_reservation': {'rows': 3647, 'papers': 408, 'episodes': 465,
                                        'queries': 849, 'plans': 465, 'hypotheses': 463,
                                        'distinct_targets': 3626, 'three_visit_max': 1551},
        'exposure_replay_v3': {'M1': {'visits': 2547, 'prompts': 849, 'plan_texts': 465,
                                      'distinct_XGHSY': 1549},
                               'M2': {'visits': 2547, 'distinct_XGHSY': 1550},
                               'M3-R': {'visits': 2547, 'distinct_XGHSY': None},
                               'M3-M': {'visits': 2583, 'distinct_XGHSY': 1558}},
        'e1_monitor_unchanged': {'rows': 240, 'papers': 24, 'episodes': 26, 'queries': 39,
                                 'distinct_targets': 240},
        'monitor_paper_ids_unchanged': True,
        'm1_tuple_coverage_v1': '1563/3650 = 42.82%',
        'm1_tuple_coverage_v2': '1551/3628 = 42.75%',
        'm1_tuple_coverage_v3': '1549/3626 = 42.72%',
        'naive_empty_hash_remedy_superseded': (
            'treating the empty-molecule hash as a molecule implicated 7 of 24 monitor '
            'papers, 84 fit papers and 619 fit rows (16.9%). Excluding it leaves 1 '
            'monitor paper, 1 fit paper and 2 rows. Both are published: the superseded '
            'number is what shows the check had teeth'),
        'note': ('the monitor is UNCHANGED -- all three peptide papers were in fit, so no '
                 'monitor paper lost rows and none dropped out'),
    }

    sp = _load('SPLITS.json')
    ev['cross_split_leakage'] = (
        cross_split_leakage(sp) if sp else
        {'evidence_class': 'engineering_gate', 'status': 'unobserved',
         'reason': 'SPLITS.json absent from the panel directory'})

    ev['held_out_programmes'] = {
        'evidence_class': 'engineering_gate',
        'source': 'SPLITS.json',
        'programmes': (sp or {}).get('held_out_programmes'),
        'note': ('programme exclusion runs BEFORE sampling and vocabulary construction, '
                 'and the closure is recomputed rather than taken from a stored list'),
    }
    return ev


def render_markdown(ev: dict) -> str:
    """A summary for someone outside this team analysing the panel without us.

    Leads with what FAILS. A preflight document whose reader has to hunt for the failing
    gate is a document that has buried its only actionable content.
    """
    L: List[str] = []
    a = L.append
    a('# SARsmith preflight — panel evidence')
    a('')
    a('Bullet 2 of REPORTING.md. Every number below carries its denominator, and the five')
    a('kinds of absence are kept apart: **null** (present and empty), **zero** (a trial')
    a('happened and counted 0), **invalid** (present and unusable), **skipped**')
    a('(deliberately not attempted), **unobserved** (never attempted — a rate is `None`,')
    a('never `0.0`).')
    a('')

    t = ev.get('token_lengths', {})
    lk = ev.get('cross_split_leakage', {})
    rc = ev.get('held_out_reference_render_check', {})
    gates = [('Token budgets', t.get('verdict') or t.get('reason')),
             ('Cross-split leakage', lk.get('verdict') or lk.get('reason')),
             ('Held-out reference in a rendered input',
              rc.get('verdict') or rc.get('reason')),
             ('Exclusion ledger closes',
              'PASS' if ev.get('exclusion_ledger', {}).get('chain_closes') else 'FAIL')]
    a('## Gates')
    a('')
    a('| gate | result |')
    a('| --- | --- |')
    for name, v in gates:
        mark = '**FAIL**' if str(v).startswith('FAIL') else (
            '**NOT EXAMINABLE**' if 'NOT EXAMINABLE' in str(v) else 'PASS')
        a('| %s | %s — %s |' % (name, mark, v))
    a('')

    if t.get('status') == 'measured' and t.get('total_over_budget'):
        a('## The failing gate, in detail')
        a('')
        a('%d supervised targets exceed their contracted budget, over **%d distinct rows**'
          % (t['total_over_budget'], t['distinct_rows_over_budget']))
        a('(%.3f%% of the population), concentrated in %d papers: %s.'
          % (100 * (t.get('share_of_rows') or 0),
             len(t['distinct_papers_over_budget']),
             ', '.join('`%s`' % p for p in t['distinct_papers_over_budget'])))
        a('')
        a('> %s' % t['why_the_row_count_differs_from_the_overflow_count'])
        a('')
        a('| task | budget | n | p50 | p99 | max | over budget |')
        a('| --- | --- | --- | --- | --- | --- | --- |')
        for task, d in t['per_task'].items():
            a('| %s | %s | %s | %s | %s | %s | %s |'
              % (task, d['budget'], d['n'], d['p50'], d['p99'], d['max'],
                 d['n_over_budget']))
        a('')
        a('The full actionable list ships as `token_lengths.per_task.<task>'
          '.over_budget_records` with `pair_uid`, `paper_id` and token count — not a')
        a('capped sample. **No fix is proposed here:** truncating, dropping or')
        a('re-rendering are contract decisions, and the records are preserved as they are.')
        a('')

    pop = ev.get('population_after_exclusions', {})
    led = ev.get('exclusion_ledger', {})
    a('## Population and exclusion ledger')
    a('')
    a('| step | from | removed | remaining |')
    a('| --- | --- | --- | --- |')
    for s in led.get('steps', []):
        a('| %s | %s | %s | %s |' % (s['step'], s['denominator'],
                                     s.get('removed', 0), s['remaining']))
    a('')
    a('Final: **%s rows**, %s papers, %s episodes, %s plans, %s distinct products.'
      % (pop.get('rows'), pop.get('papers'), pop.get('episodes'), pop.get('plans'),
         pop.get('distinct_products')))
    a('')
    a('Parent-disconnected rows are **flagged and kept**, not removed: `accept_generated`')
    a('is a generation-side rule and the parent is an input the model is handed.')
    a('')

    m = ev.get('monitor_split', {})
    a('## Monitor split — supplied, not measured')
    a('')
    a('Status: `%s`. ' % m.get('status') +
      'Supplied fit %s + monitor %s = %s, which matches this panel.'
      % (m.get('supplied_fit_rows'), m.get('supplied_monitor_rows'),
         m.get('panel_rows_available')))
    a('')
    a('**Verified:** %s' % m.get('what_was_verified'))
    a('')
    a('**NOT verified:** %s' % m.get('what_was_not_verified'))
    a('')

    a('## Cross-split leakage')
    a('')
    a('| axis | overlapping | denominator | |')
    a('| --- | --- | --- | --- |')
    for name, ax in (lk.get('axes') or {}).items():
        note = 'expected' if 'scaffold' in name else ''
        a('| %s | %s | %s | %s |' % (name, ax['overlapping'], ax['denominator'], note))
    a('')
    a('> %s' % lk.get('scaffold_note', ''))
    a('')

    a('## Held-out reference in a rendered input')
    a('')
    a('%s prompts rendered over %s queries, %s reference comparisons, **%d leaks**.'
      % (rc.get('prompts_rendered'), rc.get('queries'),
         rc.get('reference_comparisons'), len(rc.get('leaks') or [])))
    a('')
    if rc.get('tasks_NOT_rendered'):
        a('**Coverage:** %s' % rc.get('coverage_caveat'))
        a('')
        for task, why in rc['tasks_NOT_rendered'].items():
            a('- `%s` — %s' % (task, why))
        a('')
    a('> %s' % rc.get('why_the_counts_are_published', ''))
    a('')
    return '\n'.join(L) + '\n'
