"""One lightweight entry point for every v9.3 model gate. No new framework.

    python -m sarsmith_model.cli <op> [options]

Operations, in the order they are meant to be run::

    lengths        token-length distribution + exclusion log, before a context is chosen
    probe          load the pinned weights, discover real module names, measure
                   memory and tokens/s on real forward+backward steps
    adapters       FOUR INDEPENDENT ADAPTERS gate: fresh LoRA per arm on the pinned
                   frozen backbone, one Adam step, parameter-change table, probe logits
    overfit        REAL-WEIGHT OVERFIT gate on 8-16 training-only records
    resume         RESUME gate: uninterrupted control vs fresh-process resume
    onetomany      ONE-TO-MANY stress test: grouped vs row-uniform sampling
    infer          decode with a saved adapter (M3 runs R then M, autonomously)

Records come from a JSONL file, one object per line, with the Record field names.
Every op writes its evidence under ``--run-dir`` and prints the path.
"""
import argparse
import hashlib
import json
import os
import socket
import sys
import time
from typing import Dict, List, Optional, Sequence

from . import backbone
from .collate import (STRUCTURE_FIELD, collate_batch, decoded_span_table,
                      encode_example_offsets, encode_prompt_only, length_report)
from .masking import field_losses
from .sampling import (GroupedSampler, TEMPLATE_VERSION, canonical_product,
                       plan_key, prompt_group_key, row_uniform_order)
CONNECTIVITY_JSON = 'data/covf_v93_panels/CONNECTIVITY.json'


#: The keys a consumer may print from `derive_connectivity_exclusions`, with their labels.
#: Pinned by a test against what that function actually emits, so a vocabulary change fails
#: in CI rather than at the first training call of a GPU run.
#: Which exposure field answers "what did this run actually see". `realized_exposure` is
#: written for EVERY sampler; `sampler_exposures` is a GroupedSampler passthrough and is
#: legitimately empty for row_uniform. Reading the second and inferring an absence is a
#: mistake I actually made and reported, so the distinction is pinned rather than implied.
EXPOSURE_FIELD_FOR_COMPARISON = 'realized_exposure'
SAMPLER_PASSTHROUGH_FIELD = 'sampler_exposures'

CONNECTIVITY_REPORT_KEYS = (
    ('excluded_salt_containing', 'salt'),
    ('excluded_multiple_substantive_fragments', 'multi-fragment defect'),
)


def _replay_plan_rate(run_dir: str, rows, final, gate_path) -> dict:
    """Re-derive well_formed_plan_rate from raw planner output.

    Well-formed means: a non-empty <hypothesis> AND a non-empty <strategy>, and NO
    <product> tag -- the planner must not emit the molecule it is supposed to be
    reasoning toward. The leak condition is part of the definition, not a separate
    nicety: a plan that hands over the product is not a well-formed plan.
    """
    import json as _json
    import os as _os
    import re as _re

    n_ok = 0
    disagreements = []
    for r in rows:
        raw = r.get('raw') or ''
        h = _re.search(r'<hypothesis>(.*?)</hypothesis>', raw, _re.S)
        st = _re.search(r'<strategy>(.*?)</strategy>', raw, _re.S)
        leaks = '<product>' in raw
        ok = bool(h and h.group(1).strip() and st and st.group(1).strip() and not leaks)
        if ok:
            n_ok += 1
        stored_ok = bool(r.get('has_hypothesis') and r.get('has_strategy')
                         and not r.get('leaks_product_tag'))
        if ok != stored_ok:
            disagreements.append({'pair_uid': r.get('pair_uid'),
                                  'stored': stored_ok, 'replayed': ok})

    replayed = n_ok / len(rows)
    stored = final.get('well_formed_plan_rate')
    gate_value = (_json.load(open(gate_path)).get('GATE_value')
                  if _os.path.exists(gate_path) else None)
    return {
        'run_dir': _os.path.basename(run_dir),
        'gate_metric': 'well_formed_plan_rate',
        'n_rows': len(rows),
        'replayed_value': replayed,
        'stored_value': stored,
        'gate_value': gate_value,
        'matches_stored': (stored is not None and abs(replayed - stored) < 1e-9),
        'matches_gate': (gate_value is not None and abs(replayed - gate_value) < 1e-9),
        'n_row_disagreements': len(disagreements),
        'row_disagreements': disagreements[:5],
        'method': ('re-extracted <hypothesis> and <strategy> from raw and re-tested the '
                   'product-tag leak; stored flags read only to compare'),
    }


def replay_trial_scores(run_dir: str) -> dict:
    """Re-derive a gate's score from the stored raw generations, not from its verdict.

    The stored rows carry `hit`, which is the scorer's own answer. Recomputing a rate from
    `hit` would reproduce the number by construction and prove nothing -- the check running
    and agreeing with itself. This re-parses `raw`, re-canonicalises the product, and
    re-tests membership in `references_canonical`, touching `hit` only to compare at the
    end.

    A disagreement is reported, never silently preferred in either direction.
    """
    import json as _json
    import os as _os

    gen_path = _os.path.join(run_dir, 'overfit_generations.json')
    gate_path = _os.path.join(run_dir, 'overfit_gate.json')
    if not _os.path.exists(gen_path):
        raise ConfigError('no overfit_generations.json in %s: the score cannot be '
                          'replayed, and an unreplayable score is unverified rather '
                          'than confirmed' % run_dir)
    doc = _json.load(open(gen_path))
    final = doc.get('final') or {}
    rows = final.get('rows') or []
    if not rows:
        raise ConfigError('no rows in %s: nothing to replay' % gen_path)

    # Replay the metric the GATE was judged on, not a metric this function happens to
    # know how to compute. The first version always replayed exact_recovery and returned
    # 0.000 for M3-R -- the planner arm, which emits no products at all and is gated on
    # well_formed_plan_rate. That reads as a catastrophic replay failure when it is a
    # category error in the replay, and 0.000 against a passing gate is exactly the shape
    # of a number someone acts on.
    gate_metric = None
    if _os.path.exists(gate_path):
        gate_metric = _json.load(open(gate_path)).get('GATE_metric')
    if gate_metric == 'well_formed_plan_rate':
        return _replay_plan_rate(run_dir, rows, final, gate_path)
    if gate_metric not in (None, 'exact_recovery'):
        return {'run_dir': _os.path.basename(run_dir), 'gate_metric': gate_metric,
                'verdict': 'NOT_REPLAYABLE_BY_THIS_METHOD',
                'note': ('this function replays exact_recovery and well_formed_plan_rate; '
                         'returning a number computed for a different metric would be '
                         'worse than declining')}

    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog('rdApp.*')
    except ImportError:                                   # pragma: no cover
        Chem = None

    def _canon(smi):
        if Chem is None:
            return smi
        m = Chem.MolFromSmiles(smi)
        return Chem.MolToSmiles(m) if m is not None else None

    import re as _re
    n_hit = 0
    n_parsed = 0
    disagreements = []
    for r in rows:
        raw = r.get('raw') or ''
        m = _re.search(r'<product>(.*?)</product>', raw, _re.S)
        got = None
        if m:
            n_parsed += 1
            got = _canon(m.group(1).strip())
        refs = [x for x in (r.get('references_canonical') or [])]
        hit = bool(got is not None and got in refs)
        if hit:
            n_hit += 1
        if hit != bool(r.get('hit')):
            disagreements.append({'pair_uid': r.get('pair_uid'),
                                  'stored_hit': r.get('hit'), 'replayed_hit': hit})

    replayed = n_hit / len(rows)
    stored = final.get('exact_recovery')
    gate_value = None
    if _os.path.exists(gate_path):
        gate_value = _json.load(open(gate_path)).get('GATE_value')

    return {
        'run_dir': _os.path.basename(run_dir),
        'n_rows': len(rows),
        'n_parsed_on_replay': n_parsed,
        'gate_metric': 'exact_recovery',
        'replayed_value': replayed,
        'stored_value': stored,
        'replayed_exact_recovery': replayed,
        'stored_exact_recovery': stored,
        'gate_value': gate_value,
        'matches_stored': (stored is not None and abs(replayed - stored) < 1e-9),
        'matches_gate': (gate_value is not None and abs(replayed - gate_value) < 1e-9),
        'n_row_disagreements': len(disagreements),
        'row_disagreements': disagreements[:5],
        'method': ('re-parsed <product> from raw, re-canonicalised with RDKit, re-tested '
                   'membership in references_canonical; stored hit read only to compare'),
        'rdkit_available': Chem is not None,
    }


def exposures_from_consumed_log(run_dir: str) -> dict:
    """Realized per-example exposures derived from the training log, for ANY sampler.

    **CORRECTION, recorded here because the first version of this docstring was wrong.**
    I wrote that the sampler comparison "had exposures for one arm and none for the other"
    and built this function to fix it. That premise was FALSE. `realized_exposure` -- my
    own field, written by `matched_exposure_report` -- is present on all eight stage-2
    cells for BOTH samplers, carrying n_distinct_examples, the exposure distribution,
    prompt_coverage and product_coverage. I looked at `sampler_exposures`, found it empty
    for row_uniform (legitimately: it is a `GroupedSampler` passthrough), and inferred an
    absence WITHOUT DUMPING THE ARTIFACT'S KEYS. Third instance in one day of reaching for
    a key name instead of reading the ones that exist, and the only one where I then built
    a whole function on top of the mistake.

    What this function is actually worth: an INDEPENDENT derivation from a different
    source. It reproduces `realized_exposure['n_distinct_examples']` exactly on all eight
    cells, which makes it corroboration of the shipped figure rather than a replacement
    for it. That is a real thing to have -- but it is not what I claimed, and it was not
    needed.

    `train_log.jsonl` records `example_ids` per step for both samplers, so this derives the
    exposures for both arms THE SAME WAY instead of taking one arm's from its sampler and
    the other's from nowhere. A comparison whose two sides are computed by different code
    is not a comparison, which is the rule I have been applying to other people's numbers.

    The grouped arm can then be cross-checked against its own sampler's accounting; see
    `exposure_crosscheck`. Agreement validates the derivation, disagreement is a finding.
    """
    import json as _json
    import os as _os

    path = _os.path.join(run_dir, 'train_log.jsonl')
    if not _os.path.exists(path):
        raise ConfigError('no train_log.jsonl in %s: exposures cannot be derived, and an '
                          'absent exposure list must not be reported as an empty one'
                          % run_dir)
    counts: dict = {}
    n_steps = 0
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        row = _json.loads(line)
        ids = row.get('example_ids')
        if ids is None:
            continue
        n_steps += 1
        for eid in ids:
            counts[eid] = counts.get(eid, 0) + 1
    if not counts:
        raise ConfigError('train_log.jsonl in %s carries no example_ids: unmeasured, not '
                          'zero exposure' % run_dir)
    visits = sum(counts.values())
    return {
        'source': 'train_log.jsonl:example_ids',
        'n_steps_with_ids': n_steps,
        'n_distinct_examples': len(counts),
        'n_visits': visits,
        'mean_visits_per_distinct': visits / len(counts),
        'max_visits': max(counts.values()),
        'n_seen_once': sum(1 for v in counts.values() if v == 1),
        'counts': counts,
    }


def eligible_records_for_run(panel_path: str, arms, n_episodes: int, seed: int,
                             exclude_disconnected: bool = True):
    """Rebuild the EXACT record list a run trained on, in order.

    Three stages, and the order matters because each one renumbers the rows the next uses:
    load the panel, drop the data owner's connectivity exclusions, then take
    `shared_episodes`. `example_id` embeds a row index, so skipping any stage produces ids
    that resolve against nothing -- silently, as a coverage of zero.
    """
    recs = load_records(panel_path)
    if exclude_disconnected:
        conn = derive_connectivity_exclusions(
            recs, connectivity_json=resolve_connectivity_json(None, panel_path))
        drop = set(conn['excluded_query_ids'])
        recs = [r for r in recs
                if (getattr(r, 'query_id', None) or r.pair_uid) not in drop]
    return shared_episodes(recs, arms, n_episodes, seed)


def plan_coverage_from_run(run_dir: str, records, task: str) -> dict:
    """Distinct hypotheses and strategies a cell actually trained on, against eligible.

    Prompt and product coverage do not describe the planner arm. M3-R's whole question is
    how many distinct H and S it saw: a cell that revisits one hypothesis fifty times has
    the same prompt coverage as one that saw fifty, and the two are not the same training
    run. For M3-M, H and S are INPUTS rather than targets, so the same counts describe the
    diversity of conditioning it was given.

    Eligible is the denominator from the records the panel offers for this task, not from
    the whole file: a record with no hypothesis cannot contribute one, and counting it in
    the denominator would understate coverage by an amount that varies with the panel.
    """
    import json as _json
    import os as _os

    from .trainer import example_id

    path = _os.path.join(run_dir, 'train_log.jsonl')
    if not _os.path.exists(path):
        raise ConfigError('no train_log.jsonl in %s: plan coverage is unmeasured, not '
                          'zero' % run_dir)

    by_id = {}
    for row, rec in enumerate(records):
        by_id[example_id(rec, task, row)] = rec

    consumed = []
    unmatched = []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        for eid in (_json.loads(line).get('example_ids') or []):
            rec = by_id.get(eid)
            if rec is None:
                unmatched.append(eid)
            else:
                consumed.append(rec)

    # REFUSE on a partial join rather than reporting coverage over what happened to match.
    # `example_id` embeds the row INDEX, so the ids only resolve against the exact list the
    # run trained on: panel -> connectivity exclusion -> shared_episodes(max_episodes).
    # Passing the raw panel gives a 0/192 join, and the first version of this function
    # reported that as "hypothesis_coverage 0.000" for all eight cells -- a plausible
    # finding about the planner arm that was really a join failure. Only the unmatched
    # count distinguished the two, which is why it is a hard error now and not a field.
    if unmatched:
        raise ConfigError(
            'plan coverage: %d of %d example_ids did not resolve against the records '
            'given (e.g. %r). example_id embeds a row index, so `records` must be the '
            'EXACT eligible list the run used -- panel, then connectivity exclusion, then '
            'shared_episodes. Coverage over a partial join is not a measurement.'
            % (len(unmatched), len(unmatched) + len(consumed), unmatched[0]))

    def _norm(v):
        return ' '.join(str(v).split()) if v else None

    elig_h = {_norm(r.hypothesis) for r in records if _norm(r.hypothesis)}
    elig_s = {_norm(r.strategy) for r in records if _norm(r.strategy)}
    seen_h = {_norm(r.hypothesis) for r in consumed if _norm(r.hypothesis)}
    seen_s = {_norm(r.strategy) for r in consumed if _norm(r.strategy)}

    return {
        'task': task,
        'n_consumed_rows': len(consumed),
        'n_example_ids_unmatched': 0,
        'join_complete': True,
        'distinct_hypotheses_seen': len(seen_h),
        'distinct_hypotheses_eligible': len(elig_h),
        'hypothesis_coverage': (len(seen_h) / len(elig_h)) if elig_h else None,
        'distinct_strategies_seen': len(seen_s),
        'distinct_strategies_eligible': len(elig_s),
        'strategy_coverage': (len(seen_s) / len(elig_s)) if elig_s else None,
        'mean_rows_per_distinct_hypothesis': (len(consumed) / len(seen_h)) if seen_h else None,
        'hypothesis_role': ('TARGET' if task in ('M2', 'M3-R') else
                            'INPUT (conditioning)' if task == 'M3-M' else 'absent'),
        'denominator_note': ('eligible counts rows that CARRY an H or S, not all panel '
                             'rows: a record with no hypothesis cannot contribute one, '
                             'and counting it would understate coverage by an amount '
                             'that varies with the panel'),
    }


def exposure_crosscheck(run_dir: str, sampler_exposures: Optional[dict]) -> dict:
    """Compare log-derived exposures with the sampler's own, where both exist.

    Agreement validates using the log for both arms. Disagreement is reported as a
    finding rather than resolved by preferring one -- re-deriving someone else's quantity
    and then trusting my own version is the mistake this whole construction exists to
    avoid.
    """
    derived = exposures_from_consumed_log(run_dir)
    if not sampler_exposures:
        return {'verdict': 'NO_SAMPLER_ACCOUNTING_TO_COMPARE',
                'note': 'this sampler exposes no realized_exposures(); the log-derived '
                        'figure is the only measurement, and it is the same measurement '
                        'taken for the other arm',
                'derived_n_distinct': derived['n_distinct_examples'],
                'derived_n_visits': derived['n_visits']}
    a, b = derived['counts'], dict(sampler_exposures)

    # Before comparing counts, check the two accountings even SPEAK THE SAME LANGUAGE.
    # They do not: the log keys examples as "M3-M|doc_101103|<hash>|<hash>|row465" and the
    # sampler as "comp|M3-M|<hash>|doc_53163|<hash>". Fully disjoint. My first version
    # reported DIFFER with n_differing_counts=0 -- a disagreement verdict reached because
    # nothing was shared to agree on, which reads as "the sampler's accounting is wrong"
    # when the truth is "these are not comparable key by key". A defaulted verdict in the
    # exact family I have been reporting in other people's checks all day.
    #
    # They also measure different things: realized_exposures() describes the PLANNED epoch
    # order, the log records what this run actually CONSUMED before its step budget ran
    # out. For a 6-step cell against a 3-epoch plan they must differ -- 192 against 576 --
    # and that is correct behaviour from both, not a defect in either.
    if set(a).isdisjoint(set(b)):
        return {
            'verdict': 'NOT_COMPARABLE_DIFFERENT_KEY_SPACES',
            'log_key_example': sorted(a)[0] if a else None,
            'sampler_key_example': sorted(b)[0] if b else None,
            'derived_n_visits': derived['n_visits'],
            'sampler_n_visits': sum(b.values()),
            'note': ('the two accountings use disjoint identifier vocabularies, so no '
                     'key-by-key comparison is possible. They also measure different '
                     'quantities: the sampler reports the PLANNED epoch order, the log '
                     'reports what this run CONSUMED within its step budget. Neither '
                     'number is wrong; they answer different questions.'),
            'use_for_comparison': ('the log-derived figure, which is computed identically '
                                   'for both samplers'),
        }

    only_log = sorted(set(a) - set(b))[:5]
    only_sampler = sorted(set(b) - set(a))[:5]
    differing = sorted(k for k in set(a) & set(b) if a[k] != b[k])[:5]
    agree = not (only_log or only_sampler or differing)
    return {
        'verdict': 'AGREE' if agree else 'DIFFER',
        'n_only_in_log': len(set(a) - set(b)),
        'n_only_in_sampler': len(set(b) - set(a)),
        'n_differing_counts': sum(1 for k in set(a) & set(b) if a[k] != b[k]),
        'examples_only_in_log': only_log,
        'examples_only_in_sampler': only_sampler,
        'examples_differing': differing,
        'derived_n_visits': derived['n_visits'],
        'sampler_n_visits': sum(b.values()),
    }


def resolve_connectivity_json(explicit=None, records_path=None) -> str:
    """Where the data owner's connectivity lists are, for THIS invocation.

    The module default is repo-relative. On A100-B the panels live at an absolute path
    outside any checkout, so a run there resolved it against the code directory, found
    nothing, and aborted -- correctly and loudly, but for a reason that is ours rather than
    the data's. Caught by stage 2 failing in its first seconds.

    Resolution order, most specific first: an explicit --connectivity-json; the directory
    the records panel came from, since the lists ship beside the panels they describe; then
    the repo-relative default. Returns the first that EXISTS, else the default so the
    caller's own error names the path it actually looked for.
    """
    import os as _os
    cands = []
    if explicit:
        cands.append(explicit)
    if records_path:
        first = str(records_path).split(',')[0]
        cands.append(_os.path.join(_os.path.dirname(first), 'CONNECTIVITY.json'))
    cands.append(CONNECTIVITY_JSON)
    for c in cands:
        if c and _os.path.exists(c):
            return c
    return cands[0] if cands else CONNECTIVITY_JSON
from .tasks import COMPLETE_TASKS, OUTPUT_CONTRACT_VERSION, Record, TASK_SPECS
from .trainer import (TrainConfig, generate_greedy, parse_fields, plan_quality,
                      product_recovery, train)

RECORD_KEYS = ('parent_smiles', 'objective', 'hypothesis', 'strategy', 'product',
               'pocket_residues', 'pocket_contacts', 'paper_id', 'episode_uid',
               'pair_uid', 'plan_id', 'engine', 'meta')


def _records_from_group_panel(path: str) -> List[Record]:
    """Expand the data owner's ``ONETOMANY_PANEL.json`` into rows.

    The panel is stored by GROUP -- one prompt, its distinct references, and
    ``raw_rows_per_reference`` -- because that is what the one-to-many question is about.
    The trainer consumes rows, so each reference is emitted as many times as the corpus
    actually carried it. That count is the whole point: row-uniform sampling weights a
    reference by its row count, and expanding it to one row each would silently delete
    the imbalance the gate is meant to measure.
    """
    with open(path) as fh:
        panel = json.load(fh)
    out: List[Record] = []
    for g in panel.get('groups', []):
        per_ref = g.get('raw_rows_per_reference') or {p: 1 for p in g['distinct_products']}
        uids = list(g.get('pair_uids') or [])
        papers = list(g.get('paper_ids') or [])
        for prod, n_rows in per_ref.items():
            for j in range(int(n_rows)):
                out.append(Record(
                    parent_smiles=g['parent_smiles'], objective=g['objective'],
                    hypothesis=g.get('hypothesis'), strategy=g.get('strategy'),
                    product=prod,
                    paper_id=(papers[0] if papers else g.get('group_id')),
                    episode_uid=g.get('group_id'),
                    pair_uid=(uids.pop(0) if uids else '%s_r%d' % (g['group_id'], j)),
                    engine=(g.get('engines') or ['unknown'])[0]))
    return out


def load_records(path: str) -> List[Record]:
    """Records from one or more panels; ``path`` may be a comma-separated list.

    ``.jsonl`` is one record per line. ``.json`` is the group-structured one-to-many
    panel. Several paths are concatenated so the REAL panel and the hand-written
    synthetic-imbalance group can be run together -- the corpus supplied no group with a
    repeated-label imbalance of 3 or more rows at this size, so that sub-gate rests on a
    synthetic group and must say so. Provenance survives the concatenation in each
    record's ``engine`` field (``handwritten`` for ours, ``gpt``/``claude`` for the
    corpus), which is what the gate report splits on; it is never rendered into a prompt.
    """
    recs: List[Record] = []
    for one in [x for x in str(path).split(',') if x]:
        if one.endswith('.json'):
            recs.extend(_records_from_group_panel(one))
            continue
        with open(one) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                kw = {k: d.get(k) for k in RECORD_KEYS if k in d}
                if isinstance(kw.get('pocket_residues'), list):
                    kw['pocket_residues'] = [tuple(x) for x in kw['pocket_residues']]
                recs.append(Record(**kw))
    return recs


def dump(obj, path: str) -> str:
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=str)
    print('[evidence] %s' % path, flush=True)
    return path


def _mem():
    import torch
    if not torch.cuda.is_available():
        return None
    return {'allocated_gib': torch.cuda.memory_allocated() / 2**30,
            'max_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
            'reserved_gib': torch.cuda.memory_reserved() / 2**30,
            'max_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
            'device': torch.cuda.get_device_name(0)}


def _freeze_to(model, adapter: str) -> None:
    """Exactly one adapter trainable. Everything else, backbone included, frozen."""
    model.set_adapter(adapter)
    for n, p in model.named_parameters():
        p.requires_grad_('lora_' in n and ('.%s.' % adapter) in n)


# ---------------------------------------------------------------------------------

def op_lengths(a):
    tok = backbone.load_tokenizer(a.model)
    recs = load_records(a.records)
    tasks = a.tasks or list(COMPLETE_TASKS)
    rep = length_report(tok, recs, tasks, a.pocket_mode, max_len=a.max_len)
    rep['pocket_mode'] = a.pocket_mode
    rep['n_records'] = len(recs)
    return dump(rep, os.path.join(a.run_dir, 'length_report.json'))


def op_probe(a):
    import torch
    t0 = time.time()
    model, tok, ev = backbone.build_arm(a.model, adapters=(a.adapter,), rank=a.rank,
                                        alpha=a.alpha, dropout=a.dropout,
                                        dtype=a.dtype, device_map=a.device_map,
                                        quantization=a.quantization)
    ev['load_seconds'] = time.time() - t0
    ev['memory_after_load'] = _mem()
    _freeze_to(model, a.adapter)
    ev['trainable_after_freeze'] = backbone.trainable_report(model)

    recs = load_records(a.records)
    task = a.tasks[0] if a.tasks else 'M1'
    exs = []
    for r in recs[:a.n_probe]:
        try:
            exs.append(encode_example_offsets(tok, r, task, a.pocket_mode, max_len=a.max_len))
        except ValueError as e:
            ev.setdefault('probe_exclusions', []).append(str(e))
    if not exs:
        raise SystemExit('no encodable probe examples')
    ev['decoded_span_table_example'] = decoded_span_table(tok, exs[0])

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    pad = tok.pad_token_id
    w = {k: 1.0 for k in TASK_SPECS[task][1]}
    w[STRUCTURE_FIELD] = 1.0
    model.train()
    timings = []
    for i, ex in enumerate(exs):
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        s = time.time()
        b = collate_batch([ex], pad, 'right', device=next(model.parameters()).device)
        out = model(input_ids=b['input_ids'], attention_mask=b['attention_mask'],
                    use_cache=False)
        fl = field_losses(out.logits.float(), b['labels'], b['field_spans'], weights=w)
        fl['_weighted_mean'].backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.time() - s
        n = len(ex['input_ids'])
        timings.append({'i': i, 'seq_tokens': n, 'seconds': dt, 'tokens_per_s': n / dt,
                        'loss': fl['_metrics']['_weighted_mean'], 'memory': _mem()})
    ev['step_timings'] = timings
    warm = timings[1:] or timings
    ev['tokens_per_s_mean_excl_first'] = sum(t['tokens_per_s'] for t in warm) / len(warm)
    ev['seconds_per_microbatch_mean_excl_first'] = sum(t['seconds'] for t in warm) / len(warm)
    ev['peak_memory'] = _mem()
    ev['torch_version'] = torch.__version__
    return dump(ev, os.path.join(a.run_dir, 'probe_backbone.json'))


def op_adapters(a):
    """FOUR INDEPENDENT ADAPTERS. Each arm gets a fresh LoRA on the SAME pinned frozen
    backbone. One Adam step per arm; a parameter-change table proves the intended
    tensors moved, the backbone did not, and the other three adapters did not."""
    import torch
    arms = a.tasks or list(COMPLETE_TASKS)
    model, tok, ev = backbone.build_arm(a.model, adapters=tuple(arms), rank=a.rank,
                                        alpha=a.alpha, dropout=a.dropout, dtype=a.dtype,
                                        device_map=a.device_map,
                                        quantization=a.quantization,
                                        target_modules=a.target_modules)
    recs = load_records(a.records)
    pad = tok.pad_token_id
    device = next(model.parameters()).device
    results = {}
    ev['arms'] = arms
    for arm in arms:
        _freeze_to(model, arm)
        tr = backbone.trainable_report(model)
        rec = next(r for r in recs
                   if all(r.get_field(f) is not None
                          for f in TASK_SPECS[arm][0] + TASK_SPECS[arm][1]))
        ex = encode_example_offsets(tok, rec, arm, a.pocket_mode, max_len=a.max_len)
        b = collate_batch([ex], pad, 'right', device=device)
        w = {k: 1.0 for k in TASK_SPECS[arm][1]}
        w[STRUCTURE_FIELD] = 1.0

        before = backbone.param_snapshot(model, substr='lora_')
        frozen_fp = backbone.param_fingerprints(model, exclude_substr='lora_')
        model.eval()
        with torch.no_grad():
            lg0 = model(input_ids=b['input_ids'], attention_mask=b['attention_mask'],
                        use_cache=False).logits.float()
        loss0 = field_losses(lg0, b['labels'], b['field_spans'], weights=w)['_metrics']
        probe0 = lg0[0, -1, :].topk(5)

        model.train()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
        out = model(input_ids=b['input_ids'], attention_mask=b['attention_mask'],
                    use_cache=False)
        fl = field_losses(out.logits.float(), b['labels'], b['field_spans'], weights=w)
        fl['_weighted_mean'].backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0))
        opt.step()

        model.eval()
        with torch.no_grad():
            lg1 = model(input_ids=b['input_ids'], attention_mask=b['attention_mask'],
                        use_cache=False).logits.float()
        loss1 = field_losses(lg1, b['labels'], b['field_spans'], weights=w)['_metrics']
        probe1 = lg1[0, -1, :].topk(5)

        rows = backbone.param_change_table(before, model, substr='lora_')
        changed = [r['name'] for r in rows if r['changed']]
        base_changed = backbone.fingerprint_diff(frozen_fp, model, exclude_substr='lora_')
        other_adapters = [n for n in changed
                          if 'lora_' in n and ('.%s.' % arm) not in n]
        results[arm] = {
            'trainable': tr,
            'grad_norm': gnorm,
            'loss_before': loss0, 'loss_after': loss1,
            'probe_logits_before': {'ids': probe0.indices.tolist(),
                                    'values': probe0.values.tolist(),
                                    'tokens': tok.convert_ids_to_tokens(
                                        probe0.indices.tolist())},
            'probe_logits_after': {'ids': probe1.indices.tolist(),
                                   'values': probe1.values.tolist(),
                                   'tokens': tok.convert_ids_to_tokens(
                                       probe1.indices.tolist())},
            'n_frozen_tensors_fingerprinted': len(frozen_fp),
            'n_tensors_changed': len(changed),
            'n_intended_changed': len([n for n in changed if ('.%s.' % arm) in n]),
            'backbone_tensors_changed': base_changed,
            'other_adapter_tensors_changed': other_adapters,
            'example_pair_uid': rec.pair_uid,
            'PASS': bool(changed and not base_changed and not other_adapters),
        }
        print('[adapters] %-6s trainable=%d params  changed=%d  base_changed=%d  '
              'other_adapter_changed=%d  loss %.4f -> %.4f  PASS=%s'
              % (arm, tr['n_trainable_params'], len(changed), len(base_changed),
                 len(other_adapters), loss0['_weighted_mean'], loss1['_weighted_mean'],
                 results[arm]['PASS']), flush=True)
        # Undo this arm's step so the next arm starts from the pinned frozen backbone
        # with a pristine adapter: restore every tensor we snapshotted.
        with torch.no_grad():
            live = dict(model.named_parameters())
            for n, v in before.items():
                if n in live:
                    live[n].copy_(v.to(live[n].dtype).to(live[n].device))
        del opt
    ev['per_arm'] = results
    ev['ALL_PASS'] = all(v['PASS'] for v in results.values())
    ev['memory'] = _mem()
    return dump(ev, os.path.join(a.run_dir, 'adapters_gate.json'))


def op_overfit(a):
    """REAL-WEIGHT OVERFIT. 8-16 short unambiguous TRAINING-ONLY records, one completion
    each, dropout disabled for evaluation, greedy decode at step 0 and at the end."""
    import torch
    task = (a.tasks or ['M1'])[0]
    model, tok, ev = backbone.build_arm(a.model, adapters=(task,), rank=a.rank,
                                        alpha=a.alpha, dropout=a.dropout, dtype=a.dtype,
                                        device_map=a.device_map,
                                        quantization=a.quantization,
                                        target_modules=a.target_modules)
    _freeze_to(model, task)
    recs = [r for r in load_records(a.records)
            if all(r.get_field(f) is not None
                   for f in TASK_SPECS[task][0] + TASK_SPECS[task][1])][:a.n_records]
    if not 8 <= len(recs) <= 16:
        print('[overfit] WARNING: %d records, gate expects 8-16' % len(recs))
    eos = backbone.generation_eos_ids(tok)
    refs = [[r.product] for r in recs] if 'product' in TASK_SPECS[task][1] else None

    before_params = backbone.param_snapshot(model, substr='lora_')
    # Fingerprints, not clones: cloning the frozen 14B to host float32 needs 59 GB.
    frozen_before = backbone.param_fingerprints(model, exclude_substr='lora_')

    gen0 = generate_greedy(model, tok, recs, task, a.pocket_mode,
                           max_new_tokens=a.max_new_tokens, eos_ids=eos)
    exp = TASK_SPECS[task][1]
    step0 = (product_recovery(gen0, refs, exp) if refs else plan_quality(gen0, exp))
    print('[overfit] step 0: %s' % {k: v for k, v in step0.items() if k != 'rows'},
          flush=True)

    cfg = TrainConfig(task=task, adapter_name=task, pocket_mode=a.pocket_mode,
                      rank=a.rank, alpha=a.alpha, dropout=a.dropout, lr=a.lr,
                      accum=min(a.accum, len(recs)), max_steps=a.steps,
                      max_len=a.max_len, seed=a.seed, sampler='row_uniform')
    res = train(model, tok, recs, cfg, a.run_dir)

    gen1 = generate_greedy(model, tok, recs, task, a.pocket_mode,
                           max_new_tokens=a.max_new_tokens, eos_ids=eos)
    final = (product_recovery(gen1, refs, exp) if refs else plan_quality(gen1, exp))
    print('[overfit] final: %s' % {k: v for k, v in final.items() if k != 'rows'},
          flush=True)

    change = backbone.param_change_table(before_params, model, substr='lora_')
    frozen_moved = backbone.fingerprint_diff(frozen_before, model, exclude_substr='lora_')

    losses = [h['loss'] for h in res['history']]
    key = ('exact_recovery' if refs else 'well_formed_plan_rate')
    ev.update({
        'task': task, 'n_records': len(recs),
        'records_are_hand_written': bool(a.hand_written),
        'config': res['config'],
        'loss_first': losses[0] if losses else None,
        'loss_last': losses[-1] if losses else None,
        'loss_curve': losses,
        'per_field_last': res['history'][-1]['field_losses'] if res['history'] else None,
        'step0_metrics': {k: v for k, v in step0.items() if k != 'rows'},
        'final_metrics': {k: v for k, v in final.items() if k != 'rows'},
        'n_lora_tensors_changed': len([r for r in change if r['changed']]),
        'n_lora_tensors': len(change),
        'n_frozen_tensors_checked': len(frozen_before),
        'frozen_tensors_moved': frozen_moved,
        'wall_seconds': res['wall_seconds'],
        'tokens_seen': res['tokens_seen'],
        'memory': _mem(),
        'GATE_metric': key,
        'GATE_value': final[key],
        'GATE_threshold': a.threshold,
        # None is UNMEASURED, not a zero: nothing was generated, so the gate cannot have
        # a verdict. Comparing None against the threshold would raise, and defaulting it
        # to 0.0 would report a FAIL -- sending the next reader to look at the model
        # instead of at the empty run. Neither is acceptable, so it is a third state.
        'GATE_not_examinable': final.get('vacuous', False) or final[key] is None,
        # None, not False. `PASS: False` would collapse "nothing was generated" into the
        # same value as "the model failed the gate" -- so an absent result could
        # impersonate a real one, which is the same defect as a fabricated zero with the
        # sign flipped. A reader or a consumer that checks can now tell them apart.
        'PASS': (None if (final.get('vacuous', False) or final[key] is None) else
                 bool(final[key] >= a.threshold
                      and losses and losses[-1] < losses[0]
                      and not frozen_moved
                      and any(r['changed'] for r in change))),
    })
    dump({'step0': step0, 'final': final}, os.path.join(a.run_dir, 'overfit_generations.json'))
    dump(change, os.path.join(a.run_dir, 'overfit_param_change.json'))

    # Reload reproduces output: save, rebuild nothing, reload into a second adapter slot.
    if a.save_adapter:
        from .checkpoint import save_trainer_state
        man = save_trainer_state(os.path.join(a.run_dir, 'adapter_final'), model, None, None,
                                 cfg.max_steps, task, res['consumed_example_ids'], None,
                                 'overfit', TEMPLATE_VERSION, res['config'])
        ev['adapter_manifest'] = man
    gen2 = generate_greedy(model, tok, recs, task, a.pocket_mode,
                           max_new_tokens=a.max_new_tokens, eos_ids=eos)
    ev['greedy_replay_identical'] = all(
        g1['new_token_ids'] == g2['new_token_ids'] for g1, g2 in zip(gen1, gen2))
    if ev['GATE_not_examinable']:
        print('[overfit] NOT EXAMINABLE: no generations were produced, so %s is '
              'unmeasured. This is NOT a pass and NOT a fail -- look at the run, not at '
              'the model.' % key, flush=True)
    else:
        print('[overfit] PASS=%s (%s=%.3f, threshold %.2f), greedy replay identical=%s'
              % (ev['PASS'], key, final[key], a.threshold,
                 ev['greedy_replay_identical']), flush=True)
    return dump(ev, os.path.join(a.run_dir, 'overfit_gate.json'))


def op_resume(a):
    """RESUME gate.

    CONTROL (``--phase control``): one UNINTERRUPTED run of ``--steps`` steps that drops
    a checkpoint at step N/2 on the way past. Nothing is reloaded; this is the reference
    trajectory.
    TEST (``--phase resume --resume-from <ck>``): a FRESH PROCESS loads that same
    checkpoint and continues to ``--steps``.

    Both phases pass the same ``cfg.max_steps``, so the LR schedule is identical at every
    step and a post-reload divergence cannot be a schedule artifact. ``op_resume_compare``
    then diffs next sample IDs, next-step loss, reloaded logits and greedy output.
    """
    import torch
    from .checkpoint import load_trainer_state, save_trainer_state

    task = (a.tasks or ['M1'])[0]
    recs = load_records(a.records)
    model, tok, ev = backbone.build_arm(a.model, adapters=(task,), rank=a.rank,
                                        alpha=a.alpha, dropout=0.0, dtype=a.dtype,
                                        device_map=a.device_map,
                                        quantization=a.quantization,
                                        target_modules=a.target_modules)
    _freeze_to(model, task)
    sampler = GroupedSampler(recs, [task], a.pocket_mode, a.seed, TEMPLATE_VERSION)
    eos = backbone.generation_eos_ids(tok)
    probe = recs[:2]
    half = max(1, a.steps // 2)
    cfg = TrainConfig(task=task, adapter_name=task, pocket_mode=a.pocket_mode, lr=a.lr,
                      accum=a.accum, max_steps=a.steps, max_len=a.max_len, seed=a.seed,
                      dropout=0.0)

    if a.resume_from:
        # Build the optimizer the SAME way train() does, restore its state into it, and
        # hand it back to train(). train() must not rebuild it -- see FAILURE_LEDGER.md.
        from .trainer import build_optimizer
        opt, sched = build_optimizer(model, cfg)
        info = load_trainer_state(a.resume_from, model, task, optimizer=opt,
                                  scheduler=sched, sampler=sampler,
                                  expect_template_id=TEMPLATE_VERSION)
        st = {'optimizer': bool(opt.state_dict()['state'])}
        reloaded_logits = _fixed_logits(model, tok, probe, task, a.pocket_mode)
        gen = generate_greedy(model, tok, probe, task, a.pocket_mode, max_new_tokens=24,
                              eos_ids=eos)
        stream_state = (info['meta'].get('extra') or {})
        res = train(model, tok, recs, cfg, os.path.join(a.run_dir, 'resumed'),
                    sampler=sampler, start_step=info['step'],
                    consumed=info['consumed_example_ids'],
                    start_epoch=int(stream_state.get('epoch', 0)),
                    start_stream_pos=int(stream_state.get('stream_pos', 0)),
                    optimizer=opt, scheduler=sched)
        out = {'phase': 'resumed', 'resume_from': a.resume_from,
               'restored': {k: v for k, v in info.items()
                            if k != 'consumed_example_ids'},
               'optimizer_state_restored': bool(st['optimizer']),
               'stream_state_restored': stream_state,
               'reloaded_logits': reloaded_logits,
               'greedy_after_reload': [g['new_token_ids'] for g in gen],
               'history': res['history'],
               'consumed_after': res['consumed_example_ids'],
               'sampler_exposures': sampler.realized_exposures(),
               'final_logits': _fixed_logits(model, tok, probe, task, a.pocket_mode),
               'final_greedy': [g['new_token_ids'] for g in
                                generate_greedy(model, tok, probe, task, a.pocket_mode,
                                                max_new_tokens=24, eos_ids=eos)]}
        return dump(out, os.path.join(a.run_dir, 'resume_resumed.json'))

    saved = {}

    def save_fn(step, m, opt, sched, samp, consumed, stream_state):
        if step != half:
            return
        ck = os.path.join(a.run_dir, 'ck_step_%03d' % step)
        saved['manifest'] = save_trainer_state(
            ck, m, opt, sched, step, task, consumed, samp.state_dict(),
            samp.dataset_fingerprint, TEMPLATE_VERSION, cfg.__dict__.copy(),
            extra=stream_state)
        saved['dir'] = ck
        saved['logits_at_checkpoint'] = _fixed_logits(m, tok, probe, task, a.pocket_mode)
        saved['greedy_at_checkpoint'] = [
            g['new_token_ids'] for g in generate_greedy(m, tok, probe, task, a.pocket_mode,
                                                        max_new_tokens=24, eos_ids=eos)]
        m.train()

    cfg.save_every = half
    res = train(model, tok, recs, cfg, os.path.join(a.run_dir, 'control'),
                sampler=sampler, save_fn=save_fn)
    out = {'phase': 'control', 'half_step': half, 'steps': a.steps,
           'checkpoint': saved.get('dir'), 'manifest': saved.get('manifest'),
           'logits_at_checkpoint': saved.get('logits_at_checkpoint'),
           'greedy_at_checkpoint': saved.get('greedy_at_checkpoint'),
           'history': res['history'],
           'consumed_after': res['consumed_example_ids'],
           'sampler_exposures': sampler.realized_exposures(),
           'final_logits': _fixed_logits(model, tok, probe, task, a.pocket_mode),
           'final_greedy': [g['new_token_ids'] for g in
                            generate_greedy(model, tok, probe, task, a.pocket_mode,
                                            max_new_tokens=24, eos_ids=eos)],
           'next_command': ('python -m sarsmith_model.cli resume --resume-from %s '
                            '--run-dir %s (same --model/--records/--steps/--lr/--accum)'
                            % (saved.get('dir'), a.run_dir))}
    return dump(out, os.path.join(a.run_dir, 'resume_control.json'))


def op_resume_compare(a):
    """Diff the control and the resumed run. Reports differences; it does not tune them
    away, and nondeterminism is recorded rather than hidden."""
    ctrl = json.load(open(os.path.join(a.run_dir, 'resume_control.json')))
    res = json.load(open(os.path.join(a.run_dir, 'resume_resumed.json')))
    half = ctrl['half_step']
    ctrl_after = [h for h in ctrl['history'] if h['step'] >= half]
    res_after = res['history']

    ids_match = [(c['step'], c['example_ids'] == r['example_ids'])
                 for c, r in zip(ctrl_after, res_after)]
    next_step_loss = ({'control': ctrl_after[0]['loss'], 'resumed': res_after[0]['loss'],
                       'abs_diff': abs(ctrl_after[0]['loss'] - res_after[0]['loss'])}
                      if ctrl_after and res_after else None)
    def logit_diff(x, y):
        return [{'pair_uid': p['pair_uid'],
                 'top5_ids_match': p['top5_ids'] == q['top5_ids'],
                 'max_abs_top5_delta': max(abs(u - v) for u, v
                                           in zip(p['top5_values'], q['top5_values'])),
                 'logit_sum_abs_delta': abs(p['logit_sum'] - q['logit_sum'])}
                for p, q in zip(x, y)]
    out = {
        'half_step': half,
        'n_steps_compared': len(ids_match),
        'next_sample_ids_identical': all(v for _s, v in ids_match),
        'per_step_sample_ids_identical': ids_match,
        'next_step_loss': next_step_loss,
        'per_step_loss_abs_diff': [{'step': c['step'],
                                    'abs_diff': abs(c['loss'] - r['loss'])}
                                   for c, r in zip(ctrl_after, res_after)],
        'logits_at_reload_vs_checkpoint': logit_diff(ctrl['logits_at_checkpoint'],
                                                     res['reloaded_logits']),
        'greedy_at_reload_identical': (ctrl['greedy_at_checkpoint']
                                       == res['greedy_after_reload']),
        'final_logits_diff': logit_diff(ctrl['final_logits'], res['final_logits']),
        'final_greedy_identical': ctrl['final_greedy'] == res['final_greedy'],
        'tolerance_logits_abs': a.tolerance,
    }
    out['PASS'] = bool(
        out['next_sample_ids_identical']
        and out['greedy_at_reload_identical']
        and all(d['max_abs_top5_delta'] <= a.tolerance
                for d in out['logits_at_reload_vs_checkpoint'])
        and (next_step_loss is None or next_step_loss['abs_diff'] <= a.tolerance))
    print('[resume] PASS=%s  sample_ids_identical=%s  greedy_identical=%s  '
          'next_step_loss_diff=%s'
          % (out['PASS'], out['next_sample_ids_identical'],
             out['greedy_at_reload_identical'],
             next_step_loss and round(next_step_loss['abs_diff'], 8)), flush=True)
    return dump(out, os.path.join(a.run_dir, 'resume_comparison.json'))


def _fixed_logits(model, tok, recs, task, pocket_mode):
    """Logits on fixed examples, for the within-tolerance reload comparison."""
    import torch
    model.eval()
    rows = []
    for r in recs:
        e = encode_prompt_only(tok, r, task, pocket_mode)
        ids = torch.tensor([e['input_ids']], device=next(model.parameters()).device)
        with torch.no_grad():
            lg = model(input_ids=ids, use_cache=False).logits.float()
        last = lg[0, -1, :]
        rows.append({'pair_uid': r.pair_uid,
                     'top5_ids': last.topk(5).indices.tolist(),
                     'top5_values': last.topk(5).values.tolist(),
                     'logit_sum': float(last.sum()),
                     'logit_mean_abs': float(last.abs().mean())})
    return rows


def op_onetomany(a):
    """ONE-TO-MANY stress test. Grouped vs row-uniform on prompts with 2-5 references
    plus a matched single-answer control and a synthetic repeated-label imbalance."""
    import torch
    task = (a.tasks or ['M3-M'])[0]
    recs = load_records(a.records)
    out: Dict[str, object] = {'task': task, 'n_records': len(recs)}

    sam = GroupedSampler(recs, [task], a.pocket_mode, a.seed, TEMPLATE_VERSION)
    out['fanout_report'] = sam.fanout_report()
    out['row_uniform_n'] = len(row_uniform_order(recs, [task], a.seed))

    results = {}
    for mode in ('grouped', 'row_uniform'):
        model, tok, ev = backbone.build_arm(a.model, adapters=(task,), rank=a.rank,
                                            alpha=a.alpha, dropout=a.dropout,
                                            dtype=a.dtype, device_map=a.device_map,
                                            quantization=a.quantization)
        _freeze_to(model, task)
        s = GroupedSampler(recs, [task], a.pocket_mode, a.seed, TEMPLATE_VERSION) \
            if mode == 'grouped' else None
        cfg = TrainConfig(task=task, adapter_name=task, pocket_mode=a.pocket_mode,
                          lr=a.lr, accum=a.accum, max_steps=a.steps, max_len=a.max_len,
                          seed=a.seed, sampler=mode)
        res = train(model, tok, recs, cfg, os.path.join(a.run_dir, mode), sampler=s)
        eos = backbone.generation_eos_ids(tok)
        # Group the references by prompt so recovery is scored multi-reference.
        by_prompt: Dict[str, List[str]] = {}
        rep_rec: Dict[str, Record] = {}
        from .sampling import prompt_group_key
        engines: Dict[str, set] = {}
        for r in recs:
            k = prompt_group_key(r, task, a.pocket_mode, TEMPLATE_VERSION)
            by_prompt.setdefault(k, []).append(r.product)
            rep_rec.setdefault(k, r)
            engines.setdefault(k, set()).add(getattr(r, 'engine', None) or 'unknown')
        keys = sorted(by_prompt)
        qrecs = [rep_rec[k] for k in keys]
        refs = [by_prompt[k] for k in keys]
        greedy = generate_greedy(model, tok, qrecs, task, a.pocket_mode,
                                 max_new_tokens=a.max_new_tokens, eos_ids=eos)
        samples = generate_greedy(model, tok, [r for r in qrecs for _ in range(a.k)],
                                  task, a.pocket_mode, max_new_tokens=a.max_new_tokens,
                                  eos_ids=eos, do_sample=True, temperature=a.temperature,
                                  top_p=a.top_p, seed=a.seed)
        per_q = []
        for i, k in enumerate(keys):
            chunk = samples[i * a.k:(i + 1) * a.k]
            prods = [canonical_product(parse_fields(g['raw'], TASK_SPECS[task][1])['product'])
                     for g in chunk]
            prods = [p for p in prods if p]
            uniq = sorted(set(prods))
            top_share = (max(prods.count(u) for u in uniq) / len(prods)) if prods else None
            ref_can = {canonical_product(x) for x in by_prompt[k]}
            rows_per_ref = {}
            for prod in by_prompt[k]:
                cp = canonical_product(prod) or prod
                rows_per_ref[cp] = rows_per_ref.get(cp, 0) + 1
            per_q.append({'group': k, 'n_references': len(set(by_prompt[k])),
                          # SYNTHETIC vs REAL, carried onto every row of the report: the
                          # corpus supplied no real repeated-label imbalance >= 3 rows at
                          # this panel size, so that sub-gate rests on a hand-written
                          # group and may not sit unlabelled next to the real ones.
                          'provenance': ('synthetic_handwritten'
                                         if 'handwritten' in engines[k] else 'corpus'),
                          'engines': sorted(engines[k]),
                          'raw_rows_per_reference': rows_per_ref,
                          'max_rows_on_one_reference': (max(rows_per_ref.values())
                                                        if rows_per_ref else 0),
                          'n_sampled': len(chunk), 'n_parsed': len(prods),
                          'n_distinct': len(uniq),
                          'top_output_share': top_share,
                          'distinct_references_recovered':
                              len(ref_can & set(uniq)),
                          'reference_recall': len(ref_can & set(uniq)) / len(ref_can),
                          'sampled_products': prods})
        multi = [q for q in per_q if q['n_references'] > 1]
        single = [q for q in per_q if q['n_references'] == 1]
        imbalanced = [q for q in multi if q['max_rows_on_one_reference'] >= 3]
        results[mode] = {
            'train_history': res['history'],
            'sampler_exposures': (s.realized_exposures() if s else None),
            'n_distinct_rotation_buckets': (len(s.realized_exposures()) if s else None),
            'greedy': product_recovery(greedy, refs, TASK_SPECS[task][1]),
            'per_query_sampled': per_q,
            'repeated_label_imbalance': {
                'n_groups': len(imbalanced),
                'provenance': sorted({q['provenance'] for q in imbalanced}),
                'note': ('the corpus supplied no group with a real repeated-label '
                         'imbalance of >=3 rows at this panel size; a group marked '
                         'synthetic_handwritten is ours, not the literature\'s'),
                'groups': [{'group': q['group'], 'provenance': q['provenance'],
                            'raw_rows_per_reference': q['raw_rows_per_reference'],
                            'reference_recall': q['reference_recall'],
                            'top_output_share': q['top_output_share']}
                           for q in imbalanced]},
            'multi_reference': {
                'n': len(multi),
                'n_corpus': sum(1 for q in multi if q['provenance'] == 'corpus'),
                'n_synthetic': sum(1 for q in multi
                                   if q['provenance'] == 'synthetic_handwritten'),
                'mean_reference_recall': (sum(q['reference_recall'] for q in multi)
                                          / len(multi)) if multi else None,
                'mean_top_output_share': (sum(q['top_output_share'] or 0 for q in multi)
                                          / len(multi)) if multi else None},
            'single_reference_control': {
                'n': len(single),
                'mean_top_output_share': (sum(q['top_output_share'] or 0 for q in single)
                                          / len(single)) if single else None},
        }
        results[mode]['greedy'].pop('rows', None)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    out['per_sampler'] = results
    # 'not_applicable', never 0. Rotation buckets are a GroupedSampler concept; the
    # row-uniform comparator has no sampler and therefore no exposure count, and a 0
    # here reads as "no reference was ever presented" -- the opposite of what it means,
    # and precisely the comparator arm whose exposure spread is the thing in question.
    out['references_were_presented'] = {
        m: (results[m]['n_distinct_rotation_buckets']
            if results[m]['n_distinct_rotation_buckets'] is not None
            else 'not_applicable: row_uniform draws rows directly and has no rotation '
                 'buckets; see per_sampler.row_uniform.per_query_sampled for what it '
                 'actually presented')
        for m in results}
    return dump(out, os.path.join(a.run_dir, 'one_to_many.json'))


def _truncation_verdict(n_plan_trunc: int, n_plan_trunc_bad: int, n_prod_trunc: int,
                        n_prod_trunc_bad: int, products_per_plan: int,
                        n_plans_total: int, n_attempts_total: int,
                        n_queries: Optional[int] = None,
                        parse_policy: str = 'strict_tags',
                        n_scheduled: Optional[int] = None,
                        has_planning_stage: bool = True,
                        n_invalid_total: Optional[int] = None) -> dict:
    """Our run-cost setting, reported as an INSTRUCTION when it fired -- at a RATE.

    `chemdfm_base` caps `max_new_tokens` at 192, cut from the model card's 1024 to save run
    time; `inference.decoding_for_method` raises it per TASK (M1/M3-M 192, M3-R 256, M2 and
    M0-HSY 384). A completion stopped at the cap instead of at EOS loses its closing tag and
    parses as malformed, so our own budget appears as the model failing. On a PLAN the cost
    is multiplied by products-per-plan, because an invalid plan spends its slots and is
    never backfilled -- two truncated plans on a 2x10 shape cost twenty attempts.

    **Two regimes, and the denominator is not the scheduled budget.** Both corrections came
    from cross-checking this function against ``inference._truncation_block`` on one decode,
    and both were defects here:

    * *Denominator.* A slot whose owning plan failed to parse spends its place in the budget
      but makes NO generation call, so it cannot possibly have been truncated. Counting it
      dilutes the rate: on a 5x10 with one plan in five malformed, 40 of 200 scheduled slots
      never generated, and 2 truncations read as 1.0% over 200 (inside a 1% threshold)
      versus 1.2% over 160 (outside it). The denominator alone flips the verdict, so it is
      the attempts that actually called the backend.
    * *Regime.* A rate rule and a small panel do not mix. On the 12-record gate panel gold
      tops out at 71 tokens against a 256 cap, so ONE truncation is an anomaly rather than a
      tail -- and 1 in 12 is 8.3%, which a 1% rule catches only by accident, while 1 in 12
      on a 200-row panel slips under it. Zero tolerance at or below
      ``GATE_PANEL_MAX_QUERIES``; the rate rule above it.

    **Above that threshold the rerun signal is a RATE, not a nonzero count.** Gold corpus lengths run to 527
    tokens for M1/M3-M and 607 for M2, far above their p99s, so even at the raised budgets a
    handful of long rows truncate at the tail. That is expected and is what the counter is
    for. Anything at or under `tail_rate` (default 1%) is the known tail and NOT a reason to
    rerun; above it, the budget is shaping the result and the run must not be read.

    `verdict` is machine-readable on purpose: the gate driver aborts on
    RAISE_MAX_NEW_TOKENS_AND_RERUN and proceeds on KNOWN_TAIL, so neither decision needs a
    human to notice a warning.
    """
    from .inference import GATE_PANEL_MAX_QUERIES, TRUNCATION_ABORT_RATE
    small = bool(n_queries is not None and n_queries <= GATE_PANEL_MAX_QUERIES)
    tail_rate = 0.0 if small else TRUNCATION_ABORT_RATE
    plan_rate = (n_plan_trunc_bad / n_plans_total) if n_plans_total else 0.0
    if not has_planning_stage:
        plan_rate = 0.0        # cannot contribute to `worst`: there is nothing to rate
    prod_rate = (n_prod_trunc_bad / n_attempts_total) if n_attempts_total else 0.0
    worst = max(plan_rate, prod_rate)
    # Zero out of zero generations is not a pass. If every scheduled slot failed upstream
    # no completion was ever produced, so truncation cannot be measured -- and reporting
    # 'OK' there would read as "nothing was truncated" when the truth is "nothing was
    # generated". Same rule as refusing to pass a prompt scan on zero examinable prompts.
    nothing_examinable = (n_scheduled is not None and n_scheduled > 0
                          and n_attempts_total == 0)
    # THREE distinct states for the plan axis, none of which may collapse into another:
    #   not_applicable -- a direct arm has no planning stage. By design, not a zero.
    #   not_examinable -- a chain whose plans all died generated nothing. An absence of
    #                     evidence, and a problem.
    #   a measured zero -- plans ran and none truncated. A genuine pass.
    # A chain with dead plans must NOT claim the not-applicable exemption, or the failure
    # disappears into a shrug.
    plans_state = ('not_applicable' if not has_planning_stage
                   else ('measured' if n_plans_total else 'no_plans_drawn'))
    if worst > tail_rate:
        verdict = 'RAISE_MAX_NEW_TOKENS_AND_RERUN'
    elif nothing_examinable:
        verdict = 'NOT_EXAMINABLE'
    elif n_plan_trunc_bad or n_prod_trunc_bad:
        verdict = 'KNOWN_TAIL'
    else:
        verdict = 'OK'
    out = {
        'plans_truncated': int(n_plan_trunc),
        'plans_truncated_and_unparseable': int(n_plan_trunc_bad),
        'plans_total': int(n_plans_total),
        'plans_state': plans_state,
        'plans_note': ('this method has no planning stage, so the plan counts below are '
                       'NOT a measurement of zero' if plans_state == 'not_applicable'
                       else 'plans were drawn and counted'),
        # ONE rule, applied to both axes: a rate whose denominator is zero is None, never
        # 0.0. Three separate instances of this today came from spelling it per-axis.
        'plan_truncation_rate': (None if (plans_state == 'not_applicable'
                                          or not n_plans_total)
                                 else round(plan_rate, 5)),
        'plan_truncation_rate_is_unmeasured': (plans_state == 'not_applicable'
                                               or not n_plans_total),
        'slots_spent_by_truncated_plans': int(n_plan_trunc_bad) * int(products_per_plan),
        'products_truncated': int(n_prod_trunc),
        'products_truncated_and_unparseable': int(n_prod_trunc_bad),
        'attempts_that_called_the_backend': int(n_attempts_total),
        # None, never 0.0. A rate of zero shown against a threshold invites a reader --
        # or a consumer reading the rate instead of the verdict -- to conclude it passed,
        # when nothing was measured at all. Same move as plan_truncation_rate above.
        'product_truncation_rate_is_unmeasured': n_attempts_total == 0,
        'attempts_scheduled': (int(n_scheduled) if n_scheduled is not None else None),
        'denominator_note': (
            'the truncation rate is over slots that CALLED THE BACKEND. A slot whose plan '
            'failed spends its budget but makes no generation call and cannot have been '
            'truncated; including it dilutes the rate. Scoring rates use the scheduled '
            'budget instead -- that is the honest denominator for "did this method '
            'answer", and a truncation rate asks a different question.'),
        'product_truncation_rate': (None if n_attempts_total == 0
                                    else round(prod_rate, 5)),
        # The threshold is shown only for an axis that was actually rated. With nothing
        # examinable on either axis there is no threshold that was applied to anything.
        'tail_rate_threshold': (None if (n_attempts_total == 0 and not n_plans_total)
                               else tail_rate),
        'n_queries': n_queries,
        'regime': ('gate_panel: ANY truncation aborts (<=%d queries; gold tops out at 71 '
                   'tokens against a 256 cap, so one truncation is an anomaly, not a tail)'
                   % GATE_PANEL_MAX_QUERIES) if small else
                  ('corpus_scale: abort above %.0f%%, the known tail (corpus maxima 527 and '
                   '607 sit far above their p99s)' % (100 * TRUNCATION_ABORT_RATE)),
        # A boolean the driver reads directly, matching inference._truncation_block's own
        # top-level `abort`, so the two counters are comparable on the DECISION and not
        # only on the counts.
        'abort': None,
        'parse_policy': parse_policy,
        # The difference, surfaced rather than left to be subtracted. Under strict_tags a
        # complete answer followed by cut-off prose fails on text_outside_tags, so the ONLY
        # completion that parses despite a cut is one where the cut landed exactly after
        # the final closing tag -- a complete answer. A nonzero count here on a strict run
        # is therefore SURPRISING, not routine, and is more likely a parse-policy question
        # than a budget one.
        'truncated_but_parsed': int(n_plan_trunc - n_plan_trunc_bad)
                                + int(n_prod_trunc - n_prod_trunc_bad),
        'truncated_but_parsed_note': (
            'the closing tag is the sentinel: a value cut mid-content loses it and fails '
            'under every policy, so these completed and our budget did not cost us the '
            'attempt. Under strict_tags only an exact landing after the final closing tag '
            'parses, so a nonzero count here is surprising and worth a look -- and this '
            'whole bucket stops being free if the parser is ever relaxed to recover '
            'unclosed output, because a truncated SMILES would then score as the answer.'),
        # The reportable column, per arm, beside Hit@k and the invalid rate. A rate alone
        # under-reports: the baseline owner's 1.82% carried 8 invalids out of 10 truncated
        # rows, so truncation caused 7.5% of that stream's invalid rate rather than none of
        # it. The budget that was hit is recorded with the count, because two arms differing
        # only in token budget do not have the same chance of emitting a parseable product
        # and the comparison has to show that rather than absorb it.
        'hit_token_limit': {
            'n': int(n_plan_trunc + n_prod_trunc),
            'n_invalid': int(n_plan_trunc_bad + n_prod_trunc_bad),
            # TWO rates, because they answer different questions and reconciling them
            # against the baseline owner's figure showed they are not interchangeable.
            # On their 550-row stream: exposure 10/550 = 1.82%, cost 8/550 = 1.45%.
            # Neither is wrong; quoting one as the other is.
            'exposure_rate': ((n_plan_trunc + n_prod_trunc) / n_attempts_total
                              if n_attempts_total else None),
            'cost_rate': worst,
            # The THIRD denominator, and the one most easily collapsed into the other two:
            # truncation's share OF THE INVALID RATE sits over invalids, not over attempts.
            # None rather than 0 when the invalid total was not supplied -- an unmeasured
            # share is not a zero share.
            'share_of_invalid': ((n_plan_trunc_bad + n_prod_trunc_bad) / n_invalid_total
                                 if n_invalid_total else None),
            'rate_note': (
                'THREE denominators over three populations, and each must be quoted WITH '
                'its denominator every time: exposure_rate = truncated/attempts (rows that '
                'hit the ceiling); cost_rate = truncated-and-invalid/attempts (truncations '
                'that cost an attempt, and what drives the verdict); share_of_invalid = '
                'truncated-and-invalid/invalids (how much of the invalid rate is ours). On '
                'the reference stream these are 1.82%, 1.45% and 7.48% -- the same 8 rows '
                'three ways. Equating exposure and cost aborts runs over rows that '
                'truncated and still parsed; reporting cost as exposure understates how '
                'many completions the budget touched; and quoting share_of_invalid as '
                'either inflates our contribution five-fold. A later reader quoting any of '
                'these BARE is the remaining risk, which is why the denominator is in the '
                'key name and not only in this note.'),
            'budget_hit': None,              # filled by the caller, which knows the task
            'charged_to': 'decoding_policy (ours), NOT the method',
            'precedence': (
                'a row that is BOTH truncated and rdkit_unparseable is charged HERE, not '
                'to the method. A SMILES cut in half is unparseable BECAUSE it was cut, '
                'and the remedy is the budget. Classifying on parse_reason first would '
                'charge every such row to the model\'s chemistry and hide the confound '
                'inside the method\'s own column -- classification ORDER decides '
                'attribution, and only one order is causal.'),
            'do_not_equalise': (
                'do NOT raise an arm\'s budget to match another\'s exposure. The per-task '
                'budgets were set from task-specific reasoning; changing them after seeing '
                'a truncation figure is tuning a parameter until the comparison looks '
                'clean. If one arm truncates materially more, report both numbers.'),
        },
        'verdict': verdict,
        'note': ('stopped at OUR max_new_tokens, not at EOS; a truncated completion parses '
                 'as malformed, so this is a run-cost setting appearing as the model '
                 'failing, multiplied by products-per-plan for a plan. The rerun signal is '
                 'a rate: gold lengths have a long tail (corpus max 527/607 tokens), so a '
                 'small nonzero count at the raised budgets is expected.'),
    }
    if verdict == 'RAISE_MAX_NEW_TOKENS_AND_RERUN':
        out['action'] = (
            'truncation rate %.2f%% exceeds the %.2f%% known tail (%d plan(s) cut, spending '
            '%d product slots; %d product attempt(s) cut). RAISE max_new_tokens AND RERUN '
            'before reading any number from this run: the budget is shaping the result.'
            % (100 * worst, 100 * tail_rate, n_plan_trunc_bad,
               n_plan_trunc_bad * products_per_plan, n_prod_trunc_bad))
    elif verdict == 'KNOWN_TAIL':
        out['action'] = (
            'truncation rate %.2f%% is at or under the %.2f%% known tail of gold lengths. '
            'Expected, recorded, NOT a reason to rerun.' % (100 * worst, 100 * tail_rate))
    # Nothing to examine is UNKNOWN, not a failure. `abort` stays False: conflating the
    # two turns this into a gate nothing can pass, which is the mistake made earlier today
    # with abort-on-any-truncation. The verdict and `not_examinable` carry the problem.
    if verdict == 'NOT_EXAMINABLE':
        out['action'] = (
            'every one of the %d scheduled slots failed upstream, so no completion was '
            'ever generated and truncation cannot be measured. THIS IS NOT A PASS.'
            % int(n_scheduled or 0))
    out['abort'] = verdict == 'RAISE_MAX_NEW_TOKENS_AND_RERUN'
    out['not_examinable'] = verdict == 'NOT_EXAMINABLE'
    return out


def op_infer(a):
    """Decode through the INFERENCE OWNER's path, not a second implementation of it.

    ``--tasks M3`` runs the autonomous chain via ``inference.decode_chain``. There used
    to be a chain here too -- one plan per record, greedy, parsed with ``parse_fields``
    -- and two chains is how an arm silently gets the wrong budget: this one drew 1 plan
    where the scored profile draws ``n_plans`` and allocates K slots round-robin across
    them. So the slot map, the seed streams and the parse policy now all come from
    ``inference``, and this op only loads the arm and writes the gate's evidence file.

    The loading policy stays HERE: ``build_arm`` + ``load_adapter_weights`` decide
    precision, quantization, target modules and activation checkpointing, and
    ``PeftAdapterBackend.from_arm`` wraps that already-loaded arm and only decodes. A
    scored run and the training gates therefore run the same model under one name.
    """
    from .checkpoint import load_adapter_weights
    tasks = a.tasks or ['M1']
    # Queries and records are DIFFERENT artifacts with different loaders, and the arms that
    # generate run on queries. `load_records` reads a groups panel; feeding it a query panel
    # raises AttributeError on the first record. Caught by the 2-query CPU smoke, which is
    # precisely what that smoke is for -- and note how it escaped the preflight: the
    # preflight validated the panel with `load_queries` while this ran `load_records`, so it
    # proved the panel was good for a loader the run does not use. **A preflight that
    # exercises a different code path than the run is not a preflight.**
    # ---- BUDGET FLAG DISCIPLINE -------------------------------------------------------------
    # `--budget-k` governs ONLY the M3 chain (n_plans x n_products). The direct arms read
    # `--k`. Passing --budget-k 50 to a direct arm was accepted without complaint, applied to
    # nothing, and the evidence then recorded `budget_k: 8` -- the default -- which reads back
    # as a budget somebody chose. M0-Y ran 46x8=368 slots against a contracted 2,300 and every
    # other field in that run was correct.
    #
    # An unrecognised or INAPPLICABLE flag must fail at parse time, not be absorbed. A flag that
    # names the exact quantity you mean and governs nothing is worse than no flag, because it
    # reads back as confirmation.
    import sys as _sys
    _argv = set(_sys.argv)
    _tasks_now = list(getattr(a, 'tasks', None) or [])
    if '--budget-k' in _argv and _tasks_now != ['M3']:
        raise ConfigError(
            '--budget-k governs only the M3 chain and does NOT apply to tasks %r. The direct '
            'arms take --k (default %d). Passing it here would be silently ignored and the '
            'evidence would record the DEFAULT as though it were your budget. Pass --k instead.'
            % (_tasks_now, getattr(a, 'k', 8)))
    # Record what was PASSED beside what was RESOLVED: "the flag never arrived" and "the budget
    # is 8" must not look alike. Unobserved is not zero, and a default is not a declaration.
    a._budget_declared = {
        'k_passed_on_command_line': '--k' in _argv,
        'k_value': getattr(a, 'k', None),
        'budget_k_passed_on_command_line': '--budget-k' in _argv,
        'note': ('a value with k_passed_on_command_line=false is this parser\'s DEFAULT, not a '
                 'budget anyone chose for this run'),
    }

    if getattr(a, 'queries', None):
        if a.records:
            raise ConfigError('pass --queries or --records, not both: they are different '
                              'artifacts and silently preferring one would make the '
                              'manifest\'s record of its own input unreliable')
        from .inference import load_queries as _load_queries
        _qs = _load_queries(a.queries)
        recs = [q.record() for q in _qs]
        _query_objs = _qs
    else:
        recs = load_records(a.records)
        _query_objs = None
    # Arm M0 is FROZEN ChemDFM: no adapter, ever. Without this branch the task name
    # becomes an adapter name and a fresh LoRA gets attached. A freshly-initialised LoRA
    # has B=0 and is mathematically the identity, so the outputs would very likely be
    # right -- which is exactly why this must be explicit. "The adapter happened to be an
    # identity" is a property of PEFT's init, not of our intent, and a reader of the
    # artifact cannot tell a deliberate frozen run from an accidental one that worked.
    if getattr(a, 'frozen', False):
        if a.adapter_path:
            raise ConfigError('--frozen takes no --adapter-path; M0 is the frozen '
                              'backbone and loading a trained adapter into it would make '
                              'the arm something else while still producing numbers')
        adapters = ()
    else:
        adapters = tuple(sorted({'M3-R', 'M3-M'} if tasks == ['M3'] else set(tasks)))
    model, tok, ev = backbone.build_arm(a.model, adapters=adapters, rank=a.rank,
                                        alpha=a.alpha, dropout=0.0, dtype=a.dtype,
                                        device_map=a.device_map,
                                        quantization=a.quantization,
                                        target_modules=a.target_modules)
    # Dropout off for deterministic evaluation, enforced on the live modules rather than
    # trusted from the config: build_arm was given dropout=0.0 above, and this is the
    # assertion that it took.
    import torch.nn as _nn
    for mod in model.modules():
        if isinstance(mod, _nn.Dropout):
            mod.p = 0.0

    ckpt_ids = {}
    for spec in (a.adapter_path or []):
        name, path = spec.split('=', 1)
        # WEIGHTS ONLY. op_infer passes no optimizer, scheduler, scaler or sampler and uses
        # only info['step'], so load_trainer_state was being used as a weight loader -- and its
        # kind guard, its unconditional trainer_state.pt read and its hard
        # meta['consumed_example_ids'] subscript are all resume-only, which made generation from
        # ANY best snapshot impossible. Same loading policy, resume-free entry point.
        info = load_adapter_weights(path, model, name)
        # The STEP, not a hash of bytes: a scored row then names a training step.
        ckpt_ids[name] = 'step%d' % info['step']
        print('[infer] loaded adapter %s from %s at step %d'
              % (name, path, info['step']), flush=True)

    from . import inference as _inf
    backend = _inf.PeftAdapterBackend.from_arm(
        model, tok, backbone_id='%s@%s' % (os.path.basename(a.model.rstrip('/')),
                                           a.backbone_revision or 'UNSTATED'),
        adapter_checkpoints=ckpt_ids,
        device=('cuda' if str(a.device_map).startswith('cuda') else 'cpu'))
    renderer = _inf.PromptRenderer(tok, pocket_mode=a.pocket_mode)
    # The raw profile carries ONE max_new_tokens for every method. The per-TASK budget
    # lives on the MethodSpec and must be resolved here: calling decode_direct or
    # decode_chain straight past `run_method` would silently decode every arm at the
    # profile's 192, which for M2 (and for M0-HSY, the same task) truncates ~8% of gold
    # rows. Keyed on the task, so a control and its arm share a fingerprint by design.
    base_decoding = _inf.resolve_decoding(a.decoding)

    def _query(i, r):
        # When the panel came in through --queries we already HAVE the Query, carrying the
        # real query_id. Reconstructing from the Record invents 'row%d' when pair_uid is
        # absent, and E1Dev rows have no pair_uid -- so every row in a scored artifact
        # would be labelled row0, row1, ... and **could not be joined to
        # E1Dev_scoring_only.json, which is keyed on query_id**. The whole point of the
        # opaque e1_<hash> is that it is the join key; losing it here would make the
        # generation side unscoreable while looking perfectly well-formed.
        if _query_objs is not None:
            return _query_objs[i]
        return _inf.Query(query_id=(r.pair_uid or 'row%d' % i), parent_smiles=r.parent_smiles,
                          objective=r.objective, paper_id=r.paper_id,
                          episode_uid=r.episode_uid, pair_uid=r.pair_uid,
                          pocket_residues=r.pocket_residues,
                          pocket_contacts=r.pocket_contacts)

    if tasks == ['M3']:
        if a.n_plans * a.n_products != a.budget_k:
            raise SystemExit('chain shape %d x %d != budget %d; the shape IS the budget'
                             % (a.n_plans, a.n_products, a.budget_k))
        # decode_chain resolves the PLANNER's budget itself; the product calls use what
        # we pass, so this must be the generator task's budget, not the raw profile's.
        decoding = _inf.decoding_for_method(base_decoding, _inf.METHODS['M3'])
        rows, n_failed, n_attempts = [], 0, 0
        n_plans_total = n_examinable = 0
        n_plan_trunc = n_plan_trunc_bad = n_prod_trunc = n_prod_trunc_bad = 0
        for i, r in enumerate(recs):
            q = _query(i, r)
            attempts, plans, m_inputs = _inf.decode_chain(
                backend, q, renderer=renderer, decoding=decoding, n_plans=a.n_plans,
                n_products=a.n_products, root_seed=a.root_seed,
                condition_id='gate', keep_m_inputs=True)
            n_attempts += len(attempts)
            failed = [at for at in attempts if at.status == _inf.ST_PLAN_MALFORMED]
            n_failed += len(failed)
            # OUR token budget, not the model: a cut completion loses its closing tag
            # and parses as malformed. On a PLAN the cost is multiplied by
            # products-per-plan, because the slots are spent and never backfilled.
            pt = [pl for pl in plans if getattr(pl, 'hit_token_limit', False)]
            n_plans_total += len(plans)
            n_plan_trunc += len(pt)
            n_plan_trunc_bad += sum(1 for pl in pt if not pl.ok)
            at_trunc = [at for at in attempts if getattr(at, 'hit_token_limit', False)]
            n_prod_trunc += len(at_trunc)
            n_prod_trunc_bad += sum(1 for at in at_trunc if at.status != _inf.ST_OK)
            # Only slots that CALLED the backend can have been truncated; a slot whose
            # plan failed never generated and would dilute the rate.
            n_examinable += sum(1 for at in attempts
                                if at.status != _inf.ST_PLAN_MALFORMED)
            # The chain recorded NO prompt of any kind, not even a hash. Its planner prompt is
            # what a reader needs to tell a planner failure from a generator one.
            _rtxt = renderer.render(r, 'M3-R')
            rows.append({
                'prompt': _rtxt,
                'prompt_sha256': hashlib.sha256(_rtxt.encode('utf-8')).hexdigest(),
                'prompt_chars': len(_rtxt),
                'prompt_stage': 'M3-R planner prompt; per-product M-stage prompts depend on the '
                                'generated plan and are in m_inputs',
                'query_id': q.query_id, 'pair_uid': r.pair_uid, 'paper_id': r.paper_id,
                'n_plans': a.n_plans, 'n_products_per_plan': a.n_products,
                'n_attempts': len(attempts), 'n_failed_plan_slots': len(failed),
                'plans': [{'plan_index': pl.plan_index, 'plan_id': pl.plan_id,
                           'ok': pl.ok, 'rng_seed': pl.rng_seed,
                           'hypothesis': pl.hypothesis, 'strategy': pl.strategy,
                           'parse_reason': pl.parse_reason,
                           'disclosed_product': pl.disclosed_product,
                           'decoded_raw': pl.raw_text} for pl in plans],
                # The decoded plan and the EXACT serialized M input, stored separately.
                'm_inputs': m_inputs,
                'attempts': [{'attempt_index': at.attempt_index, 'status': at.status,
                              'plan_index': at.plan_index,
                              'product_slot_in_plan': at.product_slot_in_plan,
                              'plan_rng_seed': at.plan_rng_seed,
                              'product_rng_seed': at.product_rng_seed,
                              'product_raw': at.product_smiles_raw,
                              'product_canonical': at.product_canonical,
                              'parse_reason': at.parse_reason,
                              # ADDITIVE. `tokens` is the count of token IDS THE MODEL
                              # GENERATED (out[0][n_prompt:].shape[0]), NOT a re-encode of
                              # the decoded string -- the two differ and only the generated
                              # count answers throughput. ABSENT on shards produced before
                              # this revision; absent is not zero.
                              'tokens_generated': at.tokens,
                              'runtime_s': at.runtime,
                              'raw_text': at.raw_text} for at in attempts],
            })
        out = {'mode': 'M3_autonomous', 'decoder': 'inference.decode_chain',
               'timing_fields': {
                   'added_revision': 'per-attempt timing serialized from this revision onward',
                   'tokens_generated': ("count of token IDs THE MODEL GENERATED, "
                                        "out[0][n_prompt:].shape[0]. NOT a tokenizer re-encode "
                                        "of the decoded string -- the two differ and only the "
                                        "generated count answers the throughput question."),
                   'runtime_s': 'wall seconds for this attempt, model load EXCLUDED',
                   'absent_is_not_zero': ("these keys are ABSENT from every artifact produced "
                                          "before this revision. A reader must treat a missing "
                                          "key as NOT MEASURED, never as 0."),
                   'null_is_ambiguous': ("inference.py populates Attempt with "
                                         "`tokens=(gen.n_new_tokens or None)`, so a GENUINE "
                                         "zero-token completion is stored as null and is "
                                         "indistinguishable from a backend error. null means "
                                         "'no measurement OR zero', and the two cannot be "
                                         "separated from this field alone -- use `status` and "
                                         "`raw_text` to tell them apart. Reported rather than "
                                         "silently changed, because altering the existing "
                                         "population would not be additive."),
                   'derivable': 'attempts/s and tokens/s are now derivable per shard and per arm',
               },
               'n_queries': len(recs), 'shape': [a.n_plans, a.n_products],
               'budget_k': a.budget_k, 'allocation': 'round_robin_across_plans',
               'backfill_failed_plans': False,
               'decoding_profile': a.decoding,
               'decoding_fingerprint': decoding.fingerprint(),
               'parse_policy': _inf.POLICY_STRICT,
               'adapter_checkpoint_ids': ckpt_ids,
               'n_attempts_total': n_attempts, 'n_failed_plan_slots': n_failed,
               'max_new_tokens': decoding.max_new_tokens,
               'planner_max_new_tokens':
                   _inf.decoding_for_method(base_decoding,
                                            _inf.METHODS['M3-R']).max_new_tokens,
               'truncated_by_our_token_budget': _truncation_verdict(
                   n_plan_trunc, n_plan_trunc_bad, n_prod_trunc, n_prod_trunc_bad,
                   a.n_products, n_plans_total, n_examinable,
                   n_queries=len(recs), parse_policy=_inf.POLICY_STRICT,
                   n_scheduled=n_attempts),
               'rows': rows}
    else:
        task = tasks[0]
        # The METHOD, not the task. M0-Y and M0-HSY run tasks M1 and M2 on the frozen
        # backbone, so keying the spec on the task would select the adapter-bearing M1/M2
        # methods and the loaded-adapter guard would (correctly) refuse. Naming the method
        # is also what keeps the per-TASK budget attached: M0-HSY runs task M2 and
        # resolves to 384, where M0-Y resolves to 192.
        spec = _inf.METHODS[getattr(a, 'method', None) or task]
        decoding = _inf.decoding_for_method(base_decoding, spec)
        rows = []
        n_trunc = n_trunc_bad = n_att = 0
        # Opened before the loop so a failure to open is raised BEFORE a GPU-hour is spent,
        # not at the first query's end.
        _flush_path = os.path.join(a.run_dir, 'queries_partial.jsonl')
        _flush_fh = open(_flush_path, 'w')
        for i, r in enumerate(recs):
            q = _query(i, r)
            attempts = _inf.decode_direct(backend, q, spec, renderer=renderer,
                                          decoding=decoding, budget=a.k,
                                          root_seed=a.root_seed, condition_id='gate')
            n_att += len(attempts)
            tr = [at for at in attempts if getattr(at, 'hit_token_limit', False)]
            n_trunc += len(tr)
            n_trunc_bad += sum(1 for at in tr if at.status != _inf.ST_OK)
            # The RENDERED PROMPT's hash, from the SAME renderer instance decode_direct
            # just used -- not a second render for the gate. A parallel renderer written
            # for a gate is the two-chains defect this module's own docstring warns about,
            # with the gate's copy being the one nobody runs in anger. This is the
            # pre/post-migration equality invariant: the output depends on the decode, but
            # the prompt is what a namespace rewrite could silently change, and it is
            # deterministic.
            _ptxt = renderer.render(r, spec.task)
            rows.append({'query_id': q.query_id, 'pair_uid': r.pair_uid,
                         # THE PROMPT TEXT, not only its hash. A hash proves two runs saw the
                         # same prompt and cannot say WHAT was asked -- and M0-Y's 0/46 was
                         # diagnosed from file timestamps for exactly that reason. BIU then
                         # measured the frozen model emitting 0 product tags in 20/20 attempts
                         # from a prompt that DOES carry the contract, which revises the
                         # missing-contract-line explanation; that question is only answerable
                         # because the scored path stored the text. Per QUERY, not per attempt:
                         # assert_prompt_stable_across_attempts enforces one prompt per
                         # (query, condition), so per-attempt would be the same string repeated.
                         'prompt': _ptxt,
                         'prompt_sha256': hashlib.sha256(
                             _ptxt.encode('utf-8')).hexdigest(),
                         'prompt_chars': len(_ptxt),
                         'attempts': [{'attempt_index': at.attempt_index,
                                       'status': at.status,
                                       'hit_token_limit': bool(
                                           getattr(at, 'hit_token_limit', False)),
                                       'product_raw': at.product_smiles_raw,
                                       'product_canonical': at.product_canonical,
                                       'parse_reason': at.parse_reason,
                                       # ADDITIVE, see the note in the artifact's
                                       # `timing_fields` block. Generated-token count, not
                                       # a re-encode; absent on earlier shards.
                                       'tokens_generated': at.tokens,
                                       'runtime_s': at.runtime,
                                       'raw_text': at.raw_text} for at in attempts]})
            # FLUSH THIS QUERY NOW. The final artifact is written only after the whole
            # shard, so a preemption mid-shard loses every completed attempt: 35 minutes
            # and 0 rows on B, because nothing existed on disk until the end. This bounds
            # the loss at ONE QUERY.
            #
            # A WRITE-TIME change only: when bytes reach disk, never what was generated.
            # The row written here is the SAME dict appended to `rows`, so the partial file
            # cannot disagree with the artifact about content -- a second serialisation
            # would be a second source of truth.
            #
            # COMPLETION IS NOT FILE EXISTENCE. This file is present and short for the whole
            # shard; `infer_<TASK>.json` is written last and is the only completion marker.
            # A resume keyed on this file existing would read 19 flushed queries as a
            # finished 32 -- which is tonight's --out defect again, with the file present
            # rather than absent.
            if _flush_fh is not None:
                _flush_fh.write(json.dumps(rows[-1], sort_keys=True) + '\n')
                _flush_fh.flush()
                os.fsync(_flush_fh.fileno())   # flush() alone leaves it in the page cache,
                                               # which a preemption discards with the host
        if _flush_fh is not None:
            _flush_fh.close()
        # M3-R run alone is the PREFLIGHT: it is read before any 5x10 is spent.
        # Run alone, M3-R IS the planner preflight: its truncations are counted as plans,
        # because in the chain each one would spend n_products slots.
        planner = task == 'M3-R'
        out = {'mode': task, 'decoder': 'inference.decode_direct', 'n_queries': len(recs),
               'timing_fields': {
                   'added_revision': 'per-attempt timing serialized from this revision onward',
                   'tokens_generated': ("count of token IDs THE MODEL GENERATED, "
                                        "out[0][n_prompt:].shape[0]. NOT a tokenizer re-encode "
                                        "of the decoded string -- the two differ and only the "
                                        "generated count answers the throughput question."),
                   'runtime_s': 'wall seconds for this attempt, model load EXCLUDED',
                   'absent_is_not_zero': ("these keys are ABSENT from every artifact produced "
                                          "before this revision. A reader must treat a missing "
                                          "key as NOT MEASURED, never as 0."),
                   'null_is_ambiguous': ("inference.py populates Attempt with "
                                         "`tokens=(gen.n_new_tokens or None)`, so a GENUINE "
                                         "zero-token completion is stored as null and is "
                                         "indistinguishable from a backend error. null means "
                                         "'no measurement OR zero', and the two cannot be "
                                         "separated from this field alone -- use `status` and "
                                         "`raw_text` to tell them apart. Reported rather than "
                                         "silently changed, because altering the existing "
                                         "population would not be additive."),
                   'derivable': 'attempts/s and tokens/s are now derivable per shard and per arm',
               },
               # Shards generated before and after this change differ in WHEN bytes reached
               # disk. Not a scientific difference, but an artifact that cannot say how it was
               # written invites the wrong reconstruction later -- the M0-Y prompt-version
               # lesson, where provenance had to be recovered from file timestamps.
               'partial_flush': {'granularity': 'per_query',
                                 'path': os.path.basename(_flush_path),
                                 'completion_marker': 'this artifact file, written last',
                                 'note': 'queries_partial.jsonl is PRESENT AND SHORT for the '
                                         'whole shard; its existence is not completeness. '
                                         'Resume on outstanding query_ids, never on the file '
                                         'being there.'},
               'max_new_tokens': decoding.max_new_tokens,
               'max_new_tokens_reason': spec.max_new_tokens_reason,
               'truncated_by_our_token_budget': _truncation_verdict(
                   n_trunc if planner else 0, n_trunc_bad if planner else 0,
                   0 if planner else n_trunc, 0 if planner else n_trunc_bad,
                   a.n_products if planner else 0,
                   n_att if planner else 0, 0 if planner else n_att,
                   n_queries=len(recs), parse_policy=_inf.POLICY_STRICT,
                   n_scheduled=n_att, has_planning_stage=planner),
               'budget_k': a.k,
               'budget_declaration': getattr(a, '_budget_declared', None),
               'decoding_profile': a.decoding,
               'decoding_fingerprint': decoding.fingerprint(),
               'adapter_checkpoint_ids': ckpt_ids, 'rows': rows}
    out['backbone_evidence'] = {k: ev[k] for k in ('target_modules', 'trainable',
                                                   'activation_checkpointing',
                                                   'dtype_requested', 'dtype_realized',
                                                   'dtype_request_honoured',
                                                   'dtype_realized_counts')
                                if k in ev}
    # Provenance the FLAG alone does not leave behind. --frozen stops a fresh adapter from
    # being attached, but without these keys the artifact cannot distinguish a deliberate
    # frozen M0 run from an adapter run -- which is the exact distinction the flag exists
    # to make. A fix living only in the code path is the shape this repo keeps finding.
    out['method_id'] = getattr(a, 'method', None) or '_'.join(tasks)
    out['frozen_backbone'] = bool(getattr(a, 'frozen', False))
    out['adapters_attached'] = list(adapters)
    out['resolved_max_new_tokens'] = decoding.max_new_tokens
    out['n_trainable_tensors'] = ev.get('trainable', {}).get('n_trainable_tensors')
    if out['frozen_backbone']:
        assert not adapters, 'frozen run has adapters attached: %r' % (adapters,)
        assert out['n_trainable_tensors'] in (0, None), out['n_trainable_tensors']
        out['frozen_evidence'] = (
            'no adapter attached and %s trainable tensors. NOT relying on a fresh LoRA '
            'being the identity by virtue of its B=0 init -- that is a property of PEFT\'s '
            'default, not of our intent.' % out['n_trainable_tensors'])
    out['absent_fields'] = absent_field_stamp(_query_objs if _query_objs is not None
                                              else recs,
                                              getattr(a, 'scoring_only', None))
    return dump(out, os.path.join(a.run_dir, 'infer_%s.json' % '_'.join(tasks)))


# ---------------------------------------------------------------------------------
# The single configuration path (configs/covf_dev_smoke.json, dispatched by bin/sars)
# ---------------------------------------------------------------------------------

def shared_episodes(recs: List[Record], tasks: Sequence[str], n_episodes: int,
                    seed: int) -> List[Record]:
    """The SAME episodes for every arm, chosen without reference to any one task.

    A reduced panel that all four arms share is a valid comparison; a larger panel that
    only some arms complete is not. So the cap is applied to EPISODES, and an episode is
    kept only if it is eligible for every task in ``tasks`` -- otherwise M1 (which needs
    only a product) would train on episodes M2 (which needs hypothesis, strategy and
    product) had to skip, and the four arms would not be running the same experiment.

    Selection is a deterministic shuffle of the sorted episode ids under ``seed``, so
    every arm and every rerun picks the identical set, and it does not depend on the
    order the panel happens to be written in.
    """
    import random
    need = set()
    for t in tasks:
        need.update(TASK_SPECS[t][0])
        need.update(TASK_SPECS[t][1])
    by_ep: Dict[str, List[Record]] = {}
    for r in recs:
        if all(r.get_field(f) is not None for f in need):
            by_ep.setdefault(r.episode_uid or (r.pair_uid or ''), []).append(r)
    eps = sorted(by_ep)
    random.Random(seed).shuffle(eps)
    keep = eps if n_episodes <= 0 else eps[:n_episodes]
    print('[episodes] %d episodes eligible for all of %s; keeping %d (%d rows)'
          % (len(eps), ','.join(tasks), len(keep),
             sum(len(by_ep[e]) for e in keep)))
    return [r for e in keep for r in by_ep[e]]


def target_repetition(recs: List[Record], task: str, pocket_mode: str) -> dict:
    """How many RAW ROWS each distinct target answers -- the axis M3-R is worst on.

    M3-R's fanout reads 98.6% single-answer, which looks ideal, and is the wrong axis:
    its rows-per-distinct-target is p50 5 / p90 18 / p99 42 / max 106, and hundreds of
    its rationales each answer ten or more rows. A plan loss that looks healthy can be
    fitting one string. Reported beside every result so the fanout number cannot stand
    in for it.
    """
    from .tasks import render_completion
    counts: Dict[str, int] = {}
    for r in recs:
        try:
            text, _spans = render_completion(r, task)
        except Exception:
            continue
        counts[text] = counts.get(text, 0) + 1
    vals = sorted(counts.values())
    if not vals:
        return {'n_distinct_targets': 0}

    def pct(q):
        return vals[min(len(vals) - 1, int(q * (len(vals) - 1)))]

    return {'n_distinct_targets': len(vals), 'n_rows': sum(vals),
            'rows_per_target_p50': pct(0.5), 'rows_per_target_p90': pct(0.9),
            'rows_per_target_p99': pct(0.99), 'rows_per_target_max': vals[-1],
            'n_targets_answering_10_or_more': sum(1 for v in vals if v >= 10),
            'frac_rows_on_targets_answering_10_or_more':
                sum(v for v in vals if v >= 10) / sum(vals)}


def matched_exposure_report(recs: List[Record], consumed_ids: Sequence[str], task: str,
                            pocket_mode: str, sampler) -> dict:
    """What the sampler ACTUALLY presented, so a sampler comparison is about selection.

    The previous comparison ran 221 grouped units against 927 row-uniform rows at the same
    accumulation, which is **six optimizer steps against twenty-eight** -- a comparison of
    step counts wearing a sampler's name. Matching steps, accumulation and the LR schedule
    makes selection the only difference, and this report is what proves the match held
    rather than asserting it.

    A consequence worth stating rather than hiding: at equal steps the grouped sampler
    cycles its 221 groups about four times while row-uniform covers its 927 rows about
    once. That is not an imbalance to correct -- it IS the comparison. Equal gradient
    budget, different selection. What would be an imbalance is equal epochs, which is what
    gives unequal steps.
    """
    from .sampling import prompt_group_key
    from .trainer import example_id
    # Consumed ids carry the ROW index, so the same record at two rows is two examples --
    # which is the point: row-uniform presenting one reference six times is exactly the
    # imbalance being measured, and keying on the record alone would erase it.
    by_id = {example_id(r, task, i): r for i, r in enumerate(recs)}
    presented = [by_id[i] for i in consumed_ids if i in by_id]
    # SIX AND SEVEN: normalized HYPOTHESIS and STRATEGY text as consumption units.
    #
    # Rows, prompts, plans, products and papers were the five units, and none of them
    # answers "how much distinct reasoning has the model been shown". They cannot: measured
    # on the scoped panel, 1,196 distinct hypothesis texts carry 9,271 rows at a mean of
    # 7.75 presentations and a MAX OF 106, while the prompt-plan key sees 2,346 keys at a
    # mean of 3.95 -- so a plan count reports roughly half the reasoning repetition. 440 of
    # those texts appear under MORE THAN ONE PARENT (max 24), which no prompt-keyed unit can
    # see at all.
    #
    # Normalization is the SAME rule the text_cap key uses -- casefold, collapse whitespace,
    # strip -- and the two must not drift, or a consumption report and the cap that acts on
    # it would be counting different things.
    from .trainer import reasoning_text_key as _rtk
    prods, groups, seen = set(), set(), {}
    hyps, strats = set(), set()
    for r in presented:
        cp = canonical_product(r.product) if r.product else None
        if cp:
            prods.add(cp)
        groups.add(prompt_group_key(r, task, pocket_mode, TEMPLATE_VERSION))
        kh = _rtk(r, 'hypothesis')
        if kh is not None:
            hyps.add(kh)
        ks = _rtk(r, 'strategy')
        if ks is not None:
            strats.add(ks)
    for i in consumed_ids:
        seen[i] = seen.get(i, 0) + 1
    all_groups = {prompt_group_key(r, task, pocket_mode, TEMPLATE_VERSION) for r in recs}
    all_prods = {canonical_product(r.product) for r in recs if r.product}
    all_hyps = {k for k in (_rtk(r, 'hypothesis') for r in recs) if k is not None}
    all_strats = {k for k in (_rtk(r, 'strategy') for r in recs) if k is not None}
    counts = sorted(seen.values())
    return {
        'n_examples_presented': len(presented),
        'n_distinct_examples': len(seen),
        'n_distinct_products_presented': len(prods),
        'n_distinct_products_available': len(all_prods),
        'product_coverage': (len(prods) / len(all_prods)) if all_prods else None,
        'n_distinct_hypotheses_presented': len(hyps),
        'n_distinct_hypotheses_available': len(all_hyps),
        'hypothesis_coverage': (len(hyps) / len(all_hyps)) if all_hyps else None,
        'n_distinct_strategies_presented': len(strats),
        'n_distinct_strategies_available': len(all_strats),
        'strategy_coverage': (len(strats) / len(all_strats)) if all_strats else None,
        'reasoning_text_normalization': 'casefold + collapse whitespace + strip (same rule '
                                        'as trainer.reasoning_text_key, deliberately shared '
                                        'so a count and the cap acting on it cannot drift)',
        'n_prompt_groups_touched': len(groups),
        'n_prompt_groups_available': len(all_groups),
        'prompt_coverage': (len(groups) / len(all_groups)) if all_groups else None,
        'exposures_per_distinct_example': {
            'min': counts[0] if counts else None,
            'p50': counts[len(counts) // 2] if counts else None,
            'max': counts[-1] if counts else None},
        'rotation_buckets_drawn': (len(sampler.realized_exposures())
                                   if sampler is not None else
                                   'not_applicable: row_uniform draws rows directly and '
                                   'has no rotation buckets'),
    }


def derive_connectivity_exclusions(recs: List[Record], policy: str = 'product_disconnected',
                                   connectivity_json: str = CONNECTIVITY_JSON) -> dict:
    """Apply the data owner's connectivity lists. Do NOT re-derive the classification.

    Two deliberate choices, both theirs and both adopted after checking:

    **Exclude on the PRODUCT, flag the PARENT.** The product is the supervision target, so
    a disconnected product trains the model to emit exactly what `accept_generated` always
    rejects -- those rows actively train the failure mode. The parent is an input the model
    is handed; `accept_generated` is a generation-side rule, and applying it to an input
    over-extends it. Their decisive case is `doc_16427`: a salt parent with ten clean
    references, which a naive "disconnected -> exclude" rule would have dropped for an
    input property. Excluding on both sides would cost ~287 of 4,610 rows (6.2%) to buy
    nothing.

    **The salt/defect split comes from their fragment vocabulary, not from a size
    threshold.** My own first version keyed on "second-largest fragment <= 6 heavy atoms"
    and agreed with their list on membership for all 148 rows while disagreeing on the
    LABEL for 31 of them -- calling 7-heavy-atom counterions beside 40-atom drugs
    "multi-fragment defects". That is the same error, in the same direction, as the one
    they had already found and fixed in their own classifier (8 formate solvates called
    defects because RDKit's SaltRemover ships 15 definitions and formic acid is not one).
    An arbitrary size cutoff cannot tell a published counterion from a broken extraction;
    only the vocabulary can. So the classification is consumed, never recomputed.

    `derived_connectivity_membership_crosscheck` keeps the part of my implementation that
    was worth having: an independent check that the same ROWS are selected.
    """
    import json as _json
    import os as _os
    doc = _json.load(open(connectivity_json)) if _os.path.exists(connectivity_json) else None
    if doc is None:
        raise ConfigError(
            'connectivity lists not found at %s. The classification is the data owner\'s '
            'and is consumed, not re-derived -- a second implementation of their policy is '
            'the convergent-error case we already paid for.' % connectivity_json)
    excl = {r['pair_uid']: r for r in doc['excluded_pair_uids_product_disconnected']}
    flagged = {r['pair_uid'] for r in doc['flagged_pair_uids_parent_disconnected']}
    hit, flag_hit, reasons = [], [], {}
    for r in recs:
        uid = getattr(r, 'query_id', None) or r.pair_uid
        if uid in excl:
            reason = excl[uid].get('reason')
            reasons[reason] = reasons.get(reason, 0) + 1
            hit.append({'pair_uid': uid, 'paper_id': r.paper_id, 'reason': reason})
        if uid in flagged:
            flag_hit.append(uid)
    # The reason vocabulary is the data owner's and it has already changed once, from
    # {salt_or_counterion, multiple_substantive_fragments} to {formulation_artifact,
    # extraction_or_encoding_error}. Read with .get() defaults, that change turned a
    # correct breakdown into "115 excluded, 0 salt, 0 defect" -- membership still right,
    # both named counts silently zero, and a zero reads as a measured fact. So the mapping
    # is explicit and an UNKNOWN reason raises rather than defaulting.
    SALT_REASONS = ('salt_or_counterion', 'formulation_artifact')
    DEFECT_REASONS = ('multiple_substantive_fragments', 'extraction_or_encoding_error')
    unknown = set(reasons) - set(SALT_REASONS) - set(DEFECT_REASONS) - {'unparseable'}
    if unknown:
        raise ConfigError(
            'unknown connectivity reason value(s) %s in %s. Defaulting them to zero would '
            'report a breakdown that reads as measured and is a vocabulary mismatch -- '
            'which is what happened when the vocabulary last changed. Map them here, or '
            'ask the data owner which bucket they belong to.' % (sorted(unknown),
                                                                 connectivity_json))
    salt = sum(reasons.get(k, 0) for k in SALT_REASONS)
    defect = sum(reasons.get(k, 0) for k in DEFECT_REASONS)
    return {
        'policy': policy,
        'source': connectivity_json,
        'classification_owner': 'data-owner (consumed, not recomputed)',
        'side': 'product only -- the parent is FLAGGED, not excluded',
        'n_records_in': len(recs),
        'n_excluded': len(hit), 'n_kept': len(recs) - len(hit),
        'excluded_salt_containing': salt,
        # Printed even at zero: "N excluded" alone does not say whether the pipeline is
        # dropping published salts or losing molecules, and those call for opposite
        # responses.
        'excluded_multiple_substantive_fragments': defect,
        # Verbatim, so the named buckets above can always be checked against the source
        # vocabulary rather than trusted.
        'reason_counts': reasons,
        'reason_vocabulary_seen': sorted(reasons),
        'n_parent_disconnected_FLAGGED_not_excluded': len(flag_hit),
        'parent_policy_note': ('parents are flagged and kept: accept_generated is a '
                               'generation-side rule and salt parents occur throughout '
                               'the published literature'),
        'desalting': 'none -- no desalting, no repair, no regeneration, by contract',
        'excluded_query_ids': [h['pair_uid'] for h in hit],
        'excluded_detail': hit[:200],
    }


def derived_connectivity_membership_crosscheck(recs: List[Record],
                                               connectivity_json: str = CONNECTIVITY_JSON) -> dict:
    """Independently select the same ROWS, to check their list against this panel.

    Membership only. The salt/defect LABEL is deliberately not reproduced here -- a size
    threshold cannot distinguish a published counterion from a broken extraction, which is
    exactly how my first attempt mislabelled 31 rows the vocabulary gets right.
    """
    import json as _json
    from rdkit import Chem
    theirs = {r['pair_uid'] for r in _json.load(open(connectivity_json))
              ['excluded_pair_uids_product_disconnected']}
    mine = set()
    for r in recs:
        if not r.product:
            continue
        m = Chem.MolFromSmiles(r.product)
        if m is None or len(Chem.GetMolFrags(m)) > 1:
            mine.add(getattr(r, 'query_id', None) or r.pair_uid)
    panel_theirs = theirs & {getattr(r, 'query_id', None) or r.pair_uid for r in recs}
    return {'n_mine': len(mine), 'n_theirs_on_this_panel': len(panel_theirs),
            'agree': sorted(mine) == sorted(panel_theirs),
            'only_mine': sorted(mine - panel_theirs)[:20],
            'only_theirs': sorted(panel_theirs - mine)[:20],
            'checks': 'MEMBERSHIP ONLY -- the salt/defect label is theirs, not recomputed'}


def verify_projection(projection_path: str, source_path: str) -> dict:
    """Check a projection against its source HERE, in the consumer, not in the publisher.

    The publisher's staleness test compares two fresh computations and a mutated source; it
    never reads the published file, so it verifies that the stamp mechanism responds to
    content and would pass unchanged if the shipped artifact were stale. That is a property
    asserted where the STATE is what matters -- the inverse of the usual shape here.

    Two states, deliberately not one boolean. A stale `source_sha256` with identical
    renderable inputs means the source was regenerated for reasons that do not touch what a
    renderer reads; the projection is USABLE and its provenance is wrong. A renderable-field
    difference means it is not usable at all. Collapsing those into `stale: True` would
    either block a sound run or wave through an unsound one, and which of those it did
    would depend on how the reader felt about the word.
    """
    import json as _json
    proj = _json.load(open(projection_path))
    src = _json.load(open(source_path))
    src_q = src['queries'] if isinstance(src, dict) and 'queries' in src else src
    by_src = {q['query_id']: q for q in src_q}
    fields = proj['renderable_fields']
    mismatch, missing = [], []
    for q in proj['queries']:
        qid = q['join_keys']['query_id']
        s = by_src.get(qid)
        if s is None:
            missing.append(qid)
            continue
        for f in fields:
            if q['inputs'].get(f) != s.get(f):
                mismatch.append({'query_id': qid, 'field': f})
    # RE-DERIVE through the producer, never reimplement its hash. The producer stamps
    # `json.dumps(dev, sort_keys=True)` -- sorted keys, default separators, NOT the file's
    # bytes. Hashing the raw bytes gives a different quantity that the stamp never claimed,
    # and reading the difference as staleness is a conclusion about someone else's artifact
    # drawn from my own convention. Two owners reached that false conclusion independently
    # today, which is what a reimplemented hash is for.
    try:
        from .data import panels as _panels
        _v = _panels.verify_source_stamp(src, proj)
        # Take THEIR verdict, not a comparison of my own over their numbers. Re-deriving
        # the comparison is the same mistake one level up from re-deriving the hash: the
        # key name I guessed first ('expected') does not exist, and only the three-state
        # design stopped that from reading as a mismatch instead of as uncheckable.
        got = _v['expected_source_sha256']
        stamp_fresh = _v['fresh']
        convention = _v['convention']
        _producer_verdict = _v
    except AttributeError:
        # Older panels without the consumer entry point: fall back to the producer's
        # builder, which uses the same single implementation. Still never our own hash.
        got = _panels.dev_query_inputs(src)['source_sha256']
        stamp_fresh = (got == proj.get('source_sha256'))
        convention = 'producer: panels.dev_query_inputs (verify_source_stamp absent)'
        _producer_verdict = None
    except Exception as exc:                       # noqa: BLE001 - reported, never silent
        got = None
        stamp_fresh = None
        convention = 'UNAVAILABLE: %s' % exc
        _producer_verdict = None
    # A bare failure here must not read as a mismatch: unknown is not unequal.
    stamp_ok = stamp_fresh
    usable = not mismatch and not missing
    return {
        'projection': projection_path, 'source': source_path,
        'n_projection': len(proj['queries']), 'n_source': len(src_q),
        'renderable_fields': fields,
        'source_stamp_matches': stamp_ok,       # None = could not check, not a mismatch
        'source_sha256_stamped': proj.get('source_sha256'),
        'source_sha256_rederived': got,
        'stamp_convention': convention,
        'producer_verdict': _producer_verdict,
        'renderable_inputs_identical': usable,
        'renderable_mismatches': mismatch, 'query_ids_absent_from_source': missing,
        'USABLE': usable,
        'verdict': ('NOT_USABLE_INPUTS_DIFFER' if not usable else
                    'OK' if stamp_ok is True else
                    'USABLE_STAMP_UNCHECKABLE' if stamp_ok is None else
                    'USABLE_PROVENANCE_STALE'),
        'verdict_note': (
            'OK: stamp and inputs both agree. '
            'USABLE_PROVENANCE_STALE: the source was regenerated without changing any '
            'field a renderer reads, so this projection still renders the right prompts '
            'and its source_sha256 names a file that no longer exists in that form -- '
            'proceed, and fix the stamp. '
            'USABLE_STAMP_UNCHECKABLE: the producer\'s stamp function could not be '
            'called, so the provenance is UNKNOWN rather than wrong -- see '
            'stamp_convention. '
            'NOT_USABLE_INPUTS_DIFFER: a renderable field or a query_id moved; rebuild '
            'before running anything.'),
    }


#: Where a field the manifest carries as null actually lives. Keyed by the field, not by the
#: panel, because the next panel to omit something will omit it for the same reason.
ABSENT_FIELD_SOURCES = {
    'paper_id': ('E1Dev_scoring_only.json', 'query_id'),
}


#: Columns a run's artifacts do NOT carry, and why. Keyed by the commit that introduced the
#: column, because "absent" is only meaningful against a tree that was supposed to have it.
ABSENT_COLUMN_REASONS = {
    'hit_token_limit': ('fe8e1d2', 'per-arm truncation exposure/cost/share block'),
    'prompt_sha256': ('00cd469', 'per-row rendered-prompt hash'),
}


def stamp_absent_columns(run_dir: str, columns, tree_description: str) -> dict:
    """Declare in the ARTIFACTS that a column is absent because the tree predates it.

    Stage 1 runs on A100-B's pre-migration snapshot, which is a complete and self-consistent
    tree that simply predates these columns. Its gates do not read them, so this is missing
    enrichment rather than a wrong number -- but a reader comparing stage 1 and stage 2 side
    by side in a month cannot tell a column that was never emitted from one measured as
    zero.

    **An absence that reads as a measurement** is this project's standing failure mode in
    its reporting form, and the remedy is the same one the three-denominator work used: say
    it where the number would have been, not in a message to a colleague. A note in a chat
    log is not attached to the artifact a future reader opens.
    """
    import json as _json
    import os as _os
    present = sorted(set(columns) & set(ABSENT_COLUMN_REASONS))
    unknown = sorted(set(columns) - set(ABSENT_COLUMN_REASONS))
    if unknown:
        raise ConfigError('no recorded reason for absent column(s) %s -- declaring an '
                          'absence without saying what should have filled it is the '
                          'absence this function exists to prevent' % unknown)
    out = {
        'absent_columns': {c: {'introduced_by_commit': ABSENT_COLUMN_REASONS[c][0],
                               'what_it_would_have_held': ABSENT_COLUMN_REASONS[c][1],
                               'absent_because': 'the executing tree predates the commit',
                               'is_not': 'a measured zero'}
                           for c in present},
        'executing_tree': tree_description,
        'read_this_before_comparing': (
            'these columns are MISSING, not zero. A side-by-side with a later run will show '
            'them populated there and absent here; that is a tree difference, not a '
            'behavioural one. The gates in this run do not read them, so no verdict here '
            'depends on them.'),
    }
    path = _os.path.join(run_dir, 'ABSENT_COLUMNS.json')
    with open(path, 'w') as fh:
        _json.dump(out, fh, indent=1, sort_keys=True)
    return {'path': path, 'n_declared': len(present)}


def absent_field_stamp(queries, scoring_only_path=None) -> dict:
    """Say WHY a field is null, for every field this manifest carries as null throughout.

    A manifest is immutable evidence, so it has to explain itself at the time it is
    written. ``paper_id: null`` across every row of a run is indistinguishable, to any
    later reader, from a field that was dropped by accident or by a bug -- and the
    difference matters most precisely when someone is auditing whether an identifier could
    have reached the model. **An absence with no note is indistinguishable from an
    omission.**

    So this records three things per absent field: that it is absent by design, where the
    value actually lives, and -- the part a stopgap would leave out -- **whether THIS
    manifest joined it**. A manifest written before the join still has to explain itself;
    one written after should say that it joined, rather than leaving a reader to infer
    which era produced it from the file's date.

    Only fields null on EVERY query are reported. A field null on some rows and not others
    is a data question, not a provenance one, and saying 'absent by design' about it would
    be the defaulted return wearing a new costume.
    """
    stamp: dict = {}
    if not queries:
        return stamp
    for field, (src, key) in ABSENT_FIELD_SOURCES.items():
        vals = [getattr(q, field, None) for q in queries]
        if any(v is not None for v in vals):
            continue                    # present somewhere: not an absence to explain
        joined = bool(scoring_only_path)
        stamp[field] = {
            'present_on_any_row': False,
            'n_rows': len(vals),
            'absent_by_design': True,
            'reason': ('the input artifact does not carry %s at any level, so no reader '
                       'can descend into it. This is the structural form of the '
                       'paper-identity guarantee, not an extraction failure.' % field),
            'value_lives_in': src,
            'joinable_on': key,
            'this_manifest_joined_it': joined,
            'joined_from': scoring_only_path if joined else None,
        }
    return stamp


#: ``e1dev_to_jsonl`` was here. It flattened the supplied nested panel into the JSONL that
#: ``load_queries`` used to require. The inference owner has since taught the loader the
#: nested shape, so the helper is not merely redundant -- it is HARMFUL: it lifted
#: ``join_keys`` into the row, which is exactly the flattening that moved the paper_id
#: guarantee from structural to behavioural. Keeping it as dead code would leave a path that
#: silently undoes the fix the moment someone reaches for it again. Measured on the native
#: loader: a ``paper_id`` planted in ``join_keys`` yields ``Query.paper_id is None``, so the
#: compartment is sealed and nothing needs reshaping.

def op_select_dryrun(a):
    """Prove fit/monitor disjointness against the examples THIS RUN WILL CONSUME.

    Not against the manifest. A manifest check proves a property of a file; the question
    the launcher has to answer is whether *this* invocation, with *these* flags, will put
    a monitor paper into an optimizer step. Those differ whenever a flag changes the
    population -- which is exactly the class of defect that produced the v1 default.

    The selection comes from ``resolve_training_selection``, the same function
    ``op_train`` calls, and the consumed ids come from walking the real sampler. No
    adapter is built and no CUDA is touched: this runs BEFORE resource allocation, so a
    refusal costs nothing.

    Verdict is PASS only when every arm's consumed papers are disjoint from the monitor
    set. ``GATE_not_examinable`` is set when something could not be checked at all --
    unmeasured is not the same as clean, and neither is ever inferred from an exit code.
    """
    out = {'GATE': 'FAIL', 'GATE_not_examinable': True, 'GATE_metric': 'monitor_overlap',
           'records': a.records, 'monitor': getattr(a, 'monitor', None),
           'arms': list(a.arms or COMPLETE_TASKS), 'max_episodes': a.max_episodes,
           'seed': a.seed, 'sampler': a.sampler}
    if not getattr(a, 'monitor', None):
        out['reason'] = ('--monitor is required: without the monitor panel there is '
                         'nothing to be disjoint FROM, and a run that cannot check '
                         'overlap must not report that it found none')
        return dump(out, a.out or 'LAUNCHER_SELECTION_PROOF.json')

    monitor = load_records(a.monitor)
    mon_papers = {r.paper_id for r in monitor if getattr(r, 'paper_id', None)}
    if not mon_papers:
        out['reason'] = ('the monitor panel yielded zero paper ids, so an empty '
                         'intersection would be vacuous. A scan that finds nothing to '
                         'compare has not shown the sets are disjoint.')
        return dump(out, a.out or 'LAUNCHER_SELECTION_PROOF.json')
    out['monitor_papers'] = len(mon_papers)
    out['monitor_rows'] = len(monitor)

    recs, eligible, conn, arms = resolve_training_selection(a)
    out['fit_rows_after_exclusion'] = len(recs)
    out['eligible_rows'] = len(eligible)
    out['connectivity_excluded'] = (conn or {}).get('n_excluded')

    per_arm, bad, vacuous = {}, {}, []
    for task in arms:
        sampler = GroupedSampler(eligible, [task], a.pocket_mode, a.seed, TEMPLATE_VERSION)
        papers, n, unresolved = set(), 0, 0
        for g in sampler.epoch_order():
            # ONE draw per group. The first version called sample() three times here,
            # which advances the rotation cursor three times and silently samples a
            # different stream than training does -- a preflight measuring a schedule
            # the run will never take.
            row_idx, _plan = sampler.sample(g)
            n += 1
            pid = getattr(eligible[row_idx], 'paper_id', None)
            if pid is None:
                unresolved += 1
            else:
                papers.add(pid)
        hit = papers & mon_papers
        per_arm[task] = {'presentations': n, 'distinct_papers': len(papers),
                         'rows_with_no_paper_id': unresolved,
                         'monitor_papers_consumed': sorted(hit)}
        # AN EMPTY INTERSECTION IS ONLY EVIDENCE IF SOMETHING WAS COLLECTED.
        # The first version of this op read paper_id off the sampler's return value --
        # which is a row INDEX, not a record -- so every arm reported distinct_papers=0
        # and the gate returned PASS. It passed because it had measured nothing, which
        # is the failure this whole gate exists to prevent, reproduced inside the gate.
        if not papers or unresolved:
            vacuous.append('%s: %d distinct papers over %d presentations, %d rows with '
                           'no paper_id' % (task, len(papers), n, unresolved))
        if hit:
            bad[task] = sorted(hit)
    out['per_arm'] = per_arm
    if vacuous:
        out['GATE'] = 'FAIL'
        out['GATE_not_examinable'] = True
        out['reason'] = ('the consumed selection yielded no usable paper ids, so an '
                         'empty intersection with the monitor set would be vacuous: %s'
                         % '; '.join(vacuous))
        return dump(out, a.out or 'LAUNCHER_SELECTION_PROOF.json')
    out['GATE_not_examinable'] = False
    if bad:
        out['GATE'] = 'FAIL'
        out['reason'] = ('monitor papers appear in the CONSUMED training selection: %r. '
                         'Fitting on them makes every early-stopping decision circular, '
                         'because the model would be selected on data it was fit to.'
                         % bad)
    else:
        out['GATE'] = 'PASS'
        out['reason'] = ('no monitor paper appears in any arm\'s consumed selection, '
                         'checked over %d papers across %d arms'
                         % (len(mon_papers), len(arms)))
    return dump(out, a.out or 'LAUNCHER_SELECTION_PROOF.json')


def resolve_training_selection(a):
    """The ONE selection path: panel -> connectivity exclusion -> shared episode draw.

    ``op_train`` and ``op_select_dryrun`` both call this, and that is the whole point.
    A launcher preflight that re-implemented eligibility would prove a property of its
    own copy: **a preflight that exercises a different code path than the run is not a
    preflight.** If this function is wrong, the dry run is wrong in exactly the same
    way the training is, which is the only kind of agreement worth having.

    Returns (records_after_exclusion, eligible_rows, connectivity_report, arms).
    """
    recs = load_records(a.records)
    # Every arm shares one set of episodes, picked for eligibility across ALL the arms
    # named in --arms (default: all four), never for this task alone.
    arms = list(a.arms or COMPLETE_TASKS)
    # THE DEFAULT OVER-CONSTRAINS EVERY TASK THAT NEEDS FEWER THAN ALL FIVE FIELDS, and whether
    # that COSTS anything is a property of the PANEL rather than of the task. shared_episodes keeps
    # a row only if every arm in `arms` can train on it, so defaulting to all four requires a
    # product AND a strategy. On the reasoning-complete core panel that removes nothing, which is
    # why every production arm and every LoRA arm was unaffected. On a panel carrying
    # partially-supervised rows it removed 11,601 of 18,945 and two thirds of the hypothesis pool,
    # and the run trained a third of its experiment under the full one's name.
    #
    # THE GUARD IS A REFUSAL, NOT A NEW DEFAULT. Changing the default would silently alter the
    # behaviour of every run that omits the flag, including the completed arms this campaign's
    # comparisons rest on. Refusing only when the default WOULD ACTUALLY DROP ROWS leaves every
    # such run byte-reproducible -- they lost nothing, so they cannot be affected -- while making
    # the damaging case impossible rather than merely differently defaulted.
    if not a.arms:
        _task_set = list(getattr(a, 'tasks', None) or COMPLETE_TASKS)
        _kept_default = shared_episodes(recs, list(COMPLETE_TASKS), 0, a.seed)
        _kept_tasks = shared_episodes(recs, _task_set, 0, a.seed)
        if len(_kept_tasks) > len(_kept_default):
            raise SystemExit(
                'REFUSING: --arms was not given, so it defaults to all four production arms '
                '(%s), which requires a product AND a strategy. On THIS panel that drops %d of '
                '%d rows that the task(s) you are training (%s) could use.\n'
                '  default (all four) keeps %d rows | %s keeps %d rows\n'
                'Pass --arms explicitly. For a partial-supervision task that is usually the task '
                'itself. A default must not choose the population.'
                % (','.join(COMPLETE_TASKS), len(_kept_tasks) - len(_kept_default),
                   len(recs), ','.join(_task_set), len(_kept_default),
                   ','.join(_task_set), len(_kept_tasks)))
    # Connectivity exclusion is derived from THIS panel and applied BEFORE the episode
    # draw, so the draw never has to be re-matched afterwards. Applying it after would
    # give each arm a different realized panel from the same seed.
    conn = None
    if getattr(a, 'exclude_disconnected', False):
        conn = derive_connectivity_exclusions(
            recs, connectivity_json=resolve_connectivity_json(
                getattr(a, 'connectivity_json', None), getattr(a, 'records', None)))
        drop = set(conn['excluded_query_ids'])
        recs = [r for r in recs
                if (getattr(r, 'query_id', None) or r.pair_uid) not in drop]
        # Read through CONNECTIVITY_REPORT_KEYS, not by spelling the names here. This line
        # held `excluded_multi_fragment_defect` and `excluded_unparseable` -- neither of
        # which `derive_connectivity_exclusions` has emitted since the vocabulary changed,
        # so stage 2 died on a KeyError at its first training call. I had fixed the
        # CONSUMPTION side to raise on an unmapped reason and left the REPORTING side
        # spelling the old names: one module, two vocabularies, which is the same defect I
        # had just finished reporting to the data owner about theirs.
        print('[connectivity] %d excluded (%s); %d kept. No desalting.'
              % (conn['n_excluded'],
                 ' / '.join('%d %s' % (conn[k], label)
                            for k, label in CONNECTIVITY_REPORT_KEYS),
                 conn['n_kept']))
    eligible = shared_episodes(recs, arms, a.max_episodes, a.seed)
    return recs, eligible, conn, arms


def _resolve_budget(a, eligible, task, sampler) -> dict:
    """Resolve the training horizon and the evaluation schedule, as ONE statement.

    Returned and written to the run directory BEFORE the model loads, so the horizon the
    optimizer, the scheduler and the stopper actually received is a published artifact
    rather than something a reviewer has to re-derive from a log.

    THE TWO DEFECTS THIS EXISTS TO MAKE IMPOSSIBLE TO SHIP AGAIN:

    1. ``--steps`` defaults to 20 and the epoch derivation required ``steps <= 0``, so the
       documented reference invocation resolved to a 20-step run. The parser now sets the
       derive sentinel whenever --epochs is given and --steps is not, with or without
       --config, and refuses a grouped run that specifies both horizons.
    2. ``EarlyStopConfig.max_epochs`` defaults to 3.0 and was never synchronized, so a
       5- or 10-epoch run stopped at epoch three on improving losses -- AND, because
       ``eval_epoch_fractions()`` is bounded by the same field, measured nothing past it.

    THE COVERAGE SAMPLERS ARE NOT A FIXED STEP COUNT PER EPOCH. Their rounds shrink, so an
    epoch-expressed ceiling does not convert to a constant number of steps. The ceiling is
    therefore derived from the RESOLVED STEP HORIZON and rounded UP, never from the epoch
    flag alone, and a run is bounded by max_steps in every case.
    """
    import math as _math
    from .early_stopping import EarlyStopConfig

    # THE SAMPLER'S OWN UNIT DECIDES THE EPOCH, and cap-1's unit is neither a prompt group nor a
    # row. Without this branch a cap-1 run fell through to `rows` and resolved 1,185 steps/epoch
    # against its actual 187 -- max_steps 5,925 instead of 935, a 6.3x budget on an arm whose whole
    # point is controlling exposure. The sampler was correct and the BUDGET was not, which is the
    # worse half: the stream would have been cap-1 and the schedule would have been someone else's.
    #
    # IT MUST BE TESTED BEFORE `sampler is not None`. A GroupedSampler is constructed regardless of
    # cfg.sampler, so the prompt-group branch shadows every later case whenever that object exists.
    if a.sampler == 'final_rotation':
        from .trainer import final_rotation
        per_epoch_units = len(final_rotation(eligible, task, seed=a.seed, epoch=0))
        unit_name = 'distinct_targets_or_product_prompts'
    elif a.sampler in ('reasoning_cap1', 'reasoning_cap2'):
        from .trainer import reasoning_cap1_order
        per_epoch_units = len(reasoning_cap1_order(eligible, task, seed=a.seed, epoch=0, cap=int(a.sampler[-1])))
        unit_name = ('distinct_reasoning_texts' if a.sampler == 'reasoning_cap1' else 'distinct_text_parent_draws_cap2')
    elif sampler is not None:
        per_epoch_units = len(sampler.groups)
        unit_name = 'prompt_groups'
    elif a.sampler == 'product_coverage':
        from .trainer import coverage_rounds
        _rounds = coverage_rounds(eligible, task, a.pocket_mode, TEMPLATE_VERSION,
                                  seed=a.seed)
        per_epoch_units = len(_rounds[0]) if _rounds else 0
        unit_name = 'coverage_round_0 (ROUNDS SHRINK: later rounds are smaller)'
    else:
        per_epoch_units = len(row_uniform_order(eligible, [task], a.seed))
        unit_name = 'rows'
    per_epoch_units = max(1, int(per_epoch_units))

    # CEIL per epoch, not floor over the whole run. Flooring 849*3/16 gives 159 and
    # silently drops the 1-example remainder of each epoch; the schedule is
    # 3 x ceil(849/16) = 162, and every one of the 2,547 presentations is trained on.
    steps_per_epoch = max(1, _math.ceil(per_epoch_units / float(a.accum)))

    if a.epochs and a.steps <= 0:
        max_steps = steps_per_epoch * int(a.epochs)
        source = 'derived_from_epochs'
    else:
        max_steps = int(a.steps)
        source = 'explicit_steps'
    resolved_epochs = round(max_steps / float(steps_per_epoch), 6)

    # The stopper ceiling must not bind before the authorized horizon. Rounded UP so a
    # fractional final epoch is still reachable, and never BELOW the 3.0 default, so no
    # existing run's stopping behaviour changes.
    stopper_max_epochs = float(max(3.0, _math.ceil(resolved_epochs)))

    es_probe = EarlyStopConfig()
    es_probe.max_epochs = stopper_max_epochs
    if getattr(a, 'eval_every', 0):
        pts = sorted(set(range(int(a.eval_every), max_steps + 1, int(a.eval_every)))
                     | {max_steps})
    else:
        pts = sorted({int(round(f * steps_per_epoch))
                      for f in es_probe.eval_epoch_fractions()
                      if 0 < int(round(f * steps_per_epoch)) <= max_steps})
    warm = max(1, int(round(float(a.warmup_frac) * max_steps))) if max_steps else 0
    return {
        'budget_source': source,
        'max_steps': max_steps,
        'optimizer_horizon_steps': max_steps,
        'scheduler_horizon_steps': max_steps,
        'steps_per_epoch': steps_per_epoch,
        'per_epoch_units': per_epoch_units,
        'per_epoch_unit_name': unit_name,
        'resolved_epochs': resolved_epochs,
        'epochs_flag': int(a.epochs or 0),
        'steps_flag': int(a.steps),
        'accum': int(a.accum),
        'sampler': a.sampler,
        'warmup_frac': float(a.warmup_frac),
        'lr_decay_steps': int(getattr(a, 'lr_decay_steps', 0) or 0),
        'lr_floor_frac': float(getattr(a, 'lr_floor_frac', 0.0) or 0.0),
        'warmup_steps': warm,
        'planned_examples': per_epoch_units * int(a.epochs) if source ==
            'derived_from_epochs' else max_steps * int(a.accum),
        'final_partial_batch': (per_epoch_units % int(a.accum)) or int(a.accum),
        'eval_at': tuple(pts),
        'n_trained_eval_points': len([x for x in pts if x > 0]),
        'stopper_max_epochs': stopper_max_epochs,
        'note': ('planned_examples is the SCHEDULE, not the outcome: early stopping is '
                 'mandatory and every arm measured so far degrades after an early '
                 'minimum, so a run is expected to consume less. The epoch count is a '
                 'MAXIMUM SAFETY BUDGET, never a target.'),
    }


def op_train(a):
    """LoRA training with checkpointing, resumable in a fresh process.

    ``--resume CKPT`` restores the adapter, the AdamW moments, the scheduler, the RNG
    states, the sampler cursor AND the position in the epoch stream, then continues with
    ``cfg.max_steps`` unchanged so the LR schedule is identical to an uninterrupted run.
    That last part is what makes the resume gate honest; see FAILURE_LEDGER #3.
    """
    import torch
    from .checkpoint import load_trainer_state, save_trainer_state
    from .collate import collate_batch, encode_example_offsets
    from .early_stopping import (EarlyStopConfig, EarlyStopper, TrainingFault,
                                 nested_monitor_loss, write_early_stop_report)
    from .masking import field_losses
    from .trainer import STOP, build_optimizer

    task = (a.tasks or ['M1'])[0]
    recs, eligible, conn, arms = resolve_training_selection(a)
    print('[train] %d records -> %d rows on the shared panel, task %s (arms %s)'
          % (len(recs), len(eligible), task, ','.join(arms)))
    # DATA ORDER AND WEIGHT INIT ARE SEPARATE SEEDS. The four production arms share
    # both, so the step-81 bump seen in all of them is closer to ONE observation than
    # four. --data-seed re-orders the data while leaving the LoRA initialisation fixed,
    # which is what separates trajectory from noise; unset, it IS --seed, so every
    # existing run reproduces unchanged.
    _data_seed = getattr(a, 'data_seed', None)
    _data_seed = a.seed if _data_seed is None else int(_data_seed)
    # A SAMPLER OBJECT MUST EXIST FOR THE MODE THAT NEEDS ONE, ASSERTED BEFORE THE BACKBONE LOADS.
    # cap-1 died at step 0 after a 28 GB load because the training loop called .sample() on None.
    # The capability had to be present in FOUR places -- deployed tree, launcher, budget resolver,
    # and the loop's sampler construction -- and each fix made the next layer reachable, so the
    # failure moved outward rather than recurring. This assertion is the cheapest place to stop a
    # fifth layer: it costs nothing and runs before anything expensive.
    sampler = GroupedSampler(eligible, [task], a.pocket_mode, _data_seed,
                             TEMPLATE_VERSION) if a.sampler == 'grouped' else None

    # ============================ BUDGET PREFLIGHT ============================
    # Resolved and PUBLISHED before the model loads, because both P0 launch defects
    # produced runs that completed, logged cleanly and reported success. A 20-step run
    # with zero trained evaluations is indistinguishable from a short healthy run, and a
    # stopper halting at epoch three on improving losses reports `max_epochs_reached`,
    # which reads as a legitimate terminal state. Nothing raised; a reviewer executing the
    # documented invocation found them. Printing the resolved horizon and the full
    # evaluation schedule -- and REFUSING a schedule with no trained point -- is the
    # control that would have caught both without one.
    # ------------------------- LR PREFLIGHT, BEFORE THE MODEL LOADS -------------------------
    # Five expanded arms ran at 1e-4 against a requested 3e-5, and flag_provenance recorded
    # `lr: declared_on_command_line` on every one of them -- the launcher passed the wrong value
    # EXPLICITLY, so a check against parser defaults could never have caught it. Two arms in
    # forty minutes then started with a wrong resolved value, and BOTH were caught by a human
    # reading the resolved artifact rather than by any guard. A control that exists only in a
    # status probe is not a control.
    if a.lr is None:
        print('REFUSING: --lr is required and has no default. A default cannot be told from a '
              'chosen value in the artifact, which is how five arms ran at 1e-4.',
              file=sys.stderr)
        return 71
    _requested_lr = float(a.lr)
    # The resolved-vs-requested comparison happens right after cfg is CONSTRUCTED, below --
    # it cannot happen here, because cfg does not exist yet. (It was placed here first and
    # raised UnboundLocalError on the real launch, before the model loaded: the preflight
    # failing loudly in 4 seconds rather than a wrong LR training quietly for hours.)

    _budget = _resolve_budget(a, eligible, task, sampler)
    if a.run_dir:
        os.makedirs(a.run_dir, exist_ok=True)
        with open(os.path.join(a.run_dir, 'resolved_budget.json'), 'w') as _bf:
            json.dump(_budget, _bf, indent=1, sort_keys=True)
    print('[budget] %s: max_steps=%d (%d steps/epoch x %s epochs), warmup=%d, '
          'planned_examples=%d, final_partial_batch=%d'
          % (_budget['budget_source'], _budget['max_steps'],
             _budget['steps_per_epoch'], _budget['resolved_epochs'],
             _budget['warmup_steps'], _budget['planned_examples'],
             _budget['final_partial_batch']))
    print('[budget] evaluation schedule: %s  (trained points: %d) | stopper ceiling %s '
          'epochs' % (list(_budget['eval_at']), _budget['n_trained_eval_points'],
                      _budget['stopper_max_epochs']))
    if getattr(a, 'monitor', None) and _budget['n_trained_eval_points'] < 1:
        raise SystemExit(
            'REFUSING: the resolved schedule has ZERO trained evaluation points '
            '(max_steps=%d, steps/epoch=%d). Nothing could be selected on, and the run '
            'would complete and report success anyway -- which is exactly how a 20-step '
            'budget survived a shipped review.' % (_budget['max_steps'],
                                                   _budget['steps_per_epoch']))
    # ---- MONITOR DISJOINTNESS, checked against the ACTUAL training population ----
    #
    # THE MONITOR'S HELD-OUT STATUS WAS A PROPERTY OF THE 512-EPISODE CAP, NOT OF THE
    # PARTITION. Every monitor row carries `partition: train`; the capped arms were clean
    # because the cap simply never reached those papers (M1 272 papers, M2 408, overlap 0 --
    # verified, and true). The uncapped panel carries 913 papers and 18 of the monitor's 24
    # are among them, so expanded training would select checkpoints on publications it had
    # trained on. Verifying disjointness against the capped populations said nothing about
    # the expanded ones.
    #
    # No override flag. A bypass would be reached for in exactly the circumstances that
    # produce a contaminated selection, and a contaminated monitor cannot be detected
    # afterwards from the loss curve -- it just looks like a better run.
    if getattr(a, 'monitor', None):
        try:
            _mon_papers = {json.loads(_l)['paper_id']
                           for _l in open(a.monitor) if _l.strip()}
        except Exception as _exc:
            raise SystemExit('REFUSING: cannot read the monitor panel to check publication '
                             'disjointness (%s: %s). An unchecked monitor is not a held-out '
                             'monitor.' % (type(_exc).__name__, _exc))
        _tr_papers = {getattr(r, 'paper_id', None) for r in eligible}
        _overlap = sorted(x for x in (_mon_papers & _tr_papers) if x)
        _budget['monitor_publications'] = len(_mon_papers)
        _budget['training_publications'] = len([x for x in _tr_papers if x])
        _budget['monitor_training_overlap'] = len(_overlap)
        if _overlap:
            raise SystemExit(
                'REFUSING: %d of the monitor\'s %d publications are in the training '
                'population (%s%s). Early stopping and checkpoint selection would read '
                'papers the model trained on. Exclude these publications from TRAINING -- '
                'that costs ~2.2%% of rows on the uncapped panel and keeps every completed '
                'run\'s monitor value comparable, where rebuilding the monitor would '
                'discard 75%% of it and make them all incomparable.'
                % (len(_overlap), len(_mon_papers), ', '.join(_overlap[:5]),
                   ' ...' if len(_overlap) > 5 else ''))
        print('[monitor] %d monitor publications, %d training publications, overlap 0 '
              '(checked against the ACTUAL training population, not the capped one)'
              % (len(_mon_papers), _budget['training_publications']))

    steps = _budget['max_steps']
    steps_per_epoch = _budget['steps_per_epoch']
    # ==========================================================================

    # STREAM PREFLIGHT, IMMEDIATELY BEFORE THE BACKBONE LOADS. cap-1 died at step 0 after a 28 GB load
    # because the training loop's row-index allow-list omitted it and called .sample() on None.
    # The capability had to be present in FOUR places -- deployed tree, launcher, budget resolver,
    # and the loop's dispatch -- and three said yes. Each fix made the next layer reachable, so the
    # failure moved OUTWARD each time rather than recurring, which is why no earlier check caught
    # it. This builds one epoch's stream and draws its first item exactly as the loop does, so a
    # missing sampler, a missing dispatch and an empty stream all fail here for free.
    try:
        # A PROBE CONFIG, because `cfg` is constructed AFTER build_arm -- which is precisely why
        # this check has to build its own rather than wait for one. Only the fields epoch_stream
        # reads are set, from the same args the real TrainConfig is built from.
        from .trainer import TrainConfig as _TC, epoch_stream as _epoch_stream
        _pcfg = _TC(task=task, adapter_name=task, pocket_mode=a.pocket_mode,
                    sampler=a.sampler, seed=a.seed,
                    data_seed=getattr(a, 'data_seed', None))
        _probe = _epoch_stream(eligible, _pcfg, 0, sampler)
        if not _probe:
            raise RuntimeError('sampler %r produced an EMPTY epoch for task %r over %d eligible '
                               'records' % (a.sampler, task, len(eligible)))
        _item = _probe[0]
        if a.sampler == 'grouped':
            if sampler is None:
                raise RuntimeError("sampler 'grouped' needs a GroupedSampler and none was built")
            sampler.sample(_item)
        elif not (isinstance(_item, tuple) and len(_item) == 2
                  and isinstance(_item[0], int)):
            raise RuntimeError('sampler %r yielded %r, not the (row_index, task) tuple the '
                               'training loop consumes for a non-grouped mode'
                               % (a.sampler, _item))
        print('[stream] %s: epoch 0 has %d items, first item drawn OK (checked BEFORE the '
              'backbone loads)' % (a.sampler, len(_probe)))
    except (AttributeError, RuntimeError, TypeError, IndexError, KeyError) as _e:
        print('REFUSING: the stream for sampler %r cannot be built or drawn: %s' % (a.sampler, _e))
        return 73
    # The catch is NARROW on purpose. A broad `except Exception` here caught a NameError
    # from my own first version -- cfg did not exist yet at the point I placed this -- and
    # printed it as 'the stream cannot be built', which is a refusal wearing a guard's
    # clothes. 23 training tests failed with a message about samplers. A guard must not be
    # able to disguise a defect in itself as the condition it checks for.
    model, tok, ev = backbone.build_arm(a.model, adapters=(task,), rank=a.rank,
                                        alpha=a.alpha, dropout=a.dropout, dtype=a.dtype,
                                        device_map=a.device_map,
                                        quantization=a.quantization,
                                        target_modules=a.target_modules)
    _freeze_to(model, task)
    cfg = TrainConfig(task=task, adapter_name=task, pocket_mode=a.pocket_mode,
                      rank=a.rank, alpha=a.alpha, dropout=a.dropout, lr=a.lr,
                      warmup_frac=a.warmup_frac, clip=a.clip, accum=a.accum,
                      lr_decay_steps=int(getattr(a, 'lr_decay_steps', 0) or 0),
                      lr_floor_frac=float(getattr(a, 'lr_floor_frac', 0.0) or 0.0),
                      max_steps=steps, max_len=a.max_len, seed=a.seed,
                      sampler=a.sampler, save_every=a.save_every or 0,
                      structure_weight=getattr(a, 'structure_weight', 1.0),
                      field_weight_overrides=_parse_field_weights(a),
                      reasoning_multiplicity_alpha=float(
                          getattr(a, 'reasoning_multiplicity_alpha', 0.0) or 0.0),
                      reasoning_repetition_mode=str(
                          getattr(a, 'reasoning_repetition_mode', 'none') or 'none'),
                      reasoning_text_cap=int(getattr(a, 'reasoning_text_cap', 2) or 2),
                      normalization=str(
                          getattr(a, 'normalization', 'fixed_reference')
                          or 'fixed_reference'),
                      data_seed=getattr(a, 'data_seed', None))
    # PRE-LOAD LR ASSERTION: resolved == requested, before the model loads.
    if float(cfg.lr) != _requested_lr:
        print('REFUSING: resolved lr %r != requested --lr %r -- the config the '
              'trainer will use disagrees with the command line.'
              % (cfg.lr, _requested_lr), file=sys.stderr)
        return 72
    print('[lr] requested=%g resolved=%g  MATCH (asserted before the model loads)'
          % (_requested_lr, float(cfg.lr)))

    start_step, consumed, extra = 0, [], {}
    opt = sched = None
    if a.resume_from:
        opt, sched = build_optimizer(model, cfg)
        info = load_trainer_state(a.resume_from, model, task, optimizer=opt,
                                  scheduler=sched, sampler=sampler,
                                  expect_template_id=TEMPLATE_VERSION)
        start_step, consumed = info['step'], info['consumed_example_ids']
        extra = info['meta'].get('extra') or {}
        print('[train] resumed from %s at step %d (%d examples consumed, sampler %s)'
              % (a.resume_from, start_step, len(consumed), info['sampler_restored']))

    saved = []

    # Optionally keep one candidate in host memory between full checkpoints.
    # Every resumable checkpoint must reference a durable restore target.
    pending = {}

    def flush_best():
        if not pending:
            return
        params = dict(model.named_parameters())
        values = pending['weights']
        with torch.no_grad():
            live = {k: params[k].detach().to('cpu', copy=True) for k in values}
            try:
                for k, value in values.items():
                    params[k].copy_(value)
                item = stopper.history[pending['index']]
                save_fn(pending['step'], model, None, None, None, [],
                        {'epoch': item['epoch']}, path=pending['path'], kind='snapshot')
                item['ckpt'] = pending['path']
                if stopper.best_eval_index == pending['index']:
                    stopper.best_ckpt = pending['path']
            finally:
                for k, value in live.items():
                    params[k].copy_(value)
        pending.clear()

    def save_fn(step, m, o, sc, samp, cons, stream_state, path=None, kind='resumable'):
        """kind='resumable' is a full training checkpoint; 'snapshot' is inference-only.

        Not cosmetic. The best-checkpoint saves passed res_holder.get('opt') and
        res_holder was never populated, so every one carried optimizer=None,
        scheduler=None and n_consumed=0 while sitting in a directory named like a
        resumable checkpoint. Adapter-only IN FACT and labelled resumable, which is the
        worst pairing: a resume from one restores the weights and silently restarts the
        optimizer, the LR schedule and the consumed list from zero.
        """
        if kind == 'resumable':
            flush_best()
        d = path or os.path.join(a.run_dir, 'ck_step_%06d' % step)
        if stopper is not None and isinstance(stream_state, dict):
            stream_state = dict(stream_state)
            stream_state['early_stop'] = stopper.state_dict()
        man = save_trainer_state(d, m, o, sc, step, task, cons,
                                 samp.state_dict() if samp is not None else None,
                                 samp.dataset_fingerprint if samp is not None else 'row_uniform',
                                 TEMPLATE_VERSION, cfg.__dict__.copy(), extra=stream_state)
        with open(os.path.join(d, 'CHECKPOINT_KIND.json'), 'w') as _fh:
            json.dump({'kind': kind, 'resumable': kind == 'resumable',
                       'absolute_completed_optimizer_step': int(step),
                       'adapter_subdir': 'adapter',
                       'note': ('adapter-only; REFUSED as a resume source'
                                if kind != 'resumable' else
                                'full training state: optimizer, scheduler, RNG, '
                                'sampler position, consumed ids, stopping state')},
                      _fh, indent=2)
        saved.append({'dir': d, 'step': step, 'kind': kind, 'manifest': man})
        print('[train] checkpoint at step %d -> %s' % (step, d), flush=True)
        m.train()

    # ---- EARLY STOPPING, WIRED INTO THE PRODUCTION PATH -------------------------------
    # Until this block existed, early_stopping.py passed every one of its own tests and
    # production never called it: cfg.eval_at stayed empty, no eval_fn was passed, and
    # training ran fixed max_steps. The module was an empty cage at the scale of the
    # whole experiment, and its patience tests were testing something nothing invoked.
    stopper = es_report = None
    monitor_rows = None
    res_holder = {}
    if getattr(a, 'monitor', None):
        monitor_rows = load_records(a.monitor)
        es_cfg = EarlyStopConfig()
        # Plan dedupe is for the PLANNER arm only. M3-M groups on plan as well, so
        # collapsing repeated plans there would delete the distinct product supervision
        # the arm exists to learn.
        es_cfg.dedupe_plans = (task == 'M3-R')
        # Cadence-invariant patience, when asked for. Left unset the stopper keeps counting
        # EVALUATIONS, so every completed run's stopping behaviour is unchanged and remains a
        # usable reference; setting it is what makes --eval-every safe.
        if getattr(a, 'patience_epochs', None):
            es_cfg.patience_epochs = float(a.patience_epochs)
        es_cfg.validate()
        stopper = EarlyStopper(es_cfg)
        if extra.get('early_stop'):
            stopper.load_state_dict(extra['early_stop'])
            print('[earlystop] restored: %d evals, best %s at %s'
                  % (stopper.n_evals, stopper.best_value, stopper.best_ckpt))
        per_epoch_units = _budget['per_epoch_units']
        steps_per_epoch = _budget['steps_per_epoch']
        # SYNCHRONIZED CEILING. EarlyStopConfig.max_epochs defaults to 3.0 and was never
        # tied to the resolved budget, so a 5- or 10-epoch run stopped at epoch three on
        # strictly improving losses and reported `max_epochs_reached`. It also truncated
        # the SCHEDULE, because eval_epoch_fractions() is itself bounded by max_epochs --
        # one default capping both the horizon and the measurements.
        es_cfg.max_epochs = float(_budget['stopper_max_epochs'])
        # Step zero plus every half epoch. Step zero is DIAGNOSTIC ONLY -- recorded as
        # context, never the improvement baseline -- which is why it is observed with
        # is_trained=False rather than simply skipped: "untrained" and "not measured"
        # are different facts and the report distinguishes them.
        if getattr(a, 'eval_every', 0):
            # A STEP cadence, not an epoch fraction. Half-epoch evaluation cannot draw
            # the curve around step 81, which is the shape we most need to see; and
            # because patience is counted in EVALUATIONS, a denser cadence shortens
            # training unless stopping is off -- which is why --eval-every is only
            # accepted together with --no-early-stop (checked in the parser).
            pts = sorted(set(range(int(a.eval_every), cfg.max_steps + 1,
                                   int(a.eval_every))) | {cfg.max_steps})
        else:
            pts = sorted({int(round(f * steps_per_epoch))
                          for f in es_cfg.eval_epoch_fractions()
                          if 0 < int(round(f * steps_per_epoch)) <= cfg.max_steps})
        cfg.eval_at = tuple(pts)
        print('[earlystop] monitor %d rows, %d steps/epoch, eval at %s (dedupe_plans=%s)'
              % (len(monitor_rows), steps_per_epoch, pts, es_cfg.dedupe_plans))

        def _monitor_value(m):
            """Thin wrapper: the implementation is module-level `monitor_value`, so
            that an offline re-score of a checkpoint runs byte-identical code."""
            return monitor_value(
                m, tok=tok, monitor_rows=monitor_rows, task=task,
                pocket_mode=a.pocket_mode, max_len=cfg.max_len,
                dedupe_plans=es_cfg.dedupe_plans,
                training_field_weights=cfg.field_weights())

        # THE FIXED TRAIN DIAGNOSTIC: the SAME monitor_value path, so the train side of the
        # gap becomes the same KIND of measurement as the validation side -- eval mode, fixed
        # membership, same denominator. A per-step training loss is one minibatch in train mode
        # with dropout active, so it conflates learning with batch variation, which is the
        # caveat that had to travel with every percentage in this campaign.
        #
        # It is NOT a second validation set: these rows ARE trained on, by design. The panel's
        # filename carries TRAIN_DIAGNOSTIC and its builder refuses any other name.
        train_diag_rows = None
        if getattr(a, 'train_diagnostic', None):
            # load_records, NOT json.loads: monitor_value renders every row through
            # render_prompt_body, which calls rec.get_field. A list of raw dicts parses, prints a
            # plausible row count, and then raises AttributeError at the FIRST EVALUATION -- after
            # the backbone is loaded and the first steps are spent. The monitor side has always
            # used load_records; this side did not, and the two must be the same KIND of object
            # for the gap to be the same kind of measurement.
            train_diag_rows = load_records(a.train_diagnostic)
            import hashlib as _hl
            _tdsha = _hl.sha256(open(a.train_diagnostic, 'rb').read()).hexdigest()[:16]
            print('[traindiag] %d rows from %s (sha %s) -- TRAINED ON, the train side of the gap'
                  % (len(train_diag_rows), a.train_diagnostic, _tdsha))

        def _train_diag_value(m):
            if not train_diag_rows:
                return None
            return monitor_value(
                m, tok=tok, monitor_rows=train_diag_rows, task=task,
                pocket_mode=a.pocket_mode, max_len=cfg.max_len,
                dedupe_plans=es_cfg.dedupe_plans,
                training_field_weights=cfg.field_weights())

        def eval_fn(step, m):
            epoch = step / float(steps_per_epoch)
            mv = _monitor_value(m)
            if os.environ.get('SARSMITH_FINAL_CONTENT') == '1':
                from .tasks import TASK_SPECS as specs
                fields = specs[task][1]
                mv['aggregate_value'] = mv['value']
                mv['value'] = sum(mv['field_values'][f] for f in fields) / len(fields)
                mv['selection_fields'] = list(fields)
            tdv = _train_diag_value(m)
            if tdv is not None:
                _cv = {k: v for k, v in (mv.get('field_values') or {}).items()
                       if not k.startswith('_')}
                _ct = {k: v for k, v in (tdv.get('field_values') or {}).items()
                       if not k.startswith('_')}
                _cvm = (sum(_cv.values()) / len(_cv)) if _cv else None
                _ctm = (sum(_ct.values()) / len(_ct)) if _ct else None
                print('[gap] step %d  content train %s  content val %s  gap %s'
                      % (step,
                         '%.4f' % _ctm if _ctm is not None else 'n/a',
                         '%.4f' % _cvm if _cvm is not None else 'n/a',
                         '%+.4f' % (_cvm - _ctm) if (_cvm is not None and _ctm is not None)
                         else 'n/a'))
                print('[gap] step %d  per-field train %s  val %s'
                      % (step, {k: round(v, 4) for k, v in sorted(_ct.items())},
                         {k: round(v, 4) for k, v in sorted(_cv.items())}))
            # Save at EVERY new minimum, before observe() is told about it, so the
            # checkpoint the stopper may later restore is already on disk.
            # Lowest TRAINED value so far, derived from history exactly as
            # restore_target derives its checkpoint -- not from best_value, which is the
            # PATIENCE ANCHOR and moves only on a >=0.5% improvement. Saving on the
            # anchor would skip checkpoints that really were better, just not better
            # enough, which is the distinction the user approved explicitly.
            _tr = [h['value'] for h in stopper.history if h.get('is_trained')]
            prev = min(_tr) if _tr else None
            ck = os.path.join(a.run_dir, 'snapshot_best_step_%06d' % step)
            is_new_min = prev is None or mv['value'] < prev
            defer = getattr(a, 'buffer_best', False)
            if is_new_min and defer:
                weights = {k: v.detach().to('cpu', copy=True)
                           for k, v in m.named_parameters() if v.requires_grad}
                if not weights or any('lora_' not in k for k in weights):
                    raise ValueError('Buffered checkpoints require LoRA-only training')
                pending.update(step=step, path=ck, weights=weights, index=len(stopper.history))
            elif is_new_min:
                save_fn(step, m, res_holder.get('opt'), res_holder.get('sched'),
                        sampler, list(res_holder.get('consumed') or []),
                        {'epoch': epoch, 'stream_pos': 0}, path=ck, kind='snapshot')
                res_holder['last_best'] = ck
            d = stopper.observe(mv['value'], epoch, ckpt_dir=(ck if is_new_min and not defer else None),
                                is_trained=True, detail=mv)
            # Read 'should_stop' BY NAME and fail if it is absent. The first version
            # read d.get('stop') -- a key observe() has never emitted -- so the verdict
            # was always None and the loop never stopped, while every evaluation ran,
            # every checkpoint was written and the report said should_stop=True at
            # exactly the right epoch. A .get() miss returning None reads as "do not
            # stop": the defaulted return, converting "I could not find the answer" into
            # "the answer is no", in the one line that decides whether any of this does
            # anything. Unit tests could not see it; the integration test found it on
            # its first run.
            if 'should_stop' not in d:
                raise TrainingFault(
                    'early_stop_contract',
                    'observe() returned no should_stop key (got %r). Refusing to infer '
                    '"continue" from a missing verdict.' % sorted(d))
            print('[earlystop] step %d epoch %.2f monitor %.4f%s%s'
                  % (step, epoch, mv['value'],
                     ' NEW MIN' if is_new_min else '',
                     ' STOP' if d['should_stop'] else ''), flush=True)
            if d['should_stop'] and getattr(a, 'no_early_stop', False):
                # MEASURE, DO NOT ACT. The carry-to-162 diagnostic needs the monitor
                # curve for its whole schedule, and the stop rule firing is exactly the
                # thing under examination -- a run that stops when the rule says so
                # cannot show what happens after it. The verdict is still RECORDED, so
                # the report shows where the rule WOULD have stopped.
                print('        [earlystop] would STOP here; --no-early-stop is set, '
                      'continuing (the verdict is recorded)', flush=True)
                return None
            return STOP if d['should_stop'] else None

        # A restored monitor already contains the original untrained reference.
        if not start_step:
            mv0 = _monitor_value(model)
            stopper.observe(mv0['value'], 0.0, ckpt_dir=None, is_trained=False, detail=mv0)
            print('[earlystop] step 0 (diagnostic, not a baseline) monitor %.4f'
                  % mv0['value'], flush=True)
    else:
        print('[earlystop] NOT ENABLED: no --monitor panel given. Training will run the '
              'full planned schedule, and no early-stopping claim can be made about '
              'this run.')

    res_holder['opt'] = opt
    res_holder['sched'] = sched
    res = train(model, tok, eligible, cfg, a.run_dir, sampler=sampler,
                start_step=start_step, consumed=consumed, save_fn=save_fn,
                eval_fn=(eval_fn if stopper is not None else None),
                start_epoch=int(extra.get('epoch', 0)),
                start_stream_pos=int(extra.get('stream_pos', 0)),
                optimizer=opt, scheduler=sched)
    if stopper is not None:
        flush_best()
        es_report = write_early_stop_report(a.run_dir, stopper)
    # The ACTUAL completed step, not the planned one. A six-step schedule stopping at
    # three wrote ck_step_000006: the directory name and the step inside it both claimed
    # three optimizer updates that never happened. After a resume the absolute step is
    # start_step + realized, which is why it is computed and not read off a counter that
    # restarts at zero.
    final_step = start_step + int(res.get('realized_optimizer_steps') or 0)
    if not saved or saved[-1]['step'] != final_step or saved[-1]['kind'] != 'resumable':
        save_fn(final_step, model, res['optimizer'], res['scheduler'], sampler,
                res['consumed_example_ids'],
                {'epoch': res['epoch'], 'stream_pos': res['stream_pos']})
    ev.update({'task': task, 'arms_sharing_the_panel': arms,
               'sampler': a.sampler, 'comparator_axis': a.comparator_axis,
               # The three things that must MATCH for this to be a sampler comparison.
               'matched_comparison': {
                   'optimizer_steps': cfg.max_steps,
                   'grad_accum': cfg.accum,
                   'microbatch': 1,
                   'effective_batch': cfg.accum,
                   'examples_consumed': cfg.max_steps * cfg.accum,
                   'PLANNED_optimizer_steps': cfg.max_steps,
                   'REALIZED_optimizer_steps': res.get('realized_optimizer_steps'),
                   'PLANNED_examples_consumed': cfg.max_steps * cfg.accum,
                   'REALIZED_examples_consumed': res.get('realized_examples_consumed'),
                   'final_absolute_step': final_step,
                   'stopped_early': res.get('stopped_early'),
                   'lr': cfg.lr, 'warmup_frac': cfg.warmup_frac,
                   'lr_schedule': 'warmup then cosine over max_steps',
                   'note': ('steps, effective batch and the LR schedule are set from '
                            '--steps and are IDENTICAL across samplers, so selection is '
                            'the only difference. Matching epochs instead is what gave '
                            '6 grouped steps against 28 row-uniform ones.')},
               'realized_exposure': matched_exposure_report(
                   eligible, res['consumed_example_ids'], task, a.pocket_mode, sampler),
               'supervised_tokens': res['tokens_seen'],
               'max_episodes': a.max_episodes,
               'connectivity_exclusion': conn if conn is not None else {
                   'applied': False,
                   'note': ('NOT applied -- this run used the unfiltered panel. Not a '
                            'zero: no exclusion was derived, so the salt and defect '
                            'counts for this run are unmeasured, not absent.')},
               'target_repetition': target_repetition(eligible, task, a.pocket_mode),
               'sampler_exposures': (sampler.realized_exposures()
                                     if sampler is not None else None),
               'n_rotation_buckets_drawn': (len(sampler.realized_exposures())
                                            if sampler is not None else None),
               'fanout_report': (sampler.fanout_report()
                                 if sampler is not None else None),
               'config': res['config'], 'history': res['history'],
               'checkpoints': saved, 'wall_seconds': res['wall_seconds'],
               'tokens_seen': res['tokens_seen'], 'memory': _mem(),
               'n_records': len(recs), 'n_eligible': len(eligible),
               'resumed_from': a.resume_from})
    return dump(ev, os.path.join(a.run_dir, 'train_%s.json' % task))


CONFIG_VERSION = 'sars/1'

#: population -> (training records, overfit records) under data.panel_dir.
POPULATION_FILES = {
    'matched_core': ('matched_core_train_v1.jsonl', 'overfit_v1.jsonl'),
    'handwritten': ('handwritten_overfit_v1.jsonl', 'handwritten_overfit_v1.jsonl'),
}


class ConfigError(ValueError):
    """The config said something that cannot be honoured, rather than something missing."""


def load_config(path: str, op: str) -> dict:
    """Read the run config and resolve it into this module's flags.

    Three nulls in the schema are INSTRUCTIONS, not omissions, and each is enforced here
    rather than silently defaulted:

    * ``lora.target_modules: null`` -- inspect ``named_modules()`` at load and fail
      loudly rather than guess. ``backbone.discover_linear_targets`` does exactly that,
      and the discovered list is written into every run's evidence file. A non-null value
      is passed through unchanged, and ``build_arm`` refuses a name the checkpoint does
      not actually have.
    * ``train.max_seq_len: null`` -- measure first. Resolved to None, which makes
      ``encode_example_offsets`` accept any length; the ``lengths`` op is what measures
      it, and once a number is set an over-length example is EXCLUDED and logged, never
      truncated.
    * ``backbone.allow_alpaca_fallback: false`` -- there is no code path that can flip it
      true. This function refuses a config that sets it true, and
      ``test_tokenizer_real.py`` greps the package for an Alpaca template.
    """
    with open(path) as fh:
        cfg = json.load(fh)
    if cfg.get('config_version') != CONFIG_VERSION:
        raise ConfigError('config_version is %r, expected %r'
                          % (cfg.get('config_version'), CONFIG_VERSION))
    bb, lora = cfg.get('backbone', {}), cfg.get('lora', {})
    tr, data = cfg.get('train', {}), cfg.get('data', {})
    hw = cfg.get('hardware', {})

    if bb.get('allow_alpaca_fallback'):
        raise ConfigError(
            'backbone.allow_alpaca_fallback is true. There is no Alpaca path in this '
            'package and there must not be one: the pinned ChemDFM chat template is the '
            'only serialization, and a fallback would make two runs incomparable while '
            'both claimed the same template_version.')
    if bb.get('template_version') not in (None, TEMPLATE_VERSION):
        raise ConfigError('backbone.template_version is %r but this package renders %r'
                          % (bb.get('template_version'), TEMPLATE_VERSION))
    for feat, blk in (cfg.get('optional_features') or {}).items():
        if isinstance(blk, dict) and blk.get('enabled'):
            print('[config] WARNING: optional feature %r is ENABLED. This run is a '
                  'separate ablation, not part of the matched comparison.' % feat)

    pop = data.get('population', 'matched_core')
    if pop not in POPULATION_FILES:
        raise ConfigError('data.population %r unknown; known: %r'
                          % (pop, sorted(POPULATION_FILES)))
    train_file, overfit_file = POPULATION_FILES[pop]
    panel_dir = data.get('panel_dir', 'data/covf_v93_panels')
    records = data.get('records') or os.path.join(
        panel_dir, overfit_file if op == 'overfit' else train_file)

    scratch = hw.get('scratch') or 'data/covf_v93_runs'
    run_dir = cfg.get('run_dir') or os.path.join(scratch, cfg.get('run_id', 'run'), op)

    resolved = {
        'model': bb.get('path', backbone.DEFAULT_MODEL_PATH),
        'dtype': bb.get('dtype', 'bfloat16'),
        'quantization': 'nf4' if bb.get('load_in_4bit') else None,
        'rank': int(lora.get('r', 32)),
        'alpha': int(lora.get('alpha', 64)),
        'dropout': float(lora.get('dropout', 0.05)),
        'target_modules': lora.get('target_modules'),
        'records': records,
        'run_dir': run_dir,
        'pocket_mode': data.get('pocket_mode', 'none'),
        'tasks': list(tr.get('tasks') or COMPLETE_TASKS),
        'lr': float(tr.get('lr', 1e-4)),
        'warmup_frac': float(tr.get('warmup_frac', 0.03)),
        'clip': float(tr.get('max_grad_norm', 1.0)),
        'microbatch': int(tr.get('microbatch', 1)),
        'accum': int(tr.get('grad_accum', 16)),
        'epochs': int(tr.get('epochs', 1)),
        'max_len': tr.get('max_seq_len'),
        'sampler': tr.get('sampler', 'grouped'),
        'seed': int(data.get('split_seed', 20261222)),
        'eval_at_fractions': list(tr.get('eval_at_fractions') or []),
        'save_every_fraction': tr.get('save_every_fraction'),
        'budget_k': int((cfg.get('infer') or {}).get('budget_k', 50)),
        'n_plans': int((cfg.get('infer') or {}).get('plans', 5)),
        'n_products': int((cfg.get('infer') or {}).get('products_per_plan', 10)),
        'root_seed': int((cfg.get('infer') or {}).get('seed_root', 20261222)),
        'adapters': cfg.get('adapters') or {},
        '_raw': cfg,
        '_config_path': os.path.abspath(path),
    }
    if resolved['microbatch'] != 1:
        raise ConfigError('train.microbatch is %d; this trainer is microbatch 1 with '
                          'gradient accumulation and does not pack examples'
                          % resolved['microbatch'])
    return resolved


def monitor_value(m, *, tok, monitor_rows, task, pocket_mode, max_len,
                  dedupe_plans, training_field_weights):
        """Nested monitor loss: products -> prompts -> papers -> arm.

    MODULE-LEVEL SO THAT RE-SCORING A CHECKPOINT RUNS THE SAME CODE AS TRAINING DID.
    This was a closure inside op_train, which meant an offline re-score had to
    reimplement it -- and a control that exercises a different code path than the thing
    it is controlling is not a control. The per-field decomposition of the existing
    checkpoints is only comparable to the values that SELECTED them if it comes out of
    this function, so there is exactly one of it.

        No gradients, dropout OFF, and training mode restored afterwards -- a
        monitor pass that left the model in eval mode would silently disable dropout
        for the rest of training, and the loss curve would look better for it.
        """
        import torch

        from .early_stopping import TrainingFault, nested_monitor_loss

        was_training = m.training
        m.eval()
        rows, excluded = [], []
        try:
            with torch.no_grad():
                for i, rec in enumerate(monitor_rows):
                    try:
                        ex = encode_example_offsets(tok, rec, task, pocket_mode,
                                                    max_len)
                    except ValueError as err:
                        # "skip and count" -- and nothing counted. A monitor record
                        # dropped silently shrinks the denominator of the objective
                        # the stopping rule is defined against, and no artifact said
                        # so. Excluded records are now recorded with their reason.
                        excluded.append({'pair_uid': getattr(rec, 'pair_uid', None),
                                         'paper_id': rec.paper_id,
                                         'reason': str(err)[:200]})
                        continue
                    b = collate_batch([ex], tok.pad_token_id or 0, 'right',
                                      device=next(m.parameters()).device)
                    o = m(input_ids=b['input_ids'],
                          attention_mask=b['attention_mask'], use_cache=False)
                    # THE MONITOR'S WEIGHTS ARE PINNED AT THE REFERENCE
                    # CONFIGURATION, NOT THE RUN'S.
                    #
                    # This line used to pass training_field_weights, so a run with
                    # --structure-weight 0.1 did not merely change what the optimizer
                    # pursued, it changed what the monitor MEASURED and therefore what
                    # early stopping SELECTED. A lower monitored value would then be
                    # unreadable: better model, or the same model under a differently
                    # weighted average? That is a knob that moves the ruler it is
                    # measured with, and it would have produced a clean number that
                    # answers nothing.
                    #
                    # Pinning to TrainConfig(task).field_weights() -- the defaults,
                    # i.e. structure_weight 1.0 -- keeps every future run's monitored
                    # value comparable with the four production arms, whatever the
                    # training weight is. The reference is built from the dataclass
                    # default rather than a literal dict so it cannot drift from
                    # whatever field_weights() means later.
                    fl = field_losses(o.logits.float(), b['labels'],
                                      b['field_spans'],
                                      weights=_monitor_reference_weights(task))
                    # GROUP ON THE RENDERED PROMPT, not on a row identifier.
                    # This was `prompt_id = pair_uid` and `plan_text = plan_id`, both
                    # unique per row, so within-prompt averaging collapsed to a
                    # per-row mean and the planner dedup removed nothing. On the
                    # monitor panel that is 240 "prompts" where there are 39 -- the
                    # nested objective reduced to a flat row mean, which is a
                    # different quantity wearing the same name.
                    # PER-FIELD VALIDATION LOSSES ARE RECORDED, so that the whole
                    # family of selection criteria -- equal-field, content-only,
                    # product-only, balanced -- is an OFFLINE recomputation over one
                    # set of measurements instead of one training run each. The
                    # production arms logged only the aggregate, which is why their
                    # validation decomposition cannot be reconstructed at all.
                    # Exclude the AGGREGATE only. A startswith('_') filter looks
                    # right and silently drops _structure -- the field this whole
                    # decoupling exists to measure -- because the structure field's
                    # own name begins with an underscore.
                    _per_field = {k: float(v) for k, v in fl['_metrics'].items()
                                  if k != '_weighted_mean'}
                    rows.append({'paper_id': rec.paper_id,
                                 'prompt_id': prompt_group_key(rec, task,
                                                               pocket_mode,
                                                               TEMPLATE_VERSION),
                                 'plan_text': plan_key(rec),
                                 'loss': float(fl['_metrics']['_weighted_mean']),
                                 'field_losses': _per_field})
        finally:
            if was_training:
                m.train()
        mv = nested_monitor_loss(rows, dedupe_plans=dedupe_plans)

        # Per-field validation values come back from the SAME call -- see
        # nested_monitor_loss. A second call per field would duplicate the nesting
        # and change the call count, which the scripted-monitor tests count on.
        mv['monitor_field_values'] = mv.get('field_values') or {}
        mv.setdefault('offline_reweighting_is_exact', False)
        mv['monitor_rows_with_a_deviating_field_set'] = sum(
            1 for r in rows
            if tuple(sorted(r.get('field_losses') or {})) != tuple(sorted(
                rows[0].get('field_losses') or {}))) if rows else 0
        # The two weightings, side by side, so no reader has to infer which was used.
        mv['monitor_weights'] = _monitor_reference_weights(task)
        mv['training_field_weights'] = training_field_weights
        mv['monitor_weights_follow_training_weights'] = False
        # REALIZED monitor counts, per arm, beside the panel size. "240 rows" is the
        # panel; what the objective was actually computed over is this.
        mv['monitor_rows_in_panel'] = len(monitor_rows)
        mv['monitor_rows_scored'] = len(rows)
        mv['monitor_rows_excluded'] = len(excluded)
        mv['monitor_exclusions'] = excluded[:20]
        mv['distinct_prompts_scored'] = len({r['prompt_id'] for r in rows})
        mv['distinct_papers_scored'] = len({r['paper_id'] for r in rows})
        mv['dedupe_plans'] = dedupe_plans
        if not rows:
            raise TrainingFault(
                'monitor_empty',
                'every one of the %d monitor records was excluded, so the monitor '
                'loss would be computed over nothing. An empty objective cannot be '
                'reported as a value.' % len(monitor_rows))
        return mv


def op_monitor_score(a):
    """Re-score existing checkpoints on the monitor panel, per field. EVAL ONLY.

    No optimizer, no update, no checkpoint written. This exists so the per-field
    decomposition of the ALREADY-SELECTED checkpoints comes out of the same
    `monitor_value` the training runs used -- a decomposition produced by a
    reimplementation would not be comparable to the values that did the selecting.

    THE CORRECTNESS CONTROL IS THE POINT, not a formality. `--expect` takes the
    originally-recorded aggregate for each checkpoint; if the re-score does not
    reproduce it, the per-field numbers describe something other than the objective that
    chose these checkpoints, and the run says so instead of publishing a decomposition
    that looks fine. A surprising decomposition is not evidence; a failed control is.

    Step 0 is scored with a FRESHLY INITIALISED adapter, which has B = 0 and is therefore
    mathematically the identity -- the frozen backbone, reached through identical code
    rather than measured separately.
    """
    import json as _json

    from .checkpoint import load_adapter_weights

    task = a.tasks[0]
    monitor_rows = load_records(a.monitor)
    model, tok, ev = backbone.build_arm(a.model, adapters=(task,), rank=a.rank,
                                        alpha=a.alpha, dropout=a.dropout, dtype=a.dtype,
                                        device_map=a.device_map,
                                        quantization=a.quantization,
                                        target_modules=a.target_modules)
    # The monitor's own dedupe setting, replicated from training rather than defaulted:
    # op_train sets it per arm and M3-R is the only one that dedupes plans.
    dedupe = (task == 'M3-R')
    weights = _monitor_reference_weights(task)

    expect = list(a.expect or [])
    if expect and len(expect) != len(a.checkpoints):
        raise ConfigError(
            '--expect takes one value per checkpoint (%d checkpoints, %d expected '
            'values). A control with a different length than the thing it controls '
            'would silently check the wrong pairs.' % (len(a.checkpoints), len(expect)))

    out = {'task': task, 'monitor': a.monitor, 'monitor_rows': len(monitor_rows),
           'dedupe_plans': dedupe, 'monitor_weights': weights,
           'template_version': TEMPLATE_VERSION, 'pocket_mode': a.pocket_mode,
           'model': a.model, 'checkpoints': []}

    for i, ck in enumerate(a.checkpoints):
        if ck in ('frozen', 'step0', '0'):
            label, loaded = 'step_0_frozen', {'note': 'fresh adapter, B=0, identity'}
        else:
            label = os.path.basename(ck.rstrip('/'))
            loaded = load_adapter_weights(ck, model, task, strict=True) \
                if 'strict' in _adapter_loader_kwargs() else \
                load_adapter_weights(ck, model, task)
        mv = monitor_value(model, tok=tok, monitor_rows=monitor_rows, task=task,
                           pocket_mode=a.pocket_mode, max_len=a.max_len,
                           dedupe_plans=dedupe, training_field_weights=weights)
        rec = {'checkpoint': ck, 'label': label, 'value': mv['value'],
               'field_values': mv.get('field_values') or {},
               'paper_values': mv.get('paper_values') or {},
               'field_paper_values': mv.get('field_paper_values') or {},
               'n_papers': mv.get('n_papers'), 'n_prompts': mv.get('n_prompts'),
               'rows_scored': mv.get('monitor_rows_scored'),
               'rows_excluded': mv.get('monitor_rows_excluded'),
               'offline_reweighting_is_exact': mv.get('offline_reweighting_is_exact'),
               'adapter_load': loaded if isinstance(loaded, dict) else str(loaded)}
        _raw = expect[i] if expect else None
        if expect and str(_raw).lower() in ('none', '-', 'na', ''):
            # NO RECORDED VALUE EXISTS for this checkpoint -- the save-every checkpoints
            # (40, 80) were never evaluation points, so the monitor never scored them.
            # Stated explicitly rather than omitted: a checkpoint with no control must
            # not be indistinguishable from one that passed.
            rec['expected_value'] = None
            rec['control_reproduces_recorded_value'] = None
            rec['control_note'] = ('no recorded monitor value: this checkpoint was a '
                                   'save-every checkpoint, not an evaluation point')
            print('   %-28s value %.6f  (no recorded value -- NO CONTROL)'
                  % (label, mv['value']))
        elif expect:
            exp = float(_raw)
            rec['expected_value'] = exp
            rec['abs_error_vs_recorded'] = abs(mv['value'] - exp)
            rec['control_reproduces_recorded_value'] = bool(
                abs(mv['value'] - exp) <= max(1e-3, 5e-3 * abs(exp)))
            print('   %-28s value %.6f  recorded %.6f  delta %.2e  %s'
                  % (label, mv['value'], exp, abs(mv['value'] - exp),
                     'OK' if rec['control_reproduces_recorded_value'] else 'DISAGREES'))
        else:
            print('   %-28s value %.6f' % (label, mv['value']))
        print('       per field: %s' % {k: round(v, 5)
                                        for k, v in (mv.get('field_values') or {}).items()})
        out['checkpoints'].append(rec)

    if expect:
        # False only; None means "no control exists", which is not a failure.
        bad = [c['label'] for c in out['checkpoints']
               if c.get('control_reproduces_recorded_value') is False]
        out['checkpoints_without_a_control'] = [
            c['label'] for c in out['checkpoints']
            if c.get('control_reproduces_recorded_value') is None]
        out['control_failed_for'] = bad
        out['control_passed'] = not bad
        if bad:
            print('\n   CONTROL FAILED for %s -- the per-field decomposition below is '
                  'NOT comparable to the values that selected these checkpoints' % bad)

    if a.run_dir:
        os.makedirs(a.run_dir, exist_ok=True)
        dest = os.path.join(a.run_dir, 'MONITOR_RESCORE_%s.json' % task.replace('-', ''))
        with open(dest, 'w') as fh:
            _json.dump(out, fh, indent=2, sort_keys=True)
        print('\n   wrote %s' % dest)
    return 0


def _adapter_loader_kwargs():
    """Which keyword arguments load_adapter_weights accepts in this checkout."""
    import inspect

    from .checkpoint import load_adapter_weights
    return set(inspect.signature(load_adapter_weights).parameters)


def _rendered_prompt_sample(a) -> dict:
    """THE EXACT PROMPT THE MODEL WAS SHOWN, stored in the artifact.

    M0-Y scored 0/46 and the cause was that the model was never told the output format --
    it ran 37 minutes before the contract existed in version control and emitted untagged
    valid SMILES on 2,187 of 2,300 attempts. NO ARTIFACT STORED A PROMPT, so that was
    recoverable only from file modification times on a SPOT disk, which is not an
    instrument. A run whose prompt cannot be reconstructed cannot be compared with any
    other run, and the contract VERSION string alone does not settle it: the version
    names an intent, the rendered text is what the model actually received.

    One representative prompt per task, with its hash, and the record it came from so the
    rendering can be reproduced rather than merely inspected.
    """
    import hashlib

    from .tasks import render_prompt_body

    out: dict = {'output_contract_version': OUTPUT_CONTRACT_VERSION,
                 'template_version': TEMPLATE_VERSION,
                 'pocket_mode': getattr(a, 'pocket_mode', None)}
    path = getattr(a, 'records', None)
    tasks = list(getattr(a, 'tasks', None) or [])
    if not path or not isinstance(path, str) or not os.path.exists(path) or not tasks:
        out['prompts'] = {}
        out['note'] = ('no rendered prompt captured: records=%r tasks=%r -- stated rather '
                       'than omitted, because an absent prompt and an unrecorded one are '
                       'different facts' % (path, tasks))
        return out
    try:
        recs = load_records(path)
    except Exception as err:                                   # noqa: BLE001
        out['prompts'] = {}
        out['note'] = 'could not load records to render a prompt: %s' % str(err)[:200]
        return out
    prompts = {}
    for task in tasks:
        for rec in recs:
            try:
                body = render_prompt_body(rec, task, getattr(a, 'pocket_mode', 'none'))
            except Exception as err:                           # noqa: BLE001
                prompts[task] = {'error': str(err)[:200]}
                break
            prompts[task] = {
                'rendered_prompt': body,
                'sha256': hashlib.sha256(body.encode()).hexdigest()[:16],
                'chars': len(body),
                'from_record': {'paper_id': rec.paper_id,
                                'pair_uid': rec.get_field('pair_uid'),
                                'plan_id': rec.get_field('plan_id')},
            }
            break
    out['prompts'] = prompts
    return out


def _source_fingerprint(a) -> dict:
    """Exactly what the run was, so a later question about it has an instrument.

    THE PRODUCTION RUNS RECORDED NONE OF THIS, and it cost a full day plus a public
    retraction: when the logged example stream appeared to disagree with the sampler, no
    commit, code hash or source fingerprint existed anywhere in the run directory, so
    "what changed" could not be asked at all. The answer turned out to be my own join,
    but establishing that took a day it should not have.

    Hashes are over CONTENT, per file, never a directory rollup: `find | sort` collates
    by locale, so the same files hash in a different ORDER on macOS and Linux and the
    rollup differs while every file is byte-identical. The per-file map is the evidence;
    `code_sha256` is a digest OF that map, computed from sorted (path, hash) pairs so it
    is order-independent by construction rather than by luck.
    """
    import hashlib
    import subprocess

    out: dict = {}
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        rev = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=here,
                             capture_output=True, text=True, timeout=20)
        if rev.returncode != 0 or not rev.stdout.strip():
            # A DEPLOYED TREE IS NOT A GIT CHECKOUT, and the first version of this
            # reported that as `git_commit: None, git_dirty: False` -- which reads as a
            # CLEAN TREE AT NO COMMIT, a state that does not exist. Observed on host A,
            # where the code arrives as a tarball. The content hash still identifies the
            # source exactly, so provenance is not lost; what was lost was the ability to
            # tell "deployed copy" from "clean checkout".
            out['git_commit'] = None
            out['git_dirty'] = None
            out['git_note'] = ('not a git checkout (deployed copy); identify this source '
                               'by code_sha256, which is computed from file contents')
            if rev.stderr.strip():
                out['git_stderr'] = rev.stderr.strip()[:200]
        else:
            out['git_commit'] = rev.stdout.strip()
            st = subprocess.run(['git', 'status', '--porcelain'], cwd=here,
                                capture_output=True, text=True, timeout=20)
            dirty = [l for l in st.stdout.splitlines() if l.strip()]
            out['git_dirty'] = bool(dirty)
            out['git_dirty_paths'] = dirty[:20]
    except Exception as err:                                   # noqa: BLE001
        # An absence with a reason, never a silent None: "not a git checkout" and
        # "git failed" are different facts and a reader must be able to tell.
        out['git_commit'] = None
        out['git_error'] = str(err)[:200]

    # SCOPE IS PART OF THIS RESULT, so it is RECORDED and it is RECURSIVE.
    #
    # This walk used to be `os.listdir(here)` -- NON-RECURSIVE -- which covered 18 files and
    # silently excluded the 11 under `sarsmith_model/data/`, among them `preflight.py`, which
    # carries the peptide backbone rule, and `loader.py`. A change to any of them left
    # `code_sha256` UNMOVED, so the fingerprint would report "same code" truthfully about a
    # tree that had changed -- a provenance instrument asserting a property it could not test.
    # Found by biu-owner counting 18 against 29 on a deployed revision and asking which scope
    # the hash covered, rather than assuming either answer.
    #
    # AppleDouble sidecars are excluded explicitly: `._trainer.py` ends with '.py', so on a
    # tree deployed from macOS without COPYFILE_DISABLE they would enter the fingerprint
    # itself and a reader would be verifying a hash of junk.
    files = {}
    for root, dirs, names in os.walk(here):
        dirs[:] = sorted(d for d in dirs if d != '__pycache__')
        for name in sorted(names):
            if not name.endswith('.py') or name.startswith('._'):
                continue
            full = os.path.join(root, name)
            rel = os.path.relpath(full, here)
            with open(full, 'rb') as fh:
                files[rel] = hashlib.sha256(fh.read()).hexdigest()[:16]
    out['code_files_sha256'] = files
    out['code_file_count'] = len(files)
    # THE RECIPE, published so a second party can reproduce the rollup rather than compute a
    # different one and have to discard the comparison. biu-owner computed 8d2b995e4a73b57f
    # against 3f38daf6893deee1 on identical files and correctly declined to call it a
    # mismatch, because a rollup computed a different way is not a comparable instrument.
    out['code_sha256_recipe'] = ("sha256 over ''.join('%s=%s;' % (relpath, sha256(bytes)[:16]) "
                                 "for relpath in sorted(files)), then [:16]; paths are "
                                 "POSIX-relative to the sarsmith_model package directory; "
                                 "RECURSIVE over *.py, excluding __pycache__ and ._* sidecars")
    out['code_sha256_scope'] = 'sarsmith_model/**/*.py (recursive)'
    digest = hashlib.sha256()
    for k in sorted(files):
        digest.update(('%s=%s;' % (k.replace(os.sep, '/'), files[k])).encode())
    out['code_sha256'] = digest.hexdigest()[:16]

    data = {}
    for attr in ('records', 'monitor', 'queries', 'connectivity_json'):
        path = getattr(a, attr, None)
        if not path or not isinstance(path, str):
            continue
        if not os.path.exists(path):
            data[attr] = {'path': path, 'sha256': None,
                          'note': 'path does not exist at fingerprint time'}
            continue
        h = hashlib.sha256()
        n = 0
        with open(path, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b''):
                h.update(chunk)
                n += len(chunk)
        data[attr] = {'path': path, 'sha256': h.hexdigest()[:16], 'bytes': n}
    out['data_files'] = data
    return out


def _reserve_run_dir(run_dir: str, *, op: str) -> str:
    """ATOMICALLY reserve a run directory, before any log or artifact is opened.

    The marker check below catches a SEQUENTIAL collision -- a second run launched into a
    directory that already holds a completed run. It cannot catch a CONCURRENT one: two
    processes starting within the same second both see an empty directory, both pass the
    check, and both proceed. Check-then-act is not mutual exclusion.

    `os.mkdir` is atomic on POSIX: exactly one caller creates the directory and every
    other gets EEXIST, with no window between testing and taking. That is the whole
    mechanism. An O_EXCL file would do equally well; a directory is used because the
    holder's identity can then be written INSIDE it after the race is already won, so the
    reservation never depends on the contents being readable.

    A STALE LOCK IS NOT BROKEN AUTOMATICALLY. Auto-breaking on age or on a dead pid
    reintroduces exactly the race this removes -- two processes can both judge a lock
    stale and both break it. It refuses and names the holder instead, and a human removes
    the directory. The remedy is one `rmdir` and it is auditable; a silent takeover is
    neither.

    The lock is released on normal interpreter exit, so a COMPLETED run leaves no lock
    behind. That is deliberate: the two guards then compose rather than overlap -- this
    one refuses a concurrent start, the marker check refuses a start into a finished run.
    A run killed by SIGKILL leaves the lock, which is the safe direction.
    """
    os.makedirs(run_dir, exist_ok=True)
    lock = os.path.join(run_dir, '.sarsmith_run.lock')
    try:
        os.mkdir(lock)                      # ATOMIC: the reservation itself
    except FileExistsError:
        holder = '(no holder.json; the holder had not written it yet, or was killed)'
        try:
            with open(os.path.join(lock, 'holder.json')) as fh:
                h = json.load(fh)
            holder = ('pid %s on %s, op %r, started %s'
                      % (h.get('pid'), h.get('host'), h.get('op'), h.get('started')))
        except Exception:
            pass
        raise ConfigError(
            'run directory %r is already RESERVED by another process: %s. Refusing to '
            'start a second concurrent run in it -- two writers append to the same '
            'train_log.jsonl and overwrite the same checkpoints, and neither raises an '
            'error. Use a different --run-dir. If you are certain no process is running, '
            'remove %r by hand; it is not broken automatically, because two processes can '
            'both decide a lock is stale and both take it.' % (run_dir, holder, lock))
    try:
        with open(os.path.join(lock, 'holder.json'), 'w') as fh:
            json.dump({'pid': os.getpid(), 'host': socket.gethostname(), 'op': op,
                       'started': time.strftime('%Y-%m-%dT%H:%M:%S'),
                       'argv': sys.argv[:12]}, fh, indent=2)
    except Exception:
        pass                                # identity is diagnostic; the lock is the lock
    import atexit as _atexit

    def _release():
        try:
            os.remove(os.path.join(lock, 'holder.json'))
        except Exception:
            pass
        try:
            os.rmdir(lock)
        except Exception:
            pass
    _atexit.register(_release)
    return lock


def _parse_field_weights(a) -> dict:
    """FIELD=VALUE pairs from --field-weight, validated as a pair before the value.

    A malformed pair is REFUSED rather than skipped: `--field-weight hypothesis:0.5`
    would otherwise be dropped and the run would train at reference weights while its own
    command line said it did not. Whether the FIELD exists is checked in
    TrainConfig.field_weights, which is the thing that knows the task's fields.
    """
    out = {}
    for item in (getattr(a, 'field_weight', None) or []):
        if '=' not in item:
            raise ConfigError('--field-weight expects FIELD=VALUE, got %r' % item)
        k, _, v = item.partition('=')
        k = k.strip()
        if not k:
            raise ConfigError('--field-weight has an empty field name: %r' % item)
        try:
            out[k] = float(v)
        except ValueError:
            raise ConfigError('--field-weight %r has a non-numeric value %r' % (k, v))
    return out


def _monitor_reference_weights(task: str) -> dict:
    """The monitor's field weights, PINNED at the reference configuration.

    Built from TrainConfig's own defaults -- structure_weight 1.0 -- rather than a
    literal, so it tracks whatever field_weights() means without inheriting the RUN's
    weighting. The monitored value therefore stays comparable across runs that train
    under different weights, which is the only way an ablation on the training weight
    can be read at all.
    """
    from .trainer import TrainConfig as _TC
    return _TC(task=task).field_weights()


def echo_config(a, resolved: Optional[dict] = None) -> dict:
    """Print what ACTUALLY ran, not what the default was. Returns the echoed dict so the
    same values land in the run's evidence file."""
    # THE TEST OF THIS FILE IS WHETHER A RECONCILIATION CAN BE DONE FROM IT ALONE. Three times
    # in one day the resolved config could not answer a question the audit asked, because the
    # quantity governing the run was not in it: `k` (the budget: the slot count had to be read
    # from the output), and the parse policy (a matched-comparison requirement, absent entirely).
    # A file whose purpose is to state what the run was configured to do has to carry everything
    # the audit will later need to check, so `k`, `budget_k` and the resolved parse policy are
    # now echoed with the rest.
    # FOURTH INSTANCE of the same gap, found by the tiny end-to-end run: the config could
    # not show that early stopping was enabled, nor on which panel, nor the epoch budget.
    # `monitor` and `epochs` were simply absent, so an auditor reading this file would
    # conclude early stopping was OFF on a run where it demonstrably ran -- the training
    # log said [earlystop] on every evaluation. An absent field reads as a disabled
    # feature, which is the same failure as a defaulted return: the artifact answers a
    # question it does not actually know the answer to.
    keys = ('op', 'model', 'records', 'monitor', 'queries', 'run_dir', 'tasks',
            'pocket_mode', 'rank', 'alpha', 'dropout', 'lr', 'accum', 'epochs', 'steps',
            'max_episodes', 'arms', 'exclude_disconnected', 'save_every', 'warmup_frac',
            'clip', 'max_len', 'seed', 'dtype', 'device_map',
            'quantization', 'sampler', 'threshold', 'resume_from', 'k', 'budget_k',
            'method', 'frozen', 'decoding', 'structure_weight',
            'no_early_stop', 'eval_every', 'data_seed',
            'reasoning_multiplicity_alpha', 'reasoning_repetition_mode',
            'reasoning_text_cap', 'normalization',
            # TARGET_MODULES WAS ABSENT ENTIRELY, not present-with-None. A Q/V-only arm's whole
            # identity is WHICH MODULES IT ADAPTS, and its artifact recorded nothing about that:
            # `--target-modules q_proj v_proj` was on the command line and `target_modules`
            # appeared 0 times in resolved_config.json. A .get() on it returns None, which reads
            # as "recorded as None" and is in fact "never recorded" -- the absent-versus-
            # present-with-None distinction, in the one field that distinguishes the arm.
            # train_diagnostic is here for the same reason: an arm whose gap column exists only
            # because that flag was passed must record that it was passed.
            'target_modules', 'train_diagnostic')
    out = {k: getattr(a, k, None) for k in keys}
    # ABSENT AND PRESENT-WITH-NONE ARE DIFFERENT STATES, and the v9.3 production runs
    # show why: `structure_weight` is not a key in their resolved_config at all, so a
    # reader doing .get('structure_weight') gets None and concludes the field was
    # unweighted, when every one of those runs trained at an effective 1.0. The
    # EFFECTIVE value is echoed here, defaulted explicitly rather than left to getattr.
    if out.get('structure_weight') is None:
        out['structure_weight'] = 1.0
    # THE RESOLVED WEIGHTS, NOT JUST THE FLAG. `--field-weight hypothesis=0.5` records
    # what was ASKED; what the run optimized is the dict after structure_weight and the
    # overrides are composed. A reader reconstructing the ablation from the flag alone
    # would have to re-derive that composition and could get it wrong, so both go in,
    # alongside the monitor's weights -- which differ on purpose, and whose difference is
    # the whole reason a reweighted run is still comparable to the reference.
    out['field_weight_overrides'] = _parse_field_weights(a)
    try:
        _tasks = [t for t in (getattr(a, 'tasks', None) or []) if t in TASK_SPECS]
        out['resolved_field_weights'] = {
            t: TrainConfig(
                task=t,
                structure_weight=out['structure_weight'],
                field_weight_overrides=out['field_weight_overrides']).field_weights()
            for t in _tasks}
        out['monitor_reference_weights'] = {t: _monitor_reference_weights(t)
                                            for t in _tasks}
        # RENAMED, because the old name asserted a property this comparison cannot test.
        #
        # It was `monitor_is_decoupled_from_training_weights`, and it reads as a verdict on
        # the ARCHITECTURE. It is not one: it compares two weight dicts, so a run at the
        # reference configuration -- where training and monitor weights coincide
        # numerically -- reported False while the monitor was fully decoupled. A BIU probe
        # at structure_weight 1.0 was read that way and escalated as a possible regression.
        #
        # Worse, it cannot detect the defect it appears to guard. It re-derives the pinned
        # weights by calling _monitor_reference_weights() itself, instead of reading what
        # the monitor call site actually passes, so regressing that call site back to
        # cfg.field_weights() would leave this value completely unchanged.
        #
        # The authoritative field is `monitor_weights_follow_training_weights` in the
        # early-stopping report's per-evaluation detail, which is recorded FROM the monitor
        # path, and whose decisive assertion is that the monitored value equals the
        # UNWEIGHTED aggregate of the per-field values.
        out['monitor_weights_differ_from_training_numerically'] = (
            out['resolved_field_weights'] != out['monitor_reference_weights'])
        out['monitor_weight_source'] = (
            'pinned_reference_configuration (TrainConfig defaults); the monitor NEVER '
            'reads the run weighting. This states the MECHANISM; it is not a measurement '
            'of it -- for that read monitor_weights_follow_training_weights in the '
            'early-stopping report detail.')
        out['monitor_is_decoupled_from_training_weights'] = (
            'RENAMED: this key asserted an architectural property that its computation '
            '(a numeric comparison of two weight dicts) could not test, and reported '
            'False on every run at the reference weights. See '
            'monitor_weights_differ_from_training_numerically and monitor_weight_source.')
    except Exception as exc:
        out['resolved_field_weights'] = None
        out['resolved_field_weights_error'] = '%s: %s' % (type(exc).__name__, exc)
    out['source_fingerprint'] = _source_fingerprint(a)
    out['rendered_prompt_sample'] = _rendered_prompt_sample(a)
    out['config_path'] = getattr(a, 'config', None)
    out['template_version'] = TEMPLATE_VERSION
    out['early_stopping_enabled'] = bool(getattr(a, 'monitor', None))
    out['output_contract_version'] = OUTPUT_CONTRACT_VERSION
    # Recorded so verification 3 -- identical primary parsing policy within a matched comparison
    # -- can be checked RESOLVED CONFIG TO RESOLVED CONFIG, which is how it was specified and
    # which was impossible while this field did not exist.
    from .decode import POLICY_STRICT as _PS
    out['parse_policy_resolved'] = (
        dict(resolved.get('parse_policy')) if resolved and resolved.get('parse_policy')
        else {'_default': _PS,
              '_note': 'uniform default; no per-method policy. A per-method entry here means a '
                       'matched comparison is being read by two different parsers.'})
    # DERIVED HERE, not read off `a`, because echo_config runs BEFORE op_infer sets that
    # attribute -- reading it there recorded `null` and a null would be indistinguishable from
    # "no flags were passed". Each echoed value says whether it was DECLARED on the command line
    # or is this parser's default, so `budget_k: 50` in a direct run cannot read as a budget
    # somebody chose when it is a default that governs nothing.
    import sys as _sys
    _argv = set(_sys.argv)
    out['flag_provenance'] = {
        k: ('declared_on_command_line' if ('--' + k.replace('_', '-')) in _argv
            else 'parser_default_not_passed')
        for k in ('k', 'budget_k', 'seed', 'dtype', 'device_map', 'decoding',
                  'steps', 'epochs', 'accum', 'lr', 'warmup_frac', 'sampler',
                  'arms', 'max_episodes', 'target_modules', 'train_diagnostic')}
    out['flag_provenance']['_note'] = (
        'a value marked parser_default_not_passed was NOT chosen for this run. For a direct '
        'arm --budget-k governs nothing at all and is rejected at parse time; --k is the budget.')
    # STEPS AND EPOCHS ARE RECORDED BECAUSE THEIR DEFAULTS WERE THE LAUNCH BLOCKER, and the
    # mechanism built to say whether a value was chosen or defaulted did not cover the one
    # flag whose default is the defect. The collision is exact: --steps defaults to 20 and
    # --epochs to 0, so an invocation passing NEITHER records `steps 20, epochs 0,
    # config_path None` -- character-for-character what a deliberately-20-step probe records.
    # The artifact could not tell a chosen 20 from a defaulted one, and the only surviving
    # route to the answer was a local copy of a submitted script whose job had already been
    # purged from the scheduler. That is luck, not a mechanism.
    #
    # The four production arms happen to be provable without this, because they record
    # `steps: 0` and the default is 20 -- a 0 is not reachable from that default, and
    # `config_path: None` rules out the config-nested reset. A recorded 20 has no such
    # argument available, which is precisely why this is needed.
    # ARMS AND MAX_EPISODES GATE THE POPULATION, and neither was recorded until an M5-H arm
    # trained on a third of its panel. `--arms` defaults to all four production arms and
    # shared_episodes() keeps a row only if EVERY arm in that union can train on it -- which
    # requires a strategy -- so a hypothesis-only task silently lost 11,601 of 18,945 rows and
    # 1,990 of 2,977 unique hypotheses. The run was correct in its task, its panel and its seed,
    # and measured a different population than its name claimed.
    #
    # resolved_config recorded `arms: None`: the DEFAULT rather than the four arms it resolved
    # to, so the artifact could not show what was applied and the only evidence was a log line.
    # `max_episodes: 0` has the same shape -- a chosen 0 and a defaulted 0 are identical in the
    # artifact, and that flag caps the episode count through the same function.
    out['flag_provenance']['_population_note'] = (
        'arms and max_episodes BOTH gate which records reach the sampler, through '
        'shared_episodes(). arms marked parser_default_not_passed means ALL FOUR PRODUCTION '
        'ARMS were intersected, which requires a strategy and a product: for a '
        'partial-supervision task that silently removes every hypothesis-only row. Read '
        'resolved_budget.per_epoch_units against the panel\'s own group count before '
        'quoting any coverage figure.')
    out['flag_provenance']['_budget_note'] = (
        'steps/epochs provenance decides whether a budget was CHOSEN. steps=20 with '
        'epochs=0 and both marked parser_default_not_passed is the no-budget-given case; '
        'the preflight refuses it when the resulting schedule has no trained evaluation '
        'point, and resolved_budget.json records budget_source for the run that did start.')
    if resolved is not None:
        out['config_resolved'] = {k: v for k, v in resolved.items() if not k.startswith('_')}
    print('[config] resolved run configuration:')
    for k in sorted(out):
        if k != 'config_resolved':
            print('    %-16s %s' % (k, out[k]))
    return out


OPS = {'lengths': op_lengths, 'probe': op_probe, 'adapters': op_adapters,
       'overfit': op_overfit, 'train': op_train, 'resume': op_resume,
       'resume-compare': op_resume_compare, 'onetomany': op_onetomany,
       'infer': op_infer, 'select-dryrun': op_select_dryrun,
       'monitor-score': op_monitor_score}


def main(argv=None):
    p = argparse.ArgumentParser(prog='sarsmith_model.cli')
    p.add_argument('op', choices=sorted(OPS))
    p.add_argument('--model', default=backbone.DEFAULT_MODEL_PATH)
    p.add_argument('--records', default=None)
    p.add_argument('--monitor', default=None,
                   help='the monitor-only panel. select-dryrun proves the consumed '
                        'training selection is disjoint from it; there is deliberately '
                        'NO default, because a monitor panel nobody named is a monitor '
                        'panel nobody checked.')
    p.add_argument('--out', default=None)
    p.add_argument('--run-dir', default=None)
    p.add_argument('--tasks', nargs='*', default=None)
    p.add_argument('--adapter', default='M1')
    p.add_argument('--method', default=None,
                   help='decode under this METHOD id (M0-Y, M0-HSY, ...) instead of the '
                        'method whose id equals the task. Required for arm M0, whose two '
                        'methods run tasks M1 and M2 on the frozen backbone.')
    p.add_argument('--connectivity-json', default=None,
                   help="path to the data owner's CONNECTIVITY.json. Defaults to the "
                        'directory the records panel came from, then the repo-relative '
                        'location. Needed when the panels live outside a checkout, as they '
                        'do on A100-B.')
    p.add_argument('--queries', default=None,
                   help='an INPUTS-ONLY query panel (E1Dev_inputs.json or a flat JSONL), '
                        'read with inference.load_queries so its input-only guard runs. '
                        'Mutually exclusive with --records, which reads a groups panel: '
                        'they are different artifacts and the generating arms use this one.')
    p.add_argument('--scoring-only', default=None,
                   help='path to E1Dev_scoring_only.json. Supplying it records in the '
                        'manifest that THIS run joined the absent paper_id through it; '
                        'omitting it records that this run did not. Either is honest, '
                        'silence is not -- a manifest is immutable evidence and has to '
                        'explain its own nulls at the time it is written.')
    p.add_argument('--frozen', action='store_true',
                   help='arm M0: decode from the FROZEN backbone with no adapter '
                        'attached. Without this the task name becomes an adapter name and '
                        'a fresh LoRA is attached; its B=0 init makes it an identity, so '
                        'the numbers would look right for a reason that is PEFT\'s '
                        'default rather than our intent.')
    p.add_argument('--adapter-path', nargs='*', default=None,
                   help='NAME=/path/to/checkpoint_dir, repeatable')
    p.add_argument('--pocket-mode', default='none', choices=('none', 'residues', 'contacts'))
    p.add_argument('--rank', type=int, default=32)
    p.add_argument('--alpha', type=int, default=64)
    p.add_argument('--dropout', type=float, default=0.05)
    p.add_argument('--lr', type=float, default=None,
                   help='REQUIRED. No default: a default here cannot be told from a '
                        'chosen value in the artifact, and five arms ran at 1e-4.')
    p.add_argument('--accum', type=int, default=16)
    p.add_argument('--train-diagnostic', default=None,
                   help='a FIXED training subset scored in EVAL MODE at every evaluation, so '
                        'the gap is a matched measurement rather than eval-mode validation '
                        'against a single train-mode minibatch. These rows are TRAINED ON and '
                        'are not a second validation set.')
    # ITEM E(a): the mechanism test for early stopping. The monitored value is the
    # UNWEIGHTED mean of the per-field losses, and _structure is 50% of M1's and M3-M's
    # weight, so a field that saturates near 0.01 by step 10 can hold the mean down and
    # make later content gains fall under the 0.5% improvement threshold. Lowering this
    # tests that mechanism directly. It does NOT change the monitor's aggregation, which
    # stays the unweighted mean -- only the TRAINING weight moves.
    p.add_argument('--no-early-stop', action='store_true',
                   help='keep evaluating and recording the monitor, but never act on the '
                        'stop verdict (the verdict is still written to the report)')
    p.add_argument('--eval-every', type=int, default=0,
                   help='evaluate every N optimizer steps instead of at epoch fractions; '
                        'needs --patience-epochs (cadence-invariant patience) or '
                        '--no-early-stop, because patience counted in EVALUATIONS makes a '
                        'denser cadence silently shorten training')
    p.add_argument('--patience-epochs', type=float, default=None,
                   help='patience in EPOCHS instead of evaluations: stop when this much '
                        'training has passed with no improvement, however many evaluations '
                        'occurred. Decouples the stopping budget from --eval-every. Default '
                        'unset, so evaluation-counted patience and every completed run\'s '
                        'behaviour are unchanged')
    p.add_argument('--data-seed', type=int, default=None,
                   help='seed for DATA ORDER only, leaving weight init on --seed; '
                        'defaults to --seed so existing runs are unchanged')
    p.add_argument('--checkpoints', nargs='+', default=[],
                   help="checkpoint dirs to re-score; the literal 'frozen' scores step 0 "
                        'through the identical path (fresh adapter, B=0, identity)')
    p.add_argument('--expect', nargs='+', default=[],
                   help='originally-recorded aggregate monitor value per checkpoint, in '
                        'the same order: the correctness control')
    p.add_argument('--field-weight', action='append', default=None,
                   metavar='FIELD=VALUE',
                   help='per-field loss weight override, repeatable, e.g. '
                        '--field-weight hypothesis=0.5 --field-weight strategy=0.5. '
                        'An unknown field name is a hard error, never ignored. The '
                        'MONITOR is unaffected: it is pinned at the reference weights, '
                        'so a reweighted run is still measured on the same ruler.')
    p.add_argument('--normalization', default='fixed_reference',
                   choices=('fixed_reference', 'variable'),
                   help='fixed_reference (default, REQUIRED for the weighting '
                        'comparisons) keeps each field\'s effective coefficient on a '
                        'fixed denominator, so reducing reasoning does not implicitly '
                        'raise product. variable reproduces the naive behaviour, which '
                        'inflates product share 1.47x-1.92x, and exists only so the '
                        'difference can be measured.')
    p.add_argument('--reasoning-repetition-mode', default='none',
                   choices=('none', 'inv_sqrt', 'exposure_decay', 'first_only',
                            'text_cap'),
                   help='repetition-aware reasoning supervision. THREE INDEPENDENT '
                        'configurations, never combined: inv_sqrt = 1/sqrt(m) frequency '
                        'correction; exposure_decay = 1.0/0.5/0.25/0.1 by presentation '
                        'count of a prompt-plan combination; first_only = direct '
                        'reasoning supervision on the first presentation only; text_cap = keep '
                        '--reasoning-text-cap exposures of one NORMALIZED REASONING TEXT, keyed on '
                        'the text per field rather than on (prompt_group, plan_id). Product '
                        'weights are never touched, and the output contract is unchanged '
                        '-- reasoning stays a compulsory generated output at inference.')
    p.add_argument('--reasoning-text-cap', type=int, default=2,
                   help='for --reasoning-repetition-mode text_cap: how many supervised '
                        'exposures of ONE NORMALIZED reasoning text to keep before zeroing '
                        "that field's weight. Keyed on the TEXT, per field, NOT on "
                        '(prompt_group, plan_id): measured on this panel the text repeats '
                        '7.75 times on average against the prompt-plan key\'s 3.95, and 440 '
                        'of 1,196 hypothesis texts appear under more than one parent (max '
                        '24), so 40.3%% of rows carry text the prompt-plan key never '
                        'corrects. Product supervision is never affected.')
    p.add_argument('--reasoning-multiplicity-alpha', type=float, default=0.0,
                   help='correct reasoning over-representation: a prompt carrying m '
                        'products presents its hypothesis and strategy m times per epoch, '
                        'so those fields are scaled by 1/m**alpha. 0 = off (reference), '
                        '1 = every prompt contributes equal total reasoning, 0.5 = half. '
                        'A single-product prompt is a fixed point at every alpha.')
    p.add_argument('--structure-weight', type=float, default=1.0,
                   help='training loss weight for the _structure field (default 1.0, the '
                        'effective value of every v9.3 production run)')
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--max-len', type=int, default=2048)
    p.add_argument('--max-new-tokens', type=int, default=160)
    p.add_argument('--n-records', type=int, default=16)
    p.add_argument('--n-probe', type=int, default=6)
    p.add_argument('--seed', type=int, default=20261222)
    p.add_argument('--threshold', type=float, default=0.8)
    p.add_argument('--k', type=int, default=8)
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--top-p', type=float, default=0.95)
    p.add_argument('--dtype', default='bfloat16')
    p.add_argument('--device-map', default='cuda:0')
    p.add_argument('--quantization', default=None)
    p.add_argument('--resume-from', default=None)
    p.add_argument('--resume', dest='resume_from',
                   help='alias of --resume-from, the spelling bin/sars uses')
    p.add_argument('--config', default=None,
                   help='the single configuration path (configs/covf_dev_smoke.json). '
                        'Any flag given explicitly overrides the config value.')
    p.add_argument('--target-modules', nargs='*', default=None,
                   help='omit to DISCOVER them from named_modules() at load')
    p.add_argument('--warmup-frac', type=float, default=0.03)
    p.add_argument('--lr-decay-steps', type=int, default=0,
                   help='step, counted from the END OF WARMUP, at which the cosine reaches its '
                        'floor and holds. 0 (default) = span the whole run, which is every '
                        'completed arm\'s behaviour. Note the offset: with warmup 51, a floor at '
                        'training step 343 needs 292 here, not 343. VERIFY FROM THE LR TRACE.')
    p.add_argument('--lr-floor-frac', type=float, default=0.0,
                   help='fraction of PEAK lr the cosine decays to and then HOLDS. 0.0 (default) = '
                        'cosine to zero, the pre-existing behaviour. 0.10 gives a 10%%-of-peak '
                        'tail. VERIFY FROM THE LR TRACE, never from this flag.')
    p.add_argument('--clip', type=float, default=1.0)
    p.add_argument('--epochs', type=int, default=0,
                   help='with --steps 0, derive the step count from the panel size')
    p.add_argument('--save-every', type=int, default=0)
    p.add_argument('--buffer-best', action='store_true',
                   help='Persist the best adapter at every full save and at termination. '
                        'Keep intermediate minima in CPU memory until superseded or saved.')
    p.add_argument('--sampler', default='grouped',
                   choices=('grouped', 'row_uniform', 'product_coverage',
                            'global_product_dedup', 'reasoning_cap1', 'reasoning_cap2', 'final_rotation'))
    p.add_argument('--max-episodes', type=int, default=0,
                   help='cap EPISODES (not rows); 0 means all')
    p.add_argument('--exclude-disconnected', action='store_true',
                   help='derive and apply THIS panel\'s connectivity exclusion list '
                        '(never copy the dev panel\'s -- the two give different '
                        'membership and both are correct). Salt and multi-fragment-defect '
                        'counts are reported separately, complement printed even at zero. '
                        'No desalting.')
    p.add_argument('--comparator-axis', default=None,
                   help="which axis this row_uniform run probes: completion_fanout or "
                        "target_repetition. Recorded in the evidence file so a pair of "
                        "comparator runs is not read as one control run twice.")
    p.add_argument('--arms', nargs='*', default=None,
                   help='the arms that must share this panel; an episode is kept only '
                        'if every one of them can train on it. Default: all four.')
    p.add_argument('--decoding', default='chemdfm_base',
                   help='decoding profile name resolved by inference.resolve_decoding')
    p.add_argument('--budget-k', type=int, default=50)
    p.add_argument('--n-plans', type=int, default=5)
    p.add_argument('--n-products', type=int, default=10)
    p.add_argument('--root-seed', type=int, default=20261222)
    p.add_argument('--backbone-revision', default=None)
    p.add_argument('--tolerance', type=float, default=1e-3,
                   help='resume-compare: allowed absolute logit/loss deviation')
    p.add_argument('--save-adapter', action='store_true')
    p.add_argument('--hand-written', action='store_true',
                   help='mark the evidence file: these records are hand-written, not '
                        'from the data owner panel')
    given = set()
    for tokarg in (argv if argv is not None else sys.argv[1:]):
        if tokarg.startswith('--'):
            given.add(tokarg[2:].split('=', 1)[0].replace('-', '_'))
    a = p.parse_args(argv)

    resolved = None
    if a.config:
        resolved = load_config(a.config, a.op)
        # An explicitly given flag always wins over the config, so a one-off override
        # never requires editing the shared config file.
        for key, val in resolved.items():
            if key.startswith('_') or key not in vars(a):
                continue
            if key in given or (key == 'resume_from' and 'resume' in given):
                continue
            setattr(a, key, val)

    # BUDGET RESOLUTION, OUTSIDE the --config block.
    #
    # THE P0 DEFECT THIS FIXES: this reset used to live inside `if a.config`, and --steps
    # defaults to 20 while the epoch derivation in op_train requires steps <= 0. The
    # documented E2 reference invocation passes --epochs and no --steps and no --config, so
    # it resolved to a TWENTY-STEP run -- one that finishes before its first trained
    # evaluation, completes, logs cleanly and writes checkpoints. Every completed run
    # escaped only because run_carry_to_162.sh passes an explicit `--steps 0`.
    if a.op == 'train':
        _ambiguous = ('steps' in given and a.steps > 0 and 'epochs' in given and a.epochs
                      and getattr(a, 'sampler', 'grouped') == 'grouped')
        if _ambiguous:
            p.error(
                'both --epochs %d and --steps %d were given for the grouped sampler, which '
                'specifies the horizon TWICE. Resolving that silently is how a run ends up '
                'with a budget nobody chose. Pass --epochs alone to derive the budget, or '
                '--steps alone for an explicit horizon. (`--steps 0` with --epochs is the '
                'launcher idiom and means "derive"; non-grouped samplers require an '
                'explicit --steps and ignore --epochs.)' % (a.epochs, a.steps))
        if 'steps' not in given and a.epochs:
            a.steps = 0                      # derived from the panel size in op_train

    if not a.run_dir:
        p.error('--run-dir is required (or set hardware.scratch and run_id in --config)')
    # monitor-score reads ONLY the monitor panel: it re-scores existing checkpoints and
    # never touches the fit records, so requiring --records would force a caller to pass
    # a training panel the op does not read -- an argument that must be supplied but has
    # no effect is worse than absent, because it looks like it was used.
    if (a.op not in ('resume-compare', 'monitor-score') and not a.records
            and not (a.op == 'infer' and getattr(a, 'queries', None))):
        p.error('--records is required for op %r (or --queries for infer, or set '
                'data.panel_dir in --config)' % a.op)
    if (getattr(a, 'eval_every', 0) and not getattr(a, 'no_early_stop', False)
            and not getattr(a, 'patience_epochs', None)):
        # The refusal is CORRECT while patience is counted in EVALUATIONS: a denser cadence
        # then silently shortens training, so the knob would appear to improve the curve while
        # cutting the run. It is lifted by --patience-epochs, which expresses patience in a
        # unit that does NOT move with the cadence, and not by --no-early-stop alone.
        p.error('--eval-every needs either --patience-epochs (patience in a unit that does '
                'not change with the cadence) or --no-early-stop. Patience counted in '
                'EVALUATIONS makes a denser cadence silently shorten training; refusing '
                'rather than quietly changing the stopping budget.')
    if a.op == 'monitor-score':
        if not a.monitor:
            p.error('--monitor is required for op \'monitor-score\': it is the panel the '
                    'checkpoints are re-scored on')
        if not a.checkpoints:
            p.error('--checkpoints is required for op \'monitor-score\': scoring nothing '
                    'would write an empty report that reads like a completed run')
    # Seed BEFORE anything builds a model: LoRA A is kaiming-initialized at attach time,
    # so seeding later leaves the adapter's starting point process-dependent and two
    # "identical" runs diverge from step 1 even with dropout off. (Found by the CPU
    # resume smoke: the control's step-1 loss moved between processes.)
    try:
        import torch as _torch
        _torch.manual_seed(a.seed)
        if _torch.cuda.is_available():
            _torch.cuda.manual_seed_all(a.seed)
    except Exception:
        pass
    import random as _random
    _random.seed(a.seed)
    # A RUN DIRECTORY WITH A PRIOR RUN IN IT REFUSES A FRESH START.
    #
    # A double-dispatch sent a second `train` into a directory whose first run had
    # already COMPLETED all 162 steps. Nothing refused, warned or locked. The second run
    # appended 46 rows to train_log.jsonl -- leaving a clean backwards jump 161 -> 0 at
    # row 162 -- overwrote command.txt and resolved_config.json, erased the launcher's
    # stdout, and would have overwritten the first run's checkpoints within five minutes.
    # The result survived only because early_stopping.json happened not to be rewritten
    # before the second run was killed.
    #
    # "Do not overwrite an existing run" was a disposition with no mechanism behind it.
    # This is the mechanism. There is deliberately NO override flag: the remedy is a new
    # directory, which costs nothing, and a bypass would be used in exactly the hurried
    # circumstances that produced the collision.
    #
    # --resume-from is the legitimate way to continue into an existing directory and is
    # exempt; it restores the step counter instead of restarting at zero.
    if a.op == 'train' and not getattr(a, 'resume_from', None) and os.path.isdir(a.run_dir):
        import glob as _glob
        found = []
        for pat, what in (('early_stopping.json', 'a completed early-stopping report'),
                          ('train_log.jsonl', 'a training log'),
                          ('train_*.json', 'a run evidence file'),
                          ('ck_step_*', 'a checkpoint'),
                          ('snapshot_best_step_*', 'a best-snapshot')):
            hits = _glob.glob(os.path.join(a.run_dir, pat))
            if hits:
                found.append('%s (%s)' % (what, os.path.basename(sorted(hits)[0])))
        if found:
            p.error(
                'run directory %r already contains %s. Refusing to start a fresh run at '
                'step 0 in it: a second writer appends to train_log.jsonl, overwrites '
                'resolved_config.json and will overwrite the checkpoints, and none of '
                'that raises an error -- the contamination is only visible afterwards as '
                'a backwards jump in the step column. Use a new --run-dir, or '
                '--resume-from to continue the existing run.'
                % (a.run_dir, '; '.join(found)))
    # ATOMIC RESERVATION, before resolved_config.json or command.txt is opened. The
    # marker check above handles the sequential case; this handles the concurrent one.
    if a.op in ('train',):
        _reserve_run_dir(a.run_dir, op=a.op)
    os.makedirs(a.run_dir, exist_ok=True)
    dump(echo_config(a, resolved), os.path.join(a.run_dir, 'resolved_config.json'))
    with open(os.path.join(a.run_dir, 'command.txt'), 'a') as fh:
        fh.write('%s  %s\n' % (time.strftime('%Y-%m-%dT%H:%M:%S'),
                               ' '.join(sys.argv if argv is None else [a.op] + list(argv))))
    return OPS[a.op](a)


if __name__ == '__main__':
    main()
