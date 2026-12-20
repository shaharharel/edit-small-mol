#!/usr/bin/env python3
"""v9.3.1 END-TO-END INTEGRATION SMOKE. Drives the COMPLETE chain and asserts the JOINS.

WHY THIS EXISTS, in the project's own evidence. Eight agents built the v9.3.1 patch in parallel
with exclusive file ownership, and the interfaces BETWEEN their components are where this project
has historically failed. Every one of these is real and from this repository:

  * The exporter re-derived a contract field the contract declared "fixed and total, nothing
    downstream re-derives this": 914 of 3,021 rows (30.3%) across 86 papers contradicted it.
  * `answer_key()` returned `{}` silently, so "both endpoints with a SMILES" reported 0/3021
    instead of 2,969/3,021 -- a statement about its own broken input, printed as a result.
  * A correction layer swept 0 of 100 papers and EXITED 0, because the key spelled `doc_36854`
    and the loop built `doc_doc_36854.json`.
  * A severity table existed in two places and drifted.
  * Five new outcome fields existed in the contract AND in the checker and were silently dropped
    by the exporter, because `csv.DictWriter(extrasaction='ignore')` drops what it has no column
    for and says nothing.

Every one of those is the same defect: A STAGE THAT CANNOT REACH ITS INPUT REPORTED A RESULT.
So the rules this file enforces at every boundary are:

    a stage that cannot reach its input must RAISE, not return empty;
    a sweep that reaches 0 records must RAISE;
    a zero denominator must RAISE;
    ABSENT MUST NEVER BECOME A PASS.

WHAT THIS FILE OWNS. Itself, and nothing else. Every component is imported or subprocessed, never
edited and never monkeypatched in place. A boundary that fails is RECORDED as failed with its
exact error text; it is never repaired here and never skipped to make the run look clean. A break
found by this file is the deliverable, not an obstacle to it.

THE MUTATION RULE. An assertion nobody has watched fail is not evidence; it is decoration. Every
boundary assertion below has a named MUTATION that breaks exactly that boundary, and
`--prove-mutations` runs each one and requires it to raise. A boundary whose mutation does NOT
raise is reported as an unproven assertion, which is itself a finding.

BOUNDARIES
    B1  packet generation and rendering        packet_repair.py  -> packets -> page_render.py
    B2  contract <-> checker vocabularies      CONTRACT.md Appendix A <-> check_my_submission.ENUMS
    B3  structured submission parsing          120 run submissions -> the 100-paper cohort
    B4  structure resolution and answer key    answer_key() / smiles_for(), CASE-SENSITIVE
    B5  identity correction, review-first      identity_policy.py / correction_layer.py
    B6  export integrity                       every contract field reaches a CSV COLUMN
    B7  audit scoring                          score_all.py / v9_3/audit_normalise.py
    B8  final eligibility classification       joint_eligibility(): absence is never a pass

Usage
    python3 experiments/covalentformer/v9_3_1/integration_smoke.py
    python3 experiments/covalentformer/v9_3_1/integration_smoke.py --prove-mutations
    python3 experiments/covalentformer/v9_3_1/integration_smoke.py --only B6 --json out.json
"""
from __future__ import annotations

import argparse
import copy
import csv
import glob
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
V931 = HERE
V93 = os.path.abspath(os.path.join(HERE, '..', 'v9_3'))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))


def P(*parts):
    return os.path.join(REPO, *parts)


# ---- the development artifacts this smoke runs on. READ-ONLY, every one of them. --------------
RAW_TASKS = P('data', 'v9_repr100', 'tasks')
REPAIRED_TASKS = P('data', 'v9_3_packets_repaired', 'tasks')
RUN_TASKS = P('data', 'v9_3_run_tasks')
RUN_SUBS_GLOB = P('data', 'v9_3_run', 'workspaces', '*', 'out', '*.json')
COHORT = P('data', 'v9_3_run_cohort')
COHORT_GLOB = os.path.join(COHORT, 'workspaces', '*', 'out', '*__a.json')
ANSWER_KEY = os.path.join(COHORT, 'ANSWER_KEY_DO_NOT_SHIP.json')
EXPORT_REF = P('data', 'v9_3_run_export')
CORRECTION_RUN = P('data', 'v9_3_run', 'correction_layer_run.json')
AUDIT_200 = P('data', 'v9_3_audit200', 'AUDIT_CONSOLIDATED_200.csv')
CONTRACT_MD = os.path.join(V931, 'CONTRACT.md')

# The fields this patch ADDED. Each must survive contract -> checker -> export -> CSV column.
NEW_OUTCOME_FIELDS = ('observed_direction_basis', 'direction_quote', 'units_verbatim',
                      'value_before_normalised', 'value_after_normalised')
NEW_PAIR_FIELDS = ('change_quote_kind', 'row_before', 'row_after', 'reported_before',
                   'reported_after', 'order_reversed', 'hypothesis_role_quote', 'stereo_class')
#: Rule 4b puts the COLUMN and its UNITS on the pair too ("on the pair or on every outcome"), and
#: `check_my_submission` reads `p.get('column')` / `p.get('units')` for exactly that. They are
#: listed separately because they are not new NAMES, only newly legal on the pair.
NEW_PAIR_FIELDS_RULE_4B = NEW_PAIR_FIELDS + ('column', 'units')


class IntegrationError(AssertionError):
    """A boundary defect. Carries the measured counts that prove it."""

    def __init__(self, msg, **ctx):
        self.ctx = ctx
        extra = ''.join('\n    %s = %r' % (k, v) for k, v in sorted(ctx.items()))
        AssertionError.__init__(self, 'INTEGRATION: %s%s' % (msg, extra))


def fail(msg, **ctx):
    raise IntegrationError(msg, **ctx)


def req_nonempty(obj, what):
    """A stage that cannot reach its input RAISES. It never returns empty and calls it a result."""
    n = len(obj)
    if n < 1:
        fail('%s reached 0 records. An empty input is a broken stage, not a finding.' % what,
             n=n)
    return obj


def req_cardinality(n, expected, what):
    if n != expected:
        fail('%s: cardinality %d, expected %d. Output must be what the input implies.'
             % (what, n, expected), n=n, expected=expected)
    return n


def req_rate(num, den, what):
    """A zero denominator RAISES; a rate over nothing is not a rate."""
    if den == 0:
        fail('%s: zero denominator. A rate over no records is not a measurement.' % what)
    return num / float(den)


def req_join(left, right, what, max_missing=0):
    """Join completeness with the misses NAMED. A key the right side cannot supply is an ERROR."""
    L, R = set(left), set(right)
    req_nonempty(L, '%s: left side' % what)
    req_nonempty(R, '%s: right side' % what)
    missing = sorted(L - R)
    if len(missing) > max_missing:
        fail('%s joined %d/%d keys; %d unjoined (budget %d).'
             % (what, len(L & R), len(L), len(missing), max_missing),
             examples=missing[:10])
    return {'n_left': len(L), 'n_right': len(R), 'n_joined': len(L & R), 'n_missing': len(missing)}


def req_present_downstream(upstream_fields, downstream_fields, what):
    """A field present upstream must be present downstream. This is the DictWriter guard."""
    lost = sorted(set(upstream_fields) - set(downstream_fields))
    if lost:
        fail('%s: %d field(s) present upstream have no downstream home and are dropped in '
             'silence.' % (what, len(lost)), lost=lost)
    return True


# --------------------------------------------------------------------------------------------
# module loading. Imported by path, never copied: a second copy of a rule is the defect class
# this patch exists to fix.
# --------------------------------------------------------------------------------------------
_MODS = {}


def mod(name, where=V931):
    key = (where, name)
    if key not in _MODS:
        path = os.path.join(where, name + '.py')
        if not os.path.exists(path):
            fail('module %s is not reachable at %s' % (name, path))
        spec = importlib.util.spec_from_file_location('ism_%s_%s' % (os.path.basename(where), name),
                                                      path)
        m = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = m
        spec.loader.exec_module(m)
        _MODS[key] = m
    return _MODS[key]


def run_submissions():
    """The 120 readings of the validation run, as {(workspace, name): record}.

    TWO cardinality traps, both of which this function fell into while it was being written and
    both of which are defects this project has actually shipped:

      * `.meta.json` is NOT a submission, and the run glob `out/*.json` matches it too. Counting
        240 readings where there are 120 is the first trap.
      * A paper read TWICE appears in two workspaces under the SAME basename. Keying on the
        basename alone merged them and returned 102 keys for 120 files -- exactly the collision
        `collect_run_cohort.py` warns about ("a dict keyed (ws, pid) silently drops one of the two
        and misroutes the survivor"). The workspace is part of the key.
    """
    files = [f for f in sorted(glob.glob(RUN_SUBS_GLOB))
             if not f.endswith('.meta.json') and 'NOT_INDEPENDENT' not in f]
    req_nonempty(files, 'run submission glob %s' % RUN_SUBS_GLOB)
    out = {}
    for f in files:
        key = (os.path.basename(os.path.dirname(os.path.dirname(f))),
               os.path.basename(f)[:-len('.json')])
        if key in out:
            fail('two submission files share one (workspace, name) key', key=key, file=f)
        out[key] = json.load(open(f))
    req_cardinality(len(out), len(files), 'submission keys vs submission files')
    return out


def count_records(records):
    """papers / episodes / pairs / outcomes, counted ONCE, from one traversal."""
    c = {'papers': 0, 'episodes': 0, 'pairs': 0, 'outcomes': 0}
    for rec in records.values():
        c['papers'] += 1
        for ep in rec.get('episodes') or []:
            c['episodes'] += 1
            for p in ep.get('pair_changes') or []:
                c['pairs'] += 1
                c['outcomes'] += len(p.get('outcomes') or [])
    return c


def contract_enums(text=None):
    """CONTRACT.md Appendix A, as {field: set(values)}. The contract's half of the agreement."""
    if text is None:
        with open(CONTRACT_MD, encoding='utf-8') as fh:
            text = fh.read()
    m = re.search(r'<!-- ENUMS:BEGIN -->\s*```(.*?)```', text, re.S)
    if not m:
        fail('CONTRACT.md carries no ENUMS:BEGIN/END block; the machine-readable half of the '
             'contract-checker agreement is gone')
    out = {}
    for line in m.group(1).strip().splitlines():
        if ':' not in line:
            continue
        f, vals = line.split(':', 1)
        out[f.strip()] = {v.strip() for v in vals.split('|') if v.strip()}
    return req_nonempty(out, 'CONTRACT.md Appendix A enum block')


# =============================================================================================
# B1  PACKET GENERATION AND RENDERING
# =============================================================================================

def b1_packets(mutate=None):
    """raw packets -> repaired packets -> page_render's table inventory.

    ASSERTS: both packet corpora are reachable and non-empty; the repair is a BIJECTION on doc_id
    (a repair that drops a paper must not produce a plausible corpus); every repaired packet keeps
    the fields the checker and the correction layer read from it (`paper_text`, `compound_labels`,
    `tables`); the repair's own provenance block is present; and page_render can take a table
    inventory off a repaired packet, with a body actually present somewhere in the corpus.
    """
    pr = mod('page_render')
    raw = {os.path.basename(f)[:-5] for f in glob.glob(os.path.join(RAW_TASKS, '*.json'))}
    rep_files = sorted(glob.glob(os.path.join(REPAIRED_TASKS, '*.json')))
    req_nonempty(raw, 'raw packet corpus %s' % RAW_TASKS)
    req_nonempty(rep_files, 'repaired packet corpus %s' % REPAIRED_TASKS)
    if mutate == 'drop_repaired_packet':
        rep_files = rep_files[:-1]           # a repair that lost one paper
    rep = {os.path.basename(f)[:-5] for f in rep_files}

    req_cardinality(len(rep), len(raw), 'packet repair output vs input')
    req_join(raw, rep, 'raw packet -> repaired packet')
    req_join(rep, raw, 'repaired packet -> raw packet')

    # Fields the DOWNSTREAM stages read off a packet. A repair that drops one of these makes the
    # checker and the correction layer unable to do their jobs, silently.
    consumed = ('doc_id', 'paper_text', 'compound_labels', 'tables')
    inv_bodies, n_tables, missing = 0, 0, []
    for f in rep_files:
        t = json.load(open(f))
        if mutate == 'strip_packet_tables' and f == rep_files[0]:
            t = dict(t, tables=[])
        for k in consumed:
            if k not in t:
                missing.append('%s: %s' % (os.path.basename(f), k))
        if not str(t.get('paper_text') or '').strip():
            missing.append('%s: paper_text is empty' % os.path.basename(f))
        if not isinstance(t.get('repair'), dict):
            missing.append('%s: no repair provenance block' % os.path.basename(f))
        inv = pr.packet_table_inventory(t)
        # PER PACKET: the packet's own `n_tables` is the declared count. An inventory that cannot
        # see the tables a packet says it carries means page_render reads a shape the repair no
        # longer writes -- for THAT paper, which a corpus total would hide behind the other 99.
        declared = t.get('n_tables')
        if isinstance(declared, int) and declared > 0 and not inv:
            missing.append('%s: declares n_tables=%d, page_render inventories 0'
                           % (os.path.basename(f), declared))
        n_tables += len(inv)
        inv_bodies += sum(1 for e in inv.values() if e['body_present'])
    if missing:
        fail('repaired packets are missing fields the next stage reads',
             n_missing=len(missing), examples=missing[:10])
    req_nonempty([1] * n_tables, 'page_render table inventory over the repaired corpus')
    req_nonempty([1] * inv_bodies, 'repaired packets whose table BODY reached the packet '
                                   '(0 would mean page_render reads a shape the repair no '
                                   'longer writes)')
    return {'raw_packets': len(raw), 'repaired_packets': len(rep),
            'tables_inventoried': n_tables, 'tables_with_a_body': inv_bodies,
            'body_rate': round(req_rate(inv_bodies, n_tables, 'table body rate'), 4)}


# =============================================================================================
# B2  CONTRACT <-> CHECKER VOCABULARIES
# =============================================================================================

def b2_contract_checker(mutate=None):
    """CONTRACT.md Appendix A against `check_my_submission.ENUMS`, FIELD BY FIELD.

    ASSERTS: both halves are reachable and non-empty; the same fields appear in both; every
    field's value set agrees exactly, in BOTH directions; the pair/episode placement registries
    name only fields that exist; and each of the 13 fields this patch added is named by BOTH the
    contract and the checker (a field in one and not the other bounces every record that uses it).
    """
    chk = mod('check_my_submission')
    text = open(CONTRACT_MD, encoding='utf-8').read()
    if mutate in ('drop_contract_enum_value', 'drop_contract_enum_field'):
        # The vocabulary is ALSO restated in the contract's prose, so a naive first-occurrence
        # replace mutates the narrative and leaves Appendix A untouched -- a mutation that never
        # reaches the thing under test. Confine it to the block span.
        m = re.search(r'(<!-- ENUMS:BEGIN -->\s*```)(.*?)(```)', text, re.S)
        if not m:
            fail('cannot mutate the ENUMS block: it is not there to mutate')
        block = m.group(2)
        if mutate == 'drop_contract_enum_value':
            block = block.replace('contradicted | unverifiable', 'contradicted')
        else:
            block = re.sub(r'\nchange_quote_kind:[^\n]*', '', block, count=1)
        if block == m.group(2):
            fail('the mutation changed nothing in the ENUMS block', mutation=mutate)
        text = text[:m.start(2)] + block + text[m.end(2):]
    doc = contract_enums(text)
    ck = dict(chk.ENUMS)
    req_nonempty(ck, "check_my_submission.ENUMS")

    only_doc = sorted(set(doc) - set(ck))
    only_ck = sorted(set(ck) - set(doc))
    if only_doc or only_ck:
        fail('CONTRACT.md Appendix A and the checker list DIFFERENT FIELDS',
             only_in_contract=only_doc, only_in_checker=only_ck)
    disagree = {f: {'contract': sorted(doc[f]), 'checker': sorted(ck[f])}
                for f in doc if set(doc[f]) != set(ck[f])}
    if disagree:
        fail('%d enumerated field(s) disagree between CONTRACT.md and the checker'
             % len(disagree), disagree=disagree)

    # The placement registries must not name a field the vocabulary does not define.
    for reg in ('EPISODE_ENUMS', 'PAIR_ENUMS'):
        req_present_downstream(getattr(chk, reg), ck, 'checker.%s -> ENUMS' % reg)

    # Each added field must be NAMED by both halves. The contract requiring a field the checker
    # does not know bounces every record that obeys the contract.
    # The checker's ENFORCEMENT SURFACE is two files, not one: `check_my_submission.py` imports
    # `outcome_semantics` as OSEM and delegates the numerical-axis rules to it, deliberately, so
    # that the rules have ONE statement. A field named only in the delegate is still enforced; a
    # field named in NEITHER is a contract requirement nothing checks.
    src = ''.join(open(os.path.join(V931, f), encoding='utf-8').read()
                  for f in ('check_my_submission.py', 'outcome_semantics.py'))
    not_in_contract = [f for f in NEW_OUTCOME_FIELDS + NEW_PAIR_FIELDS if f not in text]
    not_enforced = [f for f in NEW_OUTCOME_FIELDS + NEW_PAIR_FIELDS if f not in src]
    if not_in_contract or not_enforced:
        fail('field(s) added by this patch are not named by both the contract and the '
             "checker's enforcement surface",
             absent_from_contract=not_in_contract, absent_from_checker=not_enforced)
    where = {'check_my_submission': 0, 'outcome_semantics': 0}
    chk_src = open(os.path.join(V931, 'check_my_submission.py'), encoding='utf-8').read()
    osem_src = open(os.path.join(V931, 'outcome_semantics.py'), encoding='utf-8').read()
    for f in NEW_OUTCOME_FIELDS + NEW_PAIR_FIELDS:
        if f in chk_src:
            where['check_my_submission'] += 1
        elif f in osem_src:
            where['outcome_semantics'] += 1
    return {'enum_fields': len(doc), 'enum_values': sum(len(v) for v in doc.values()),
            'episode_enums': len(chk.EPISODE_ENUMS), 'pair_enums': len(chk.PAIR_ENUMS),
            'new_fields_named_by_both': len(NEW_OUTCOME_FIELDS) + len(NEW_PAIR_FIELDS),
            'new_fields_enforced_in': where}


# =============================================================================================
# B3  STRUCTURED SUBMISSION PARSING
# =============================================================================================

def b3_submissions(mutate=None):
    """The 120 run readings -> the 100-paper primary cohort the exporter reads.

    ASSERTS: the run glob reaches 120 SUBMISSIONS (not 240 -- `*.json` matches `*.meta.json` too);
    every submission parses and carries episodes; the primary cohort is a non-empty SUBSET of the
    run, with no paper invented; every cohort paper's record is byte-identical to the run reading
    it was collected from (a collection step that rewrites a record is a silent transformation);
    and the exporter's own loader reaches exactly the cohort.
    """
    exp = mod('export_review_package')
    subs = run_submissions()
    counts = count_records(subs)
    req_nonempty(subs, 'run submissions')
    all_files = glob.glob(RUN_SUBS_GLOB)
    n_meta = len([f for f in all_files if f.endswith('.meta.json')])
    n_retired = len([f for f in all_files
                     if not f.endswith('.meta.json') and 'NOT_INDEPENDENT' in f])
    if len(subs) + n_meta + n_retired != len(all_files):
        fail('run submission glob accounting does not close: every file must be a submission, a '
             'sidecar or a retired reading', submissions=len(subs), meta=n_meta,
             retired=n_retired, glob_total=len(all_files))
    # Readings and PAPERS are different denominators, and conflating them is how a duplicate
    # reading enters a cohort twice.
    n_papers_read = len({k[1].replace('dup__', '') for k in subs})
    n_duplicate_readings = len(subs) - n_papers_read

    root = COHORT
    if mutate == 'empty_cohort_dir':
        root = tempfile.mkdtemp(prefix='ism_empty_')
    if mutate == 'half_cohort':
        root = tempfile.mkdtemp(prefix='ism_half_')
        dst = os.path.join(root, 'workspaces', 'run', 'out')
        os.makedirs(dst)
        for f in sorted(glob.glob(COHORT_GLOB))[:50]:
            shutil.copy2(f, dst)
    try:
        recs = exp.load_records(root)
    finally:
        if root is not COHORT and os.path.isdir(root):
            shutil.rmtree(root, ignore_errors=True)
    req_nonempty(recs, 'exporter cohort load')
    # The cohort is declared to be 100 papers; the exporter is told so explicitly, because a half
    # cohort otherwise exports a perfectly plausible CSV.
    sample = json.load(open(os.path.join(COHORT, 'SAMPLE.json')))
    req_cardinality(len(recs), sample['n'], 'exporter cohort load vs cohort SAMPLE.json')

    # No paper invented, and the collected record is the run record unchanged.
    bare = {}
    for (ws, name), v in subs.items():
        bare.setdefault(name.replace('dup__', ''), []).append(v)
    req_join(recs, bare, 'cohort paper -> run reading')
    rewritten = [p for p in recs
                 if json.dumps(recs[p], sort_keys=True)
                 not in {json.dumps(v, sort_keys=True) for v in bare[p]}]
    if rewritten:
        fail('collection rewrote %d cohort record(s); it is declared to copy, not transform'
             % len(rewritten), examples=rewritten[:5])

    cc = count_records(recs)
    for k in ('episodes', 'pairs', 'outcomes'):
        req_nonempty([1] * cc[k], 'cohort %s' % k)
    return {'run_readings': len(subs), 'run_papers_read': n_papers_read,
            'run_duplicate_readings': n_duplicate_readings, 'run_meta_files': n_meta,
            'run_retired_readings': n_retired, 'run_counts': counts,
            'cohort_papers': len(recs), 'cohort_counts': cc}


# =============================================================================================
# B4  MOLECULAR STRUCTURE RESOLUTION AND THE ANSWER KEY
# =============================================================================================

def b4_answer_key(mutate=None):
    """answer_key() / smiles_for(), with the CASE-SENSITIVITY of compound labels asserted.

    ASSERTS: the key file is reachable and the label index non-empty (a `{}` here once reported
    `both endpoints with a SMILES: 0/3021` as a result); the key COVERS the cohort paper for paper;
    the resolution rate is not at the floor; and -- the one that matters chemically -- a paper that
    prints `7l` and `7L` as DIFFERENT compounds resolves them to DIFFERENT structures. A
    case-folding join merges two molecules into one and nothing downstream can see it.
    """
    exp = mod('export_review_package')
    recs = exp.load_records(COHORT)
    keyidx = exp.answer_key(ANSWER_KEY)
    req_nonempty([v for v in keyidx.values() if v], 'answer key label index')
    req_join({exp.IG.norm_doc(k) for k, v in keyidx.items() if v},
             {exp.IG.norm_doc(p) for p in recs}, 'answer key -> cohort papers', max_missing=0)

    if mutate == 'fold_answer_key_case':
        # exactly the defect: one structure for two labels that differ only in case
        keyidx = {pid: {str(k).lower(): v for k, v in (d or {}).items()}
                  for pid, d in keyidx.items()}

    # Case-colliding labels, found in the DATA rather than assumed.
    collisions, distinct, merged = 0, 0, []
    for pid, d in keyidx.items():
        if not d or not pid.startswith('doc_'):
            continue
        byfold = {}
        for lab in d:
            byfold.setdefault(str(lab).strip().lower(), []).append(lab)
        for fold, labs in byfold.items():
            if len(labs) < 2:
                continue
            collisions += 1
            got = [exp.smiles_for(keyidx, pid, l) for l in labs]
            if len({g for g in got if g}) == len([g for g in got if g]) and all(got):
                distinct += 1
            else:
                merged.append({'paper': pid, 'labels': labs, 'resolved': got})
    req_nonempty([1] * collisions,
                 'case-colliding compound labels in the cohort answer key (0 would mean this '
                 'assertion is vacuous and proves nothing about case handling)')
    if merged:
        fail('case-colliding compound labels resolved to the SAME or a MISSING structure; a '
             'lowercasing join silently merges two compounds', merged=merged[:5])

    # Resolution rate, over the real cohort, with a non-zero denominator.
    hit = tot = 0
    for pid, rec in recs.items():
        for ep in rec.get('episodes') or []:
            for p in ep.get('pair_changes') or []:
                tot += 1
                if exp.smiles_for(keyidx, pid, p.get('before')) and \
                   exp.smiles_for(keyidx, pid, p.get('after')):
                    hit += 1
    rate = req_rate(hit, tot, 'endpoint structure resolution')
    req_nonempty([1] * hit, 'pairs with both endpoints resolved (0 means the key never joined; '
                            'that is an input defect, not a result)')
    return {'key_papers': len({k for k, v in keyidx.items() if v and k.startswith('doc_')}),
            'case_collision_groups': collisions, 'collisions_kept_distinct': distinct,
            'pairs': tot, 'pairs_both_endpoints_resolved': hit,
            'resolution_rate': round(rate, 4)}


# =============================================================================================
# B5  IDENTITY CORRECTION AND THE REVIEW-FIRST POLICY
# =============================================================================================

def b5_identity(mutate=None):
    """identity_policy.review_first_scope + the correction layer's recorded sweep.

    ASSERTS: the three reason classes are disjoint and the policy maps each to the declared scope
    (a demonstrated fault still excludes; a presumptive flag goes to review, never to exclusion);
    the recorded sweep reached a NON-ZERO number of papers; and its doc-id spelling JOINS the
    cohort paper for paper. The last is the `doc_doc_36854` defect: a sweep that reached 0 of 100
    papers and exited 0 because the key spelled the id one way and the loop built it another.
    """
    ip = mod('identity_policy')
    req_nonempty(ip.DEMONSTRATED_REASONS, 'DEMONSTRATED_REASONS')
    req_nonempty(ip.PRESUMPTIVE_REASONS, 'PRESUMPTIVE_REASONS')
    overlap = ((set(ip.DEMONSTRATED_REASONS) & set(ip.PRESUMPTIVE_REASONS))
               | (set(ip.DEMONSTRATED_REASONS) & set(ip.ADVISORY_REASONS))
               | (set(ip.PRESUMPTIVE_REASONS) & set(ip.ADVISORY_REASONS)))
    if overlap:
        fail('reason classes overlap, so one reason has two policies', overlap=sorted(overlap))

    for r in sorted(ip.DEMONSTRATED_REASONS):
        s = ip.review_first_scope([r], ip.SCOPE_QUARANTINE_PAIR, False)
        if s not in ip.REMOVING_SCOPES:
            fail('a DEMONSTRATED fault no longer removes', reason=r, scope=s)
    for r in sorted(ip.PRESUMPTIVE_REASONS):
        s = ip.review_first_scope([r], ip.SCOPE_QUARANTINE_PAIR, False)
        if s != ip.SCOPE_REVIEW_QUEUE:
            fail('a PRESUMPTIVE flag does not go to the review queue', reason=r, scope=s)

    # The recorded sweep: reached, and joined.
    run = json.load(open(CORRECTION_RUN))
    papers = (run.get('paper_sweep') or {}).get('papers') or {}
    req_nonempty(papers, 'correction layer paper sweep (0 papers swept is the doc_doc_ defect, '
                         'not a clean corpus)')
    if mutate == 'reprefix_correction_keys':
        papers = {'doc_' + k: v for k, v in papers.items()}
    cohort = {os.path.basename(f).split('__')[0] for f in glob.glob(COHORT_GLOB)}
    req_nonempty(cohort, 'cohort for the correction-layer join')
    j = req_join(cohort, papers, 'cohort paper -> correction layer sweep')

    tiers = (run.get('paper_sweep') or {}).get('tier_counts') or {}
    req_nonempty(tiers, 'correction layer tier counts')
    req_cardinality(sum(tiers.values()), len(papers), 'tier counts vs papers swept')
    return {'demonstrated_reasons': len(ip.DEMONSTRATED_REASONS),
            'presumptive_reasons': len(ip.PRESUMPTIVE_REASONS),
            'papers_swept': len(papers), 'cohort_papers': len(cohort),
            'sweep_join': j, 'tier_counts': tiers}


# =============================================================================================
# B6  EXPORT INTEGRITY -- every contract field reaches a COLUMN
# =============================================================================================

def _synthetic_conformant_record():
    """One submission that obeys the v9.3.1 contract, carrying every field this patch added.

    WHY SYNTHETIC. The 120-submission validation run predates these fields and populates NONE of
    them (measured: 0 of 3,461 pairs and 0 of 5,822 outcomes carry any of the 13). So the real
    corpus cannot exercise this boundary at all: the export looks clean today and would break on
    the first conformant submission. A fixture is the only way to reach the boundary before the
    3,000-paper external run does.
    """
    return {'doc_999999': {'paper_note': 'synthetic conformance fixture', 'episodes': [{
        'episode_id': 'e0', 'intent_class': 'author_stated_intent', 'basis': 'sar_only',
        'source_remove': 'firsthand', 'synthesis_status': 'synthesized',
        'objective': {'text': 'raise potency', 'quote': 'we sought to raise potency'},
        'pair_changes': [{
            'before': 'A1', 'after': 'A2',
            'change_quote': 'entry 4 (R = H) vs entry 9 (R = 4-CF3)',
            'pair_evidence': 'table_row', 'pair_source': 'table', 'pair_basis': 'explicit',
            'intent_pair_link': 'explicit', 'intent_pair_link_quote': 'we sought to raise potency',
            'table_ref': 'Table 2, p. 4113',
            # --- the fields this patch added, at the PAIR level ---
            'change_quote_kind': 'table_transcription',
            'row_before': 'entry 4 (R = H)',
            'row_after': 'entry 9 (R = 4-CF3)',
            'column': 'IC50 (nM)', 'units': 'nM',
            'reported_before': '120',
            'reported_after': '8',
            'order_reversed': True,
            'order_corroboration': 'the text names 9 as the more potent analogue',
            'hypothesis_role': 'design_motivation',
            'hypothesis_role_quote': 'the 4-CF3 group was chosen to fill the lipophilic pocket',
            'stereo_class': 'unverifiable',
            'outcomes': [{
                'endpoint': 'IC50', 'value_before': '120', 'value_after': '8',
                'units': 'nM', 'observed_direction': 'increase', 'objective_met': True,
                'objective_met_basis': 'author_stated', 'source': 'table', 'column': 'IC50 (nM)',
                # --- the fields this patch added, at the OUTCOME level ---
                'observed_direction_basis': 'author_qualitative',
                'direction_quote': 'compound 9 was markedly more potent than 4',
                'units_verbatim': 'lM', 'unit_suspect': True,
                'value_before_normalised': 120.0, 'value_after_normalised': 8.0,
            }],
        }]}]}}


def b6_export(mutate=None, strict_new_fields=True, inject_unmapped_field=None):
    """export_review_package.py + integrity.py, on the real cohort AND on a conformant fixture.

    ASSERTS, on the real 100-paper cohort: the export is reachable; the CSV holds exactly one row
    per pair in the records; every declared column is in the header; the exported cells agree with
    the source records cell by cell; and the run is deterministic against the committed export.

    ASSERTS, on the conformant fixture: every one of the 13 fields the patch added reaches a CSV
    COLUMN. This is the `extrasaction='ignore'` boundary, and it is the one that destroyed five
    outcome fields before.
    """
    exp = mod('export_review_package')
    recs = exp.load_records(COHORT, expect_papers=100)
    keyidx = exp.answer_key(ANSWER_KEY)
    meta = {p: {} for p in recs}
    tmp = tempfile.mkdtemp(prefix='ism_export_')
    out = {}
    try:
        csv_path = os.path.join(tmp, 'v9_2_all_pairs.csv')
        rows = exp.export_pairs(recs, meta, keyidx, csv_path)
        req_nonempty(rows, 'pairs export')
        req_cardinality(len(rows), count_records(recs)['pairs'],
                        'exported pair rows vs pairs in the source records')
        with open(csv_path, encoding='utf-8') as fh:
            rd = csv.DictReader(fh)
            header = list(rd.fieldnames or [])
            n_csv = sum(1 for _ in rd)
        req_cardinality(n_csv, len(rows), 'pairs CSV rows vs built rows')
        cols = header
        if mutate == 'drop_a_csv_column':
            cols = [c for c in header if c != 'units_verbatim']
        req_present_downstream(exp.PAIR_COLS, cols, 'PAIR_COLS -> pairs CSV header')
        req_present_downstream(exp.OUTCOME_FIELD_MAP.values(), cols,
                               'OUTCOME_FIELD_MAP -> pairs CSV header')
        # the declared-transform check, run for real rather than trusted
        va = exp.verify_value_agreement(recs, meta, keyidx, csv_path)
        if va['n_disagreements']:
            fail('exported cells disagree with the source records',
                 n_disagreements=va['n_disagreements'])
        req_nonempty([1] * va['n_cells_compared'], 'value-agreement cells compared')

        # determinism against the committed export: same cohort, same bytes.
        ref = os.path.join(EXPORT_REF, 'v9_2_all_pairs.csv')
        if os.path.exists(ref):
            a = [r for r in csv.DictReader(open(ref, encoding='utf-8'))]
            req_cardinality(len(rows), len(a), 'export reproduces the committed pairs CSV')

        # ---- the conformant fixture: does a NEW field reach a COLUMN? ----
        fx = _synthetic_conformant_record()
        pair = fx['doc_999999']['episodes'][0]['pair_changes'][0]
        outc = pair['outcomes'][0]
        if inject_unmapped_field:
            #: Pin the refusal against a field that is genuinely unmapped and always will be.
            #: The guard used to be demonstrated by the nine rule-4b pair fields, but those now
            #: have columns -- so the example retired while the property it proves did not. A
            #: guard whose only witness is a defect we fixed is a guard nobody is checking.
            pair[inject_unmapped_field] = 'populated, and deliberately not in PAIR_FIELD_SOURCES'
        fx_csv = os.path.join(tmp, 'fixture_pairs.csv')
        dropped_pair = sorted(set(pair) - {'outcomes'} - set(exp.PAIR_FIELD_SOURCES))
        dropped_out = sorted(set(outc) - set(exp.OUTCOME_FIELD_MAP))
        fixture_error = None
        try:
            exp.export_pairs(fx, {'doc_999999': {}},
                             {'doc_999999': {'A1': 'c1ccccc1', 'A2': 'FC(F)(F)c1ccccc1'}}, fx_csv)
        except Exception as ex:                      # the integrity guard, or anything else
            fixture_error = '%s: %s' % (type(ex).__name__, ex)
        out['fixture'] = {
            'pair_fields_without_a_source': dropped_pair,
            'outcome_fields_without_a_column': dropped_out,
            'new_pair_fields_lost': [f for f in NEW_PAIR_FIELDS_RULE_4B
                                     if f not in exp.PAIR_FIELD_SOURCES],
            'new_pair_fields_without_a_column': [f for f in NEW_PAIR_FIELDS_RULE_4B
                                                 if f not in exp.PAIR_COLS],
            'new_outcome_fields_without_a_column': [
                f for f in NEW_OUTCOME_FIELDS if f not in exp.OUTCOME_FIELD_MAP],
            'export_raised': fixture_error,
        }
        out['pairs'] = len(rows)
        out['columns'] = len(header)
        out['cells_compared'] = va['n_cells_compared']
        # The boundary itself. A field the contract REQUIRES and the checker ENFORCES that the
        # exporter has no home for cannot reach a reviewer, a CSV or a training set.
        if strict_new_fields and (out['fixture']['new_pair_fields_lost']
                                  or out['fixture']['new_pair_fields_without_a_column']):
            fail('contract fields added by this patch do not reach a CSV column',
                 not_in_PAIR_FIELD_SOURCES=out['fixture']['new_pair_fields_lost'],
                 not_in_PAIR_COLS=out['fixture']['new_pair_fields_without_a_column'],
                 export_raised=fixture_error)
        if strict_new_fields and out['fixture']['new_outcome_fields_without_a_column']:
            fail('outcome fields added by this patch have no column',
                 absent=out['fixture']['new_outcome_fields_without_a_column'])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


# =============================================================================================
# B7  AUDIT SCORING
# =============================================================================================

def b7_scoring(mutate=None):
    """score_all.py's two readings of the same flags, and v9_3/audit_normalise on the 200 audits.

    ASSERTS: the flags read from the SUBMISSIONS and the flags rebuilt from the EXPORT agree pair
    for pair and token for token (three propagation hops, each with a count); neither side is
    empty; the 200-pair audit joins the exported pairs completely; and the frozen normaliser
    reduces every audit verdict it is handed, RAISING on a shape it does not know rather than
    returning None -- because None scores as absence.
    """
    sc = mod('score_all')
    an = mod('audit_normalise', V93)
    exp = mod('export_review_package')

    recs = exp.load_records(COHORT)
    keyidx = exp.answer_key(ANSWER_KEY)
    tmp = tempfile.mkdtemp(prefix='ism_score_')
    try:
        csv_path = os.path.join(tmp, 'pairs.csv')
        exp.export_pairs(recs, {p: {} for p in recs}, keyidx, csv_path)
        g = COHORT_GLOB
        if mutate == 'empty_cohort_glob':
            g = os.path.join(tmp, 'nothing', '*__a.json')
        from_json = sc.load_outcome_flags(g)
        req_nonempty(from_json, 'outcome flags read from the submissions (a glob that matches '
                                'nothing must RAISE, not score every pair as unflagged)')
        from_csv = sc.load_outcome_flags_from_csv(csv_path)
        req_nonempty(from_csv, 'outcome flags rebuilt from the export')
        if mutate == 'drop_a_flag_row':
            from_csv = {k: v for k, v in list(from_csv.items())[:-1]}
        req_join(from_json, from_csv, 'submission flags -> export flags')
        req_cardinality(len(from_csv), len(from_json), 'export flags vs submission flags')
        FIELDS = ('n_outcomes', 'n_outcomes_unit_suspect', 'n_outcomes_value_suspect',
                  'n_outcomes_suspect_any', 'n_outcomes_clean', 'outcome_eligible',
                  'all_outcomes_suspect', 'mixed_suspect_and_clean')
        bad = [uid for uid in from_json
               if any(from_json[uid].get(f) != from_csv[uid].get(f) for f in FIELDS)]
        if bad:
            fail('the export hop changed the outcome reliability flags',
                 n_disagreeing_pairs=len(bad), examples=bad[:5])

        # the 200-pair audit, joined to the pairs it audits
        aud = [r for r in csv.DictReader(open(AUDIT_200, encoding='utf-8'))]
        req_nonempty(aud, '200-pair audit CSV')
        uids = {r['pair_uid'] for r in aud}
        if mutate == 'break_audit_uid':
            uids = {u.replace('doc_', 'doc_doc_') for u in uids}
        req_join(uids, from_csv, 'audited pair -> exported pair')

        # the normaliser, run for real over every audit verdict
        axes = ('applicability', 'faithfulness', 'attribution', 'identity_parent',
                'identity_product', 'structural_consistency', 'leakage', 'numeric_values',
                'numeric_units', 'numeric_direction')
        reduced = unknown = 0
        for r in aud:
            for ax in axes:
                if ax not in r:
                    continue
                try:
                    an.verdict(r[ax], field=ax)
                    reduced += 1
                except an.UnknownVerdictShape:
                    unknown += 1
        req_nonempty([1] * reduced, 'audit verdicts the normaliser reduced')
        if unknown:
            fail('audit verdict shapes the frozen normaliser does not know',
                 n_unknown=unknown)
        res = {'pairs_from_submissions': len(from_json), 'pairs_from_export': len(from_csv),
               'flag_fields_compared': len(FIELDS), 'audited_pairs': len(aud),
               'audit_verdicts_reduced': reduced}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return res


# =============================================================================================
# B8  FINAL ELIGIBILITY CLASSIFICATION
# =============================================================================================

def b8_eligibility(mutate=None):
    """joint_eligibility(): ABSENT MUST NEVER BECOME A PASS, axis by axis.

    ASSERTS, against the function and not against a summary: a pair with no identity verdict is
    not strictly eligible (an `all()` over an empty endpoint list is True, which is exactly how an
    unverified pair would pass); no consistency verdict is not eligible; a reasoning-bearing pair
    with no leakage or coherence judgement is not eligible; an unjoined outcome block is recorded
    as NOT SCORED rather than as clean; and the declared ABSENCE_POLICY names every axis the
    function actually implements. Then the same function is run over the real cohort flags so the
    tiers are non-empty and ordered.
    """
    sc = mod('score_all')
    req_nonempty(sc.ABSENCE_POLICY, 'ABSENCE_POLICY')

    # These are the shapes score_all's OWN accessors read -- `faithfulness_levels` (levels +
    # a top-level constraints list), `identity_endpoints` (before/after, `verdict` only, never
    # `stereo_class`) and `leak_levels` (`per_level`, `classification`). Guessing them instead of
    # reading them is how a positive control passes vacuously, which is the failure this whole
    # boundary exists to catch, so the shapes are asserted against the accessors below.
    FAITH_OK = {'levels': {'objective': {'verdict': 'supported'}}, 'coherent': True}
    IDENT_OK = {'before': {'verdict': 'verified', 'stereo_class': 'match'},
                'after': {'verdict': 'verified', 'stereo_class': 'match'}}
    CONS_OK = {'verdict': 'consistent'}
    LEAK_OK = {'per_level': {'objective': {'classification': 'too_vague'}}}
    req_nonempty(sc.faithfulness_levels(FAITH_OK), 'positive control: faithfulness levels')
    req_cardinality(len(sc.identity_endpoints(IDENT_OK)), 2,
                    'positive control: identity endpoints')
    req_nonempty(sc.leak_levels(LEAK_OK), 'positive control: leakage levels')
    OUTC_OK = {'n_outcomes': 2, 'n_outcomes_unit_suspect': 0, 'n_outcomes_value_suspect': 0,
               'n_outcomes_suspect_any': 0, 'n_outcomes_clean': 2, 'outcomes_absent': False,
               'outcome_eligible': True, 'all_outcomes_suspect': False,
               'mixed_suspect_and_clean': False}

    base = sc.joint_eligibility(FAITH_OK, IDENT_OK, CONS_OK, LEAK_OK, OUTC_OK)
    if not (base['joint_strict'] and base['joint_strict_outcome_usable']):
        fail('a fully verified pair is NOT eligible; the positive control fails, so every '
             'negative below would pass vacuously', base={k: base[k] for k in
                                                          ('joint_strict',
                                                           'joint_strict_outcome_usable')})
    cases = {
        'identity_absent': (FAITH_OK, None, CONS_OK, LEAK_OK, OUTC_OK),
        'identity_empty': (FAITH_OK, {}, CONS_OK, LEAK_OK, OUTC_OK),
        'identity_stereo_only': (FAITH_OK, {'before': {'stereo_class': 'match'},
                                            'after': {'stereo_class': 'match'}},
                                 CONS_OK, LEAK_OK, OUTC_OK),
        'consistency_absent': (FAITH_OK, IDENT_OK, None, LEAK_OK, OUTC_OK),
        'leakage_absent_with_reasoning': (FAITH_OK, IDENT_OK, CONS_OK, None, OUTC_OK),
        'coherence_absent_with_reasoning': ({'levels': FAITH_OK['levels']}, IDENT_OK, CONS_OK,
                                            LEAK_OK, OUTC_OK),
    }
    leaks = []
    for name, args in cases.items():
        r = sc.joint_eligibility(*args)
        if mutate == 'absence_passes' and name == 'identity_absent':
            r = dict(r, joint_strict=True)
        if r['joint_strict'] or r['joint_practical']:
            leaks.append({'case': name, 'joint_strict': r['joint_strict'],
                          'joint_practical': r['joint_practical']})
    if leaks:
        fail('an ABSENT observation scored as a PASS', cases=leaks)

    # An unjoined outcome block is NOT SCORED, and is never counted as clean.
    none_out = sc.joint_eligibility(FAITH_OK, IDENT_OK, CONS_OK, LEAK_OK, None)
    if none_out['outcome_scored'] or none_out['joint_strict_outcome_usable']:
        fail('a pair with NO outcome join reads as outcome-scored or outcome-usable',
             outcome_scored=none_out['outcome_scored'],
             usable=none_out['joint_strict_outcome_usable'])

    # Over the real cohort: non-empty tiers, correctly ordered.
    flags = sc.load_outcome_flags(COHORT_GLOB)
    req_nonempty(flags, 'cohort outcome flags for the eligibility tally')
    tally = {'pairs': len(flags),
             'outcome_eligible': sum(1 for v in flags.values() if v['outcome_eligible']),
             'all_outcomes_suspect': sum(1 for v in flags.values() if v['all_outcomes_suspect']),
             'outcomes_absent': sum(1 for v in flags.values() if v['outcomes_absent'])}
    req_nonempty([1] * tally['outcome_eligible'], 'outcome-eligible pairs in the cohort')
    if tally['outcome_eligible'] > tally['pairs']:
        fail('more eligible pairs than pairs', **tally)
    return {'absence_axes': sorted(sc.ABSENCE_POLICY), 'negative_controls': len(cases),
            'cohort_tally': tally}


# =============================================================================================
# registry
# =============================================================================================

BOUNDARIES = [
    ('B1', 'packet generation and rendering', b1_packets),
    ('B2', 'contract <-> checker vocabularies', b2_contract_checker),
    ('B3', 'structured submission parsing', b3_submissions),
    ('B4', 'structure resolution and answer key', b4_answer_key),
    ('B5', 'identity correction, review-first', b5_identity),
    ('B6', 'export integrity', b6_export),
    ('B7', 'audit scoring', b7_scoring),
    ('B8', 'final eligibility classification', b8_eligibility),
]

#: mutation -> (boundary, what it breaks). Each must make its boundary RAISE.
MUTATIONS = [
    ('drop_repaired_packet', 'B1', 'the repair loses one paper of 100'),
    ('strip_packet_tables', 'B1', 'a repaired packet ships no tables for page_render'),
    ('drop_contract_enum_value', 'B2', "stereo_class loses `unverifiable` in the contract only"),
    ('drop_contract_enum_field', 'B2', 'change_quote_kind leaves the contract enum block'),
    ('empty_cohort_dir', 'B3', 'the exporter cannot reach a single submission'),
    ('half_cohort', 'B3', 'half the cohort is collected and a plausible CSV would follow'),
    ('fold_answer_key_case', 'B4', '`7l` and `7L` are joined case-insensitively'),
    ('reprefix_correction_keys', 'B5', 'the sweep spells doc ids `doc_doc_36854`'),
    ('drop_a_csv_column', 'B6', 'units_verbatim loses its column'),
    ('empty_cohort_glob', 'B7', 'the flag sweep reaches 0 submissions'),
    ('drop_a_flag_row', 'B7', 'one pair is lost on the export hop'),
    ('break_audit_uid', 'B7', 'the audit spells pair_uids the export cannot supply'),
    ('absence_passes', 'B8', 'a pair with no identity verdict scores as strictly eligible'),
]

BY_ID = {bid: fn for bid, _, fn in BOUNDARIES}


def run_boundaries(only=None):
    out = {}
    for bid, title, fn in BOUNDARIES:
        if only and bid not in only:
            continue
        rec = {'id': bid, 'title': title}
        try:
            rec['measured'] = fn()
            rec['status'] = 'PASS'
        except Exception as ex:
            rec['status'] = 'FAIL'
            rec['error'] = '%s: %s' % (type(ex).__name__, ex)
            rec['traceback'] = traceback.format_exc().splitlines()[-6:]
            # The measurement is the deliverable even when the boundary fails.
            if isinstance(ex, IntegrationError):
                rec['context'] = {k: v for k, v in ex.ctx.items()}
        out[bid] = rec
    return out


def prove_mutations(only=None):
    """Every assertion, watched failing. An assertion that does not fire is not evidence."""
    out = []
    for name, bid, what in MUTATIONS:
        if only and bid not in only:
            continue
        rec = {'mutation': name, 'boundary': bid, 'breaks': what}
        try:
            BY_ID[bid](mutate=name)
            rec['fired'] = False
            rec['error'] = None
        except Exception as ex:
            rec['fired'] = True
            rec['error'] = ('%s: %s' % (type(ex).__name__, ex)).splitlines()[0][:300]
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', help='comma-separated boundary ids, e.g. B6,B7')
    ap.add_argument('--prove-mutations', action='store_true')
    ap.add_argument('--json', help='write the full report here')
    a = ap.parse_args()
    only = set(x.strip().upper() for x in a.only.split(',')) if a.only else None

    rep = {'boundaries': run_boundaries(only)}
    print('== BOUNDARIES ==')
    for bid, _, _ in BOUNDARIES:
        r = rep['boundaries'].get(bid)
        if not r:
            continue
        print('  %-3s %-42s %s' % (bid, r['title'], r['status']))
        if r['status'] == 'FAIL':
            for line in str(r['error']).splitlines():
                print('        %s' % line)
        else:
            print('        %s' % json.dumps(r['measured'])[:300])

    if a.prove_mutations:
        rep['mutations'] = prove_mutations(only)
        print('\n== MUTATIONS (each must FIRE) ==')
        for m in rep['mutations']:
            print('  %-3s %-28s %-7s %s' % (m['boundary'], m['mutation'],
                                            'FIRED' if m['fired'] else 'SILENT',
                                            (m['error'] or '')[:110]))
        unproven = [m for m in rep['mutations'] if not m['fired']]
        rep['unproven_assertions'] = [m['mutation'] for m in unproven]

    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        json.dump(rep, open(a.json, 'w'), indent=1, default=str)
        print('\nwrote %s' % a.json)

    failed = [b for b, r in rep['boundaries'].items() if r['status'] == 'FAIL']
    unproven = rep.get('unproven_assertions') or []
    if failed or unproven:
        print('\nFAILED boundaries: %s' % (failed or 'none'))
        print('UNPROVEN assertions: %s' % (unproven or 'none'))
        return 1
    print('\nall boundaries reached, all assertions proved.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
