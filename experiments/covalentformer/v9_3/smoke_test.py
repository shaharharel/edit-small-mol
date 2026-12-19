#!/usr/bin/env python3
"""v9.3 END-TO-END SMOKE TEST. Proves the pipeline runs as a CONNECTED chain, not as parts.

WHY THIS EXISTS. Every v9.3 component -- packet_repair, check_my_submission, correction_layer,
score_all, packet_benchmark, the v9 CSV exporters -- was built and measured in isolation. Nothing
had ever been run as one chain. A component that passes its own unit measurement can still be
unreachable from the stage before it: the integration defects this file looks for are fields one
stage WRITES and the next never READS, argument conventions that differ between scripts, and
fixtures that nothing consumes.

WHAT THIS FILE MAY NOT DO. It owns nothing but itself. Every other component is imported or
subprocessed, never edited and never monkeypatched. A stage that fails is RECORDED as failed with
its exact error text; it is never repaired here and never skipped to make the run look clean. A
break found by this file is the deliverable, not an obstacle to it.

PAPERS. Chosen because each has a documented, specific fault, so a stage that silently does
nothing can be told apart from a stage that works:
  doc_10058  ChEMBL labels start at 22, so prose-named design parents 1-7/10/15-17/20 are below
             the label floor; all 7 tables are numbered in ROMAN numerals, so v9.2 saw zero
             tables and the repair had to rescue them.
  doc_21491  all three amide replacements are registered in ChEMBL WITHOUT their amide carbonyls,
             a SHARED delta {O:+1, H:-2}; the correction layer's SHAPE channel should fire.
  doc_13145  five cyclic pentapeptides registered as the complete ENANTIOMERS of the published
             compounds; the D/L-sequence vs CIP mirror test should fire.
  doc_60171  Tables 1-3 destroyed (captions survive), alpha prints as capital `R`, `+` as thorn.
  doc_8136   zero tables, scrambled column headers, four Table VI labels on ONE molregno.
  doc_16893  metal complexes (free ligand + disconnected Zn), the `7l`/`7L` case collision,
             a 200-pair episode.

Usage:
    python experiments/covalentformer/v9_3/smoke_test.py \
        [--papers doc_10058,doc_21491,...] [--stages 1,2,3,4,5,6,7] \
        [--out data/v9_3_applicability/smoke_test_report.json]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
V9 = os.path.abspath(os.path.join(HERE, '..', 'v9'))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))

DEFAULT_PAPERS = ['doc_10058', 'doc_21491', 'doc_13145', 'doc_60171', 'doc_8136', 'doc_16893']

FROZEN_TASKS = os.path.join(REPO, 'data', 'v9_repr100', 'tasks')
REPAIRED_TASKS = os.path.join(REPO, 'data', 'v9_3_packets_repaired', 'tasks')
APPLIC = os.path.join(REPO, 'data', 'v9_3_applicability')
ANSWER_KEY = os.path.join(REPO, 'data', 'v9_repr100', 'ANSWER_KEY_DO_NOT_SHIP.json')
PAIRS_CSV = os.path.expanduser('~/Downloads/res_pair/v9_2_all_pairs.csv')
IDENT_VERDICTS = os.path.join(REPO, 'data', 'v9_final_validation', 'identity_verdicts.json')
BENCH = os.path.join(APPLIC, 'STRUCTURAL_BENCHMARK.json')


# =============================================================================================
# FINDINGS. Written by hand from the stage output below, and kept IN this file so the report is
# self-describing. Each entry names the evidence field in `stages` that supports it, so a reader
# can disagree with the wording without having to re-derive the number.
# =============================================================================================

FINDINGS = [
 {"id": "F1", "severity": "integration_gap", "stage": "1->2",
  "title": "packet_repair writes compound_labels_mined; the checker rejects those very labels",
  "detail": "packet_repair mines labels printed in the paper but below ChEMBL's label floor into "
            "`compound_labels_mined` (doc_10058: 1, 3, 7, 10, 11). check_my_submission.py reads "
            "`compound_labels` only and raises a hard rule-6 ERROR for anything else. Proved by "
            "a negative control: a submission whose `before` is the mined label '1' is rejected "
            "with \"before='1' is not in compound_labels (rule 6)\". So the repair's own rescue "
            "cannot be used by an extractor working on the repaired packet.",
  "evidence": ["stages.1.field_consumption", "stages.2.mined_label_negative_control"]},

 {"id": "F2", "severity": "integration_gap", "stage": "1->benchmark",
  "title": "the same field mismatch makes the label rescue score 0.0 on its own benchmark",
  "detail": "packet_benchmark.measure_packet reads `compound_labels` only, so label recall for "
            "the repaired directory is reported as 0.0 although mining recovers 4 of the 12 "
            "ground-truth missing labels of doc_10058 (0.3333 if the mined field were read).",
  "evidence": ["stages.1.field_consumption.per_paper.doc_10058",
               "stages.1.v93_repaired_benchmark.labels"]},

 {"id": "F3", "severity": "integration_gap", "stage": "1->3",
  "title": "the correction layer is wired to the FROZEN packets, and the repair buys it nothing",
  "detail": "correction_layer.main() defaults to --tasks data/v9_repr100/tasks, so the shipped "
            "100-paper report never saw a rescued table. Sweeping the repaired packets instead "
            "changes NOTHING on all six papers -- same tier, same signals, same flagged labels "
            "-- even where tables go 0->8 (doc_10058) and 0->4 (doc_8136). The only channel that "
            "reads `tables` is sweep_mw, which needs a column header naming a molecular weight "
            "and fires on 1 of 100 papers.",
  "evidence": ["stages.3.integration", "stages.3.papers.*.frozen_packet_sweep"]},

 {"id": "F4", "severity": "bug", "stage": "4",
  "title": "the case-collision quarantine discards two pairs that resolve exactly",
  "detail": "correction_layer's own docstring promises exact match first and NO structure only on "
            "an ambiguous collision. LabelIndex does exactly that: 7l and 7L both resolve "
            "`exact`, to two different structures, and the CSV export carries both correctly. "
            "build_quarantine then lowercases the label before testing membership of the "
            "collision group {'7l'}, so BOTH pairs match and both are quarantined under "
            "`label_case_collision__no_structure_returned` -- a rule whose name asserts no "
            "structure was returned, when one was. Two good pairs lost in doc_16893.",
  "evidence": ["stages.6.case_collision_probe", "stages.4.by_paper.doc_16893"]},

 {"id": "F5", "severity": "integration_gap", "stage": "4->5",
  "title": "quarantine decisions never reach scoring",
  "detail": "score_all.py mentions neither quarantine, nor correction_layer, nor the repaired "
            "packets. Every figure it reports is computed over the uncorrected cohort, so the "
            "87 quarantined pairs of these six papers (3 excluded from primary training) are "
            "still inside the 2,534 it scores.",
  "evidence": ["stages.1.scoring_inputs", "stages.4.rule_hits", "stages.5"]},

 {"id": "F6", "severity": "integration_gap", "stage": "2->6",
  "title": "export_review_package silently drops pair_basis",
  "detail": "`pair_basis` is the one field v9.3 adds and the only one the checker hard-errors on. "
            "It appears nowhere in export_review_package.py, and the writer is "
            "csv.DictWriter(..., extrasaction='ignore'), so a v9.3 submission exports without it "
            "-- no error, no warning, no column. Reviewers of the v9.3 package would not see the "
            "field the contract is built around.",
  "evidence": ["stages.6.forward_compatibility"]},

 {"id": "F7", "severity": "fixture_unconsumed", "stage": "7",
  "title": "STRUCTURAL_BENCHMARK.json is a fixture nothing consumes",
  "detail": "No Python in experiments/, src/, tests/ or scripts/ loads it; the only reference is "
            "prose in ACCEPTANCE_CRITERIA.md A2.3. There is no structural-anomaly detector. The "
            "benchmark was executed here by a probe written inside this smoke test: all four "
            "cases' parent and product SMILES parse, the element deltas and MCS were computed, "
            "and after NFKC the probe flags the three negatives and spares A003 (4/4). That "
            "number is not a measured detector performance -- four cases is a fixture.",
  "evidence": ["stages.7.detector_search", "stages.7.probe_summary"]},

 {"id": "F8", "severity": "finding", "stage": "7",
  "title": "a ligature in the fixture's own quote turns the positive control into a false positive",
  "detail": "Run on A003's change_quote AS STORED, the probe flags it too (3/4), because "
            "\"fluorine\" is written with U+FB02 LATIN SMALL LIGATURE FL and is not findable as "
            "a substring. The fixture therefore carries the same PDF damage class packet_repair "
            "exists to fix, and any text-based detector must NFKC-normalise it first. This only "
            "appears when stage 1's damage model and stage 7's fixture are looked at together.",
  "evidence": ["stages.7.cases.A003.probe"]},

 {"id": "F9", "severity": "overstated_claim", "stage": "1",
  "title": "the repair's in-packet note claims an invertibility it does not have for deletions",
  "detail": "doc_10058's repair block says 'repair_log inverts every applied substitution', and "
            "its repair_log is EMPTY -- yet paper_text shrank 51,371 -> 50,954 characters and "
            "the sha changed. A character diff shows running heads and table captions deleted "
            "and blocks moved. Those are text changes outside the log, so the original paper_text "
            "cannot be reconstructed from the repaired packet alone. The frozen packets are "
            "nevertheless preserved untouched in their own directory, and sha_before/sha_after "
            "both verify, so the ORIGINAL is preserved -- just not recoverable in-packet.",
  "evidence": ["stages.1.papers.doc_10058"]},

 {"id": "F10", "severity": "partial_catch", "stage": "3",
  "title": "doc_13145's mirror test catches the paper but only 1 of the 5 enantiomers by label",
  "detail": "The known fault is five cyclic pentapeptides registered as complete enantiomers. "
            "sweep_stereo finds ONE printed D/L sequence (label '1', expected CIP {R:3,S:2} vs "
            "mapped {R:2,S:3}) and flags that label only. Paper-level catch succeeds -- tier "
            "`strong`, and the quarantine then sweeps 56 of the paper's 63 pairs via the "
            "adjudicated identity verdicts -- but label-level recall of the mirror test on this "
            "paper is 1/5.",
  "evidence": ["stages.3.papers.doc_13145", "stages.4.by_paper.doc_13145"]},

 {"id": "F11", "severity": "snapshot_caveat", "stage": "all",
  "title": "data/v9_3_packets_repaired was being rebuilt WHILE this ran",
  "detail": "packet_repair.py is modified in the working tree and was running with flags that do "
            "not exist in the committed version (--keep-original, --guard-report) during this "
            "smoke test; a new table_merge.py appeared untracked. The repaired-packet table "
            "object count moved 99 -> 101 between two runs of this script half an hour apart. "
            "Every stage-1 number here is a snapshot of that directory at the generated "
            "timestamp, not a stable measurement.",
  "evidence": ["meta.generated", "stages.1.v93_repaired_benchmark.tables"]},
]


def jsonable(o):
    """json.dump default= that never hides a value behind an exception."""
    if isinstance(o, set):
        return sorted(str(x) for x in o)
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
    except Exception:
        pass
    return str(o)


def submission_path(paper):
    hits = sorted(glob.glob(os.path.join(
        REPO, 'data', 'v9_repr100', 'workspaces', '*', 'out', paper + '__*.json')))
    return hits[0] if hits else None


# =============================================================================================
# STAGE 1 -- packet preparation
# =============================================================================================

def stage1_packets(papers):
    """Usable tables before/after, and whether the repair PRESERVES the original."""
    sys.path.insert(0, HERE)
    import packet_benchmark as pb

    out = {'stage': 'packet_preparation', 'papers': {}, 'notes': [], 'errors': []}
    for p in papers:
        fz, rp = os.path.join(FROZEN_TASKS, p + '.json'), os.path.join(REPAIRED_TASKS, p + '.json')
        rec = {'frozen_exists': os.path.exists(fz), 'repaired_exists': os.path.exists(rp)}
        if not (rec['frozen_exists'] and rec['repaired_exists']):
            rec['error'] = 'packet missing'
            out['papers'][p] = rec
            continue
        a, b = json.load(open(fz)), json.load(open(rp))
        # "usable" = a packet table object that packet_benchmark classifies as carrying real rows
        ma, mb = pb.measure_packet(fz), pb.measure_packet(rp)
        ka = collections.Counter(o['kind'] for o in ma['objs'])
        kb = collections.Counter(o['kind'] for o in mb['objs'])
        rec.update({
            'n_table_objects': {'before': len(ma['objs']), 'after': len(mb['objs'])},
            'usable_data_tables': {'before': ka.get('data', 0), 'after': kb.get('data', 0)},
            'object_kinds': {'before': dict(ka), 'after': dict(kb)},
            'paper_text_len': {'before': len(a.get('paper_text') or ''),
                               'after': len(b.get('paper_text') or '')},
            'n_compound_labels': {'before': a.get('n_compound_labels'),
                                  'after': b.get('n_compound_labels')},
            'new_keys': sorted(set(b) - set(a)),
            'dropped_keys': sorted(set(a) - set(b)),
        })
        # ---- originals preserved?  Two separate questions, not one.
        rp_log = b.get('repair') or {}
        rec['repair_block_keys'] = sorted(rp_log)
        subs = rp_log.get('text_substitutions') or rp_log.get('repair_log') or []
        rec['n_text_substitutions'] = len(subs) if isinstance(subs, (list, tuple)) else None
        rec['repair_log_invertible'] = bool(subs) and all(
            isinstance(s, dict) and ('before' in s or 'old' in s or 'orig' in s) for s in subs
        ) if isinstance(subs, (list, tuple)) and subs else None
        rec['frozen_packet_unmodified'] = (len(a.get('paper_text') or '') > 0
                                           and a.get('n_tables') == len(a.get('tables') or []))
        rec['original_text_recoverable_from_packet'] = bool(
            rp_log.get('paper_text_original') or rp_log.get('original_paper_text'))
        out['papers'][p] = rec

    # ---- FIELD CONSUMPTION: a field one stage writes that the next never reads.
    # packet_repair writes `compound_labels_mined` (labels printed in the paper but absent from
    # ChEMBL's label floor). Three downstream readers were checked by grep and by reading the
    # code: check_my_submission.py line 250 reads `compound_labels` ONLY and raises a hard rule-6
    # ERROR for anything outside it; packet_benchmark.measure_packet line 371 reads
    # `compound_labels` ONLY, so the rescue scores 0.0 on its own benchmark; correction_layer
    # keys off ANSWER_KEY, not the packet's labels at all.
    fc = {'field': 'compound_labels_mined', 'written_by': 'packet_repair.py',
          'read_by': [], 'per_paper': {}}
    for p in papers:
        rp = os.path.join(REPAIRED_TASKS, p + '.json')
        if not os.path.exists(rp):
            continue
        b = json.load(open(rp))
        declared = set(b.get('compound_labels') or [])
        mined = set(b.get('compound_labels_mined') or [])
        gt = set((pb.GROUND_TRUTH_MISSING_LABELS.get(p) or {}).get('missing') or [])
        fc['per_paper'][p] = {
            'n_compound_labels': len(declared),
            'n_mined': len(mined),
            'mined_not_in_compound_labels': sorted(mined - declared),
            'gt_missing_labels': sorted(gt),
            'gt_missing_recovered_by_mining': sorted(gt & mined),
            'recall_if_benchmark_read_the_mined_field': (
                round(len(gt & mined) / len(gt), 4) if gt else None),
            'recall_as_benchmark_actually_measures_it': (
                round(len(gt & declared) / len(gt), 4) if gt else None),
        }
    fc['consequence'] = (
        'An extractor who records a mined label on the REPAIRED packet gets a hard rule-6 ERROR '
        'from check_my_submission.py, because the checker reads compound_labels only. The '
        'rescue is also invisible to packet_benchmark, which reports label recall 0.0 for the '
        'repaired directory although mined labels recover part of the ground-truth list.')
    out['field_consumption'] = fc

    # score_all.py reads NO v9.3 artifact: not the quarantine, not the correction report, not the
    # repaired packets. Quarantined pairs are therefore still inside every figure it reports.
    sa = open(os.path.join(HERE, 'score_all.py')).read()
    out['scoring_inputs'] = {
        'score_all_mentions_quarantine': 'quarantine' in sa,
        'score_all_mentions_correction_layer': 'correction_layer' in sa,
        'score_all_mentions_repaired_packets': 'v9_3_packets_repaired' in sa,
        'consequence': 'the correction layer\'s quarantine decisions do not reach scoring; '
                       'score_all measures the uncorrected cohort.',
    }

    # cohort-level benchmark, both directories, so before/after is measured the same way
    for name, d in (('v92_frozen', FROZEN_TASKS), ('v93_repaired', REPAIRED_TASKS)):
        try:
            out[name + '_benchmark'] = pb.score_against_ground_truth(d, verbose=False)
        except Exception as e:
            out['errors'].append('%s benchmark: %s: %s' % (name, type(e).__name__, e))
    return out


# =============================================================================================
# STAGE 2 -- the checker, on the REAL v9.2 submissions
# =============================================================================================

def stage2_checker(papers):
    """v9.2 submissions are EXPECTED to fail the v9.3 checker (pair_basis is new). The test is
    that it exits 1 with named errors, not that it exits 0, and above all that it never crashes."""
    out = {'stage': 'checker', 'papers': {},
           'expectation': 'v9.2 submissions SHOULD fail: v9.3 rule 4e adds pair_basis',
           'errors': []}
    checker = os.path.join(HERE, 'check_my_submission.py')
    for p in papers:
        sub, task = submission_path(p), os.path.join(REPAIRED_TASKS, p + '.json')
        rec = {'submission': os.path.relpath(sub, REPO) if sub else None}
        if not sub:
            rec['error'] = 'no v9.2 submission found'
            out['papers'][p] = rec
            continue
        t0 = time.time()
        cp = subprocess.run([sys.executable, checker, sub, task],
                            capture_output=True, text=True, cwd=REPO, timeout=600)
        rec['seconds'] = round(time.time() - t0, 2)
        rec['returncode'] = cp.returncode
        rec['crashed'] = ('Traceback' in cp.stderr) or cp.returncode not in (0, 1, 2)
        rec['stderr_tail'] = cp.stderr.strip()[-2000:] or None
        errs = [l[8:].strip() for l in cp.stdout.splitlines() if l.startswith('ERROR ')]
        warns = [l[8:].strip() for l in cp.stdout.splitlines() if l.startswith('WARN ')]
        rec['n_errors'], rec['n_warnings'] = len(errs), len(warns)
        # error CLASS = the rule / field the message is about, not the row it fired on
        def klass(m):
            low = m.lower()
            for k in ('pair_basis', 'pair_source', 'change_quote', 'intent_class', 'basis',
                      'pair_evidence', 'link', 'direction', 'synth', 'source_remove',
                      'decision_type', 'relationship_type', 'hypothesis_role', 'parent_basis',
                      'direction_basis', 'quote', 'label', 'episode', 'schema'):
                if k in low:
                    return k
            return 'other'
        rec['error_classes'] = dict(collections.Counter(klass(e) for e in errs))
        rec['warning_classes'] = dict(collections.Counter(klass(w) for w in warns))
        rec['first_errors'] = errs[:6]
        rec['first_warnings'] = warns[:4]
        out['papers'][p] = rec
    out['all_nonzero_as_expected'] = all(
        r.get('returncode') == 1 for r in out['papers'].values() if 'returncode' in r)
    out['any_crash'] = any(r.get('crashed') for r in out['papers'].values())

    # ---- POSITIVE CONTROL. A gate that only ever rejects proves nothing. Take one real v9.2
    # submission, add the single new v9.3 field and NOTHING else, and confirm the checker passes
    # it. Without this, "v9.2 fails" is indistinguishable from "the checker fails everything".
    pc = {'paper': 'doc_10058', 'method': 'add pair_basis/pair_source to every pair_change; '
                                          'change nothing else'}
    try:
        src = submission_path('doc_10058')
        d = json.load(open(src))
        pcs = [x for e in d.get('episodes') or [] for x in (e.get('pair_changes') or [])]
        pc['n_pair_changes'] = len(pcs)
        pc['pair_basis_present_before'] = sum('pair_basis' in x for x in pcs)
        for x in pcs:
            x.setdefault('pair_basis', 'explicit')
            x.setdefault('pair_source', 'prose')
        tmp = os.path.join(APPLIC, 'smoke_test_v93_probe_submission.json')
        json.dump(d, open(tmp, 'w'))
        cp = subprocess.run([sys.executable, checker, tmp,
                             os.path.join(REPAIRED_TASKS, 'doc_10058.json')],
                            capture_output=True, text=True, cwd=REPO, timeout=600)
        pc['returncode'] = cp.returncode
        pc['n_errors'] = sum(1 for l in cp.stdout.splitlines() if l.startswith('ERROR '))
        pc['n_warnings'] = sum(1 for l in cp.stdout.splitlines() if l.startswith('WARN '))
        pc['gate_is_satisfiable'] = (cp.returncode == 0)
        pc['probe_file'] = os.path.relpath(tmp, REPO)
    except Exception as e:
        pc['error'] = '%s: %s' % (type(e).__name__, e)
        pc['traceback'] = traceback.format_exc()[-1500:]
    out['positive_control'] = pc

    # ---- NEGATIVE CONTROL for the mined-label gap: point one pair at a label that the REPAIR
    # mined (printed in the paper, below ChEMBL's label floor) and see whether rule 6 rejects it.
    nc = {'paper': 'doc_10058',
          'question': 'does the checker accept a label the repair mined into '
                      'compound_labels_mined but that is absent from compound_labels?'}
    try:
        task = json.load(open(os.path.join(REPAIRED_TASKS, 'doc_10058.json')))
        mined = [x for x in (task.get('compound_labels_mined') or [])
                 if x not in set(task.get('compound_labels') or [])]
        nc['mined_label_tested'] = mined[0] if mined else None
        if mined:
            d2 = json.load(open(submission_path('doc_10058')))
            done = False
            for e in d2.get('episodes') or []:
                for x in (e.get('pair_changes') or []):
                    x.setdefault('pair_basis', 'explicit')
                    x.setdefault('pair_source', 'prose')
                    if not done:
                        x['before'] = mined[0]
                        done = True
            tmp2 = os.path.join(APPLIC, 'smoke_test_minedlabel_probe_submission.json')
            json.dump(d2, open(tmp2, 'w'))
            cp2 = subprocess.run([sys.executable, checker, tmp2,
                                  os.path.join(REPAIRED_TASKS, 'doc_10058.json')],
                                 capture_output=True, text=True, cwd=REPO, timeout=600)
            errs = [l[8:].strip() for l in cp2.stdout.splitlines() if l.startswith('ERROR ')]
            nc['returncode'] = cp2.returncode
            nc['errors'] = errs[:4]
            nc['rejected_with_rule_6'] = any('compound_labels' in e for e in errs)
            nc['probe_file'] = os.path.relpath(tmp2, REPO)
    except Exception as e:
        nc['error'] = '%s: %s' % (type(e).__name__, e)
        nc['traceback'] = traceback.format_exc()[-1500:]
    out['mined_label_negative_control'] = nc
    return out


# =============================================================================================
# STAGE 3 + 4 -- correction layer and quarantine
# =============================================================================================

def stage34_correction(papers):
    sys.path.insert(0, HERE)
    import correction_layer as cl
    import pandas as pd

    out = {'stage': 'correction_layer', 'papers': {}, 'errors': [],
           'known_fault_expectation': {
               'doc_21491': 'SHAPE: three labels sharing one element-count delta {O:+1,H:-2}',
               'doc_13145': 'STEREO: printed D/L sequence implies the mirror CIP multiset',
               'doc_16893': 'case-colliding labels 7l / 7L; Zn complexes must NOT read as dups',
               'doc_8136': 'MULTI/DUP: four Table VI labels on one molregno',
           }}
    key = json.load(open(ANSWER_KEY))
    verdicts = json.load(open(IDENT_VERDICTS))

    swept = {}
    for p in papers:
        num = p.split('_', 1)[1]          # the key is BARE-numbered, tasks are doc_-prefixed
        rec = {'bare_key': num, 'in_answer_key': num in key}
        if num not in key or not isinstance(key[num], dict):
            rec['error'] = 'paper absent from ANSWER_KEY (keyed by bare number)'
            out['papers'][p] = rec
            continue
        task = json.load(open(os.path.join(REPAIRED_TASKS, p + '.json')))
        try:
            r = cl.sweep_paper(num, task, key[num], 400)
        except Exception as e:
            rec['error'] = '%s: %s' % (type(e).__name__, e)
            rec['traceback'] = traceback.format_exc()[-2000:]
            out['papers'][p] = rec
            continue
        swept[r['doc']] = r
        rec.update({
            'doc_as_swept': r['doc'],
            'tier': r.get('tier'),
            'signals_fired': {k: len(r.get(k) or []) for k in (
                'formula_mismatches', 'mw_mismatches', 'stereo_findings', 'shared_shapes',
                'duplicate_structures', 'multi_structure_labels',
                'case_colliding_label_groups', 'counterion_or_metal_only_collisions')},
            'flagged_labels': sorted(r.get('flagged_labels') or []),
            'n_labels_in_key': len(key[num]),
        })
        rec['signals_nonzero'] = sorted(k for k, v in rec['signals_fired'].items() if v)
        for k in ('shared_shapes', 'stereo_findings', 'duplicate_structures',
                  'multi_structure_labels', 'case_colliding_label_groups'):
            if r.get(k):
                rec['detail_' + k] = r[k][:4] if isinstance(r[k], list) else r[k]
        # ---- INTEGRATION A/B: does the stage-1 repair change what stage 3 sees?
        # correction_layer.main() DEFAULTS to --tasks data/v9_repr100/tasks, i.e. the FROZEN,
        # unrepaired packets, so the shipped 100-paper report never saw a rescued table. Run the
        # same sweep on both directories and report whether the repair buys any signal at all.
        try:
            ft = json.load(open(os.path.join(FROZEN_TASKS, p + '.json')))
            fr = cl.sweep_paper(num, ft, key[num], 400)
            fs = {k: len(fr.get(k) or []) for k in rec['signals_fired']}
            rec['frozen_packet_sweep'] = {
                'tier': fr.get('tier'),
                'signals_fired': fs,
                'flagged_labels': sorted(fr.get('flagged_labels') or []),
                'n_tables': len(ft.get('tables') or []),
            }
            rec['repaired_n_tables'] = len(task.get('tables') or [])
            rec['repair_changes_stage3'] = (
                fs != rec['signals_fired']
                or fr.get('tier') != rec['tier']
                or sorted(fr.get('flagged_labels') or []) != rec['flagged_labels'])
        except Exception as e:
            rec['frozen_packet_sweep'] = {'error': '%s: %s' % (type(e).__name__, e)}

        out['papers'][p] = rec

    out['integration'] = {
        'shipped_default_tasks_dir': 'data/v9_repr100/tasks  (FROZEN, UNREPAIRED)',
        'this_run_tasks_dir': os.path.relpath(REPAIRED_TASKS, REPO),
        'papers_where_repair_changes_stage3': sorted(
            k for k, v in out['papers'].items() if v.get('repair_changes_stage3')),
        'papers_where_repair_changes_nothing': sorted(
            k for k, v in out['papers'].items() if v.get('repair_changes_stage3') is False),
    }

    # ---- STAGE 4: quarantine, on the real pair table, restricted to these papers
    q = {'stage': 'quarantine'}
    try:
        df = pd.read_csv(PAIRS_CSV)
        sub = df[df['paper_id'].isin(papers)].copy()
        q['n_pairs_total_in_csv'] = int(len(df))
        q['n_pairs_for_these_papers'] = int(len(sub))
        nulls = cl.null_edit_scan(sub)
        tauts = cl.tautomer_scan(sub)
        quar = cl.build_quarantine(sub, swept, verdicts, nulls, tauts)
        q['rule_hits'] = quar['rule_hits']
        q['scope_counts'] = quar['scope_counts']
        q['n_pairs_with_any_record'] = quar['n_pairs_with_any_record']
        q['null_edit_counts'] = nulls['counts']
        q['null_edit_normalisation_declared'] = nulls['normalisation_declared']
        q['by_paper'] = {}
        for d in quar['decisions']:
            b = q['by_paper'].setdefault(d['paper'], {'n': 0, 'rules': collections.Counter(),
                                                      'examples': []})
            b['n'] += 1
            for r_ in d['reasons']:
                b['rules'][r_] += 1
            if len(b['examples']) < 4:
                b['examples'].append({'pair_uid': d['pair_uid'], 'reasons': d['reasons'],
                                      'scope': d['scope'],
                                      'labels': [d['parent_label'], d['product_label']]})
        for b in q['by_paper'].values():
            b['rules'] = dict(b['rules'])
    except Exception as e:
        q['error'] = '%s: %s' % (type(e).__name__, e)
        q['traceback'] = traceback.format_exc()[-3000:]
    return out, q


# =============================================================================================
# STAGE 5 -- scoring
# =============================================================================================

def stage5_scoring():
    out = {'stage': 'scoring'}
    tmp = os.path.join(APPLIC, 'smoke_test_score_all.json')
    cp = subprocess.run(
        [sys.executable, os.path.join(HERE, 'score_all.py'),
         '--cohort', 'data/v9_repr100/workspaces/*/out/*__a.json',
         '--validation', 'data/v9_final_validation',
         '--boot', '400', '--json', tmp],
        capture_output=True, text=True, cwd=REPO, timeout=1800)
    out['returncode'] = cp.returncode
    out['crashed'] = 'Traceback' in cp.stderr
    out['stderr_tail'] = cp.stderr.strip()[-2500:] or None
    out['stdout_tail'] = cp.stdout.strip()[-3000:] or None
    if os.path.exists(tmp):
        d = json.load(open(tmp))
        out['json_written'] = os.path.relpath(tmp, REPO)
        out['top_keys'] = sorted(d)
        txt = json.dumps(d)
        out['emits_raw_and_weighted'] = ('"raw"' in txt or '_raw' in txt) and (
            'weighted' in txt)
        out['emits_clustered_interval'] = ('cluster' in txt.lower() and 'ci' in txt.lower())
        # pull a couple of named figures so the claim is checkable, not asserted
        def dig(o, want, path='', hits=None):
            hits = hits if hits is not None else []
            if len(hits) > 14:
                return hits
            if isinstance(o, dict):
                for k, v in o.items():
                    if any(w in k.lower() for w in want) and not isinstance(v, (dict, list)):
                        hits.append((path + '/' + k, v))
                    dig(v, want, path + '/' + k, hits)
            elif isinstance(o, list):
                for i, v in enumerate(o[:3]):
                    dig(v, want, '%s[%d]' % (path, i), hits)
            return hits
        out['sample_figures'] = [{'path': k, 'value': v}
                                 for k, v in dig(d, ('raw', 'weighted', 'lo', 'hi', 'ci'))]
    else:
        out['json_written'] = None
    return out


# =============================================================================================
# STAGE 6 -- CSV exports
# =============================================================================================

def stage6_exports(papers):
    out = {'stage': 'csv_export', 'runs': {}, 'errors': []}
    outdir = os.path.join(REPO, 'data', 'v9_3_applicability', 'smoke_export')
    os.makedirs(outdir, exist_ok=True)

    cp = subprocess.run([sys.executable, os.path.join(V9, 'export_review_package.py'),
                         '--cohort', 'data/v9_repr100', '--out',
                         os.path.relpath(outdir, REPO)],
                        capture_output=True, text=True, cwd=REPO, timeout=2400)
    out['runs']['export_review_package'] = {
        'returncode': cp.returncode, 'crashed': 'Traceback' in cp.stderr,
        'stderr_tail': cp.stderr.strip()[-2500:] or None,
        'stdout_tail': cp.stdout.strip()[-1500:] or None,
        'files': sorted(os.path.basename(x) for x in glob.glob(os.path.join(outdir, '*'))),
    }

    vcsv = os.path.join(outdir, 'validation_flat.csv')
    cp2 = subprocess.run([sys.executable, os.path.join(V9, 'export_validation_csv.py'), vcsv],
                         capture_output=True, text=True, cwd=REPO, timeout=600)
    out['runs']['export_validation_csv'] = {
        'returncode': cp2.returncode, 'crashed': 'Traceback' in cp2.stderr,
        'stderr_tail': cp2.stderr.strip()[-2500:] or None,
        'stdout_tail': cp2.stdout.strip()[-1200:] or None,
        'exists': os.path.exists(vcsv),
    }

    # ---- do the rows for OUR papers survive the export, and do structures resolve?
    import csv as _csv
    pair_csvs = [x for x in glob.glob(os.path.join(outdir, '*.csv'))
                 if 'pair' in os.path.basename(x).lower()]
    out['pair_csvs'] = [os.path.basename(x) for x in pair_csvs]
    rows_by_paper = collections.Counter()
    smiles_cols, blank_smiles = set(), collections.Counter()
    unparsable = collections.Counter()
    collision_rows = []
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog('rdApp.*')
    except Exception:
        Chem = None
    for path in pair_csvs:
        with open(path, newline='') as fh:
            rd = _csv.DictReader(fh)
            cols = rd.fieldnames or []
            # `*_resolved` is a BOOLEAN flag in this exporter, not a structure; counting it as a
            # SMILES column reports a resolved row as a blank structure.
            sc = [c for c in cols if 'smiles' in c.lower() and not c.endswith('_resolved')]
            smiles_cols.update(sc)
            for r in rd:
                pid = r.get('paper_id') or r.get('paper') or ''
                if pid not in papers:
                    continue
                rows_by_paper[pid] += 1
                for c in sc:
                    v = (r.get(c) or '').strip()
                    if not v:
                        blank_smiles[pid + '/' + c] += 1
                    elif Chem is not None and Chem.MolFromSmiles(v) is None:
                        unparsable[pid + '/' + c] += 1
                if r.get('parent_label') in ('7l', '7L') or r.get('product_label') in ('7l', '7L'):
                    collision_rows.append({
                        'pair_uid': r.get('pair_uid'),
                        'parent_label': r.get('parent_label'),
                        'product_label': r.get('product_label'),
                        'product_smiles': (r.get('product_smiles') or '')[:70] or None,
                        'product_smiles_resolved_flag': r.get('product_smiles_resolved'),
                    })
    out['rows_per_paper'] = dict(rows_by_paper)
    out['smiles_columns'] = sorted(smiles_cols)
    out['blank_smiles_cells'] = dict(blank_smiles)
    out['unparsable_smiles_cells'] = dict(unparsable)
    out['case_collision_export_rows'] = collision_rows
    out['case_collision_export_distinct'] = (
        len(collision_rows) == 2
        and collision_rows[0]['product_smiles'] != collision_rows[1]['product_smiles']
        and all(r['product_smiles'] for r in collision_rows))

    # ---- the 7l / 7L case collision must return NO structure, never a guess
    coll = {'paper': 'doc_16893', 'labels': ['7l', '7L']}
    try:
        sys.path.insert(0, HERE)
        import correction_layer as cl
        key = json.load(open(ANSWER_KEY))
        labels = key.get('16893') or {}
        idx = cl.LabelIndex(labels)
        for lab in ('7l', '7L', '7I', '7i'):
            ent, how = idx.get(lab)
            coll[lab] = {'resolution': how,
                         'n_entries': (len(ent) if ent else 0),
                         'smiles': cl.smiles_of_entries(ent)[:2] if ent else []}
        coll['both_distinct_and_exact'] = (
            coll.get('7l', {}).get('resolution') == 'exact'
            and coll.get('7L', {}).get('resolution') == 'exact'
            and coll['7l']['smiles'] != coll['7L']['smiles'])
        # The quarantine's collision rule folds the label to lower case, so BOTH members of an
        # exactly-resolvable collision match its group key. Record the contradiction instead of
        # asserting one behaviour: LabelIndex says `exact`, the quarantine says `no structure`.
        groups = []
        for pp in (json.load(open(os.path.join(APPLIC, 'correction_layer_report.json')))
                   .get('paper_sweep', {}).get('papers', {}) or {}).items():
            if pp[0] == 'doc_16893':
                groups = pp[1].get('case_colliding_label_groups') or []
        coll['quarantine_group_keys'] = groups
        coll['quarantine_would_fire_on'] = [l for l in ('7l', '7L')
                                            if l.lower() in {g.lower() for g in groups}]
        coll['contradiction'] = (
            'LabelIndex resolves BOTH 7l and 7L by exact match to two DIFFERENT structures, but '
            'build_quarantine folds the label to lower case before testing membership of the '
            'collision group, so both pairs are quarantined under '
            '`label_case_collision__no_structure_returned` -- a rule whose own name says no '
            'structure was returned, when one was.'
            if coll.get('both_distinct_and_exact') and len(coll['quarantine_would_fire_on']) == 2
            else None)
    except Exception as e:
        coll['error'] = '%s: %s' % (type(e).__name__, e)
        coll['traceback'] = traceback.format_exc()[-1500:]
    out['case_collision_probe'] = coll

    # ---- FORWARD-COMPATIBILITY: v9.3's one new field must survive the export.
    # export_review_package.py builds each pair row by hand and writes it with
    # csv.DictWriter(..., extrasaction='ignore'), so a field absent from PAIR_COLS is dropped
    # SILENTLY -- no error, no warning, no column. `pair_basis` is the single field v9.3 adds
    # and the only one the checker hard-errors on, and it is in neither place.
    exp = open(os.path.join(V9, 'export_review_package.py')).read()
    hdr = []
    for path in pair_csvs:
        with open(path, newline='') as fh:
            hdr = (_csv.reader(fh).__next__() or [])
    out['forward_compatibility'] = {
        'new_v93_fields': ['pair_basis'],
        'in_PAIR_COLS': 'pair_basis' in exp.split('PAIR_COLS')[1].split(']')[0]
                        if 'PAIR_COLS' in exp else None,
        'in_exporter_source_anywhere': 'pair_basis' in exp,
        'in_exported_csv_header': 'pair_basis' in hdr,
        'writer_mode': "csv.DictWriter(..., extrasaction='ignore')"
                       if "extrasaction='ignore'" in exp else 'unknown',
        'consequence': 'a v9.3 submission that carries pair_basis will export without it, with '
                       'no error and no column; the review package then cannot show reviewers '
                       'the field the v9.3 contract is built around.',
    }
    return out


# =============================================================================================
# STAGE 7 -- the structural benchmark, EXECUTED
# =============================================================================================

def stage7_structural():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFMCS, rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')

    d = json.load(open(BENCH))
    out = {'stage': 'structural_benchmark', 'n_declared': d.get('n'),
           'n_cases': len(d.get('cases') or []),
           'case_ids': [c['case_id'] for c in d['cases']],
           'has_expected_four': sorted(c['case_id'] for c in d['cases']) ==
                                ['A002', 'A003', 'A044', 'A090'],
           'positive_control': [c['case_id'] for c in d['cases']
                                if 'POSITIVE' in (c.get('kind') or '').upper()],
           'cases': {}}

    def counts(m):
        c = collections.Counter(a.GetSymbol() for a in m.GetAtoms())
        for a in m.GetAtoms():
            c['H'] += a.GetTotalNumHs()
        return c

    for c in d['cases']:
        r = {'kind': c.get('kind'), 'expected_behaviour': c.get('expected_behaviour'),
             'parent_label': c.get('parent_label'), 'product_label': c.get('product_label')}
        pa, pb_ = Chem.MolFromSmiles(c['parent_smiles']), Chem.MolFromSmiles(c['product_smiles'])
        r['parent_parses'], r['product_parses'] = pa is not None, pb_ is not None
        if pa is None or pb_ is None:
            out['cases'][c['case_id']] = r
            continue
        ca, cb = counts(pa), counts(pb_)
        delta = {k: cb.get(k, 0) - ca.get(k, 0)
                 for k in set(ca) | set(cb) if cb.get(k, 0) != ca.get(k, 0)}
        r['formula'] = {'parent': rdMolDescriptors.CalcMolFormula(pa),
                        'product': rdMolDescriptors.CalcMolFormula(pb_)}
        r['element_delta'] = delta
        r['heavy_atoms'] = {'parent': pa.GetNumHeavyAtoms(), 'product': pb_.GetNumHeavyAtoms()}
        try:
            mcs = rdFMCS.FindMCS([pa, pb_], timeout=20, ringMatchesRingOnly=True,
                                 completeRingsOnly=False)
            r['mcs'] = {'smarts': mcs.smartsString, 'num_atoms': mcs.numAtoms,
                        'num_bonds': mcs.numBonds, 'canceled': bool(mcs.canceled)}
            r['atoms_removed'] = pa.GetNumHeavyAtoms() - mcs.numAtoms
            r['atoms_added'] = pb_.GetNumHeavyAtoms() - mcs.numAtoms
        except Exception as e:
            r['mcs_error'] = '%s: %s' % (type(e).__name__, e)

        # ---- REFERENCE PROBE, written HERE, not a shipped detector.
        # The brief's question is whether a structural-anomaly detector would flag the three
        # negatives and spare A003. No such detector exists in the codebase (see
        # `detector_search` below), so this is the simplest honest stand-in: an element
        # INTRODUCED by the edit that the hypothesis text never names is an anomaly, and an
        # element DELETED by the edit that the change_quote never mentions is an anomaly. It is
        # reported as a probe result, never as a measured detector performance.
        names = {'F': ('fluor',), 'Cl': ('chlor', 'halogen'), 'Br': ('brom', 'halogen'),
                 'I': ('iod', 'halogen'), 'N': ('amin', 'amid', 'nitrogen', 'azide', 'nitro'),
                 'O': ('hydroxy', 'oxy', 'oxygen', 'carbonyl', 'amide', 'ester', 'ether'),
                 'S': ('sulf', 'thio')}
        introduced = [k for k, v in delta.items() if v > 0 and k != 'H']
        deleted = [k for k, v in delta.items() if v < 0 and k != 'H']
        expect_flag = 'DO NOT FLAG' not in (c.get('expected_behaviour') or '')

        # Run the SAME probe twice: once on the fixture's text as stored, once after NFKC.
        # A003's change_quote stores "fluorine" with a U+FB02 LATIN SMALL LIGATURE FL, so a raw
        # substring test cannot see the element the paper names -- the packet damage class that
        # stage 1 exists to repair reaches all the way into stage 7 and turns the positive
        # control into a false positive. Reporting only the normalised pass would hide that.
        import unicodedata as _ud
        probes = {}
        for mode in ('as_stored', 'nfkc'):
            def _n(t):
                t = t or ''
                return _ud.normalize('NFKC', t).lower() if mode == 'nfkc' else t.lower()
            hyp, quote = _n(c.get('hypothesis_text')), _n(c.get('change_quote'))
            ui = [k for k in introduced
                  if not any(w in hyp or w in quote for w in names.get(k, ()))]
            ud_ = [k for k in deleted
                   if not any(w in hyp or w in quote for w in names.get(k, ()))]
            probes[mode] = {'introduced_not_named_in_text': ui,
                            'deleted_not_named_in_text': ud_,
                            'would_flag': bool(ui or ud_),
                            'agrees_with_expectation': bool(ui or ud_) == expect_flag}
        r['probe'] = {'elements_introduced': introduced, 'elements_deleted': deleted,
                      'expected_flag': expect_flag,
                      'as_stored': probes['as_stored'], 'nfkc': probes['nfkc'],
                      'normalisation_changes_the_verdict':
                          probes['as_stored']['would_flag'] != probes['nfkc']['would_flag'],
                      'non_ascii_in_change_quote': sorted(
                          {'U+%04X %s' % (ord(ch), _ud.name(ch, '?'))
                           for ch in (c.get('change_quote') or '') if ord(ch) > 0x2000}),
                      }
        # the headline verdict uses the normalised pass, and says so
        r['probe']['would_flag'] = probes['nfkc']['would_flag']
        r['probe']['agrees_with_expectation'] = probes['nfkc']['agrees_with_expectation']
        out['cases'][c['case_id']] = r

    agree = {k: v['probe']['agrees_with_expectation']
             for k, v in out['cases'].items() if 'probe' in v}
    out['probe_summary'] = {
        'agreements': agree,
        'n_agree': sum(1 for v in agree.values() if v),
        'n_cases': len(agree),
        'flags_all_three_negatives': all(
            out['cases'][k]['probe']['would_flag'] for k in ('A002', 'A044', 'A090')
            if k in out['cases'] and 'probe' in out['cases'][k]),
        'spares_positive_control': (not out['cases'].get('A003', {})
                                    .get('probe', {}).get('would_flag', True)),
        'agreements_as_stored': {k: v['probe']['as_stored']['agrees_with_expectation']
                                 for k, v in out['cases'].items() if 'probe' in v},
        'normalisation_matters_for': sorted(
            k for k, v in out['cases'].items()
            if v.get('probe', {}).get('normalisation_changes_the_verdict')),
        'finding': 'Run on the fixture AS STORED the probe flags A003 too (3/4). The only cause '
                   'is a U+FB02 LATIN SMALL LIGATURE FL inside A003\'s own change_quote, so '
                   '"fluorine" is not findable as a substring. After NFKC the probe flags the '
                   'three negatives and spares A003 (4/4). Any text-based structural-anomaly '
                   'detector must normalise the fixture first, and the fixture itself carries '
                   'the same PDF damage class that packet_repair exists to fix.',
        'caveat': 'This probe is implemented inside smoke_test.py for this check only. It is NOT '
                  'a component of the pipeline and nothing in the pipeline calls it. Four cases '
                  'is a fixture, not an evaluation set: a probe tuned on four cases carries no '
                  'measured precision.',
    }

    # ---- does ANY shipped component read this fixture?
    # grep must be bounded: an unrestricted -r over experiments/ walks gigabytes of run output
    # and never returns. Only source and prose can "consume" a fixture, so only those are read.
    hits = []
    for root in ('experiments', 'src', 'tests', 'scripts'):
        base = os.path.join(REPO, root)
        if not os.path.isdir(base):
            continue
        cp = subprocess.run(
            ['grep', '-rl', '--include=*.py', '--include=*.md', '--include=*.sh',
             '--include=*.yaml', '--include=*.yml', 'STRUCTURAL_BENCHMARK', base],
            capture_output=True, text=True, timeout=300)
        hits += cp.stdout.split()
    out['detector_search'] = {
        'files_referencing_the_fixture': [os.path.relpath(h, REPO) for h in hits],
        'python_consumers': [os.path.relpath(h, REPO) for h in hits if h.endswith('.py')],
        'verdict': None,
    }
    pyc = [h for h in hits if h.endswith('.py') and 'smoke_test' not in h]
    out['detector_search']['verdict'] = (
        'NO structural-anomaly detector exists. The fixture is referenced only by prose '
        '(ACCEPTANCE_CRITERIA.md A2.3); no Python in experiments/, src/, tests/ or scripts/ '
        'loads it, so nothing in the pipeline consumes it.' if not pyc else
        'consumed by: %s' % ', '.join(os.path.relpath(h, REPO) for h in pyc))
    return out


# =============================================================================================

STAGES = {
    '1': ('packet_preparation', lambda P: stage1_packets(P)),
    '2': ('checker', lambda P: stage2_checker(P)),
    '5': ('scoring', lambda P: stage5_scoring()),
    '6': ('csv_export', lambda P: stage6_exports(P)),
    '7': ('structural_benchmark', lambda P: stage7_structural()),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--papers', default=','.join(DEFAULT_PAPERS))
    ap.add_argument('--stages', default='1,2,3,4,5,6,7')
    ap.add_argument('--out', default=os.path.join(APPLIC, 'smoke_test_report.json'))
    a = ap.parse_args()
    papers = [x.strip() for x in a.papers.split(',') if x.strip()]
    want = [x.strip() for x in a.stages.split(',') if x.strip()]

    report = {'meta': {'generated': time.strftime('%Y-%m-%d %H:%M:%S'),
                       'papers': papers, 'stages_requested': want,
                       'repo': REPO, 'python': sys.version.split()[0],
                       'owns': 'experiments/covalentformer/v9_3/smoke_test.py only; every other '
                               'component is imported or subprocessed, never edited'},
              'stages': {}}

    def run(key, label, fn):
        print('\n=== STAGE %s: %s ===' % (key, label), flush=True)
        t0 = time.time()
        try:
            r = fn(papers)
            r['_ok'] = True
        except Exception as e:
            r = {'stage': label, '_ok': False, 'fatal': '%s: %s' % (type(e).__name__, e),
                 'traceback': traceback.format_exc()[-4000:]}
            print('FATAL: %s' % r['fatal'], flush=True)
        r['_seconds'] = round(time.time() - t0, 1)
        report['stages'][key] = r
        print('  -> %s in %ss' % ('ok' if r['_ok'] else 'FAILED', r['_seconds']), flush=True)

    for k in ('1', '2'):
        if k in want:
            run(k, STAGES[k][0], STAGES[k][1])
    if '3' in want or '4' in want:
        print('\n=== STAGE 3+4: correction_layer + quarantine ===', flush=True)
        t0 = time.time()
        try:
            s3, s4 = stage34_correction(papers)
            s3['_ok'], s4['_ok'] = True, 'error' not in s4
        except Exception as e:
            s3 = {'stage': 'correction_layer', '_ok': False,
                  'fatal': '%s: %s' % (type(e).__name__, e),
                  'traceback': traceback.format_exc()[-4000:]}
            s4 = {'stage': 'quarantine', '_ok': False, 'fatal': 'not reached: stage 3 failed'}
            print('FATAL: %s' % s3['fatal'], flush=True)
        s3['_seconds'] = s4['_seconds'] = round(time.time() - t0, 1)
        if '3' in want:
            report['stages']['3'] = s3
        if '4' in want:
            report['stages']['4'] = s4
        print('  -> %s in %ss' % ('ok' if s3['_ok'] else 'FAILED', s3['_seconds']), flush=True)
    for k in ('5', '6', '7'):
        if k in want:
            run(k, STAGES[k][0], STAGES[k][1])

    report['findings'] = FINDINGS
    report['summary'] = {
        'all_seven_stages_ran': sorted(report['stages']) == ['1', '2', '3', '4', '5', '6', '7'],
        'n_findings': len(FINDINGS),
        'findings_by_severity': dict(collections.Counter(f['severity'] for f in FINDINGS)),
        'stages_run': sorted(report['stages']),
        'stages_ok': sorted(k for k, v in report['stages'].items() if v.get('_ok')),
        'stages_failed': sorted(k for k, v in report['stages'].items() if not v.get('_ok')),
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(report, open(a.out, 'w'), indent=1, default=jsonable)
    print('\nwritten: %s' % a.out)
    print('ok: %s   failed: %s' % (report['summary']['stages_ok'],
                                   report['summary']['stages_failed']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
