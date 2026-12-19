"""Tripwire: the 25 fresh confirmation papers must stay uncontaminated and undispatched.

The user's standing instruction is absolute -- no extraction, no dispatch, and no
inspection of the fresh holdout's scientific contents for development purposes, even
if every test passes. The holdout's whole value is that nothing in v9.3.1 was tuned
against it; a single development look destroys that, silently and irreversibly, and
no later test can detect it from the artifacts alone.

So this asserts the part that IS mechanically checkable: that no extraction output,
staged packet, render, or submission record exists for any of the 25. It cannot prove
nobody read a PDF. It CAN prove no pipeline ran over one, which is the failure mode
with artifacts attached.

The id list is pinned here deliberately, rather than read from the cohort file. If the
cohort were silently re-drawn, a test that reads the live file would follow it and
assert nothing -- the same absent-becomes-a-pass shape this project has hit repeatedly
(a correction layer that swept 0 of 100 papers and exited 0; an answer_key() that
returned {} and reported 0/3021). A pinned list fails loudly instead, and a legitimate
re-draw is then a deliberate edit to this file with a reason.
"""
import glob
import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: The 25 fresh papers, as drawn and frozen before the overnight work of 2026-12-19/20.
FRESH_HOLDOUT_25 = frozenset("""
doc_108234 doc_108264 doc_113382 doc_11653 doc_119723 doc_120111 doc_12021
doc_121364 doc_121536 doc_12727 doc_127523 doc_12999 doc_14645 doc_14802
doc_16794 doc_17514 doc_36626 doc_42049 doc_45483 doc_51825 doc_52784
doc_53940 doc_74365 doc_76454 doc_77115
""".split())

COHORT_FILE = os.path.join(HERE, 'data', 'v9_3_1_confirm', 'COHORT_FRESH_25.json')


def _ids_in(blob):
    if isinstance(blob, str):
        return {blob}
    if isinstance(blob, dict):
        out = set()
        for v in blob.values():
            out |= _ids_in(v)
        return out
    if isinstance(blob, list):
        out = set()
        for v in blob:
            out |= _ids_in(v)
        return out
    return set()


def test_the_pinned_holdout_still_matches_the_cohort_file():
    """A silent re-draw must fail loudly, not be followed."""
    assert os.path.exists(COHORT_FILE), 'the fresh cohort file is missing: %s' % COHORT_FILE
    live = {i for i in _ids_in(json.load(open(COHORT_FILE))) if i.startswith('doc_')}
    assert live == set(FRESH_HOLDOUT_25), (
        'the fresh cohort no longer matches the list pinned in this test.\n'
        'only in the file: %s\nonly pinned here: %s\n'
        'If the cohort was legitimately re-drawn, edit this test deliberately and say why. '
        'Do NOT make the test read the live file -- then it asserts nothing.'
        % (sorted(live - set(FRESH_HOLDOUT_25)), sorted(set(FRESH_HOLDOUT_25) - live)))


def test_no_extraction_output_exists_for_any_fresh_holdout_paper():
    """No pipeline has run over a holdout paper and left an artifact."""
    patterns = [
        'data/v9_3_1_confirm/tasks_v931/*',
        'data/v9_3_1_confirm/workspaces/*/out/*',
        'data/v9_3_1_confirm/render/*',
        'data/v9_3_1/export_v931_confirm/*',
    ]
    hits = []
    for pat in patterns:
        for path in glob.glob(os.path.join(HERE, pat)):
            base = os.path.basename(path)
            for pid in FRESH_HOLDOUT_25:
                if pid in base:
                    hits.append(path)
    assert not hits, (
        'HOLDOUT CONTAMINATED -- %d artifact(s) exist for fresh confirmation papers. '
        'The cohort must stay undispatched until explicitly approved:\n  %s'
        % (len(hits), '\n  '.join(sorted(hits)[:20])))


def test_the_dispatch_gate_still_reports_no_staged_packets():
    """Packets absent is the gate's fail-closed state and must hold overnight."""
    staged = glob.glob(os.path.join(HERE, 'data/v9_3_1_confirm/tasks_v931', '*.json'))
    assert not staged, (
        'confirmation packets are staged (%d). Staging is a prerequisite of dispatch and '
        'must not happen before approval:\n  %s' % (len(staged), '\n  '.join(sorted(staged)[:10])))


def test_holdout_papers_are_absent_from_the_v93_development_corpus():
    """The fresh 25 must not overlap the 100 papers v9.3.1 was developed against.

    Overlap would mean the 'fresh' cohort is not fresh, and every absolute number the
    confirmation produces would be measuring papers we have already tuned on.
    """
    dev = set()
    for f in glob.glob(os.path.join(HERE, 'data/v9_3_run/workspaces/*/out/*.json')):
        base = os.path.basename(f)
        if base.startswith('doc_'):
            dev.add(base.split('__')[0].replace('.json', ''))
    overlap = dev & set(FRESH_HOLDOUT_25)
    assert not overlap, (
        'the fresh cohort overlaps the development corpus on %d paper(s): %s -- '
        'those papers cannot measure generalisation' % (len(overlap), sorted(overlap)))
