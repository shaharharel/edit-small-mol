"""Tripwire: the 25 fresh confirmation papers must stay uncontaminated and undispatched.

DISPATCH WAS APPROVED 2026-12-20. Two tests were re-pointed rather than deleted; see each docstring.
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


def test_no_extraction_RESULT_exists_for_any_fresh_holdout_paper():
    """RE-POINTED 2026-12-20, on explicit approval to dispatch the confirmation cohort.

    This test used to assert that NO artifact of any kind existed for a holdout paper, including
    staged packets and rendered pages. That was right while dispatch was unapproved: building a
    packet is the step before handing the paper out, and an unapproved build is the thing to catch.

    Dispatch is now approved, so packets and renders exist BY INSTRUCTION. The guard is not
    retired, because the property that actually protects the holdout's value has not changed and
    will not change until the extractors return: *nobody has extracted anything yet*. A build
    product is ours; an extraction RESULT would be an answer, and an answer existing before the
    external extractors have worked would mean the holdout had been read by us after all.

    So the distinction this now draws is exactly the one that matters: INPUTS may exist, OUTPUTS
    may not.
    """
    result_patterns = [
        'data/v9_3_1_confirm/workspaces/*/out/*',          # an extractor's submission
        'data/v9_3_1/export_v931_confirm/*',               # a scored export of one
        'data/v9_3_1_confirm/audit_v931/*',                # an audit verdict on one
    ]
    hits = []
    for pat in result_patterns:
        for path in glob.glob(os.path.join(HERE, pat)):
            base = os.path.basename(path)
            for pid in FRESH_HOLDOUT_25:
                if pid in base:
                    hits.append(path)
    assert not hits, (
        'HOLDOUT CONTAMINATED -- %d extraction RESULT(s) exist for fresh confirmation papers. '
        'Packets and renders are approved inputs; an answer, export or audit verdict is not, '
        'because none can exist before the external extractors have returned their work:\n  %s'
        % (len(hits), '\n  '.join(sorted(hits)[:20])))


def test_the_dispatch_inputs_are_complete_for_every_holdout_paper():
    """INVERTED 2026-12-20. Was: no packet may be staged. Now: every one must be.

    The old assertion was the fail-closed state before approval. Inverting rather than deleting it
    keeps the same file answering the same question -- is the holdout in the state it is supposed
    to be in? -- and the answer simply moved. A deleted test would have left nothing watching the
    inputs at all, at the exact moment they started to exist.

    An incomplete stage is worse here than no stage: an extractor handed 4 of 5 packets produces a
    submission that looks finished.
    """
    staged = {os.path.basename(p)[:-len('.json')]
              for p in glob.glob(os.path.join(HERE, 'data/v9_3_1_confirm/tasks_v931', '*.json'))}
    missing = sorted(FRESH_HOLDOUT_25 - staged)
    assert not missing, (
        'dispatch is approved but %d holdout packet(s) were never built: %s'
        % (len(missing), missing))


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
