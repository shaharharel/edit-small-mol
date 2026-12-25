"""Tripwire: the reserved holdout has TWO pinned manifests, and neither may silently change.

WHY THIS FILE EXISTS. ``test_v9_3_1_holdout_uncontaminated.py`` pinned 25 document ids and asserted
set EQUALITY against ``data/v9_3_1_confirm/COHORT_FRESH_25.json``. On 2026-12-20 at 14:24:43 that
file was overwritten with a 50-paper draw and the assertion broke. The investigation (recorded in
``data/v93_audit/HOLDOUT_MANIFESTS.json``) established that this was **not** a re-draw and **not**
two unrelated holdouts:

    The cohort was RE-SCOPED. The original design was 25 affected + 25 fresh. The affected arm was
    emptied to n=0 and the fresh arm was widened from 25 to 50, using the SAME seed (25122026) and
    the SAME eligible pool, taking 10 per compound-count quintile instead of 5. Since the
    per-quintile shuffle is seeded identically and ``band[:5]`` is a prefix of ``band[:10]``, the 50
    CONTAINS all 25 originals by construction. Nothing was dropped.

So the honest property is not equality against one list. It is three things at once, and this file
asserts each separately so that a future change tells you WHICH one moved:

    1. ORIGINAL_FRESH_25 is still a SUBSET of the live cohort     -- nothing was silently dropped;
    2. the live cohort is EXACTLY PRODUCTION_FRESH_50             -- nothing was silently added;
    3. ORIGINAL_FRESH_25 is still exactly what the frozen backup holds -- the superseded manifest
       is still on disk and still says what the audit says it says.

BOTH lists are pinned here as literals, deliberately, and neither is read from the live file. A
test that derives its expectation from the artifact it is checking follows a silent re-draw instead
of catching it -- the absent-becomes-a-pass shape this project has hit repeatedly. A legitimate
re-scope is a deliberate edit to this file, with a reason, and an appended entry in
``data/v93_audit/HOLDOUT_MANIFESTS.json``.

NOTE ON SCOPE. This file asserts manifest INTEGRITY and the id-level contamination invariant. It
does not re-measure the component-resolved overlap (26/50 papers share a molecule with the training
corpus, 41/50 share a scaffold); those numbers need RDKit canonicalisation over 73,500 corpus
structures and live in the audit record, not in a unit test.
"""
import glob
import json
import os

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: MANIFEST A -- the v9.3.1 confirmation FRESH arm as originally drawn and frozen, 25 papers.
#: Built by prepare_confirmation.py (SEED_FRESH=25122026, N_PER_COHORT=25, 5 per quintile).
#: Superseded as the cohort on 2026-12-20; preserved verbatim at FROZEN_BACKUP_PATH below.
ORIGINAL_FRESH_25 = frozenset("""
doc_108234 doc_108264 doc_113382 doc_11653 doc_119723 doc_120111 doc_12021
doc_121364 doc_121536 doc_12727 doc_127523 doc_12999 doc_14645 doc_14802
doc_16794 doc_17514 doc_36626 doc_42049 doc_45483 doc_51825 doc_52784
doc_53940 doc_74365 doc_76454 doc_77115
""".split())

#: MANIFEST B -- the external production confirmation cohort, 50 entirely fresh papers, dispatched
#: 2026-12-20. Same seed and pool as A, 10 per quintile. This is the LIVE cohort.
PRODUCTION_FRESH_50 = frozenset("""
doc_10208 doc_104323 doc_105342 doc_108234 doc_108264 doc_10903 doc_112601
doc_113382 doc_11653 doc_118467 doc_119723 doc_120111 doc_12021 doc_121364
doc_121536 doc_12321 doc_12668 doc_127024 doc_12727 doc_127523 doc_129036
doc_12958 doc_12999 doc_13274 doc_13444 doc_13752 doc_14645 doc_14647
doc_14802 doc_16794 doc_17285 doc_17514 doc_36626 doc_36647 doc_37251
doc_37594 doc_42049 doc_45483 doc_51825 doc_52784 doc_53940 doc_53989
doc_64896 doc_65956 doc_74365 doc_76454 doc_77115 doc_90436 doc_90873
doc_93181
""".split())

LIVE_COHORT = os.path.join(HERE, 'data', 'v9_3_1_confirm', 'COHORT_FRESH_25.json')
FROZEN_BACKUP_PATH = os.path.join(
    HERE, 'data', 'v9_3_1_confirm_FROZEN_BACKUP_20261220', 'COHORT_FRESH_25.json')
PROD50_TWIN = os.path.join(HERE, 'data', 'v9_3_1_prod50', 'FRESH_50_DRAW.json')
AUDIT_RECORD = os.path.join(HERE, 'data', 'v93_audit', 'HOLDOUT_MANIFESTS.json')


def _ids(path, key='papers'):
    with open(path, encoding='utf-8') as fh:
        blob = json.load(fh)
    return {p['paper_id'] for p in blob[key]}


# ----------------------------------------------------------------- 1. the two manifests themselves

def test_the_two_pinned_manifests_nest_as_the_audit_says_they_do():
    """A is a strict subset of B. If this breaks, the audit record's central claim is wrong."""
    assert ORIGINAL_FRESH_25 < PRODUCTION_FRESH_50, (
        'the audit record states manifest B is a strict superset of manifest A. It is not.\n'
        'in A but not B: %s' % sorted(ORIGINAL_FRESH_25 - PRODUCTION_FRESH_50))
    assert len(ORIGINAL_FRESH_25) == 25
    assert len(PRODUCTION_FRESH_50) == 50


def test_nothing_was_silently_DROPPED_from_the_original_holdout():
    """Property 1. The 25 originally reserved papers must still all be in the live cohort.

    This is the assertion that actually protects the original holdout. It survives a widening (which
    is what happened) and fails on a re-draw, a shrink, or a swap -- which is the distinction the
    equality assertion could not draw.
    """
    assert os.path.exists(LIVE_COHORT), 'the live cohort file is missing: %s' % LIVE_COHORT
    live = _ids(LIVE_COHORT)
    dropped = sorted(ORIGINAL_FRESH_25 - live)
    assert not dropped, (
        '%d paper(s) of the ORIGINAL reserved holdout are no longer in the live cohort: %s\n'
        'A paper leaving the holdout is the failure this guards. It cannot be fixed by editing the '
        'pinned list -- find out what re-drew the cohort first.' % (len(dropped), dropped))


def test_nothing_was_silently_ADDED_to_the_live_cohort():
    """Property 2. The live cohort is exactly manifest B -- pinned here, not read from the file.

    A widening is legitimate but must be DELIBERATE: it changes what the confirmation measures and
    what the 3K corpus had to exclude. So a further change fails here and is resolved by a
    deliberate edit plus an appended entry in the audit record, never by re-reading the artifact.
    """
    live = _ids(LIVE_COHORT)
    assert live == set(PRODUCTION_FRESH_50), (
        'the live cohort no longer matches PRODUCTION_FRESH_50 pinned in this test.\n'
        'only in the file: %s\nonly pinned here: %s\n'
        'If the cohort was re-scoped again, edit this test deliberately, say why, and append to '
        'data/v93_audit/HOLDOUT_MANIFESTS.json. Do NOT make the test read the live file.'
        % (sorted(live - set(PRODUCTION_FRESH_50)), sorted(set(PRODUCTION_FRESH_50) - live)))


def test_the_superseded_manifest_is_still_preserved_on_disk():
    """Property 3. Manifest A must remain recoverable, and must still be manifest A.

    The frozen backup is the ONLY place the original 25-paper fresh cohort survives as an artifact;
    the live path was overwritten. Losing it would make the re-scope unauditable.
    """
    assert os.path.exists(FROZEN_BACKUP_PATH), (
        'the frozen backup of the ORIGINAL holdout is gone: %s -- manifest A now exists only as a '
        'literal in this file and in the audit record.' % FROZEN_BACKUP_PATH)
    assert _ids(FROZEN_BACKUP_PATH) == set(ORIGINAL_FRESH_25), (
        'the frozen backup no longer holds exactly the original 25.')


def test_the_live_cohort_and_the_prod50_draw_still_agree():
    """The confirm/ file is the prod50 draw re-wrapped. If they diverge, one was rebuilt alone."""
    if not os.path.exists(PROD50_TWIN):
        pytest.skip('prod50 draw absent')
    with open(PROD50_TWIN, encoding='utf-8') as fh:
        twin = json.load(fh)
    assert set(twin['ids']) == _ids(LIVE_COHORT) == set(PRODUCTION_FRESH_50), (
        'FRESH_50_DRAW.json and COHORT_FRESH_25.json no longer describe the same 50 papers.')


def test_the_affected_arm_is_still_empty_and_still_preserved():
    """The affected arm was emptied, not re-drawn. Both halves of that must stay true."""
    live_aff = os.path.join(HERE, 'data', 'v9_3_1_confirm', 'COHORT_AFFECTED_25.json')
    backup_aff = os.path.join(
        HERE, 'data', 'v9_3_1_confirm_FROZEN_BACKUP_20261220', 'COHORT_AFFECTED_25.json')
    if not os.path.exists(live_aff):
        pytest.skip('affected cohort file absent')
    with open(live_aff, encoding='utf-8') as fh:
        aff = json.load(fh)
    assert aff['n'] == 0 and not aff['papers'], (
        'the affected arm is populated again (n=%s). This run was recorded as 50 entirely fresh '
        'papers with no affected arm; if that changed, the confirmation design changed.' % aff['n'])
    assert os.path.exists(backup_aff), 'the superseded affected arm is no longer preserved'
    assert len(_ids(backup_aff)) == 25
    assert not (_ids(backup_aff) & set(PRODUCTION_FRESH_50)), (
        'the preserved affected arm now overlaps the fresh cohort')


def test_the_audit_record_still_pins_the_same_two_lists():
    """The durable record and this test must not drift apart."""
    assert os.path.exists(AUDIT_RECORD), 'the audit record is missing: %s' % AUDIT_RECORD
    with open(AUDIT_RECORD, encoding='utf-8') as fh:
        rec = json.load(fh)
    m = rec['manifests']
    assert set(m['A_original_fresh_25']['ids']) == set(ORIGINAL_FRESH_25), (
        'HOLDOUT_MANIFESTS.json manifest A disagrees with ORIGINAL_FRESH_25 pinned here')
    assert set(m['B_production_fresh_50']['ids']) == set(PRODUCTION_FRESH_50), (
        'HOLDOUT_MANIFESTS.json manifest B disagrees with PRODUCTION_FRESH_50 pinned here')


# ------------------------------------------------------- 2. the id-level contamination invariant

def test_no_holdout_paper_entered_the_training_corpus():
    """0/50 by document id AND by DOI, against the 3K production corpus.

    That zero is not luck: ~11.6 hits were expected by chance, and the corpus's own
    SAMPLING_MANIFEST.json records `confirm_50: 50` as a deliberate exclusion. If a rebuild of the
    corpus ever drops that exclusion, this is where it surfaces. Checked both ways because the two
    namespaces are only known to agree empirically.
    """
    pytest.importorskip('pandas')
    # The parquet engine is a hard requirement, not an optional nicety: without it this check
    # cannot read the corpus and must say so rather than pass vacuously. Present in `quris`.
    pytest.importorskip('pyarrow')
    root = os.path.join(HERE, 'data', 'v93_production_reference', 'tables')
    hits = glob.glob(os.path.join(root, 'papers*.parquet'))
    if not hits:
        pytest.skip('v9.3 production reference not present')
    import pandas as pd
    papers = pd.read_parquet(hits[0])
    corpus_ids = set(papers['paper_id'].astype(str))
    corpus_dois = set(papers['doi'].dropna().astype(str).str.strip().str.lower())
    assert len(corpus_ids) > 2000, 'corpus papers table looks truncated (%d rows)' % len(corpus_ids)

    by_id = sorted(set(PRODUCTION_FRESH_50) & corpus_ids)
    assert not by_id, (
        'HOLDOUT IN THE TRAINING CORPUS -- %d of the 50 reserved papers are in the corpus papers '
        'table by document id: %s' % (len(by_id), by_id))

    with open(LIVE_COHORT, encoding='utf-8') as fh:
        doi_of = {p['paper_id']: (p.get('doi') or '').strip().lower()
                  for p in json.load(fh)['papers']}
    by_doi = sorted(i for i, d in doi_of.items() if d and d in corpus_dois)
    assert not by_doi, (
        'HOLDOUT IN THE TRAINING CORPUS BY DOI -- %d of the 50 reserved papers share a DOI with a '
        'corpus paper even though their ids differ: %s' % (len(by_doi), by_doi))


def test_the_corpus_still_records_the_holdout_exclusion_that_makes_that_zero_meaningful():
    """An absent exclusion and a satisfied one look identical from the overlap count alone."""
    p = os.path.join(HERE, 'data', 'v93_production_reference', 'SAMPLING_MANIFEST.json')
    if not os.path.exists(p):
        pytest.skip('sampling manifest absent')
    with open(p, encoding='utf-8') as fh:
        man = json.load(fh)
    exc = man.get('exclusions', {})
    assert exc.get('confirm_50') == 50, (
        "the 3K sampling manifest no longer records confirm_50:50 as an excluded set (got %r). "
        "Without it, a 0/50 overlap is unexplained rather than by design." % exc.get('confirm_50'))
    assert man.get('doi_overlap_with_prior_cohorts') == 0


def test_neither_development_vocabulary_has_been_frozen():
    """Both must stay is_frozen:false until the real train/val/test split is frozen.

    A provisional vocabulary and a frozen one are indistinguishable once a number is in a table --
    which is exactly why exclusions.py refuses to let a scored number be quoted off one.
    """
    for name in ('vocab_dev_reduced.json', 'vocab_dev_full.json'):
        p = os.path.join(HERE, 'data', 'baselines', name)
        if not os.path.exists(p):
            continue
        with open(p, encoding='utf-8') as fh:
            pv = json.load(fh)['provenance']
        assert pv['is_frozen'] is False, (
            '%s reports is_frozen=%r. It must stay False until the split freezes and the vocabulary '
            'is rebuilt from TRAINING data only.' % (name, pv['is_frozen']))


def test_no_holdout_paper_contributed_a_transform_to_either_vocabulary():
    """Measured 0/50 on both vocabularies; transforms carry an explicit per-transform paper list."""
    for name in ('vocab_dev_reduced.json', 'vocab_dev_full.json'):
        p = os.path.join(HERE, 'data', 'baselines', name)
        if not os.path.exists(p):
            continue
        with open(p, encoding='utf-8') as fh:
            tr = json.load(fh)['transforms']
        assert tr and all(isinstance(t.get('papers'), list) for t in tr), (
            '%s transforms no longer carry a papers list; this check would silently assert '
            'nothing.' % name)
        src = set()
        for t in tr:
            src |= {str(x) for x in t['papers']}
        leaked = sorted(set(PRODUCTION_FRESH_50) & src)
        assert not leaked, (
            'HOLDOUT IN THE VOCABULARY -- %d reserved paper(s) contributed a transform to %s: %s'
            % (len(leaked), name, leaked))
