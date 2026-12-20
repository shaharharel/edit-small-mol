"""No document we author may hand an extractor the answer to a paper they are assigned.

THE DEFECT. The external package shipped worked examples citing 14 papers by DOI that were in
somebody's assignment, with the answers spelled out: which field value is correct, which pairs are
affected, the auditor's verdict, and in three cases the paper's own sentence as a search key. An
extractor holding that PDF did not have to cheat -- following the instructions handed them the
answer. Two of the fourteen were among the ten DUPLICATED papers, so both independent readers were
contaminated and the agreement measurement on those papers measured nothing.

WHY A DOI IS NOT SAFER THAN AN INTERNAL ID. The edition build converts internal paper ids to DOIs,
which reads like a privacy improvement and is the opposite: an internal id means nothing to a
contractor, while a DOI matches the PDF sitting in their own folder.

THE SPLIT THIS FILE ENFORCES.

- Documents WE wrote for external extractors (the vocabulary reference, the qualification exercise,
  the task docs) have no internal counterpart. Any cohort paper cited there is exposure the internal
  extractors never had, created by us, in a file that is not frozen contract text. It must be ZERO,
  and three such citations were removed to get there.
- The CONTRACT is different. Internal extractors read the same worked examples about the same
  papers, so the exposure is symmetric and removing it would make the external task easier than the
  internal one -- breaking the equivalence the confirmation depends on. Its count is therefore PINNED
  rather than zeroed: the number may not grow, and a deliberate change must come with a decision.

Identity is not only the DOI. A topic descriptor that names a research programme, a compound number
with a table row, or a cross-reference tying two examples to one publication all identify the paper
to whoever holds it, and all were removed as well. A regex cannot test for that, so it is recorded
here in prose and in the constants below.
"""
from __future__ import annotations

import glob
import json
import os
import re

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXT = os.path.join(ROOT, 'experiments/covalentformer/v9_3_1/external')
CONFIRM = os.path.join(ROOT, 'data/v9_3_1_confirm')

#: Documents we authored for external extractors. No internal counterpart, so no excuse.
OURS = ['VOCABULARY_REFERENCE.md', 'QUALIFICATION_EXERCISE.md', 'EXTRACTION_INSTRUCTIONS.md']

#: DECONTAMINATED, by ruling, on 2026-12-20. The contract's exposure was symmetric with the internal
#: run, which is why it was pinned at 11 rather than zeroed: removing it unilaterally would have made
#: the external task easier than the internal one. The ruling was to decontaminate anyway and treat
#: the asymmetry as the lesser cost -- an extractor handed the answer to their own paper measures
#: nothing at all, whereas the equivalence gap is a known, documented, bounded difference. Every rule,
#: requirement, enum, threshold and eligibility criterion was preserved; only the attributions and the
#: searchable specifics changed, with three worked examples rebuilt as declared constructions that
#: carry the real cases' counts and outcomes.
CONTRACT_PINNED = 0


def _cohort_dois():
    dois = {}
    for f in ('COHORT_AFFECTED_25.json', 'COHORT_FRESH_25.json'):
        path = os.path.join(CONFIRM, f)
        if not os.path.exists(path):
            pytest.skip('confirmation cohort not staged')
        for p in json.load(open(path, encoding='utf-8'))['papers']:
            pid = p['paper_id']
            doi = p.get('doi')
            if not doi:
                for cand in (os.path.join(CONFIRM, 'tasks_v931', '%s.json' % pid),
                             os.path.join(ROOT, 'data/v9_3_packets_repaired/tasks/%s.json' % pid)):
                    if os.path.exists(cand):
                        d = json.load(open(cand, encoding='utf-8'))
                        doi = d.get('doi') or d.get('DOI') or d.get('paper_doi')
                        if doi:
                            break
            if doi:
                dois[pid] = str(doi).lower().strip()
    return dois


def _cited(path, dois):
    if not os.path.exists(path):
        return []
    t = open(path, encoding='utf-8').read().lower()
    return sorted(pid for pid, d in dois.items() if d in t)


@pytest.mark.parametrize('name', OURS + ['CONTRACT.candidate.md'])
def test_our_authored_documents_cite_no_cohort_paper(name):
    dois = _cohort_dois()
    hits = _cited(os.path.join(EXT, name), dois)
    assert hits == [], (
        '%s cites %d paper(s) that are in somebody\'s assignment: %s. This document has no internal '
        'counterpart, so the citation is exposure we created. Re-source the example to a held-out '
        'paper, or de-identify it -- the teaching value is in the SHAPE of the case, never in whose '
        'paper it was.' % (name, len(hits), hits))


def test_the_task_docs_cite_no_cohort_paper():
    dois = _cohort_dois()
    bad = {}
    for f in sorted(glob.glob(os.path.join(EXT, 'task_docs', '*.md'))):
        hits = _cited(f, dois)
        if hits:
            bad[os.path.basename(f)] = hits
    assert bad == {}, bad


def test_contract_exposure_is_pinned_not_growing():
    """The contract may not acquire NEW worked examples about assigned papers."""
    dois = _cohort_dois()
    hits = _cited(os.path.join(EXT, 'CONTRACT.candidate.md'), dois)
    assert len(hits) <= CONTRACT_PINNED, (
        'the contract now cites %d assigned papers, up from the pinned %d: %s. A new worked example '
        'about a paper someone is extracting hands them the answer.'
        % (len(hits), CONTRACT_PINNED, hits))


def test_the_pin_still_describes_reality():
    """A pin nobody checks downward is a pin that hides a fix.

    If the contamination is resolved, this fails and the pin should be lowered deliberately -- the
    point is that the number cannot drift in EITHER direction unnoticed.
    """
    dois = _cohort_dois()
    hits = _cited(os.path.join(EXT, 'CONTRACT.candidate.md'), dois)
    assert len(hits) == CONTRACT_PINNED, (
        'contract exposure is now %d, not the pinned %d. If this was deliberate, lower '
        'CONTRACT_PINNED and record the decision.' % (len(hits), CONTRACT_PINNED))


def test_a_doi_is_detectable_at_all():
    """Guard against the whole suite passing because no DOI was ever found."""
    dois = _cohort_dois()
    assert len(dois) >= 40, 'only %d cohort DOIs resolved; the scan would pass vacuously' % len(dois)
    probe = sorted(dois.values())[0]
    assert re.match(r'10\.\d{4,9}/', probe), 'resolved DOI does not look like a DOI: %r' % probe
