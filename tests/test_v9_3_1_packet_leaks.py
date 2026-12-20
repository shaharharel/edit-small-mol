"""No task packet may carry internal information to an external extractor.

WHY THIS FILE EXISTS. The external bundle has had a leak guard for some time -- clause 5 (a verdict
row) and clause 6 (any internal identifier) are enforced over the candidate-facing DOCUMENTS and
the two shipped executables, and nine planted secrets are refused on every build. But nothing was
ever pointed at the TASK PACKETS, which are the other half of what an extractor receives, and which
are generated rather than written.

They leaked. Found at the final pre-dispatch check, by scanning the staged packets directly:

  * `page_evidence.note` named an internal paper id as its worked example, in ALL 50 packets, and
    that paper is itself in the confirmation cohort.
  * `repair.flags[].why` said "readings MEASURED across this cohort", telling the extractor they
    are inside a measured cohort.
  * the `ambiguous_molarity_mM` warning cited an internal finding id and two more internal paper
    ids, both also in the cohort.

Three of the four exposed ids belong to papers in the cohort, so the leak did not merely expose an
identifier -- it told an external reader that another of their own assigned papers was one of our
examples. That defeats "use worked examples from outside the confirmation cohort".

None of it was secret in the sense of an answer key. That is precisely why it survived: every check
we had was looking for answer keys, verdicts and quarantine predictions, and this was none of those.
It was a worked example that happened to carry a name.

THE RULE THESE TESTS ENFORCE: a packet may teach from an example, but the example must be anonymous.
What teaches is the shape of the defect, never whose paper it was.
"""
import glob
import json
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGED = os.path.join(ROOT, 'data/v9_3_1_confirm/tasks_v931')
WORKSPACES = os.path.join(ROOT, 'data/v9_3_1_confirm/workspaces')

#: Internal identifiers that must never reach an extractor. A paper's OWN id is allowed: it is
#: that packet's name and the extractor needs it to name their output file.
DOC_ID = re.compile(r'doc_\d+')
READER_ID = re.compile(r'(?<![\w/])[axy]\d\d(?![\w])')
#: CALIBRATED AGAINST THE REAL PACKETS. `A-\d+` was the first draft and it was wrong: it matched
#: `A-198401`, a genuine Abbott COMPOUND CODE printed in the paper and correctly mined into
#: `compound_labels`. Rejecting a packet for carrying a compound's real name would be the guard
#: doing exactly what this release spent the night eliminating -- failing on a correct record whose
#: only remedy is to misreport it. Internal finding ids run A-1..A-39, so two digits bound them,
#: and a six-digit code is a molecule.
FINDING_ID = re.compile(r'\b(?:A-\d{1,2}|F-R\d+|C\d\d_[a-z_]+)\b(?!\d)')
INTERNAL_PHRASE = re.compile(
    r'\b(?:this cohort|across this cohort|the confirmation cohort|affected cohort|fresh cohort|'
    r'answer key|adjudicat\w*|quarantin\w*|previous submission|prior submission|'
    r'workstream|ws-[a-z]\b)', re.I)
#: A verdict attached to a record coordinate -- clause 5, applied to packets.
VERDICT_ROW = re.compile(r'doc_\d+/e\d+/p\d+.{0,80}?\b[a]\d\d\b')


def _packets():
    files = sorted(glob.glob(os.path.join(STAGED, '*.json')))
    if not files:
        pytest.skip('no staged packets in this tree')
    return files


def _strings(obj, path=''):
    """Every string in the packet, with the field path that holds it."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _strings(v, path + '/' + str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _strings(v, path + '[%d]' % i)
    elif isinstance(obj, str):
        yield path, obj


#: Fields whose content is the PAPER'S OWN TEXT, quoted from the publication. An author may write
#: any word, including "cohort" and "duplicate", and we must not rewrite a publication to satisfy
#: our own vocabulary. The guard applies to OUR prose: the fields we generate.
PAPER_TEXT_FIELDS = ('/paper_text', '/title', '/abstract', '/tables', '/captions', '/body',
                     '/sections', '/full_text', '/text')


def _is_ours(path):
    return not any(path.startswith(p) or p.startswith(p + '[') for p in PAPER_TEXT_FIELDS) \
        and not any(seg in path for seg in PAPER_TEXT_FIELDS)


def test_no_packet_names_another_papers_internal_id():
    """The defect that shipped in all 50 packets. A packet may name itself and nothing else."""
    bad = []
    for f in _packets():
        me = os.path.basename(f)[:-len('.json')]
        for path, s in _strings(json.load(open(f, encoding='utf-8'))):
            if not _is_ours(path):
                continue
            for other in set(DOC_ID.findall(s)) - {me}:
                bad.append((os.path.basename(f), path[:60], other))
    assert not bad, (
        'packets name FOREIGN internal paper ids in our own prose (%d occurrences). Three of the '
        'four found at the pre-dispatch check belonged to papers in this very cohort, so the leak '
        'told an external extractor that another of their assignments was one of our examples. '
        'Make the example anonymous -- the shape teaches, the name does not:\n  %s'
        % (len(bad), '\n  '.join('%s %s -> %s' % b for b in bad[:12])))


def test_no_packet_carries_internal_framing_or_reader_ids():
    """Cohort language, reader ids, finding ids: provenance for us, noise or a tell to them."""
    bad = []
    for f in _packets():
        for path, s in _strings(json.load(open(f, encoding='utf-8'))):
            if not _is_ours(path):
                continue
            for rx, what in ((INTERNAL_PHRASE, 'internal phrase'),
                             (READER_ID, 'reader id'),
                             (FINDING_ID, 'finding id')):
                for m in set(rx.findall(s)):
                    bad.append((os.path.basename(f), path[:50], what, str(m)[:24]))
    assert not bad, (
        '%d internal references in generated packet prose:\n  %s'
        % (len(bad), '\n  '.join('%s %s [%s] %r' % b for b in bad[:12])))


def test_no_packet_carries_a_verdict_row():
    """Clause 5, applied where it had never been applied: the packets."""
    bad = []
    for f in _packets():
        if VERDICT_ROW.search(open(f, encoding='utf-8').read()):
            bad.append(os.path.basename(f))
    assert not bad, 'packets carry a record coordinate attributed to a reader: %s' % bad


def test_the_two_cohorts_are_not_distinguishable_by_packet_shape():
    """An extractor must not be able to sort their assignment into our two arms.

    Structure only. Content differs because the papers differ -- that is not a tell. What would be
    a tell is a KEY or a block present in one arm and absent in the other, which is how the build
    plan's own warning about reusing v9.3 packets would have failed.
    """
    aff_f = os.path.join(ROOT, 'data/v9_3_1_confirm/COHORT_AFFECTED_25.json')
    fre_f = os.path.join(ROOT, 'data/v9_3_1_confirm/COHORT_FRESH_25.json')
    if not (os.path.exists(aff_f) and os.path.exists(fre_f)):
        pytest.skip('cohort files absent')
    aff = {p['paper_id'] for p in json.load(open(aff_f, encoding='utf-8'))['papers']}
    fre = {p['paper_id'] for p in json.load(open(fre_f, encoding='utf-8'))['papers']}
    assert not (aff & fre), 'a paper is in both arms'

    def shapes(ids):
        out = set()
        for i in ids:
            p = os.path.join(STAGED, '%s.json' % i)
            if os.path.exists(p):
                out.add(tuple(sorted(json.load(open(p, encoding='utf-8')).keys())))
        return out

    only = shapes(aff) ^ shapes(fre)
    assert not only, 'a top-level key-set occurs in one arm only, which labels it: %s' % (only,)


def test_every_staged_workspace_holds_only_its_own_assignment():
    """Each extractor receives their own five packets and no index of anyone else's."""
    if not os.path.isdir(WORKSPACES):
        pytest.skip('workspaces not staged')
    seen = {}
    for w in sorted(glob.glob(os.path.join(WORKSPACES, '*'))):
        ins = sorted(glob.glob(os.path.join(w, 'in', '*.json')))
        assert ins, 'workspace %s has no packets' % os.path.basename(w)
        for f in ins:
            seen.setdefault(os.path.basename(f), []).append(os.path.basename(w))
    repeats = {k: v for k, v in seen.items() if len(v) > 1}
    for k, v in repeats.items():
        assert len(set(v)) == len(v), (
            '%s was given TWICE to the same extractor (%s). A duplicate read by one person '
            'measures nothing about agreement.' % (k, v))
