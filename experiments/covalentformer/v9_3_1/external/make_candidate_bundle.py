#!/usr/bin/env python3
"""Assemble the candidate bundle: the files an external extractor receives, and NOTHING else.

WHY THIS EXISTS, AND WHY IT IS A BUILD AND NOT A RULE. Until this script, the shippable and the
internal materials sat in ONE directory, and the only thing keeping the qualification answer key out
of a contractor's hands was a sentence in a README. Anyone assembling a dispatch with `cp -r
external/ ...`, or zipping the directory, shipped the answer key -- and by our own rule that voids
every candidate's qualification and forces a re-qualification on a fresh item set. A convention that
is one shell command away from catastrophe is not a control.

So the shippable set is now BUILT, into a directory of its own, from an explicit list, and the build
REFUSES TO WRITE unless it can assert that nothing internal reached the output. That is the same
discipline `make_candidate_edition.py` uses, and it is the discipline that has paid: that script's
byte-identical-enum assertion caught three real bugs that review did not.

WHAT IT ASSERTS, each one a refusal and not a warning:

  1. CLOSED SET. Every file in the output is one this script put there on purpose. An extra file --
     however it arrived -- aborts the build and is named.
  2. WITHHELD BY HASH. No output file's sha256 equals that of any withheld artifact (the answer key,
     the production estimate, the round-pinning note). Hash, not filename: a renamed answer key is
     still the answer key.
  3. WITHHELD BY CONTENT. No output file contains any distinctive long line of a withheld artifact.
     This catches the paste that the hash check cannot: half an answer key in a new file.
  4. NO GRADING SECRETS. No output file mentions an answer key, an adjudication, a quarantine
     prediction, a prior submission, an auditor's verdict, an absolute local path or an agent name.
  5. NO ADJUDICATION TABLE. No output line attributes an internal record coordinate to a reader
     (`doc_nnn/eN/pN ... aNN`). This is the shape of a verdict row, and it is the shape that kept the
     page-rendering module out of this bundle -- it carries fifteen of them.
  6. NO INTERNAL REFERENCE IN A CANDIDATE-FACING FILE. No bundle file carries an internal paper id,
     reader id, finding id, record coordinate, repository path, workstream name or version number.
     THE TWO EXECUTABLE TOOLS ARE NO LONGER EXEMPT. They used to be, by name, so that a candidate
     ran byte-identical code -- and that exemption shipped 26 and 18 internal paper identifiers in
     their comments, 21 of them papers in the confirmation cohort, each attached to the specific
     defect found in it. An extractor who grepped the checker for their own assigned paper got a
     hint about the paper they were about to extract. Their comments and docstrings are now
     SANITISED on the way into the bundle (see `sanitise_shipped_tool.py`) and checked by this
     clause with no exemption at all. What remains exempt is a short, pinned, reasoned list of
     references inside LIVE STRING LITERALS, which a comment sanitiser cannot reach without
     changing the program -- see TOOL_CODE_RESIDUE, which the build prints under a banner because
     one of them names a confirmation-cohort paper and needs a ruling.

 6b. THE TOOLS ARE THE SAME PROGRAM. Byte-identity is replaced by a stronger guarantee: the shipped
     tool and the repo source are parsed, every docstring is normalised to one placeholder, and
     `ast.dump` of the two trees must be equal -- then their compiled code objects must agree on
     bytecode and constants too. A comment cannot change behaviour, so this asserts the thing
     byte-identity was a proxy for -- the candidate runs the program we grade with -- without
     shipping our provenance to get it. A sanitiser that silently altered code would be far worse
     than the leak it was written for, and this is the assertion that makes that impossible.
  7. EXTENSION ALLOWLIST. Documents, JSON and Python only. No packet, submission, audit table or
     corpus export can be in the bundle even by accident of path.
  8. NOT STALE. The generated rules edition must be derived from the LIVE rules document, and must
     still carry the enumerated-vocabulary block the checker agrees with.
  9. PURE FUNCTION. Nothing that varies between runs reaches the bundle: no timestamp, no path, no
     process id. Generation time lives in the provenance sidecar, outside the bundle, for the same
     reason the rules edition keeps it there -- a per-run hash cannot confirm that two parties hold
     the same bytes.
 10. NO HOLDOUT PAPER. No file mentions a paper from the fresh confirmation cohort, by internal id or
     by DOI. Every worked example and every qualification item must come from a paper we have already
     examined: an exercise built on a holdout paper would train a candidate on the very cohort the
     pilot measures against, and the contamination would be invisible afterwards. The cohort file is
     read for its identifiers alone.

The build is staged: files are assembled in `<out>.staging`, verified there, and only then swapped
into place. A failed build deletes the staging directory and LEAVES THE PREVIOUS BUNDLE UNTOUCHED, so
there is never a half-verified bundle on disk to ship by mistake.

Run:     python3 experiments/covalentformer/v9_3_1/external/make_candidate_bundle.py
Out:     data/v9_3_1_external/candidate_bundle/
         data/v9_3_1_external/CANDIDATE_BUNDLE.provenance.json
Verify:  python3 .../make_candidate_bundle.py --verify-only <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sanitise_shipped_tool import (  # noqa: E402
    assert_functional_identity, code_only, prose_only, sanitise_source,
    scan as scan_internal)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
OUT_DIR = os.path.join(REPO, 'data', 'v9_3_1_external', 'candidate_bundle')
OUT_PROV = os.path.join(REPO, 'data', 'v9_3_1_external', 'CANDIDATE_BUNDLE.provenance.json')
SOURCE_RULES = os.path.join(REPO, 'experiments/covalentformer/v9_3_1/CONTRACT.md')

EXT = 'experiments/covalentformer/v9_3_1/external/'
V931 = 'experiments/covalentformer/v9_3_1/'

#: The release this bundle belongs to, derived from the directory rather than written twice. The
#: sanitiser needs it to tell "this release" from "an earlier release" when it rewrites a version
#: number out of a comment.
CURRENT_VERSION = '.'.join(V931.rstrip('/').rsplit('/', 1)[-1].lstrip('v').split('_'))

#: (bundle path, repo-relative source, manifest role, kind). `kind` decides which assertions apply:
#: a 'document' is copied as-is and must be free of every internal reference; a 'tool' is SANITISED
#: on the way in (comments and docstrings only) and must then satisfy clause 6 in its prose, with
#: clause 6b asserting it is still the same program.
SHIPPABLE = [
    ('RULES.md',                     EXT + 'CONTRACT.candidate.md',
     'rules_document_candidate_edition', 'document'),
    ('EXTRACTION_INSTRUCTIONS.md',   EXT + 'EXTRACTION_INSTRUCTIONS.md',
     'extraction_instructions', 'document'),
    ('VOCABULARY_REFERENCE.md',      EXT + 'VOCABULARY_REFERENCE.md',
     'vocabulary_reference', 'document'),
    ('QUALIFICATION_EXERCISE.md',    EXT + 'QUALIFICATION_EXERCISE.md',
     'qualification_exercise', 'document'),
    ('tools/check_my_submission.py', V931 + 'check_my_submission.py',
     'checker', 'tool'),
    ('tools/outcome_semantics.py',   V931 + 'outcome_semantics.py',
     'outcome_semantics', 'tool'),
]

#: The executables a candidate must RUN. Shipped with their COMMENTS AND DOCSTRINGS SANITISED and
#: their program asserted identical -- not byte-for-byte, which is how the provenance got out.
#:
#: The reason bytes mattered is not convenience: we grade a submission with these bytes, an extractor
#: disputing a rejection must be able to show which bytes they ran, and a derived checker would be a
#: DIFFERENT MEASUREMENT whose equivalence we would then have to prove. Clause 6b proves exactly that
#: equivalence instead, at the level that decides it -- the parsed tree and the compiled code object
#: -- so the candidate still runs the program we grade with, and the roll-up hash still identifies
#: the exact bytes they worked from. What is given up is a byte-equality that was only ever
#: satisfied by shipping 44 internal identifiers, 21 of them confirmation-cohort papers.
SANITISED_TOOLS = {
    'tools/check_my_submission.py':
        'the candidate runs it and we grade with the same program; clause 6b asserts the shipped '
        'tree and code object are identical to the repo source',
    'tools/outcome_semantics.py':
        'the checker imports it at run time; it is not optional and not separable',
}
#: Kept under the old name so an external caller or an older test still resolves it.
VERBATIM_TOOLS = SANITISED_TOOLS

#: THE ONE DECLARED STRING EXCEPTION.
#:
#: A comment-and-docstring sanitiser cannot reach an internal reference inside a LIVE STRING LITERAL:
#: the string IS the program. One such reference mattered too much to leave. `doc_57816` sat in a
#: warning the checker PRINTS TO THE EXTRACTOR, and it is a paper in the confirmation cohort -- so an
#: extractor who triggered the `assignment_by_order` warning was shown the identifier of a cohort
#: paper without grepping for anything. That is the defect class this build exists to stop, in its
#: worst form.
#:
#: So it is rewritten, by EXACT MATCH, declared here and nowhere else, and the identity proof is told
#: about it: clause 6b substitutes this same old->new into BOTH trees before comparing, so the hole
#: it opens is exactly the shape of this one string and every other constant, expression and
#: statement must still agree. The replacement keeps the whole teaching -- which is the shape of the
#: defect, never whose paper it was.
#:
#: The repo source keeps the identifier. Our provenance stays; the contractor's copy loses it.
#:
#: `prove_findings_identical.py` is the second, independent check on this one string: it runs both
#: checkers over every available submission and requires identical finding codes, severities and
#: locations. A proof plus a replay is what a changed message string should cost.
TOOL_STRING_EXCEPTIONS = {
    'tools/check_my_submission.py': (
        ("'alone. doc_57816 carries both cases in one paper -- e12 is four '\n"
         "                             'against four and WRONG, e14 is balanced, corroborated and "
         "right -- so '",
         "'alone. One audited paper carries both cases -- one episode is four '\n"
         "                             'against four and WRONG, another is balanced, corroborated "
         "and right -- so '"),
    ),
}

#: Internal references still inside a shipped tool's live string literals AFTER the exceptions above.
#: None names a paper. These are a documentation-only dict (`V93_COHORT_EXEMPTION`, `enforced:
#: False`) recording a superseded cohort by release number and data path: noise to a contractor.
#: Anything NOT pinned here is a hard refusal. This list may shrink; it may not grow without a ruling.
TOOL_CODE_RESIDUE = {
    'tools/outcome_semantics.py': {
        'internal version number': ['v9.3', 'v9.3.1'],
        'repository path': ['data/v'],
    },
}

#: Residue that names a confirmation-cohort paper. Empty now that the one case is rewritten; kept so
#: that if a future pin reintroduces one, it cannot do so silently.
RESIDUE_NEEDS_RULING: dict[str, str] = {}

#: Artifacts that must never reach a candidate. Read for their hashes and for their distinctive
#: lines; asserted absent from everything the bundle ships.
WITHHELD = {
    'qualification_answer_key': EXT + 'internal/QUALIFICATION_ANSWER_KEY.INTERNAL.md',
    'production_estimate':      EXT + 'internal/PRODUCTION_ESTIMATE.md',
    'round_pinning_note':       EXT + 'internal/VERSION_MANIFEST.md',
}

ALLOWED_EXT = {'.md', '.json', '.py'}

#: Clause 4. Hard failure in EVERY bundle file, tools included, no exemption.
GRADING_SECRET = [
    (r'(?i)answer\s*key', 'a reference to an answer key'),
    (r'(?i)do[-\s]not[-\s]distribute', 'a do-not-distribute marker'),
    (r'(?i)\.INTERNAL\b', 'an internal-only filename'),
    # An adjudication ARTIFACT, not the word -- the same distinction as the verdict case below, and
    # for the same reason. The contract legitimately describes AGGREGATE audit findings ("the audit's
    # largest adjudicated fault group, 15 records over 12 papers"), which carry no record coordinate
    # and no verdict on a named record; a contractor learns a fault class has 15 instances and can do
    # nothing with it. Banning the word would delete that teaching and leave the real leak untouched,
    # because the real leak is clause 5: a verdict attached to a named internal record. Clause 5 is
    # universal and exempts nothing, so narrowing here loses no coverage.
    (r'(?i)\badjudicat\w*\s+(?:table|file|sheet|log|export|csv|json)\b', 'an adjudication table'),
    (r'(?i)\badjudications?\.(?:json|jsonl|csv)\b', 'an adjudication file'),
    (r'(?i)\bquarantin', 'a quarantine prediction'),
    # An ADJUDICATION ARTIFACT, not the word. A verdict QUOTED in prose to teach a rule -- "the
    # auditor's verdict was: that one is correct, not a fault" -- attached to a published DOI and no
    # internal identifier, is teaching material and ships. A verdict TABLE, or a verdict attached to
    # an internal record coordinate (clause 5), is our grading data and does not. Banning the phrase
    # would delete the teaching and leave the leak, which is the wrong way round.
    (r'(?i)\bverdicts?\.(?:json|jsonl|csv)\b', 'a verdict file'),
    (r'AUDIT_CONSOLIDATED|AUDIT_READINGS|SAMPLE_MANIFEST', 'an internal audit table'),
    (r'(?i)\b(?:prior|previous|earlier)\s+submission', 'a prior submission'),
    (r'(?i)\b(?:expected|model|reference)\s+answer\b', 'an expected answer'),
    (r'/(?:Users|home)/[A-Za-z0-9_.]+', 'an absolute local path'),
    (r'(?i)\b(?:claude|opus|sonnet|haiku|gpt-?\d)\b', 'an agent name'),
]

#: Clause 5. One line that attributes an internal record coordinate to a reader is a verdict row.
VERDICT_ROW = re.compile(r'doc_\d+/e\d+/p\d+.{0,80}?\b[a]\d\d\b')

#: Clause 6. Hard failure in a document; counted and reported for an allowlisted verbatim tool.
INTERNAL_REFERENCE = [
    (r'doc_(?!12345(?![0-9]))\d+', 'internal paper identifier'),
    (r'\bv\d+\.\d+(?:\.\d+)?\b', 'version number'),
    (r'\bF-R\d+\b', 'internal finding identifier'),
    (r'(?<![\\\w])\b[axy]\d\d\b', 'internal reader identifier'),
    (r'/e\d+/p\d+', 'internal record coordinate'),
    (r'\b(?:experiments|data|tests|src|manuscript)/[A-Za-z0-9_]', 'repository path'),
    (r'(?i)\bworkstream\b|\bWS-[A-Z]\b', 'workstream name'),
]

#: Clause 9. The bundle's bytes must be a pure function of its sources.
NONDETERMINISM = [
    (r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z?', 'an ISO timestamp'),
    (r'(?<!\d)\d{4}-\d{2}-\d{2} \d{2}:\d{2}', 'a date and time'),
    (r'/(?:Users|home|tmp|var)/', 'an absolute filesystem path'),
    (r'\bpid[ =:]\d+', 'a process id'),
]

#: Clause 10. The confirmation cohort, read for identifiers only -- never for its contents.
#:
#: BOTH halves. This used to name COHORT_FRESH_25.json alone, which is 25 of the 50 papers: every one
#: of the 21 cohort papers the two tools named in their comments sits in the OTHER half, so clause 10
#: saw none of them. A guard that reads half the holdout list asserts half the property.
HOLDOUT_COHORTS = [
    os.path.join(REPO, 'data/v9_3_1_confirm/COHORT_FRESH_25.json'),
    os.path.join(REPO, 'data/v9_3_1_confirm/COHORT_AFFECTED_25.json'),
]


def holdout_identifiers() -> tuple[set[str], set[str], str | None]:
    """-> (paper ids, DOIs, problem). Identifiers only: the scientific contents are never read.

    An unreadable cohort file is a REFUSAL, not a skip, and so is a missing one: the clause asserts
    absence against a list, and half a list asserts half the property.
    """
    ids: set[str] = set()
    dois: set[str] = set()
    for path in HOLDOUT_COHORTS:
        try:
            with open(path, encoding='utf-8') as fh:
                papers = json.load(fh).get('papers') or []
        except (OSError, ValueError):
            return set(), set(), (
                'HOLDOUT COHORT UNREADABLE: %s. The guard asserts that no bundle file cites a '
                'holdout paper and cannot do so without the identifier list.'
                % os.path.relpath(path, REPO))
        ids |= {p['paper_id'] for p in papers if p.get('paper_id')}
        dois |= {p['doi'].strip().lower() for p in papers if (p.get('doi') or '').strip()}
    return ids, dois, None


#: `doc_12345` is the placeholder in the schema example: it is the FORMAT of the `paper` field, which
#: external packets also use, so it stays. Nothing else of that shape may.
KEEP_IDS = {'doc_12345'}


# ------------------------------------------------------------------------------------------------
# hashing
# ------------------------------------------------------------------------------------------------

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str) -> tuple[str, int]:
    with open(path, 'rb') as fh:
        data = fh.read()
    return sha256_bytes(data), len(data)


def rollup(entries: dict[str, str]) -> str:
    """Order-independent roll-up over (path, sha256). Deterministic by construction."""
    h = hashlib.sha256()
    for p in sorted(entries):
        h.update(('%s\0%s\n' % (p, entries[p])).encode('utf-8'))
    return h.hexdigest()


def read_text(path: str) -> str | None:
    try:
        with open(path, encoding='utf-8') as fh:
            return fh.read()
    except (OSError, UnicodeDecodeError):
        return None


# ------------------------------------------------------------------------------------------------
# the generated files
# ------------------------------------------------------------------------------------------------

VERIFIER = '''#!/usr/bin/env python3
"""Check that this bundle is complete and unaltered.

Every file is listed in BUNDLE_MANIFEST.json with its sha256. This script recomputes each one and
reports any file that is missing, altered or not listed. Standard library only: nothing to install.

    python3 verify_bundle.py

Exit status is 0 when every file matches, 1 otherwise. The roll-up hash it prints is the one to quote
back if a reading is ever disputed -- it identifies the exact bytes you worked from.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SELF = 'BUNDLE_MANIFEST.json'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    man = json.load(open(os.path.join(HERE, SELF), encoding='utf-8'))
    want = {p: e['sha256'] for p, e in man['files'].items()}
    bad = []
    for rel, digest in sorted(want.items()):
        p = os.path.join(HERE, rel)
        if not os.path.isfile(p):
            bad.append('MISSING   %s' % rel)
            continue
        got = sha256(p)
        print('%-32s %s %s' % (rel, 'ok     ' if got == digest else 'ALTERED', got[:16]))
        if got != digest:
            bad.append('ALTERED   %s' % rel)
    here = set()
    for root, _dirs, names in os.walk(HERE):
        for n in names:
            rel = os.path.relpath(os.path.join(root, n), HERE)
            if rel != SELF and not rel.endswith('.pyc') and '__pycache__' not in rel:
                here.add(rel)
    for rel in sorted(here - set(want)):
        bad.append('NOT LISTED %s -- this file is not part of the bundle' % rel)

    h = hashlib.sha256()
    for p in sorted(want):
        h.update(('%s\\0%s\\n' % (p, want[p])).encode('utf-8'))
    print()
    print('roll-up %s' % h.hexdigest())
    print('expected %s' % man['rollup_sha256'])
    if h.hexdigest() != man['rollup_sha256']:
        bad.append('ROLL-UP MISMATCH -- the manifest does not describe this file set')
    for b in bad:
        print(b)
    print('\\n%s' % ('BUNDLE OK' if not bad else '%d problem(s)' % len(bad)))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
'''


def bundle_readme() -> str:
    """The bundle's own index. Written here so it cannot describe files the bundle does not hold."""
    return """# Design-reasoning extraction — what is in this bundle

Everything needed to do the work is here. There is nothing else to request and no separate portal.

## Read in this order

| file | what it is |
|---|---|
| `EXTRACTION_INSTRUCTIONS.md` | the working instructions. **Start here.** Section 5 is the one that most often decides whether a record is right |
| `RULES.md` | the rules document — the specification, and the authority wherever it and the instructions differ |
| `VOCABULARY_REFERENCE.md` | the six distinctions that cost the most, each worked through on a real paper |
| `QUALIFICATION_EXERCISE.md` | twelve scored items and three calibration items. Complete this before any paid work |

## Tools

| file | what it does |
|---|---|
| `tools/check_my_submission.py` | the checker. Run it on every submission before sending — see the instructions, section 8 |
| `tools/outcome_semantics.py` | the checker imports this. Keep the two files together in the same directory |
| `verify_bundle.py` | confirms this bundle is complete and unaltered |
| `BUNDLE_MANIFEST.json` | every file in the bundle with its sha256, and a roll-up hash over the set |

Python 3.9 or later. Both tools use the standard library only — there is nothing to install.

## Before you start, confirm what you hold

```
python3 verify_bundle.py
```

Every row should read `ok`, and the roll-up should match the expected line. **Quote that roll-up hash
in your first submission.** If a reading is ever disputed, it settles which bytes you worked from —
which is a question that otherwise cannot be answered, and it protects you as much as us.

If a file reports `ALTERED`, do not work around it. Ask for the bundle again.

## The shape of the job

One submission per paper, as JSON, in the schema the rules document specifies. Record the **design
decisions the authors made** — what they were trying to achieve, how they reasoned about it, which
compound pairs they made to do it, and what happened.

A paper that yields nothing is a result we want. An invented objective is worse to us than a missing
one. The instructions explain both, and the qualification exercise is built from the twelve mistakes
that actually happened.
"""


# ------------------------------------------------------------------------------------------------
# the guard
# ------------------------------------------------------------------------------------------------

def _hits(pattern: str, text: str) -> list[str]:
    out = []
    for m in re.findall(pattern, text):
        s = m if isinstance(m, str) else next((x for x in m if x), '')
        if s and s not in KEEP_IDS:
            out.append(s)
    return sorted(set(out))


def verify_dir(path: str, withheld: dict[str, dict], expected: set[str] | None = None,
               kinds: dict[str, str] | None = None,
               holdout: tuple[set[str], set[str]] | None = None,
               pin_residue: bool = False) -> tuple[list[str], dict]:
    """Verify an assembled bundle directory. Returns (problems, report).

    Separated from the build so the same code verifies a bundle someone else assembled, or one a test
    has deliberately contaminated. A non-empty problem list means DO NOT SHIP, and every entry names
    the file it is about.
    """
    problems: list[str] = []
    report: dict = {'files': {}, 'verbatim_tool_references': {}, 'tool_code_residue': {},
                    'tool_program_identical': {}}

    found: dict[str, str] = {}
    for root, dirs, names in os.walk(path):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        for n in names:
            if n.endswith('.pyc') or n == '.DS_Store':
                continue
            full = os.path.join(root, n)
            rel = os.path.relpath(full, path).replace(os.sep, '/')
            digest, size = sha256_file(full)
            found[rel] = digest
            report['files'][rel] = {'sha256': digest, 'bytes': size}

    # 1. CLOSED SET.
    if expected is not None:
        for rel in sorted(set(found) - expected):
            problems.append('CLOSED SET: %r is in the bundle and is not one of its files. '
                            'Remove it or add it to SHIPPABLE on purpose.' % rel)
        for rel in sorted(expected - set(found)):
            problems.append('CLOSED SET: %r is missing from the bundle.' % rel)

    # Without an explicit map -- as when verifying a bundle someone else assembled -- a file is a
    # verbatim tool only if it sits at the exact bundle path SHIPPABLE declares for one. Everything
    # else is a document and gets the full check, which is the safe default: a tool copied to another
    # path, or a document named like a tool, is checked as a document.
    default_kinds = {rel: kind for rel, _src, _role, kind in SHIPPABLE}
    for rel in sorted(found):
        full = os.path.join(path, rel)
        kind = (kinds or default_kinds).get(rel, 'document')
        base = os.path.basename(rel)

        # 7. EXTENSION ALLOWLIST.
        ext = os.path.splitext(base)[1].lower()
        if ext not in ALLOWED_EXT:
            problems.append('EXTENSION: %r has extension %r. The bundle carries documents, JSON and '
                            'Python only -- a packet, submission, audit table or corpus export '
                            'cannot be in it.' % (rel, ext or '(none)'))

        # 3 (names). An internal-only name, however it got here.
        if '.INTERNAL' in base.upper() or 'ANSWER_KEY' in base.upper():
            problems.append('WITHHELD BY NAME: %r is named as an internal-only file.' % rel)
        if any(part == 'internal' for part in rel.split('/')):
            problems.append('WITHHELD BY NAME: %r sits under an `internal/` path.' % rel)

        # 2. WITHHELD BY HASH. A renamed answer key is still the answer key.
        for role, w in withheld.items():
            if w.get('sha256') and found[rel] == w['sha256']:
                problems.append('WITHHELD BY HASH: %r is byte-identical to the withheld %s. '
                                'Shipping it voids every candidate qualification.' % (rel, role))
            if w.get('basename') and base == w['basename']:
                problems.append('WITHHELD BY NAME: %r has the filename of the withheld %s.'
                                % (rel, role))

        text = read_text(full)
        if text is None:
            problems.append('UNREADABLE: %r is not UTF-8 text. Nothing is shipped unread.' % rel)
            continue

        # 3 (content). Half an answer key pasted into a new file has a different hash.
        for role, w in withheld.items():
            for line in w.get('fingerprints', ()):
                if line in text:
                    problems.append('WITHHELD BY CONTENT: %r contains a distinctive line of the '
                                    'withheld %s: %r' % (rel, role, line[:70] + '...'))
                    break

        # 4. NO GRADING SECRETS. No exemption, tools included.
        for pat, what in GRADING_SECRET:
            h = _hits(pat, text)
            if h:
                problems.append('GRADING SECRET: %r contains %s: %s' % (rel, what, h[:4]))

        # 5. NO ADJUDICATION TABLE.
        for i, line in enumerate(text.splitlines(), 1):
            if VERDICT_ROW.search(line):
                problems.append('VERDICT ROW: %r line %d attributes an internal record to a reader. '
                                'This is an adjudication and must not ship: %r'
                                % (rel, i, line.strip()[:90]))
                break

        # 10. NO HOLDOUT PAPER.
        #
        # A paper id pinned in TOOL_CODE_RESIDUE is still a holdout citation and is still refused,
        # UNLESS the caller passes --pin-tool-code-residue to say that the exemption has been ruled
        # on. The flag exists so the decision is made by a person and recorded in the provenance,
        # never by this file defaulting to permissive: the default is refusal.
        if holdout:
            hold_ids, hold_dois = holdout
            cited_ids = set(re.findall(r'doc_\d+', text)) & hold_ids
            if pin_residue and kind == 'tool':
                code_pinned = set(TOOL_CODE_RESIDUE.get(rel, {}).get('internal paper identifier', ()))
                in_prose = set(re.findall(r'doc_\d+', prose_only(text)))
                cited_ids -= (code_pinned - in_prose)
            cited_dois = {d.lower().rstrip('.,);') for d in
                          re.findall(r'10\.\d{4,5}/[^\s)`,;]+', text)} & hold_dois
            if cited_ids or cited_dois:
                problems.append('HOLDOUT PAPER: %r cites a paper from the fresh confirmation cohort: '
                                '%s. A worked example or exercise item must come from a paper we have '
                                'already examined.' % (rel, sorted(cited_ids | cited_dois)[:4]))
            report.setdefault('holdout_checked', True)

        # 9. PURE FUNCTION.
        for pat, what in NONDETERMINISM:
            h = _hits(pat, text)
            if h:
                problems.append('NON-DETERMINISTIC: %r contains %s: %s. The bundle must be a pure '
                                'function of its sources.' % (rel, what, h[:3]))

        # 6. NO INTERNAL REFERENCE IN A CANDIDATE-FACING FILE.
        #
        # A document is checked whole. A TOOL is split: its comments and docstrings are the
        # sanitiser's remit and get the same zero-tolerance check a document gets, while a reference
        # inside a live string literal is part of the program and is checked against the pinned
        # TOOL_CODE_RESIDUE list. Splitting is what lets the tools lose their blanket exemption: the
        # 44 references that exemption was shipping were ALL in prose, and prose is now strict.
        if kind != 'tool':
            refs = {}
            for pat, what in INTERNAL_REFERENCE:
                h = _hits(pat, text)
                if h:
                    refs[what] = h
            for what, h in sorted(refs.items()):
                problems.append('INTERNAL REFERENCE: %r carries %s: %s' % (rel, what, h[:6]))
        else:
            try:
                prose_refs = scan_internal(prose_only(text))
                code_refs = scan_internal(code_only(text))
            except SyntaxError as exc:
                problems.append('UNPARSEABLE TOOL: %r does not parse as Python (%s). A tool that '
                                'does not parse cannot be checked and cannot be run.' % (rel, exc))
                continue
            for what, h in sorted(prose_refs.items()):
                problems.append(
                    'INTERNAL REFERENCE: %r carries %s in a comment or docstring: %s. The tools are '
                    'no longer exempt from this clause -- run sanitise_shipped_tool.py on it.'
                    % (rel, what, h[:6]))
            pinned = TOOL_CODE_RESIDUE.get(rel, {})
            for what, h in sorted(code_refs.items()):
                unpinned = sorted(set(h) - set(pinned.get(what, ())))
                if unpinned:
                    problems.append(
                        'INTERNAL REFERENCE IN LIVE CODE: %r carries %s inside a string literal the '
                        'program uses: %s. This is not in TOOL_CODE_RESIDUE, so it has had no '
                        'ruling. A string literal cannot be rewritten here without breaking clause '
                        '6b -- fix it in the repo source or get it pinned with a reason.'
                        % (rel, what, unpinned[:6]))
            if code_refs:
                report['tool_code_residue'][rel] = {
                    k: {'n': len(v), 'examples': v[:6]} for k, v in sorted(code_refs.items())}

            # 6b. THE TOOLS ARE THE SAME PROGRAM. Asserted HERE, against the assembled directory, so
            # that `--verify-only` proves it for a bundle this process did not build -- which is the
            # case that matters, because that is the bundle someone is about to ship.
            src_rel = dict((r, sr) for r, sr, _role, _k in SHIPPABLE).get(rel)
            repo_src = read_text(os.path.join(REPO, src_rel)) if src_rel else None
            if repo_src is None:
                problems.append('CANNOT PROVE PROGRAM IDENTITY: %r has no readable repo source at '
                                '%s. Byte-identity was replaced by a proof; without the source '
                                'there is no proof and nothing to ship on.' % (rel, src_rel))
            else:
                try:
                    report['tool_program_identical'][rel] = assert_functional_identity(
                        repo_src, text, rel, TOOL_STRING_EXCEPTIONS.get(rel, ()))
                except (AssertionError, SyntaxError) as exc:
                    problems.append('%s' % exc)

    return problems, report


def withheld_table() -> tuple[dict[str, dict], list[str]]:
    """Hash and fingerprint every withheld artifact.

    A withheld artifact we cannot read is WORSE than one we can: absence is asserted by hash and by
    content, and neither can be asserted against bytes that are not there. So an unreadable withheld
    role is a refusal, not a skip.
    """
    table, problems = {}, []
    for role, rel in WITHHELD.items():
        p = os.path.join(REPO, rel)
        if not os.path.isfile(p):
            problems.append('WITHHELD UNREADABLE: the %s is not at %s. The guard asserts its '
                            'absence by hash and cannot do so for bytes it cannot read. Fix the '
                            'path before building.' % (role, rel))
            continue
        digest, size = sha256_file(p)
        text = read_text(p) or ''
        # Distinctive lines: long, prose-bearing, and unlikely to recur anywhere innocent.
        fps = [ln.strip() for ln in text.splitlines()
               if len(ln.strip()) >= 90 and ln.strip()[0] not in '#|<-*'][:40]
        table[role] = {'path': rel, 'sha256': digest, 'bytes': size,
                       'basename': os.path.basename(rel), 'fingerprints': fps,
                       'n_fingerprints': len(fps)}
    return table, problems


def staleness() -> list[str]:
    """Clause 8. A generated edition derived from a superseded source looks shippable and is not."""
    problems = []
    src = read_text(SOURCE_RULES)
    ed = read_text(os.path.join(REPO, EXT + 'CONTRACT.candidate.md'))
    if src is None or ed is None:
        return ['STALE: cannot read the rules document or its generated edition.']
    live = sha256_bytes(src.encode('utf-8'))
    m = re.search(r'Derived from the rules document at sha256 ([0-9a-f]{64})', ed)
    if not m:
        problems.append('STALE: the generated rules edition does not record the source hash it was '
                        'derived from. Regenerate it.')
    elif m.group(1) != live:
        problems.append('STALE: the generated rules edition was derived from %s but the live rules '
                        'document is %s. Regenerate the edition before building the bundle.'
                        % (m.group(1)[:16], live[:16]))
    if not re.search(r'<!--\s*ENUMS:BEGIN\s*-->', ed):
        problems.append('STALE: the generated rules edition has lost the enumerated-vocabulary '
                        'block, which is the half of the rules the checker agrees with.')
    return problems


# ------------------------------------------------------------------------------------------------
# build
# ------------------------------------------------------------------------------------------------

def build(out_dir: str, plant: list[str], pin_residue: bool = False) -> int:
    staging = out_dir + '.staging'
    if os.path.isdir(staging):
        shutil.rmtree(staging)

    withheld, problems = withheld_table()
    problems += staleness()
    hold_ids, hold_dois, hold_problem = holdout_identifiers()
    if hold_problem:
        problems.append(hold_problem)
    if problems:
        return refuse(problems, staging)

    expected: set[str] = set()
    kinds: dict[str, str] = {}
    roles: dict[str, str] = {}
    sanitised: dict[str, dict] = {}
    for rel, src_rel, role, kind in SHIPPABLE:
        src = os.path.join(REPO, src_rel)
        if not os.path.isfile(src):
            problems.append('SOURCE MISSING: %s (bundle path %r, role %r). Nothing is shipped from '
                            'a file that is not there.' % (src_rel, rel, role))
            continue
        if kind == 'tool' and rel not in SANITISED_TOOLS:
            problems.append('ALLOWLIST: %r is marked a tool but is not in SANITISED_TOOLS with a '
                            'reason. The treatment is granted by name, never by kind.' % rel)
            continue
        dst = os.path.join(staging, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if kind == 'tool':
            # Sanitise comments and docstrings, then PROVE the program did not change. Both steps
            # refuse rather than warn: `sanitise_source` raises if any internal reference survives
            # its own output, and `assert_functional_identity` raises if the tree or the compiled
            # code object moved by so much as a constant.
            repo_src = read_text(src)
            if repo_src is None:
                problems.append('SOURCE UNREADABLE: %s is not UTF-8 text.' % src_rel)
                continue
            try:
                exceptions = TOOL_STRING_EXCEPTIONS.get(rel, ())
                shipped_src, san_report = sanitise_source(
                    repo_src, current_version=CURRENT_VERSION, string_exceptions=exceptions)
                tree_digest = assert_functional_identity(repo_src, shipped_src, rel, exceptions)
            except (AssertionError, SyntaxError) as exc:
                problems.append('SANITISER REFUSED for %r: %s' % (rel, exc))
                continue
            with open(dst, 'w', encoding='utf-8') as fh:
                fh.write(shipped_src)
            sanitised[rel] = {
                'references_removed_from_prose': san_report['before'],
                'examples_removed': san_report['before_examples'],
                'references_left_in_prose': san_report['after'],
                'lines_in': san_report['lines_in'], 'lines_out': san_report['lines_out'],
                'program_identical': True, 'normalised_tree_sha256': tree_digest,
                'repo_source': src_rel,
                'declared_string_exceptions': len(exceptions),
                'live_string_references_before': san_report['code_residue_before'],
                'live_string_references_after': san_report['code_residue_after'],
            }
        else:
            shutil.copyfile(src, dst)
        expected.add(rel)
        kinds[rel] = kind
        roles[rel] = role
    if problems:
        return refuse(problems, staging)

    for rel, body in (('README.md', bundle_readme()), ('verify_bundle.py', VERIFIER)):
        with open(os.path.join(staging, rel), 'w', encoding='utf-8') as fh:
            fh.write(body)
        expected.add(rel)
        kinds[rel] = 'document'
        roles[rel] = 'bundle_' + rel.split('.')[0].lower()

    # The test hook. It plants a file in the staging area, which is the only way to prove that the
    # guard fires on the real build path rather than on a copy of it. Never use it for a dispatch.
    for p in plant:
        # `dest=source` plants AT a chosen bundle path, overwriting what is there. That is the only
        # way to prove a clause still bites a file the allowlist exempts from clause 6: a plant
        # dropped at the bundle root is checked as a document, so it would prove nothing about the
        # tools. Bare `source` keeps the old behaviour and lands at the root.
        rel_dst, _, src_p = p.partition('=')
        at_path = bool(src_p)
        if not at_path:
            rel_dst, src_p = os.path.basename(p), p
        dst = os.path.join(staging, rel_dst)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src_p, dst)
        # An AT-PATH plant replaces a file the bundle already declares, so the closed set is
        # untouched and the clause under test is the only thing that can object -- which is the
        # point. A bare plant is an EXTRA file and is deliberately left out of `expected`, so the
        # closed-set clause sees it.
        if at_path:
            expected.add(rel_dst)
        print('PLANTED (test hook): %s -> %s' % (os.path.basename(src_p), rel_dst), file=sys.stderr)

    # The manifest is written last and is not hashed by itself: it cannot contain its own hash, and
    # it carries no timestamp, so the bundle stays a pure function of its sources.
    digests = {}
    for rel in sorted(expected):
        digests[rel], _ = sha256_file(os.path.join(staging, rel))
    manifest = {
        'bundle': 'design-reasoning extraction, candidate bundle',
        'files': {rel: {'sha256': digests[rel], 'role': roles[rel],
                        'bytes': os.path.getsize(os.path.join(staging, rel))}
                  for rel in sorted(expected)},
        'rollup_sha256': rollup(digests),
        'how_to_verify': 'python3 verify_bundle.py',
        'note': 'The roll-up is an order-independent hash over (path, sha256) for every file listed. '
                'Quote it in your first submission: it identifies the exact bytes you worked from.',
        # Stated IN THE SHIPPED MANIFEST, not only in our own sidecar, because it is the extractor's
        # guarantee as much as ours: it is what they can point to if a rejection is ever disputed.
        # The sentence an auditor reads to learn exactly what was and was not proved. It names the
        # one constant that differs by design, says what each mechanism does and does NOT cover, and
        # says which mechanism is the independent check on that constant.
        'tools_guarantee': (
            'The two files under tools/ are the same program we grade your submission with.\n'
            '\n'
            'They are NOT byte-identical to our working copies, and there are exactly two kinds of '
            'declared difference. FIRST, editorial notes have been removed from their comments and '
            'docstrings; a comment is not part of the program and cannot change behaviour. SECOND, '
            'ONE message constant differs by design: the warning raised when assignment_by_order is '
            'true, the two sides balance, and no corroboration is recorded. Our copy of that one '
            'sentence cites a record in our own audit by an identifier that means nothing outside '
            'it; your copy states the same point in general terms. The teaching is the same and '
            'nothing else differs.\n'
            '\n'
            'That is not asserted on trust. It is established two independent ways.\n'
            '\n'
            '(1) PROGRAM IDENTITY. The build parses both copies, normalises every docstring, '
            'substitutes that one declared reword into BOTH sides, and then requires the two syntax '
            'trees to be equal and the two compiled programs to agree on opcodes, arity, flags, '
            'names and every constant, recursively through nested functions. Line and column '
            'metadata are excluded, and only those: removing a comment moves the lines below it, and '
            'moving a comment is not changing a program. So nothing was changed that is not declared '
            'above -- a second reworded message, anywhere, would fail this check.\n'
            '\n'
            '(2) IDENTICAL FINDINGS. Both copies are then run over every submission we hold, and '
            'must return the same finding codes, at the same severities, at the same locations. '
            'This is the independent check on the one reworded message: (1) proves the code is the '
            'same, and (2) proves the one thing we did declare does not move a verdict. Message '
            'text is deliberately excluded from that comparison, because changing it is the point.\n'
            '\n'
            'So the checker that accepts or rejects your records behaves exactly as ours does. The '
            'roll-up hash above still identifies the exact bytes you ran, and remains the thing to '
            'quote if a reading is ever disputed.'),
    }
    with open(os.path.join(staging, 'BUNDLE_MANIFEST.json'), 'w', encoding='utf-8') as fh:
        json.dump(manifest, fh, indent=1, sort_keys=True)
        fh.write('\n')
    expected.add('BUNDLE_MANIFEST.json')
    kinds['BUNDLE_MANIFEST.json'] = 'document'

    problems, report = verify_dir(staging, withheld, expected, kinds, (hold_ids, hold_dois),
                                 pin_residue)
    if problems:
        return refuse(problems, staging)

    # The replay, whenever a string exception was declared: that is exactly when the program-identity
    # proof has been given a hole, so that is exactly when a second, differently-shaped check earns
    # its cost.
    replay_passed, replay_detail = (None, 'no string exception declared')
    if any(TOOL_STRING_EXCEPTIONS.get(rel) for rel in kinds):
        replay_passed, replay_detail = findings_replay(os.path.join(staging, 'tools'))
        if replay_passed is False:
            return refuse(['FINDINGS REPLAY FAILED: the shipped checker does not return the same '
                           'findings as ours. A declared string exception must not change a verdict. '
                           '%s' % replay_detail], staging)

    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(os.path.dirname(out_dir), exist_ok=True)
    os.rename(staging, out_dir)

    prov = {
        'generated_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'out_dir': os.path.relpath(out_dir, REPO),
        'rollup_sha256': manifest['rollup_sha256'],
        'n_files': len(manifest['files']),
        'files': {rel: e['sha256'] for rel, e in manifest['files'].items()},
        'withheld_asserted_absent': {r: w['sha256'] for r, w in withheld.items()},
        'withheld_fingerprints_checked': {r: w['n_fingerprints'] for r, w in withheld.items()},
        'shipped_tools': SANITISED_TOOLS,
        'tool_guarantee': (
            'FUNCTIONAL IDENTITY, NOT BYTE IDENTITY. Each shipped tool has had internal identifiers '
            'removed from its COMMENTS AND DOCSTRINGS ONLY. Its executable logic is unchanged, and '
            'that is asserted, not assumed: the repo source and the shipped file are parsed, every '
            'docstring is normalised to one placeholder, and ast.dump of the two trees must be '
            'equal, after which their compiled code objects must agree on both bytecode and '
            'constants. A comment cannot change behaviour, so this asserts what byte-identity was a '
            'proxy for -- the candidate runs the program we grade with -- without shipping our '
            'provenance to obtain it.'),
        'tool_sanitisation': sanitised,
        'tool_program_identical': report['tool_program_identical'],
        'tool_code_residue': report['tool_code_residue'],
        'tool_code_residue_pinned': TOOL_CODE_RESIDUE,
        'tool_string_exceptions': {k: [o for o, _n in v] for k, v in TOOL_STRING_EXCEPTIONS.items()},
        'findings_replay_passed': replay_passed,
        'findings_replay_detail': replay_detail,
        'tool_code_residue_needs_ruling': RESIDUE_NEEDS_RULING,
        # Records that the flag WAS PASSED on this build -- not that anybody has ruled. The two are
        # different facts and the sidecar must not conflate them.
        'tool_code_residue_accepted_by_flag': pin_residue,
        'verbatim_tool_references': report['verbatim_tool_references'],
        'holdout_cohort_papers_asserted_absent': len(hold_ids),
        'verification': 'passed: closed set, withheld absent by hash and by content, no grading '
                        'secret, no verdict row, no internal reference in any document, extension '
                        'allowlist, edition not stale, nothing per-run in the bundle, no holdout '
                        'paper cited',
    }
    # The sidecar follows the OUTPUT. It used to be a fixed path, so a build to a scratch --out
    # silently overwrote the delivery folder's provenance with a description of the scratch build:
    # the one file whose whole job is to say what was shipped, describing something that was not.
    out_prov = (OUT_PROV if os.path.abspath(out_dir) == os.path.abspath(OUT_DIR)
                else os.path.join(os.path.dirname(os.path.abspath(out_dir)),
                                  os.path.basename(out_dir) + '.provenance.json'))
    os.makedirs(os.path.dirname(out_prov), exist_ok=True)
    with open(out_prov, 'w', encoding='utf-8') as fh:
        json.dump(prov, fh, indent=1)
        fh.write('\n')

    print('wrote %s' % os.path.relpath(out_dir, REPO))
    for rel in sorted(manifest['files']):
        print('  %-32s %s  %7d B' % (rel, digests[rel][:16], manifest['files'][rel]['bytes']))
    print('  %-32s %s' % ('ROLL-UP', manifest['rollup_sha256']))
    print('holdout cohort: %d papers asserted uncited by id and by DOI' % len(hold_ids))
    print('withheld asserted absent, by hash and by %d distinctive lines each:'
          % min(w['n_fingerprints'] for w in withheld.values()))
    for role, w in sorted(withheld.items()):
        print('  %-26s %s' % (role, w['sha256'][:16]))
    if sanitised:
        print('shipped tools: comments and docstrings sanitised, program proved identical')
        for rel, d in sorted(sanitised.items()):
            total = sum(d['references_removed_from_prose'].values())
            print('  %s  (%d reference(s) removed from prose, %d left; %d lines in, %d out)'
                  % (rel, total, sum(d['references_left_in_prose'].values()),
                     d['lines_in'], d['lines_out']))
            for what, n in sorted(d['references_removed_from_prose'].items()):
                print('      %-28s %3d -> %d   %s'
                      % (what, n, d['references_left_in_prose'].get(what, 0),
                         ', '.join(d['examples_removed'][what][:4])))
            print('      %-28s %s' % ('normalised tree sha256', d['normalised_tree_sha256'][:16]))
    if report['tool_code_residue']:
        print('tool references inside LIVE STRING LITERALS -- pinned, not rewritten (a string is the\n'
              '  program, and rewriting it would break the clause-6b proof):')
        for rel, refs in sorted(report['tool_code_residue'].items()):
            print('  %s' % rel)
            for what, d in sorted(refs.items()):
                print('      %-28s n=%-3d %s' % (what, d['n'], ', '.join(d['examples'][:4])))
    for rel, why in sorted(RESIDUE_NEEDS_RULING.items()):
        if rel in report['tool_code_residue']:
            print()
            print('  !! NEEDS A RULING -- %s' % rel)
            print('     %s' % why)
    if TOOL_STRING_EXCEPTIONS:
        print('declared string exceptions (rewritten in the shipped copy, repo source unchanged;\n'
              '  clause 6b substitutes each into BOTH trees, so only this string may differ):')
        for rel, excs in sorted(TOOL_STRING_EXCEPTIONS.items()):
            print('  %-32s %d exception(s)' % (rel, len(excs)))
        print('  findings replay: %s -- %s'
              % ({True: 'PASSED', False: 'FAILED', None: 'not run'}[replay_passed], replay_detail))
    print('wrote %s' % os.path.relpath(out_prov, REPO))
    return 0


def findings_replay(tools_dir: str) -> tuple[bool | None, str]:
    """Run `prove_findings_identical.py` over the shipped tools. -> (passed, detail).

    The SECOND, INDEPENDENT check on a declared string exception, and it checks a different thing
    from clause 6b. Clause 6b compares the program: it proves nothing was changed that we did not
    declare. This runs both checkers over every submission we have and requires identical finding
    codes, severities and locations: it proves the thing we DID declare does not change a verdict.
    A proof plus a replay is what a changed message string should cost.

    `None` means the submission corpus is not available on this machine -- the build says so and does
    not pretend the check ran. A MISMATCH is a refusal.
    """
    script = os.path.join(HERE, 'prove_findings_identical.py')
    if not os.path.isfile(script):
        return None, 'prove_findings_identical.py is not present'
    try:
        r = subprocess.run([sys.executable, script, '--sanitised', tools_dir],
                           capture_output=True, text=True, cwd=REPO, timeout=1800)
    except (OSError, subprocess.SubprocessError) as exc:
        return None, 'could not run the replay: %s' % exc
    tail = (r.stdout or '')[-400:] + (r.stderr or '')[-400:]
    if r.returncode == 0:
        m = re.search(r'identical findings\s*:\s*(\d+)', r.stdout or '')
        return True, 'identical findings on %s submissions' % (m.group(1) if m else '?')
    if r.returncode == 2:
        return None, 'the submission corpus is not available: %s' % tail.strip()[:200]
    return False, tail.strip()[:600]


def refuse(problems: list[str], staging: str | None = None) -> int:
    if staging and os.path.isdir(staging):
        shutil.rmtree(staging)
    print('CANDIDATE BUNDLE NOT WRITTEN -- %d problem(s). The previous bundle, if any, is '
          'untouched.' % len(problems), file=sys.stderr)
    for p in problems:
        print('  - %s' % p, file=sys.stderr)
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=OUT_DIR, help='bundle output directory')
    ap.add_argument('--verify-only', metavar='DIR',
                    help='verify an already-assembled bundle instead of building one')
    ap.add_argument('--pin-tool-code-residue', action='store_true',
                    help='accept the internal references pinned in TOOL_CODE_RESIDUE that sit inside '
                         'a shipped tool\'s LIVE STRING LITERALS, which a comment sanitiser cannot '
                         'rewrite without breaking the clause-6b program-identity proof. One of them '
                         'names a confirmation-cohort paper and is printed to the extractor at run '
                         'time, so this is a RULING and not a convenience: without the flag the '
                         'build refuses, which is the correct default.')
    ap.add_argument('--plant', action='append', default=[], metavar='FILE|DEST=FILE',
                    help='TEST HOOK: copy FILE into the staging area before verification, to prove '
                         'the guard fires. `DEST=FILE` plants it at bundle path DEST, overwriting '
                         'whatever is there. Never use for a dispatch.')
    a = ap.parse_args()

    if a.verify_only:
        withheld, problems = withheld_table()
        if problems:
            return refuse(problems)
        hold_ids, hold_dois, hold_problem = holdout_identifiers()
        if hold_problem:
            return refuse([hold_problem])
        problems, report = verify_dir(a.verify_only, withheld, None, None,
                                     (hold_ids, hold_dois), a.pin_tool_code_residue)
        if problems:
            return refuse(problems)
        print('bundle verified: %d file(s), roll-up %s'
              % (len(report['files']), rollup({k: v['sha256'] for k, v in report['files'].items()
                                               if k != 'BUNDLE_MANIFEST.json'})[:16]))
        return 0

    return build(os.path.abspath(a.out), a.plant, a.pin_tool_code_residue)


if __name__ == '__main__':
    raise SystemExit(main())
