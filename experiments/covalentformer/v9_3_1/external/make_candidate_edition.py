#!/usr/bin/env python3
"""Generate the candidate-facing edition of the rules document from the source document.

WHY THIS IS GENERATED AND NOT WRITTEN. An external extractor needs the rule and the reason the rule
exists. It does not need our revision chronology, our internal paper identifiers, our reader ids, our
file paths or our version numbers -- and we must not hand those to paid contractors. But a hand-copied
edition is a second place for the vocabulary to drift, which is exactly the failure this project has
already had once (a rule added a value the checker rejected). So the edition is DERIVED, from the
source at a named hash, and this script is the derivation.

WHAT IT GUARANTEES, by assertion rather than by hope. After transforming, it verifies:

  1. no banned pattern survives anywhere in the output -- internal paper ids, reader ids, finding ids,
     version numbers, repository paths, module filenames;
  2. the enumerated-vocabulary block is carried through BYTE-IDENTICAL, hashed on both sides. This is
     the only part of the document the checker also reads, and the one place a derived edition must
     never differ;
  3. every rule heading in the source survives into the output, except the change-log appendices this
     script removes on purpose, which are named in DROP_SECTIONS.

Any failure aborts without writing. A stale or leaking edition is worse than none, because its whole
purpose is to be shippable without further review.

The source document is READ ONLY. This script never writes to it.

Run:  python3 experiments/covalentformer/v9_3_1/external/make_candidate_edition.py
Out:  experiments/covalentformer/v9_3_1/external/CONTRACT.candidate.md
      data/v9_3_1_external/CANDIDATE_EDITION.provenance.json
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decontaminate import decontaminate  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
SOURCE = os.path.join(REPO, 'experiments/covalentformer/v9_3_1/CONTRACT.md')
OUT_MD = os.path.join(REPO, 'experiments/covalentformer/v9_3_1/external/CONTRACT.candidate.md')
OUT_PROV = os.path.join(REPO, 'data/v9_3_1_external/CANDIDATE_EDITION.provenance.json')
DOI_TABLE = os.path.join(REPO, 'data/v9_3_1/export_v93_run/v9_2_all_pairs.csv')

# Top-level sections removed in full: the revision chronology. Matched on the heading prefix.
# Appendix A (the enumerated vocabularies) is deliberately NOT here -- it is the half of the document
# the checker agrees with and the edition is useless without it.
DROP_SECTIONS = (
    '## Appendix B',          # covers 'Appendix B' and 'Appendix B2'
)

# The placeholder paper id in the JSON schema example. It is the FORMAT of the `paper` field, which
# external packets also use, so it stays.
KEEP_IDS = {'doc_12345'}

# Ordered phrase rewrites, applied before the generic ones. Longest and most context-bearing first:
# each removes a version number while keeping the sentence's meaning and its evidential force.
PHRASE_SUBS = [
    (r'\*\*v9\.3\.1 CHANGES THE SHAPE OF THIS RULE, because the old shape did not work\.\*\* v9\.3 asked',
     '**THIS RULE CHANGED SHAPE, because the old shape did not work.** An earlier revision asked'),
    (r'`not_determined` is new in v9\.3\.1 and it is not a failure',
     '`not_determined` is not a failure'),
    (r'\*\*Why the numerical fields were rebuilt in v9\.3\.1\.\*\*',
     '**Why the numerical fields are shaped this way.**'),
    (r'\*\*In v9\.3\.1 `order_corroboration` is required, not\nadvised\.\*\*',
     '**`order_corroboration` is required, not advised.**'),
    (r'#### Balanced counts are not safe either \(v9\.3\.1\)',
     '#### Balanced counts are not safe either'),
    (r'This rule was rewritten in v9\.3\. The v9\.2 rule said',
     'This rule was rewritten. The rule it replaced said'),
    (r'`constraints` is \*\*optional in v9\.3,',
     '`constraints` is **optional,'),
    (r'\(\*\*optional in v9\.3\*\*\)', '(**optional**)'),
    (r'Measured on v9\.2:', 'Measured in an earlier round:'),
    (r'(?:in|on|of|from) v9\.2', 'in an earlier round'),
    (r'v9\.2 left it', 'an earlier revision left it'),
    (r'v9\.2 (?:asked|said|had|did)', 'an earlier revision did'),
    (r'v9\.3 (?:asks|adds|added|left|says)', 'this contract asks'),
    (r'(?:in|In) v9\.3\.1', 'Here'),
    (r'(?:in|In) v9\.3', 'here'),
    (r'v9\.4', 'a later revision'),
    # A version used as an adjective ('v9.2 measurements', 'one v9.2 extractor's') breaks under a
    # bare token swap, so it is handled before the fallbacks.
    (r'\s*\(v9\.\d(?:\.\d)?\)', ''),
    (r'\bv9\.\d(?:\.\d)? run\b', 'validation run'),
    (r'\bv9\.\d(?:\.\d)?\s+(?=[a-z])', 'earlier '),
    (r'\bv9\.3\.1\b', 'this revision'),
    (r'\bv9\.3\b', 'this contract'),
    (r'\bv9\.2\b', 'an earlier round'),
    (r'\bv[1-8]\b', 'an earlier round'),
    # Repository paths, module names and the test suite.
    (r'`tests/test_v9_3_1_outcomes\.py`', 'the contract test suite'),
    (r'`tests/test_v9_3_contract\.py`', 'the contract test suite'),
    (r'`outcome_semantics\.py`', 'a single shared module'),
    (r'`check_my_submission\.py`', 'the supplied checker'),
    (r'python check_my_submission\.py <your submission> <the task file>',
     'python3 <the supplied checker> <your submission> <the task file>'),
    (r'tests/test_v9_3_contract\.py', 'the contract test suite'),
    (r'check_my_submission\.py', 'the supplied checker'),
    # Internal reader and finding identifiers.
    (r'\bF-R\d+\b', 'a run finding'),
    (r'\((?:a\d\d)(?:,\s*a\d\d)*\)', '(independent auditors)'),
    (r'\ba\d\d\b', 'an auditor'),
    (r'\b[xy]\d\d\b', 'an extractor'),
]

# Nothing matching these may appear in the output. Checked after transformation; a hit aborts.
BANNED = [
    (r'doc_(?!12345(?![0-9]))\d+', 'internal paper identifier'),
    (r'\bv\d+\.\d+(\.\d+)?\b', 'version number'),
    (r'\bF-R\d+\b', 'internal finding identifier'),
    (r'\b[axy]\d\d\b', 'internal reader identifier'),
    (r'/e\d+/p\d+|(?<![A-Za-z0-9])/p\d+\b', 'internal record coordinate'),
    (r'\.py\b', 'module filename'),
    (r'\b(?:experiments|data|tests|manuscript|src)/[A-Za-z0-9_]', 'repository path'),
    (r'workstream', 'workstream name'),
]

HEADING = re.compile(r'^(#{2,4}) (.+)$', re.M)
ENUM_BLOCK = re.compile(r'<!--\s*ENUMS:BEGIN\s*-->(.*?)<!--\s*ENUMS:END\s*-->', re.S)


def sha256_text(t: str) -> str:
    return hashlib.sha256(t.encode('utf-8')).hexdigest()


def doi_map() -> dict[str, str]:
    """paper id -> DOI, read from the corpus export so it cannot go stale by hand."""
    m: dict[str, str] = {}
    try:
        with open(DOI_TABLE, newline='', encoding='utf-8') as fh:
            for row in csv.DictReader(fh):
                pid, doi = row.get('paper_id'), (row.get('doi') or '').strip()
                if pid and doi and pid not in m:
                    m[pid] = doi
    except OSError:
        pass
    return m


def drop_sections(text: str) -> tuple[str, list[str]]:
    """Remove each '## ' section whose heading starts with a DROP_SECTIONS prefix."""
    parts = re.split(r'(?m)^(?=## )', text)
    kept, dropped = [], []
    for part in parts:
        head = part.split('\n', 1)[0].strip()
        if any(head.startswith(pref) for pref in DROP_SECTIONS):
            dropped.append(head)
            continue
        kept.append(part)
    return ''.join(kept), dropped


def substitute(text: str, dois: dict[str, str]) -> str:
    # Record coordinates first: 'doc_123/e4/p7' names one record, whose episode and pair indices are
    # internal and meaningless outside our store. Keep the paper as a DOI, drop the coordinates.
    # The DOI stands in for the record, which also keeps the sentence grammatical wherever the
    # identifier sat -- including at the start of a sentence and inside a heading.
    def _uid(m: re.Match) -> str:
        pid = m.group(1)
        if pid in KEEP_IDS:
            return m.group(0)
        return dois.get(pid, 'one audited paper')

    # 'doc_123/e4/p4 and /p5' -- two records on one paper, the second written as a bare suffix.
    text = re.sub(r'\b(doc_\d+)/e\d+/p\d+ and /p\d+\b',
                  lambda m: _uid(m) + ' (two records)', text)
    text = re.sub(r'\b(doc_\d+)/e\d+/p\d+\b', _uid, text)
    text = re.sub(r'\b(doc_\d+)/e\d+\b', _uid, text)
    text = re.sub(r'\b(doc_\d+) (episode \d+)\b',
                  lambda m: dois.get(m.group(1), 'one audited paper') + f' ({m.group(2)})'
                  if m.group(1) not in KEEP_IDS else m.group(0), text)

    def _pid(m: re.Match) -> str:
        pid = m.group(0)
        if pid in KEEP_IDS:
            return pid
        return dois.get(pid, 'one audited paper')

    text = re.sub(r'\bdoc_\d+\b', _pid, text)

    for pat, rep in PHRASE_SUBS:
        text = re.sub(pat, rep, text)
    # A DOI may now appear twice in one clause after the coordinate rewrite; harmless, but tidy the
    # commonest shape: 'a record on X and a record on X' -> 'two records on X'.
    text = re.sub(r'a record on (10\.\S+?) and a record on \1\b', r'two records on \1', text)
    return text


def header(source_sha: str, source_name: str) -> str:
    """The provenance header.

    **No timestamp.** The edition's bytes must be a pure function of its source, because its hash has
    two jobs that a per-second-varying hash cannot do: confirming that a contractor holds the document
    we think they hold (two parties with byte-identical editions would compute different hashes, so the
    check would always fail and would be ignored within a week), and detecting a hand-patched edition
    (any mismatch would be indistinguishable from "regenerated a second later", which destroys the one
    tamper-evidence property the design has). WHEN it was generated is metadata about the derivation,
    not part of the document, and it lives in the provenance sidecar instead.
    """
    return (
        '<!-- GENERATED FILE. Do not edit by hand.\n'
        f'     Derived from the rules document at sha256 {source_sha}\n'
        f'     by {source_name}. Regenerate after any change to the source; do not patch this file.\n'
        '     These bytes are a pure function of the source: regenerating from the same source must\n'
        '     reproduce this file exactly. Generation time is recorded in the provenance sidecar. -->\n\n'
    )


def verify(out: str, src: str, dropped_headings: list[str], dois: dict[str, str]) -> list[str]:
    problems: list[str] = []

    # 1. Nothing banned survives.
    body = out.split('-->', 1)[1] if out.startswith('<!--') else out
    for pat, what in BANNED:
        hits = sorted(set(re.findall(pat, body)))
        if hits:
            found = [h if isinstance(h, str) else h[0] for h in hits][:6]
            problems.append(f'{what} still present: {found}')

    # 2. The enumerated vocabulary is byte-identical.
    ms, mo = ENUM_BLOCK.search(src), ENUM_BLOCK.search(out)
    if not ms:
        problems.append('source has no enum block')
    elif not mo:
        problems.append('output lost the enum block')
    elif sha256_text(ms.group(1)) != sha256_text(mo.group(1)):
        problems.append('ENUM BLOCK DIFFERS between source and output -- this is the drift this '
                        'script exists to prevent')

    # 3. Every rule heading survives, except those inside the dropped sections. The comparison is
    #    made against the TRANSFORMED source headings, because a heading that itself names a paper id
    #    or a version is meant to be rewritten -- what must not happen is a heading going missing.
    def headings(t: str) -> list[str]:
        return [h for _, h in HEADING.findall(t)]

    src_dropped, _ = drop_sections(src)
    want = set(headings(substitute(src_dropped, dois)))
    have = set(headings(out))
    missing = sorted(want - have)
    if missing:
        problems.append(f'headings lost in transformation: {missing[:6]}')
    if not dropped_headings:
        problems.append('no change-log section was dropped -- DROP_SECTIONS may no longer match')

    # 4. The artifact must be a pure function of its source: no timestamp, nothing else that varies
    #    between runs. The authoritative check is the two-invocation determinism test that runs this
    #    script twice as separate processes; this one is the cheap guard that stops a timestamp being
    #    reintroduced into the hashed bytes.
    stamps = re.findall(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z?', out)
    if stamps:
        problems.append(f'timestamp inside the hashed artifact: {stamps[:3]} -- the edition hash must '
                        f'not change between runs on an unchanged source')

    # 5. The substitutions must not have left visible scars in the prose. Measured as a DIFFERENCE
    #    against the source: the source's own ' ... ' quote-join convention legitimately puts a space
    #    before a full stop, so only an INCREASE is a scar this script made.
    for pat, what in ((r' [.,;:]', 'space before punctuation'),
                      (r'[a-z]  +[a-z]', 'doubled space inside a sentence'),
                      (r'\(\s*\)', 'empty parentheses')):
        introduced = len(re.findall(pat, body)) - len(re.findall(pat, src))
        if introduced > 0:
            problems.append(f'{what}: {introduced} occurrence(s) introduced by substitution')
    return problems


def main() -> int:
    src = open(SOURCE, encoding='utf-8').read()
    source_sha = sha256_text(src)
    dois = doi_map()
    if not dois:
        print('WARNING: no DOI table found; paper ids will be neutralised, not cited',
              file=sys.stderr)

    #: Decontamination runs on the INTERNAL text, before ids become DOIs: the anchors are paper ids,
    #: which we assign and never change, whereas the DOI mapping is a build product. It raises rather
    #: than returns on a stale anchor or on any change to a rule, so a reworded contract fails the
    #: build instead of quietly shipping a citation. `clean` is also what verify() compares against:
    #: two worked-example headings legitimately lose their citation here, and checking them against
    #: the raw source would report that intended change as a lost heading.
    clean, n_decon, _ = decontaminate(src)

    def build() -> str:
        stripped_, dropped_ = drop_sections(clean)
        return (header(source_sha, os.path.basename(__file__))
                + substitute(stripped_, dois).rstrip() + '\n'), dropped_

    out, dropped = build()
    again, _ = build()
    if again != out:
        print('CANDIDATE EDITION NOT WRITTEN -- the transformation is not deterministic: two builds '
              'from one source in one process differ.', file=sys.stderr)
        return 1

    problems = verify(out, clean, dropped, dois)
    if problems:
        print('CANDIDATE EDITION NOT WRITTEN -- verification failed:', file=sys.stderr)
        for p in problems:
            print(f'  - {p}', file=sys.stderr)
        return 1

    os.makedirs(os.path.dirname(OUT_PROV), exist_ok=True)
    with open(OUT_MD, 'w', encoding='utf-8') as fh:
        fh.write(out)
    prov = {
        'generated_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'source_sha256': source_sha,
        'source_bytes': len(src.encode('utf-8')),
        'output_sha256': sha256_text(out),
        'output_bytes': len(out.encode('utf-8')),
        'enum_block_sha256': sha256_text(ENUM_BLOCK.search(src).group(1)),
        'dropped_sections': dropped,
        'paper_ids_resolved_to_doi': sum(1 for i in set(re.findall(r'doc_\d+', src))
                                         if i in dois),
        'paper_ids_unresolved': sorted(i for i in set(re.findall(r'doc_\d+', src))
                                       if i not in dois and i not in KEEP_IDS),
        'verification': 'passed: no banned pattern, enum block byte-identical, all rule headings '
                        'retained',
    }
    with open(OUT_PROV, 'w', encoding='utf-8') as fh:
        json.dump(prov, fh, indent=1)
        fh.write('\n')

    print(f'wrote {OUT_MD}')
    print(f'  source sha256      {source_sha[:16]}  ({prov["source_bytes"]:,d} B)')
    print(f'  output sha256      {prov["output_sha256"][:16]}  ({prov["output_bytes"]:,d} B)')
    print(f'  enum block sha256  {prov["enum_block_sha256"][:16]}  (byte-identical, verified)')
    print(f'  dropped            {", ".join(dropped) or "nothing"}')
    print(f'  paper ids -> DOI   {prov["paper_ids_resolved_to_doi"]}'
          f'{", unresolved: " + ", ".join(prov["paper_ids_unresolved"]) if prov["paper_ids_unresolved"] else ""}')
    print(f'wrote {OUT_PROV}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
