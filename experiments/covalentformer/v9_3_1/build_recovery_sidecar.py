#!/usr/bin/env python3
"""Collect genuine checker-blocked comparisons into an optional recovery sidecar.

A comparison is *checker-blocked* when the extractor judged it sound but could not record it
because the frozen checker rejects it — not because the evidence was absent. Three causes are
known and verified (see data/v93_claude_cohort/incidents/INCIDENTS.jsonl):

  render_unreachable_label  a compound label is in compound_labels and legible on a rendered page
                            the packet itself directed the extractor to read, but occurs nowhere
                            in paper_text and its table was never reconstructed, so rule 4's
                            label check hard-errors.
  ocr_stem_one_directional  the OCR stem map runs digit->letter only, so a scan printing `61` for
                            label `6l` cannot satisfy rule 2.
  house_code_label          compound_labels carries `4, HS665` while the prose prints bare `4`;
                            _stems_of never yields `4`, so prose_names_pair fails rule 2.

This script does NOT re-extract, does not alter any passing submission, and does not add records
to the primary engine comparison. It reads what the extractors already wrote — paper_note,
packet_defects, contract_questions, episode notes and no_change_reason — and emits one sidecar
row per blocked comparison with its source location, evidence, labels, rejection reason and the
original checker error.

The sidecar is explicitly OPTIONAL and must be excluded from the frozen primary comparison.

Usage:
    python3 experiments/covalentformer/v9_3_1/build_recovery_sidecar.py \
        --workspaces data/v93_claude_cohort/workspaces \
        --out data/v93_claude_cohort/recovery_sidecar.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

# Phrases the extractors actually used when they recorded a blocked comparison. Matching is
# deliberately conservative: a note that merely mentions a lost table is not a blocked comparison.
BLOCKED_HINTS = (
    'unreachable', 'hard error', 'hard-error', 'rule 4', 'rule 2',
    'dropped', 'could not be recorded', 'cannot be recorded', 'not recordable',
    'unrecordable', 'checker rejects', 'stem', 'range or plural',
)
CAUSE_PATTERNS = (
    ('render_unreachable_label',
     re.compile(r'(render|rendered page|raster|vector|pixels).{0,160}'
                r'(nowhere in|not in|absent from).{0,60}(paper_text|text layer)|'
                r'(paper_text|text layer).{0,80}(raster|vector|render)', re.I | re.S)),
    ('ocr_stem_one_directional',
     re.compile(r'(ocr|digit\s*one|letter\s*l|\bl/1\b|1984|scan).{0,160}(stem|label|prints)', re.I | re.S)),
    ('house_code_label',
     re.compile(r'(house[- ]code|compound_labels spells|bare\s+[`\'"]?\d).{0,160}'
                r'(prose|stems?|rule 2)', re.I | re.S)),
)


# A note qualifies only if the extractor says a COMPARISON could not be recorded. Hint words
# alone over-match wildly: an early version tagged notes about histamine release and a "Rationale"
# section as OCR and house-code blocks, because 'scan', '1984' and 'stem' appear incidentally.
DROP_STATEMENT = re.compile(
    r'(drop(?:ped|ping)?|exclud(?:ed|ing)|lost|not recordable|unrecordable|unreachable|'
    r'could not|cannot|had to be left|left out)\b[^.]{0,120}\b'
    r'(pair|pairs|comparison|comparisons|conversion|conversions|record|records|episode)\b'
    r'|\b(pair|pairs|comparison|comparisons|conversion|conversions)\b[^.]{0,120}\b'
    r'(drop(?:ped|ping)?|exclud(?:ed|ing)|lost|not recordable|unrecordable|unreachable|'
    r'could not be recorded|cannot be recorded)\b', re.I)
# and it must point at a specific transformation or label pair
PAIR_SHAPE = re.compile(r'\b[\dA-Za-z]{1,6}\s*(?:->|→|-->)\s*[\dA-Za-z]{1,6}\b'
                        r'|\bcompounds?\s+[\dA-Za-z]{1,6}\b')


def classify(text: str) -> str | None:
    """Return a cause only for a note that explicitly reports a blocked comparison."""
    if not DROP_STATEMENT.search(text):
        return None
    if not PAIR_SHAPE.search(text):
        return None
    for name, pat in CAUSE_PATTERNS:
        if pat.search(text):
            return name
    return 'blocked_cause_unclassified'


def harvest_note_fields(obj, out, path=''):
    """Walk a submission and yield (field_path, text) for every note-bearing string."""
    keys = ('paper_note', 'packet_defects', 'contract_questions', 'note', 'notes',
            'no_change_reason', 'alternative', 'episode_note')
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f'{path}.{k}' if path else k
            if k in keys:
                if isinstance(v, str) and v.strip():
                    out.append((p, v))
                elif isinstance(v, list):
                    for i, item in enumerate(v):
                        if isinstance(item, str) and item.strip():
                            out.append((f'{p}[{i}]', item))
                        elif isinstance(item, dict):
                            harvest_note_fields(item, out, f'{p}[{i}]')
            else:
                harvest_note_fields(v, out, p)
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            harvest_note_fields(item, out, f'{path}[{i}]')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workspaces', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--min-chars', type=int, default=40,
                    help='ignore note fragments shorter than this')
    a = ap.parse_args()

    rows = []
    n_sub = 0
    for ws in sorted(glob.glob(os.path.join(a.workspaces, 'claude_*'))):
        session = os.path.basename(ws)
        for f in sorted(glob.glob(os.path.join(ws, 'answers', '*.json'))):
            if f.endswith('.meta.json'):
                continue
            try:
                sub = json.load(open(f, encoding='utf-8'))
            except Exception:
                continue
            n_sub += 1
            paper = os.path.basename(f)[:-len('.json')]
            notes = []
            harvest_note_fields(sub, notes)
            # the companion meta file, where one exists, carries packet_defects too
            meta_path = f[:-len('.json')] + '.meta.json'
            if os.path.exists(meta_path):
                try:
                    harvest_note_fields(json.load(open(meta_path, encoding='utf-8')), notes)
                except Exception:
                    pass
            for field, text in notes:
                if len(text) < a.min_chars:
                    continue
                low = text.lower()
                if not any(h in low for h in BLOCKED_HINTS):
                    continue
                cause = classify(text)
                if cause is None:
                    continue
                rows.append({
                    'session': session,
                    'paper_id': paper,
                    'source_field': field,
                    'cause': cause,
                    'extractor_account': text.strip()[:4000],
                    'labels_mentioned': sorted(set(re.findall(r'\b\d+[a-z]{1,2}\b', text)))[:40],
                    'optional': True,
                    'in_primary_comparison': False,
                    'provenance': 'extractor note, verbatim; not re-extracted',
                })

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')

    by_cause = {}
    for r in rows:
        by_cause[r['cause']] = by_cause.get(r['cause'], 0) + 1
    print(f'submissions scanned : {n_sub}')
    print(f'sidecar rows        : {len(rows)}')
    for k, v in sorted(by_cause.items()):
        print(f'  {k:28s} {v}')
    print(f'written to          : {a.out}')
    print('\nThis sidecar is OPTIONAL and is excluded from the primary engine comparison.')


if __name__ == '__main__':
    main()
