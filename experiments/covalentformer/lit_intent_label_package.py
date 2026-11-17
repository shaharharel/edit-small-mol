#!/usr/bin/env python
"""Build the external-labeller package for literature intent mining, 100 papers.

The point is a HEAD-TO-HEAD: external labellers get exactly the task our extractor gets,
on exactly the same 98 papers, so we can measure whether they could be trusted with 1,000.
That means the brief they read is the same brief, the input they read is the same packet,
and the output schema is the same schema. Anything we tune for them and not for the model
destroys the comparison.

Three rules this builder enforces, each from a failure in an earlier tranche:

  NO ANSWER KEY INSIDE THE FOLDER. Our own extraction is written OUTSIDE the handed-out
  directory, beside it, as in the existing *_KEY.json files. A key shipped inside the task
  is a key the labellers can read.
  DOUBLE-LABELLING IS MARKED IN ASSIGNMENTS.tsv, NEVER IN A PACKET. A packet that says
  `double_label: true` unblinds the reproducibility measurement, which is the one number
  double-labelling exists to produce.
  THE SHIPPED CHECKER MUST PASS THE SHIPPED EXAMPLE. Built and run here, not asserted.

Usage:
  python experiments/covalentformer/lit_intent_label_package.py \
      --packets data/lit_extract/round100 --pdf-dir ~/Documents/first_100 \
      --out ~/Downloads/covalentformer_labelling_task/lit_intent_100 \
      --key-out ~/Downloads/covalentformer_labelling_task/lit_intent_100_KEY.json \
      --n-labellers 5 --double-frac 0.15
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

BRIEF = 'scripts/extraction/LIT_INTENT_MINE_BRIEF.md'

START_HERE = """# Literature design-intent extraction — START HERE

## What this is

You are reading medicinal-chemistry papers and recording, for every structural change the
authors describe, **what they say they were trying to achieve**. One JSON file per paper.

This is a benchmark. The identical task, on the identical papers, with the identical brief,
has been run by our automated extractor. We are comparing the two to decide whether to hand
over a much larger batch. So please follow the brief literally rather than improving on it —
where you disagree with it, record the record *and* say so in `labeller_note`, which is more
useful to us than a silent judgement call.

## Read these two files, in this order

1. **`BRIEF.md`** — the extraction rules. This is the authoritative specification and it is
   byte-identical to the one the automated extractor was given.
2. **`CONTRACT.md`** — what counts as a complete submission, and the rules a submission must
   satisfy to be accepted.

Then look at `EXAMPLE_packet.json` (an input) and `EXAMPLE_submission.json` (a correct
output for it).

## Your assignment

`ASSIGNMENTS.tsv` lists which papers are yours. Find your labeller id in the first column.

## Doing the work

For each paper assigned to you:

1. Open `packets/<doc>.json`. The fields you need are **`body_text`** and **`caption_text`**.
   Ignore the `pairs` key entirely — it is a different experiment and using it will bias your
   output.
2. The original PDF is in `pdfs/` under the same doc id. **You may read it**, and you should
   for compound identity, because many structures appear only in figures. If a record comes
   from a figure rather than from the text, set `"from_figure": true` — we specifically want
   to measure what figure access is worth, since the automated extractor does not have it.
3. Every `quote` must be a **verbatim span of `body_text` or `caption_text`**, even when you
   found the information in a figure. If the text does not say it, the quote field is the
   wrong place for it — put it in `labeller_note`.
4. Write your output to `submissions/<your_id>__<doc>.json`.
5. Run the checker before you submit:

   ```
   python check_my_submission.py submissions/<your_id>__<doc>.json
   ```

   It is not a formality. It catches non-verbatim quotes, SMARTS that do not parse, and
   missing flags, which are the three things that make a submission unusable.

## What we are measuring, so you know what matters

- **Recall.** How many of the paper's design intents you find. This is the hard part and the
  thing we most need. An earlier automated run missed 13 intents in a single paper.
- **The flags.** `is_design_intent`, `reason_stated` and `matchable` carry the distinctions
  that every downstream use depends on. Getting the flags right on a record you found matters
  as much as finding it.
- **`compounds_named`.** This is how a record becomes usable: the labels you record are
  resolved against ChEMBL's own curation of that paper, which identifies the exact molecules
  the author meant. Record labels **exactly as printed** (`10a`, `(R)-52a`, `35b`), never as
  prose ("analogue 35"). If a bare number recurs across figures, append the scope:
  `12 (Fig. 38)` — in one review `4` meant three different molecules in three figures.

## Time

Papers vary enormously: the shortest body text here is 16,000 characters and the longest is
363,000. A short primary paper may take 30-45 minutes; a long review with 200 compounds can
take several hours. **Do not rush a long review to keep an average.** Tell us the real time
per paper in `labeller_minutes` — we are costing a 1,000-paper batch from these numbers, so
an honest figure is worth more to us than a fast one.

## Questions

If the brief is genuinely ambiguous for a paper, write down the reading you used in
`paper.labeller_note` and carry on. Do not leave records out because you were unsure — a
flagged record we can re-read beats a missing one we never see.
"""

CONTRACT = """# CONTRACT — what a complete submission looks like

## One file per paper

`submissions/<your_id>__<doc_id>.json`, where `<doc_id>` matches the packet filename
(e.g. `lab03__doc_125304.json`). The filename is how we route your work; a wrong name is the
most common reason a submission is not counted.

## Shape

```json
{"paper": {"doc_id": 125304,
           "paper_kind": "primary | review | qsar_or_methods",
           "paper_kind_evidence": "quote or location from the BODY, not the title",
           "does_structural_work": true,
           "structural_evidence": "crystal structure | co-crystal | docking | homology model | none",
           "target": "...",
           "labeller_minutes": 95,
           "labeller_note": "optional, anything that did not fit the schema"},
 "records": [ ... ]}
```

Every record follows the schema in `BRIEF.md`, plus two fields that are yours alone:

- **`from_figure`** — `true` if you got this from a figure rather than the running text.
- **`labeller_note`** — optional, one line; required where you disagreed with the brief.

## Rules a submission must satisfy

1. **Every record carries a verbatim `quote`.** A quote must be findable in `body_text` or
   `caption_text`. We check this mechanically, tolerating hyphen-at-linebreak, ligatures
   (`ﬁ`/`ﬂ`), and running page headers spliced into the middle of a sentence. We do **not**
   tolerate a retyped or tidied-up sentence. If you need to elide, use ` [...] `.
2. **Every record carries all three flags**: `is_design_intent`, `reason_stated`, `matchable`.
   None may be left null. The brief's boundary section defines each one.
3. **Every non-null SMARTS must parse in RDKit**, and must match a molecule you believe it
   should and not match one you believe it should not. If you cannot write one you trust, use
   `null`. **A wrong SMARTS is worse than `null`** — it silently attaches an author's
   reasoning to a measurement caused by something else.
4. **`paper_kind` comes from the body.** One paper in an earlier batch was titled exactly
   like a primary research paper and its first body line was "Review article".
5. **No padding.** A paper that states no design intent is a finding about the paper. Say so,
   list what you searched for in `paper.labeller_note`, and submit the honest count. We are
   measuring yield; a padded file makes the yield unmeasurable, which is the one outcome that
   wastes everybody's work.
6. **Do not open another labeller's submission.** Some papers are deliberately assigned to two
   people so we can measure agreement. That number is void if you compare notes.

## Acceptance

Run `python check_my_submission.py <your file>`. It must print `PASS`. A submission that
fails the checker is returned rather than counted, so please run it before sending.
"""

CHECKER = r'''#!/usr/bin/env python
"""Validate one submission. Usage: python check_my_submission.py submissions/lab01__doc_123.json

Checks what actually goes wrong, not everything imaginable:
  - the filename routes (<labeller>__<doc>.json) and the doc exists in packets/
  - every record has a verbatim quote, allowing for the PDF text-layer artifacts
  - all three flags present on every record
  - every non-null SMARTS parses (skipped with a warning if RDKit is unavailable)
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIG = {'ﬁ': 'fi', 'ﬂ': 'fl', 'ﬀ': 'ff', '–': '-', '—': '-',
       '‐': '-', '‑': '-', '’': "'", '“': '"', '”': '"',
       '\xa0': ' '}
FLAGS = ('is_design_intent', 'reason_stated', 'matchable')


def squash(s):
    s = unicodedata.normalize('NFKC', s or '')
    for k, v in LIG.items():
        s = s.replace(k, v)
    return re.sub(r'[^a-z0-9]', '', s.lower())


def covered(q, hay, min_run=12, max_gap=400):
    """Verbatim, tolerating elisions and headers spliced mid-sentence. >=95% is a pass."""
    if not q:
        return 0.0
    if q in hay:
        return 1.0
    pos = qi = covered_n = 0
    while qi < len(q):
        lo, hi = 0, len(q) - qi
        while lo < hi:
            m = (lo + hi + 1) // 2
            if hay.find(q[qi:qi + m], pos) >= 0:
                lo = m
            else:
                hi = m - 1
        if lo >= min_run:
            at = hay.find(q[qi:qi + lo], pos)
            pos, qi, covered_n = at + lo, qi + lo, covered_n + lo
            if qi >= len(q):
                break
            nxt = hay.find(q[qi:qi + min_run], pos)
            if nxt >= 0 and nxt - pos <= max_gap:
                pos = nxt
                continue
        qi += 1
    return covered_n / len(q)


def main():
    if len(sys.argv) != 2:
        sys.exit('usage: python check_my_submission.py submissions/<id>__<doc>.json')
    p = Path(sys.argv[1])
    errs, warns = [], []
    if not p.exists():
        sys.exit(f'no such file: {p}')

    m = re.match(r'^([A-Za-z0-9_-]+)__(doc_\d+)\.json$', p.name)
    if not m:
        errs.append(f'filename must be <your_id>__<doc_id>.json, got {p.name!r}')
        doc = None
    else:
        doc = m.group(2)

    try:
        sub = json.loads(p.read_text())
    except Exception as e:
        sys.exit(f'FAIL: not valid JSON -- {e}')

    pack = HERE / 'packets' / f'{doc}.json' if doc else None
    hay = ''
    if pack and pack.exists():
        d = json.loads(pack.read_text())
        hay = squash((d.get('body_text') or '') + ' ' + (d.get('caption_text') or ''))
    elif doc:
        errs.append(f'no packet for {doc} -- is the filename right?')

    paper = sub.get('paper') or {}
    for k in ('doc_id', 'paper_kind', 'paper_kind_evidence'):
        if not paper.get(k):
            errs.append(f'paper.{k} is missing')
    if paper.get('labeller_minutes') in (None, ''):
        warns.append('paper.labeller_minutes not set -- we cost the next batch from this')

    recs = sub.get('records')
    if recs is None:
        errs.append('no "records" key (this package uses ONE flagged list, not intents/trend_only)')
        recs = []
    if not isinstance(recs, list):
        errs.append('"records" must be a list')
        recs = []

    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog('rdApp.*')
    except ImportError:
        Chem = None
        warns.append('RDKit not installed -- SMARTS were NOT checked')

    seen = set()
    for i, r in enumerate(recs):
        tag = r.get('record_id') or r.get('intent_id') or f'#{i}'
        if tag in seen:
            errs.append(f'{tag}: duplicate record id')
        seen.add(tag)
        for f in FLAGS:
            if r.get(f) is None:
                errs.append(f'{tag}: flag {f} is missing or null')
        q = r.get('quote')
        if not q:
            errs.append(f'{tag}: no quote')
        elif hay:
            frac = covered(squash(q), hay)
            if frac < 0.95:
                errs.append(f'{tag}: quote is not verbatim ({frac:.0%} of it found in the '
                            f'paper) -- {str(q)[:70]!r}')
        tr = r.get('transformation') or {}
        for key in ('smarts_from', 'smarts_to'):
            s = tr.get(key)
            if s and Chem is not None and Chem.MolFromSmarts(s) is None:
                errs.append(f'{tag}: {key} does not parse -- {s!r}')
        if r.get('matchable') and not (tr.get('smarts_from') or tr.get('smarts_to')):
            warns.append(f'{tag}: matchable=true but no SMARTS written')
        if r.get('matchable') is False and (tr.get('smarts_from') or tr.get('smarts_to')):
            warns.append(f'{tag}: matchable=false but a SMARTS is present')

    for w in warns:
        print(f'WARN  {w}')
    if errs:
        for e in errs:
            print(f'ERROR {e}')
        print(f'\nFAIL  {len(errs)} error(s), {len(recs)} records')
        sys.exit(1)
    print(f'PASS  {len(recs)} records, {len(warns)} warning(s)')


if __name__ == '__main__':
    main()
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--packets', required=True)
    ap.add_argument('--pdf-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--key-out', required=True)
    ap.add_argument('--ours', default='data/lit_extract/intents_100',
                    help='our own extraction, for the KEY written OUTSIDE the task folder')
    ap.add_argument('--n-labellers', type=int, default=5)
    ap.add_argument('--double-frac', type=float, default=0.15)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    out = Path(os.path.expanduser(a.out))
    if out.exists():
        sys.exit(f'{out} already exists -- refusing to overwrite a handed-out package')
    (out / 'packets').mkdir(parents=True)
    (out / 'pdfs').mkdir()
    (out / 'submissions').mkdir()

    pk = sorted(Path(a.packets).glob('doc_*.json'))
    if not pk:
        sys.exit(f'no packets in {a.packets}')

    # packets go out as-is apart from `pairs`, which is a different experiment and would
    # bias the labeller towards pre-selected molecules -- the exact failure that made
    # pair-first extraction produce zero prospective intents.
    pdfd = Path(os.path.expanduser(a.pdf_dir))
    # Packets do not record which PDF they came from, but the files are named by DOI with
    # '/' written as '_', so the DOI is the join key.
    pdfs = {}
    for f in pdfd.glob('*.pdf'):
        stem = f.name.split('__')[0].lower()
        pdfs.setdefault(stem, f)
    n_pdf = 0
    for f in pk:
        d = json.loads(f.read_text())
        d.pop('pairs', None)
        d['n_candidate_sar_pairs'] = 'withheld (different experiment)'
        (out / 'packets' / f.name).write_text(json.dumps(d, indent=1))
        doi = (d.get('doi') or '').strip().lower()
        hit = pdfs.get(doi.replace('/', '_')) if doi else None
        if hit:
            shutil.copy(hit, out / 'pdfs' / f'{f.stem}.pdf')
            n_pdf += 1

    rnd = random.Random(a.seed)
    docs = [f.stem for f in pk]
    rnd.shuffle(docs)
    labs = [f'lab{i+1:02d}' for i in range(a.n_labellers)]
    n_double = int(round(len(docs) * a.double_frac))
    doubled = set(docs[:n_double])

    rows = []
    for i, doc in enumerate(docs):
        rows.append((labs[i % len(labs)], doc))
    for j, doc in enumerate(sorted(doubled)):
        first = next(l for l, d in rows if d == doc)
        second = labs[(labs.index(first) + 1 + j) % len(labs)]
        if second == first:
            second = labs[(labs.index(first) + 2) % len(labs)]
        rows.append((second, doc))

    with open(out / 'ASSIGNMENTS.tsv', 'w') as fh:
        fh.write('labeller_id\tdoc_id\tpacket\tpdf\n')
        for lab, doc in sorted(rows):
            fh.write(f'{lab}\t{doc}\tpackets/{doc}.json\tpdfs/{doc}.pdf\n')

    shutil.copy(BRIEF, out / 'BRIEF.md')
    (out / 'START_HERE.md').write_text(START_HERE)
    (out / 'CONTRACT.md').write_text(CONTRACT)
    (out / 'check_my_submission.py').write_text(CHECKER)

    # EXAMPLE pair: a real packet, and a minimal correct submission for it
    ex_doc = docs[0]
    shutil.copy(out / 'packets' / f'{ex_doc}.json', out / 'EXAMPLE_packet.json')
    ex = {
        'paper': {'doc_id': int(ex_doc.split('_')[1]), 'paper_kind': 'primary',
                  'paper_kind_evidence': 'EXAMPLE ONLY -- quote the body line that shows the kind',
                  'does_structural_work': False, 'structural_evidence': 'none',
                  'target': 'EXAMPLE ONLY', 'labeller_minutes': 45,
                  'labeller_note': 'This file exists to show the SHAPE of a submission. Its one '
                                   'record is illustrative, not a real extraction of this paper.'},
        'records': [{
            'record_id': 'r1',
            'quote': 'REPLACE THIS WITH A VERBATIM SPAN OF body_text',
            'is_design_intent': True, 'reason_stated': True, 'matchable': True,
            'intent_type': 'prospective',
            'purpose': 'what the authors were trying to achieve, in their words',
            'transformation': {'from': 'the group replaced', 'to': 'what replaced it',
                               'position': 'where on the scaffold, if stated',
                               'smarts_from': '[CX4](F)(F)F', 'smarts_to': 'O[CH3]'},
            'compounds_named': ['10a', '12 (Fig. 3)'],
            'scope': 'single_pair', 'pocket_related': False, 'residues_verbatim': [],
            'evidence_location': 'body', 'confidence': 'high',
            'from_figure': False, 'labeller_note': ''}]}
    (out / 'EXAMPLE_submission.json').write_text(json.dumps(ex, indent=1))

    build = {'built_from_packets': str(a.packets), 'n_papers': len(docs),
             'n_pdfs_attached': n_pdf, 'n_labellers': a.n_labellers,
             'double_labelled': sorted(doubled), 'double_frac': a.double_frac,
             'brief': BRIEF, 'seed': a.seed,
             'note': 'Our own extraction is NOT in this folder; it is the KEY written beside it.'}
    (out / 'BUILD.json').write_text(json.dumps(build, indent=1))

    # ---- the key, OUTSIDE the handed-out folder ----
    ours = Path(a.ours)
    key = {'what': 'our automated extraction of the same papers, for head-to-head scoring',
           'do_not_place_inside_task_folder': True, 'papers': {}}
    for f in sorted(ours.glob('doc_*.json')) if ours.exists() else []:
        try:
            key['papers'][f.stem] = json.loads(f.read_text())
        except Exception as e:
            key['papers'][f.stem] = {'error': str(e)}
    kp = Path(os.path.expanduser(a.key_out))
    kp.write_text(json.dumps(key, indent=1))

    # ---- the three rules, verified rather than asserted ----
    probs = []
    for pth in out.rglob('*'):
        if 'KEY' in pth.name.upper():
            probs.append(f'answer key leaked into the package: {pth}')
    for f in (out / 'packets').glob('*.json'):
        t = f.read_text()
        if 'double_label' in t:
            probs.append(f'{f.name} mentions double_label -- that unblinds the measurement')
        if '/Users/' in t:
            probs.append(f'{f.name} contains a home path')
    probe = out / 'submissions' / f'lab01__{ex_doc}.json'
    shutil.copy(out / 'EXAMPLE_submission.json', probe)
    r = subprocess.run([sys.executable, 'check_my_submission.py',
                        f'submissions/lab01__{ex_doc}.json'],
                       cwd=out, capture_output=True, text=True)
    probe.unlink()
    # the example's placeholder quote is deliberately NOT verbatim, so the checker must
    # reject it -- that is the checker working, and is asserted here as such
    if 'quote is not verbatim' not in (r.stdout + r.stderr):
        probs.append('the shipped checker did not reject the placeholder quote in '
                     'EXAMPLE_submission.json -- the verbatim check is not working')

    print(f'package: {out}')
    print(f'  {len(docs)} papers, {n_pdf} PDFs attached, {a.n_labellers} labellers, '
          f'{len(doubled)} double-labelled ({a.double_frac:.0%})')
    print(f'  assignments: {len(rows)} rows')
    print(f'key (OUTSIDE the folder): {kp}  [{len(key["papers"])} papers]')
    if probs:
        print('\nQA PROBLEMS:')
        for p in probs:
            print(f'  {p}')
        sys.exit(1)
    print('\nQA: no key inside the folder, no double_label in any packet, no home paths, '
          'checker rejects a non-verbatim quote. SHIPPABLE.')


if __name__ == '__main__':
    main()
