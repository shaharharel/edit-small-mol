#!/usr/bin/env python3
"""Per-batch quality monitoring for the production run. Reports; does not interrupt.

Run after `ingest.py` on each returned batch. It compares the batch against the 90-paper
confirmation run -- the only cohort whose quality was measured by two independent audit panels --
and says where this batch differs.

THE ONE RULE
------------
This script does not stop production. It prints findings and writes a JSON report. The only
exception is a STOP condition agreed in advance (see `STOP`), and even then it reports the
condition rather than acting: stopping a 16-hour external run is a human decision with a cost,
and an automated halt on a metric this noisy would fire on normal variation.

WHY THESE SIX METRICS
---------------------
Each one failed, or nearly failed, somewhere in the validation campaign, and each is computable
from a batch alone without re-reading papers:

  yield                extraction producing far fewer or far more pairs per paper than the
                       confirmation run means the packets or the papers differ
  reasoning coverage   the fraction of pairs carrying a hypothesis; this is the metric the
                       dataset exists for and the one that silently collapsed before
  duplicate agreement  the ONLY defect detector running during production. Measured on the 5%
                       duplicated papers. Three defect classes found by the audit panels are
                       invisible to every mechanical check and show up here or nowhere.
  structural coverage  the fraction of pairs with both endpoints resolved to a structure
  suspicious units     unit_suspect rate and self-contradiction rate; a 1000-fold error shipped
                       in the confirmation run with the record's own note disagreeing with it
  missing fields       populated-field coverage, and unknown field names the contract never
                       closed -- two consecutive runs coined new spellings for the same quantity

BASELINES are the confirmation run's measured values, not targets. A batch outside a band is
worth a look, not an alarm: with ~450 readings a batch, these move.
"""
import argparse, collections, csv, glob, json, math, os, re, sys

#: measured on the 90-paper confirmation run (100 readings, 20 extractors, two audit panels)
BASELINE = dict(
    pairs_per_paper=32.88,
    reasoning_coverage=0.242,          # pairs with a hypothesis / all pairs
    duplicate_jaccard=0.817,
    structural_coverage=0.936,
    unit_suspect_rate=0.150,           # outcome rows flagged
    unit_contradiction_rate=0.026,     # pair rows contradicting their own note
)

#: Outside these, say so loudly. Wide on purpose: a band that fires on normal variation gets
#: ignored, and an ignored monitor is worse than none.
BAND = dict(
    pairs_per_paper=(20.0, 46.0),
    reasoning_coverage=(0.12, 0.40),
    duplicate_jaccard=(0.65, 1.01),
    structural_coverage=(0.85, 1.01),
    unit_suspect_rate=(0.0, 0.30),
    unit_contradiction_rate=(0.0, 0.08),
)

#: The agreed stop conditions. Reported, never enforced here.
STOP = """
  * more than 10% of readings exhaust all 3 attempts      (confirmation: 0%)
  * any session needs an operator turn to finish          (confirmation: 0 of 20)
  * first-attempt pass rate below 40% over 100 readings   (confirmation: 65%)
  * two or more sessions fail with the same infrastructure error
"""


def norm(s):
    return re.sub(r'\s+', ' ', re.sub(r'-\s+', '', s or '')).strip().lower()


def duplicate_agreement(cohort):
    """Jaccard over (before, after) label pairs, for papers read twice in THIS batch.

    Label-level, not structure-level: the second reader's job is to find the same comparisons,
    and a disagreement about which pairs exist is the finding. Returns per-paper values, because
    a single pooled number hides the case where one paper collapses and nine are fine.
    """
    by = collections.defaultdict(list)
    for f in glob.glob(os.path.join(cohort, '**', '*__a.json'), recursive=True):
        by[os.path.basename(f).split('__')[0]].append(f)
    out = []
    for pid, fs in sorted(by.items()):
        if len(fs) < 2:
            continue
        sets = []
        for f in fs[:2]:
            d = json.load(open(f, encoding='utf-8'))
            s = set()
            for e in d.get('episodes') or []:
                for p in e.get('pair_changes') or []:
                    b, a = norm(p.get('before')), norm(p.get('after'))
                    if b or a:
                        s.add((b, a))
            sets.append(s)
        u = sets[0] | sets[1]
        if not u:
            continue
        out.append(dict(paper_id=pid, n_a=len(sets[0]), n_b=len(sets[1]),
                        shared=len(sets[0] & sets[1]), jaccard=len(sets[0] & sets[1]) / len(u),
                        contained=bool(sets[0] <= sets[1] or sets[1] <= sets[0])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ingested', required=True, help='an ingest.py output directory')
    ap.add_argument('--cohort', required=True, help='the returned submissions, for duplicates')
    ap.add_argument('--batch', required=True)
    ap.add_argument('--out')
    a = ap.parse_args()

    pairs = list(csv.DictReader(open(os.path.join(a.ingested, 'pairs.csv'), encoding='utf-8')))
    outs = list(csv.DictReader(open(os.path.join(a.ingested, 'outcomes.csv'), encoding='utf-8')))
    npap = len({r['paper_id'] for r in pairs})
    i = lambda r, k: int(r.get(k) or 0)

    dups = duplicate_agreement(a.cohort)
    m = dict(
        pairs_per_paper=len(pairs) / max(1, npap),
        reasoning_coverage=sum(1 for r in pairs if (r.get('hypothesis_text') or '').strip())
                           / max(1, len(pairs)),
        duplicate_jaccard=(sum(d['jaccard'] for d in dups) / len(dups)) if dups else None,
        structural_coverage=sum(i(r, 'use_structural') for r in pairs) / max(1, len(pairs)),
        unit_suspect_rate=sum(i(r, 'unit_suspect') for r in outs) / max(1, len(outs)),
        unit_contradiction_rate=sum(i(r, 'unit_self_contradiction') for r in pairs)
                                / max(1, len(pairs)),
    )

    # missing fields: which declared fields are empty across the whole batch
    empt = {}
    for k in pairs[0]:
        n = sum(1 for r in pairs if not (r.get(k) or '').strip())
        if n == len(pairs):
            empt[k] = 'empty in ALL rows'
    side = os.path.join(a.ingested, 'UNKNOWN_FIELDS_SIDECAR.json')
    unknown = json.load(open(side, encoding='utf-8')) if os.path.exists(side) else {}

    anomalies = []
    print('== batch quality: %s ==  %d papers, %d pairs, %d outcomes'
          % (a.batch, npap, len(pairs), len(outs)))
    print()
    print('%-26s %10s %10s %12s' % ('metric', 'batch', 'baseline', 'band'))
    for k in BASELINE:
        v, b = m[k], BASELINE[k]
        lo, hi = BAND[k]
        if v is None:
            print('%-26s %10s %10.3f  %s' % (k, 'n/a', b, 'no duplicates in batch'))
            continue
        flag = '' if lo <= v <= hi else '   <-- OUTSIDE BAND'
        if flag:
            anomalies.append(dict(metric=k, value=v, baseline=b, band=[lo, hi]))
        print('%-26s %10.3f %10.3f  [%.2f-%.2f]%s' % (k, v, b, lo, hi, flag))

    if dups:
        worst = sorted(dups, key=lambda d: d['jaccard'])[:3]
        print()
        print('duplicate readings: %d paper(s), mean Jaccard %.3f' % (len(dups), m['duplicate_jaccard']))
        for d in worst:
            print('   %-14s %3d vs %3d shared %3d  J=%.3f%s'
                  % (d['paper_id'], d['n_a'], d['n_b'], d['shared'], d['jaccard'],
                     '  (one set contains the other: omission, not conflict)'
                     if d['contained'] else ''))
        low = [d for d in dups if d['jaccard'] < 0.5]
        if low:
            anomalies.append(dict(metric='duplicate_jaccard_per_paper',
                                  papers=[d['paper_id'] for d in low],
                                  note='below 0.5 -- the two readers found different comparisons'))
    if empt:
        print()
        print('fields empty in EVERY row of this batch: %s' % sorted(empt))
        anomalies.append(dict(metric='always_empty_fields', fields=sorted(empt)))
    if unknown:
        print()
        print('unknown field names (preserved in the sidecar, not dropped):')
        for f, d in sorted(unknown.items(), key=lambda kv: -kv[1]['n_records'])[:8]:
            print('   %-30s %5d record(s)' % (f, d['n_records']))

    print()
    if anomalies:
        print('ANOMALIES: %d -- reported, production NOT interrupted' % len(anomalies))
    else:
        print('no anomalies: every metric inside its band')
    print()
    print('agreed STOP conditions (reported by the coordinator, not by this script):%s' % STOP)

    rep = dict(batch=a.batch, n_papers=npap, n_pairs=len(pairs), n_outcomes=len(outs),
               metrics=m, baseline=BASELINE, bands=BAND, anomalies=anomalies,
               duplicates=dups, always_empty_fields=sorted(empt),
               unknown_fields={k: v['n_records'] for k, v in unknown.items()})
    if a.out:
        json.dump(rep, open(a.out, 'w', encoding='utf-8'), indent=1)
        print('written -> %s' % a.out)


if __name__ == '__main__':
    main()
