#!/usr/bin/env python3
"""Production ingestion: one returned batch of submissions -> linked tables, ready to use.

Run this per batch as it comes back. It is deterministic, it never edits a submission, and it
never deletes a row: everything it decides is recorded as a column beside the data, so a
disagreement with any decision here can be undone by filtering differently rather than by
re-running extraction.

STAGES
------
  1  load        every submission in the batch, each one an ERROR if unreadable (a batch that
                 silently loses a paper still produces a plausible CSV, which is worse)
  2  export      pair and outcome rows, with the unknown-field sidecar so a field name the
                 contract never closed is preserved instead of halting the run
  3  structures  resolve parent/product labels to SMILES from the batch answer key
  4  dedup       within and across batches, by content not by id
  5  normalise   outcome values, units, censoring; flag what cannot be normalised
  6  consistency unit_self_contradiction, change_quote_kind
  7  filter      use-flags and curated views; NOTHING is removed
  8  roles       hypothesis_role classification, inferred kept separate from extractor's own
  9  provenance  batch, archive, extractor, attempt count and timing on every row
 10  monitor     the batch quality report (see batch_monitor.py)

WHAT "NOTHING IS REMOVED" MEANS
-------------------------------
`pairs.csv` holds every pair the extractors recorded, including the ones no view will use.
Exclusions are columns (`excl_*`), use-flags are columns (`use_*`), curated views are columns
(`view_*`). The original submissions are copied verbatim into `submissions/` and are the record
of record. If a downstream decision here is later judged wrong, the fix is a different query, not
a re-extraction.
"""
import argparse, collections, csv, glob, hashlib, json, os, re, subprocess, sys, datetime

HERE = os.path.dirname(os.path.abspath(__file__))


def sha(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def norm_smiles(s):
    """Canonical form for deduplication. RDKit when available; otherwise the raw string.

    Falling back to the raw string is stated rather than silent: without RDKit two spellings of
    one molecule count as two, so the dedup rate is a LOWER bound and the log says so.
    """
    if not s:
        return ''
    try:
        from rdkit import Chem
        from rdkit import RDLogger
        RDLogger.DisableLog('rdApp.*')
        m = Chem.MolFromSmiles(s)
        return Chem.MolToSmiles(m) if m else s
    except Exception:
        return s


def pair_identity(r):
    """What makes two pair rows THE SAME COMPARISON.

    Structures, not labels: two papers calling different molecules `12` are not a duplicate, and
    one molecule written two ways is not two comparisons. Where a structure is unresolved the
    label is used instead, which is weaker -- those rows carry `dedup_basis=label`.
    """
    ps, qs = r.get('parent_smiles'), r.get('product_smiles')
    if ps and qs:
        return 'smiles', sha('%s>>%s' % (norm_smiles(ps), norm_smiles(qs)))
    return 'label', sha('%s|%s>>%s' % (r.get('paper_id'), r.get('parent_label'),
                                       r.get('product_label')))


def run(cmd, what):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        sys.stderr.write(p.stdout[-4000:] + '\n' + p.stderr[-4000:] + '\n')
        raise SystemExit('ingest: %s failed (exit %d)' % (what, p.returncode))
    return p.stdout


def stage_export(cohort, out, answer_key, expect, max_papers_without_key=0):
    """Stage 2+3: the existing exporter already does records -> rows -> structures.

    `max_papers_without_key` forwards export_review_package.py's existing Fix-3 budget for
    cohort papers the answer key cannot resolve. It had no passthrough here, so a cohort
    containing such a paper could not be ingested at all even though the exporter is built to
    record it. The default stays 0 -- one uncovered paper remains an ERROR unless a caller
    declares otherwise -- so every existing invocation behaves exactly as before.

    An uncovered paper is one whose ChEMBL compound_records carry molregnos but whose
    compound_structures rows are absent, so every canonical_smiles is NULL. Its pairs are
    still ingested and simply carry use_structural=0 / excl_structure_unresolved=1, which is
    the pipeline's own way of saying so. Both cohorts contain exactly two such papers:
    GPT-3K doc_16085 and doc_15069, Claude-2K doc_12989 and doc_17814.
    """
    cmd = [sys.executable, os.path.join(HERE, 'export_review_package.py'),
           '--cohort', cohort, '--out', out, '--answer-key', answer_key,
           '--max-papers-without-key', str(max_papers_without_key)]
    if expect:
        cmd += ['--expect-papers', str(expect)]
    return run(cmd, 'export')


def stage_consistency(pairs_csv, out_json):
    return run([sys.executable, os.path.join(HERE, 'unit_consistency.py'),
                '--pairs', pairs_csv, '--out', out_json, '--annotate'], 'unit consistency')


def stage_roles(pairs_csv, tasks, out_json):
    return run([sys.executable, os.path.join(HERE, 'hypothesis_role_backfill.py'),
                '--pairs', pairs_csv, '--tasks', tasks, '--out', out_json], 'hypothesis roles')


# --------------------------------------------------------------------------- stages done here

def stage_dedup(rows, seen_path):
    """Stage 4. Within-batch and across-batch, by content.

    `seen_path` is a JSON index carried between batches. A pair already seen in an EARLIER batch
    is marked `dup_of_batch`; a repeat inside this batch is `dup_in_batch`. Both are FLAGGED, not
    dropped -- the 5% duplicate readings are deliberate and must stay countable.
    """
    seen = {}
    if os.path.exists(seen_path):
        seen = json.load(open(seen_path, encoding='utf-8'))
    first_here, n_in, n_across = {}, 0, 0
    for r in rows:
        basis, key = pair_identity(r)
        r['dedup_basis'] = basis
        r['pair_identity'] = key
        if key in seen:
            r['duplicate_status'] = 'dup_of_batch'
            r['duplicate_of'] = seen[key]
            n_across += 1
        elif key in first_here:
            r['duplicate_status'] = 'dup_in_batch'
            r['duplicate_of'] = first_here[key]
            n_in += 1
        else:
            r['duplicate_status'] = 'first'
            r['duplicate_of'] = ''
            first_here[key] = r.get('pair_uid', '')
    return dict(n_dup_in_batch=n_in, n_dup_of_earlier_batch=n_across,
                n_first=len(rows) - n_in - n_across,
                dedup_basis=dict(collections.Counter(r['dedup_basis'] for r in rows)),
                note=('structures were canonicalised with RDKit'
                      if _rdkit_ok() else
                      'RDKit unavailable: SMILES compared as written, so this is a LOWER bound'),
                index_after=len(set(list(seen) + list(first_here))))


def _rdkit_ok():
    try:
        import rdkit  # noqa: F401
        return True
    except Exception:
        return False


def stage_normalise(rows):
    """Stage 5. Outcome values and units, per OUTCOME, never per pair.

    A pair carrying one clean and one suspect outcome must not pass its suspect number to a
    consumer, so eligibility is decided on the outcome and the pair only inherits a summary.
    `outcome_kind` separates a two-ended COMPARISON from a one-ended OBSERVATION from a row with
    no value at all: conflating the first two silently invents deltas.
    """
    sys.path.insert(0, HERE)
    import outcome_semantics as OS
    out, stats = [], collections.Counter()
    for r in rows:
        sp = lambda f: (r.get(f) or '').split('||')
        eps, vb, va = sp('endpoints'), sp('values_before'), sp('values_after')
        un, uv = sp('units'), sp('units_verbatim')
        sus, vsu = sp('outcome_unit_suspect'), sp('outcome_value_suspect')
        n = max(len(eps), len(va), 1)
        clean_here = 0
        for i in range(n):
            g = lambda L: (L[i].strip() if i < len(L) else '')
            b, a = g(vb), g(va)
            us = g(sus).lower() in ('true', '1', 'yes')
            vs = g(vsu).lower() in ('true', '1', 'yes')
            kind = ('numerical_comparison' if (b and a) else
                    'single_endpoint_observation' if (b or a) else 'no_value_recorded')
            mb = OS.parse_value(b) if b else None
            ma = OS.parse_value(a) if a else None
            rec = dict(
                pair_uid=r.get('pair_uid'), paper_id=r.get('paper_id'), outcome_index=i,
                endpoint=g(eps), value_before=b, value_after=a,
                unit=g(un), unit_verbatim=g(uv),
                unit_suspect=int(us), value_suspect=int(vs), outcome_kind=kind,
                censored_before=int(bool(mb and mb.censor)), censored_after=int(bool(ma and ma.censor)),
                parse_failed=int((bool(b) and mb is None) or (bool(a) and ma is None)),
                outcome_eligible_quantitative=int(
                    kind == 'numerical_comparison' and not us and not vs),
                outcome_eligible_observation=int(
                    kind == 'single_endpoint_observation' and not us and not vs))
            if rec['outcome_eligible_quantitative']:
                clean_here += 1
            stats[kind] += 1
            stats['unit_suspect'] += int(us)
            stats['censored'] += int(rec['censored_before'] or rec['censored_after'])
            stats['parse_failed'] += rec['parse_failed']
            out.append(rec)
        r['n_outcomes_eligible'] = clean_here
    return out, dict(sorted(stats.items()))


def stage_change_quote(rows, tasks):
    """Stage 6b. Is `change_quote` a QUOTE, or prose the extractor wrote?

    37% of rows in the confirmation cohort hold a constructed table description -- "Table 2, rows
    30 and 38: vary substitution on the indole ring" -- in a field named `_quote`. Both audit
    panels found it independently. It is not fabrication: the descriptions are accurate and every
    one names its table. It is a field whose name promises provenance it does not carry, and a
    consumer treating it as evidence reads our own text back.

    The separator is the paper itself, not a proxy. An earlier version keyed off
    `pair_evidence == 'table_row'`, which looked perfect on 135 audited records and held for only
    89.2% of the full cohort: 290 genuine prose quotes cite a table, and 30 table_row rows hold a
    bare cell value that is neither quote nor description.
    """
    cache = {}

    def text(pid):
        if pid not in cache:
            f = os.path.join(tasks, '%s.json' % pid)
            d = json.load(open(f, encoding='utf-8')) if os.path.exists(f) else {}
            cache[pid] = (_n(d.get('paper_text', '')) + ' '
                          + _n(json.dumps(d.get('tables', []))))
        return cache[pid]

    n = collections.Counter()
    for r in rows:
        q = _n(r.get('change_quote'))
        if not q:
            r['change_quote_kind'] = 'absent'
        else:
            spans = [x.strip() for x in re.split(r'\.\.\.|\u2026', q) if len(x.strip()) >= 12] or [q]
            if all(x in text(r['paper_id']) for x in spans):
                r['change_quote_kind'] = 'verbatim'
            elif len(q) < 18:
                r['change_quote_kind'] = 'short_cell_value'
            else:
                r['change_quote_kind'] = 'constructed'
        r['change_quote_is_constructed'] = int(r['change_quote_kind'] == 'constructed')
        n[r['change_quote_kind']] += 1
    return dict(n)


def _n(s):
    return re.sub(r'\s+', ' ', re.sub(r'-\s+', '', s or '')).strip().lower()


def stage_filter(rows):
    """Stage 7. Use-flags and curated views. Nothing is removed."""
    i = lambda r, k: int(r.get(k) or 0)
    n = collections.Counter()
    for r in rows:
        res = bool(r.get('parent_smiles') and r.get('product_smiles'))
        syn = (r.get('relationship_type') or '') == 'synthetic_relationship'
        clean = i(r, 'n_outcomes_eligible') > 0
        hyp = bool((r.get('hypothesis_text') or '').strip())
        r['excl_structure_unresolved'] = int(not res)
        r['excl_synthetic_precursor'] = int(syn)
        r['excl_no_eligible_outcome'] = int(not clean)
        r['use_structural'] = int(res)
        r['use_quantitative'] = int(res and clean and not syn)
        r['use_design_reasoning'] = int(res and clean and not syn and hyp)
        # a record that contradicts itself about its own units cannot supply a number
        if i(r, 'unit_self_contradiction'):
            r['use_quantitative'] = 0
            r['use_design_reasoning'] = 0
            n['blocked_by_unit_contradiction'] += 1
        for k in ('use_structural', 'use_quantitative', 'use_design_reasoning'):
            n[k] += i(r, k)
    return dict(n)


def stage_provenance(rows, cohort, batch):
    """Stage 9. Where every row came from, so a defect can be traced to a session."""
    src = {}
    for f in glob.glob(os.path.join(cohort, 'workspaces/*/out/*__a.json')):
        pid = os.path.basename(f).split('__')[0]
        src[pid] = os.path.basename(os.path.dirname(os.path.dirname(f)))
    now = datetime.datetime.now().isoformat(timespec='seconds')
    for r in rows:
        r['batch'] = batch
        r['extractor_session'] = src.get(r.get('paper_id'), '')
        r['ingested_at'] = now
    return dict(sessions=len(set(src.values())), papers=len(src))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cohort', required=True, help='returned batch: workspaces/*/out/*__a.json')
    ap.add_argument('--tasks', required=True, help='the packets this batch was extracted from')
    ap.add_argument('--answer-key', required=True)
    ap.add_argument('--out', required=True, help='output directory for this batch')
    ap.add_argument('--batch', required=True, help='batch label, e.g. batch_1')
    ap.add_argument('--expect-papers', type=int)
    ap.add_argument('--dedup-index', default='data/v9_3_prod3000/DEDUP_INDEX.json')
    ap.add_argument('--max-papers-without-key', type=int, default=0,
                    help='declared budget for cohort papers whose every ChEMBL structure is '
                         'NULL; forwarded to export_review_package.py. Default 0 = error.')
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    log = {}

    print('[1-3] export + structures')
    stage_export(a.cohort, a.out, a.answer_key, a.expect_papers, a.max_papers_without_key)
    pairs_csv = os.path.join(a.out, 'v9_2_all_pairs.csv')
    rows = list(csv.DictReader(open(pairs_csv, encoding='utf-8')))
    log['n_pairs'] = len(rows)
    log['n_papers'] = len({r['paper_id'] for r in rows})
    print('      %d pairs over %d papers' % (len(rows), log['n_papers']))

    print('[6] consistency')
    stage_consistency(pairs_csv, os.path.join(a.out, 'unit_consistency.json'))
    rows = list(csv.DictReader(open(pairs_csv, encoding='utf-8')))

    print('[4] dedup')
    log['dedup'] = stage_dedup(rows, a.dedup_index)
    print('      first %(n_first)d | in-batch %(n_dup_in_batch)d | earlier-batch '
          '%(n_dup_of_earlier_batch)d' % log['dedup'])

    print('[5] normalise outcomes')
    outcomes, log['outcomes'] = stage_normalise(rows)
    print('      %d outcome rows | %s' % (len(outcomes), log['outcomes']))

    print('[6b] change_quote provenance')
    log['change_quote'] = stage_change_quote(rows, a.tasks)
    print('      %s' % log['change_quote'])

    print('[7] filter')
    log['filter'] = stage_filter(rows)
    print('      %s' % log['filter'])

    # Two different questions, two different columns. `outcome_eligible_quantitative` asks whether
    # the MEASUREMENT is sound: a two-ended comparison, no suspect unit, no suspect value.
    # `outcome_usable_quantitative` also asks whether the PAIR it sits on is usable -- structures
    # resolved, not a synthetic precursor, not self-contradicting about its units. The second is
    # what a modelling consumer wants; the first is what a curator auditing units wants. Reporting
    # only one of them conflates "this number is fine" with "this comparison is fine", and the
    # 977-row difference between them is exactly the measurements that are sound in themselves but
    # sit on a pair nothing can use.
    pq = {r.get('pair_uid'): int(r.get('use_quantitative') or 0) for r in rows}
    for o in outcomes:
        o['pair_use_quantitative'] = pq.get(o['pair_uid'], 0)
        o['outcome_usable_quantitative'] = int(
            o['outcome_eligible_quantitative'] and o['pair_use_quantitative'])
    log['outcomes']['eligible_measurement'] = sum(
        o['outcome_eligible_quantitative'] for o in outcomes)
    log['outcomes']['usable_on_a_usable_pair'] = sum(
        o['outcome_usable_quantitative'] for o in outcomes)
    print('      eligible measurements %d | of those on a usable pair %d'
          % (log['outcomes']['eligible_measurement'],
             log['outcomes']['usable_on_a_usable_pair']))

    print('[9] provenance')
    log['provenance'] = stage_provenance(rows, a.cohort, a.batch)

    with open(os.path.join(a.out, 'pairs.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.out, 'outcomes.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(outcomes[0].keys()))
        w.writeheader()
        w.writerows(outcomes)

    print('[8] hypothesis roles')
    stage_roles(os.path.join(a.out, 'pairs.csv'), a.tasks,
                os.path.join(a.out, 'hypothesis_roles.json'))

    # carry the dedup index forward
    seen = {}
    if os.path.exists(a.dedup_index):
        seen = json.load(open(a.dedup_index, encoding='utf-8'))
    for r in rows:
        seen.setdefault(r['pair_identity'], r.get('pair_uid', ''))
    os.makedirs(os.path.dirname(a.dedup_index) or '.', exist_ok=True)
    json.dump(seen, open(a.dedup_index, 'w', encoding='utf-8'))

    json.dump(log, open(os.path.join(a.out, 'INGEST_LOG.json'), 'w', encoding='utf-8'), indent=1)
    print()
    print('ingested %s -> %s' % (a.batch, a.out))


if __name__ == '__main__':
    main()
