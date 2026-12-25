#!/usr/bin/env python3
"""Ingest one returned production batch, immediately, and merge it into the growing dataset.

    python3 run_batch.py --cohort <returned batch> --tasks <packets> \
                         --answer-key <key> --batch batch_1 --root data/v9_3_production

Run it the moment a batch lands. Each batch is processed on its own and merged; nothing waits for
the full 3,000 papers, and a batch that fails to ingest leaves every earlier batch untouched.

LAYOUT

    <root>/batches/<batch>/            this batch alone: ingest output + tables + its submissions
    <root>/merged/                     every batch so far, as linked tables
    <root>/DEDUP_INDEX.json            structural identities seen, carried between batches
    <root>/BATCH_LOG.json              one entry per ingested batch

DEDUPLICATION: WHAT IS AND IS NOT A DUPLICATE

Deduplication is by STRUCTURE, never by label: two papers numbering different molecules `12` are
not a duplicate, and one molecule written two ways is not two transformations. The identity is the
canonical `parent_smiles >> product_smiles`.

Three things that look alike and are kept apart:

  * a DUPLICATE READING -- the same paper read twice, by design, 5% of the corpus. Marked
    `reading_role=duplicate`. It must never be merged into the primary record: it exists to be
    compared against it.
  * a REPEATED MEASUREMENT -- the same transformation measured on a different endpoint, in a
    different assay, or by a different paper. Legitimate, and kept: collapsing these would destroy
    the replication the dataset is for.
  * a REDUNDANT ROW -- the identical transformation from the identical reading. Flagged
    `dup_in_batch` / `dup_of_earlier_batch`.

Nothing is deleted for being a duplicate. Every row keeps `pair_identity`, `duplicate_status`,
`first_seen_batch` and `first_seen_pair_uid`, so a consumer can collapse on identity if they want
to and the provenance of what was collapsed survives.
"""
import argparse, collections, csv, datetime, glob, json, os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd, what):
    p = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(p.stdout[-3000:])
    if p.returncode != 0:
        sys.stderr.write(p.stderr[-3000:] + '\n')
        raise SystemExit('run_batch: %s failed (exit %d)' % (what, p.returncode))
    return p.stdout


def norm_smiles(s):
    if not s:
        return ''
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog('rdApp.*')
        m = Chem.MolFromSmiles(s)
        return Chem.MolToSmiles(m) if m else s
    except Exception:
        return s


def load(p):
    return list(csv.DictReader(open(p, encoding='utf-8'))) if os.path.exists(p) else []


def write(p, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


TABLES = ('readings', 'papers', 'episodes', 'hypotheses', 'pair_hypotheses',
          'pairs', 'outcomes')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cohort', required=True)
    ap.add_argument('--tasks', required=True)
    ap.add_argument('--answer-key', required=True)
    ap.add_argument('--batch', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--expect-papers', type=int)
    a = ap.parse_args()

    bdir = os.path.join(a.root, 'batches', a.batch)
    mdir = os.path.join(a.root, 'merged')
    os.makedirs(bdir, exist_ok=True)
    os.makedirs(mdir, exist_ok=True)
    idx_path = os.path.join(a.root, 'DEDUP_INDEX.json')

    print('=' * 72)
    print('batch %s' % a.batch)
    print('=' * 72)

    print('\n--- ingest (structures, units, eligibility) ---')
    cmd = [sys.executable, os.path.join(HERE, 'ingest.py'),
           '--cohort', a.cohort, '--tasks', a.tasks, '--answer-key', a.answer_key,
           '--out', os.path.join(bdir, 'ingest'), '--batch', a.batch,
           '--dedup-index', os.path.join(bdir, 'ingest_dedup.json')]
    if a.expect_papers:
        cmd += ['--expect-papers', str(a.expect_papers)]
    run(cmd, 'ingest')

    print('\n--- tables (from the original submissions) ---')
    run([sys.executable, os.path.join(HERE, 'build_tables.py'),
         '--cohort', a.cohort, '--ingested', os.path.join(bdir, 'ingest'),
         '--tasks', a.tasks, '--out', os.path.join(bdir, 'tables'),
         '--batch', a.batch], 'build_tables')

    print('\n--- preserve submissions verbatim ---')
    dst = os.path.join(bdir, 'submissions')
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(a.cohort, dst)
    n_sub = sum(len(f) for _, _, f in os.walk(dst))
    print('    %d file(s) copied' % n_sub)

    print('\n--- structural dedup across batches ---')
    seen = json.load(open(idx_path, encoding='utf-8')) if os.path.exists(idx_path) else {}
    pairs = load(os.path.join(bdir, 'tables', 'pairs.csv'))
    first_here, n_in, n_across, n_nostruct = {}, 0, 0, 0
    for r in pairs:
        ps, qs = r.get('parent_smiles'), r.get('product_smiles')
        if ps and qs:
            ident = '%s>>%s' % (norm_smiles(ps), norm_smiles(qs))
            r['dedup_basis'] = 'structure'
        else:
            # No structure: identity falls back to the paper's own labels, which cannot be
            # compared ACROSS papers. Marked, so nobody reads these as cross-paper duplicates.
            ident = '%s|%s>>%s' % (r['paper_id'], r['before_label'], r['after_label'])
            r['dedup_basis'] = 'label_within_paper_only'
            n_nostruct += 1
        r['pair_identity'] = ident
        if ident in seen:
            r['duplicate_status'] = 'dup_of_earlier_batch'
            r['first_seen_batch'] = seen[ident]['batch']
            r['first_seen_pair_uid'] = seen[ident]['pair_uid']
            n_across += 1
        elif ident in first_here:
            r['duplicate_status'] = 'dup_in_batch'
            r['first_seen_batch'] = a.batch
            r['first_seen_pair_uid'] = first_here[ident]
            n_in += 1
        else:
            r['duplicate_status'] = 'first'
            r['first_seen_batch'] = a.batch
            r['first_seen_pair_uid'] = r['pair_uid']
            first_here[ident] = r['pair_uid']
    for ident, pu in first_here.items():
        seen[ident] = dict(batch=a.batch, pair_uid=pu)
    json.dump(seen, open(idx_path, 'w', encoding='utf-8'))
    write(os.path.join(bdir, 'tables', 'pairs.csv'), pairs)
    print('    first %d | repeat in batch %d | repeat of earlier batch %d'
          % (len(first_here), n_in, n_across))
    print('    identity by structure %d | label-only (no structure) %d'
          % (len(pairs) - n_nostruct, n_nostruct))
    print('    index now holds %d distinct transformations' % len(seen))

    print('\n--- merge into the growing dataset ---')
    counts = {}
    for t in TABLES:
        src = load(os.path.join(bdir, 'tables', '%s.csv' % t))
        dstf = os.path.join(mdir, '%s.csv' % t)
        cur = load(dstf)
        key = dict(readings='reading_uid', papers='paper_id', episodes='episode_uid',
                   hypotheses='hypothesis_uid', pair_hypotheses='association_uid',
                   pairs='pair_uid', outcomes='outcome_uid')[t]
        have = {r[key] for r in cur}
        add = [r for r in src if r[key] not in have]
        # hypotheses are keyed on (paper, text), so the same hypothesis seen again in a later
        # batch must accumulate its counts rather than be dropped as already-present
        if t == 'hypotheses':
            by = {r['hypothesis_uid']: r for r in cur}
            for r in src:
                o = by.get(r['hypothesis_uid'])
                if o:
                    for f in ('n_episodes', 'n_pair_associations'):
                        o[f] = str(int(o.get(f) or 0) + int(r.get(f) or 0))
        write(dstf, cur + add)
        counts[t] = dict(added=len(add), total=len(cur) + len(add))
        print('    %-18s +%-6d -> %d' % (t, len(add), len(cur) + len(add)))

    print('\n--- assign reading roles across ALL batches ---')
    # A batch cannot know whether an earlier batch already holds a reading of the same paper, so
    # the provisional per-batch role is replaced here by a global one: for each paper, the
    # earliest reading (by ingestion order, then source path) is the primary record and every
    # later one is a duplicate reading. Done on the merged table so it stays correct however the
    # duplicated papers happen to fall across batches.
    rpath = os.path.join(mdir, 'readings.csv')
    rows = load(rpath)
    order = {b['batch']: i for i, b in enumerate(
        json.load(open(os.path.join(a.root, 'BATCH_LOG.json'), encoding='utf-8'))
        if os.path.exists(os.path.join(a.root, 'BATCH_LOG.json')) else [])}
    order.setdefault(a.batch, len(order))
    rows.sort(key=lambda r: (r['paper_id'], order.get(r.get('batch'), 99), r.get('source_file', '')))
    seen_paper, changed = set(), 0
    role_of = {}
    for r in rows:
        role = 'primary' if r['paper_id'] not in seen_paper else 'duplicate'
        seen_paper.add(r['paper_id'])
        if r.get('reading_role') != role:
            changed += 1
        r['reading_role'] = role
        r['reading_role_scope'] = 'global_across_batches'
        role_of[r['reading_uid']] = role
    write(rpath, rows)
    n_dup = sum(1 for r in rows if r['reading_role'] == 'duplicate')
    print('    %d reading(s) over %d paper(s): %d primary, %d duplicate (%d role(s) corrected)'
          % (len(rows), len(seen_paper), len(rows) - n_dup, n_dup, changed))
    for t in ('episodes', 'pairs', 'outcomes', 'pair_hypotheses'):
        f = os.path.join(mdir, '%s.csv' % t)
        rr = load(f)
        for r in rr:
            if r.get('reading_uid') in role_of:
                r['reading_role'] = role_of[r['reading_uid']]
        write(f, rr)

    log_path = os.path.join(a.root, 'BATCH_LOG.json')
    log = json.load(open(log_path, encoding='utf-8')) if os.path.exists(log_path) else []
    prim = [r for r in pairs if r.get('reading_role') == 'primary']
    log.append(dict(
        batch=a.batch, ingested_at=datetime.datetime.now().isoformat(timespec='seconds'),
        cohort=os.path.abspath(a.cohort), n_submission_files=n_sub,
        n_pairs=len(pairs), n_pairs_primary=len(prim),
        dedup=dict(first=len(first_here), dup_in_batch=n_in,
                   dup_of_earlier_batch=n_across, label_only_identity=n_nostruct),
        merged=counts))
    json.dump(log, open(log_path, 'w', encoding='utf-8'), indent=1)

    print('\n--- quality monitor ---')
    run([sys.executable, os.path.join(HERE, 'batch_monitor.py'),
         '--ingested', os.path.join(bdir, 'ingest'), '--cohort', a.cohort,
         '--batch', a.batch, '--out', os.path.join(bdir, 'QUALITY.json')], 'monitor')

    print('\nbatch %s ingested. merged dataset -> %s' % (a.batch, mdir))


if __name__ == '__main__':
    main()
