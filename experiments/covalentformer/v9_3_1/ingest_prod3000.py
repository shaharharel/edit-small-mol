#!/usr/bin/env python3
"""Ingest the frozen 3,000-paper production cohort into linked tables.

The 3k campaign's raw submissions were never ingested: the largest pair table in the repo is
the older v9.2/repr100 corpus (32,238 pairs), and the results archive carries only operational
CSVs. Every denominator the evaluation suite is specified against (sections 2, 4, 7 and 9 of
CovalentFormer_evaluation_v2.md) keys off tables that do not yet exist.

This driver does not re-extract anything and does not modify the frozen cohort. It:

  1. stages the returned submissions into the layout ingest.py globs
     (``workspaces/<session>/out/<paper>__a.json``) using symlinks, so the originals under
     ``work/results/`` are never copied, rewritten or touched;
  2. stages the task packets out of the shipped ``dist/extractor_NNN.zip`` archives, which are
     the only place the 3k packets survive, into a read-only staging tree;
  3. runs ingest.py once per batch, in BATCHES.json order, so the cumulative dedup index
     accumulates in the same sequence the campaign ran in;
  4. runs export_tables.py over the ingested batches to produce the linked tables.

Both ``.meta.json`` sidecars (the 3k convention) and an ``extraction_meta`` key embedded inside a
submission (seen once in the Claude cohort) are left alone here; ingest.py reads submissions only.

Usage:
    python3 experiments/covalentformer/v9_3_1/ingest_prod3000.py \
        --prod3000 ~/Downloads/covalentformer_labelling_task/v93_prod3000 \
        --out data/v9_3_prod3000_ingest \
        [--batches batch_1 batch_2] [--stage-only] [--jobs 8]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
INGEST = os.path.join(HERE, 'ingest.py')
EXPORT = os.path.join(HERE, 'export_tables.py')


def log(msg: str) -> None:
    print(msg, flush=True)


def stage_submissions(prod: str, stage: str) -> dict:
    """Symlink returned submissions into the layout ingest.py expects.

    ingest.py globs ``<cohort>/workspaces/*/out/*__a.json``; the 3k cohort stores them as
    ``work/results/<session>/answers/<paper>.json``. Symlinks keep the frozen originals
    untouched and cost no disk.
    """
    src_root = os.path.join(prod, 'work', 'results')
    if not os.path.isdir(src_root):
        sys.exit(f'no returned submissions at {src_root}')
    n_sessions = n_subs = n_meta = 0
    for session in sorted(os.listdir(src_root)):
        answers = os.path.join(src_root, session, 'answers')
        if not os.path.isdir(answers):
            continue
        out_dir = os.path.join(stage, 'workspaces', session, 'out')
        os.makedirs(out_dir, exist_ok=True)
        n_sessions += 1
        for fn in sorted(os.listdir(answers)):
            if not fn.endswith('.json'):
                continue
            if fn.endswith('.meta.json'):
                n_meta += 1
                continue
            paper = fn[:-len('.json')]
            link = os.path.join(out_dir, f'{paper}__a.json')
            target = os.path.abspath(os.path.join(answers, fn))
            if os.path.islink(link) or os.path.exists(link):
                os.unlink(link)
            os.symlink(target, link)
            n_subs += 1
    return {'sessions': n_sessions, 'submissions': n_subs, 'meta_sidecars': n_meta}


def _extract_tasks(args) -> int:
    """Pull the tasks/ members out of one dist archive. Returns how many packets landed."""
    zip_path, tasks_dir = args
    n = 0
    try:
        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.namelist():
                if not member.startswith('tasks/') or not member.endswith('.json'):
                    continue
                name = os.path.basename(member)
                dest = os.path.join(tasks_dir, name)
                if os.path.exists(dest):          # duplicate papers ship in two archives
                    n += 1
                    continue
                with zf.open(member) as fh, open(dest, 'wb') as out:
                    out.write(fh.read())
                n += 1
    except zipfile.BadZipFile:
        log(f'  ! unreadable archive: {os.path.basename(zip_path)}')
    return n


def stage_tasks(prod: str, stage: str, jobs: int) -> dict:
    """Recover the task packets from the shipped extractor archives."""
    dist = os.path.join(prod, 'dist')
    tasks_dir = os.path.join(stage, 'tasks')
    os.makedirs(tasks_dir, exist_ok=True)
    zips = sorted(
        os.path.join(dist, f) for f in os.listdir(dist)
        if f.startswith('extractor_') and f.endswith('.zip')
    ) if os.path.isdir(dist) else []
    if not zips:
        sys.exit(f'no extractor archives under {dist}; the 3k packets survive nowhere else')
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(_extract_tasks, [(z, tasks_dir) for z in zips]))
    return {'archives': len(zips),
            'packets': len([f for f in os.listdir(tasks_dir) if f.endswith('.json')])}


def run_batches(prod: str, stage: str, out: str, answer_key: str,
                only: list[str] | None) -> dict:
    """Run ingest.py per batch in campaign order so the dedup index accumulates correctly."""
    batches = json.load(open(os.path.join(prod, 'BATCHES.json'), encoding='utf-8'))
    dedup = os.path.join(out, 'DEDUP_INDEX.json')
    results = {}
    for name in sorted(batches, key=lambda b: int(b.rsplit('_', 1)[-1])):
        if only and name not in only:
            continue
        spec = batches[name]
        batch_out = os.path.join(out, name)
        os.makedirs(batch_out, exist_ok=True)
        # Present only this batch's sessions to ingest.py.
        batch_cohort = os.path.join(stage, '_cohorts', name)
        os.makedirs(os.path.join(batch_cohort, 'workspaces'), exist_ok=True)
        for session in spec.get('sessions', []):
            src = os.path.join(stage, 'workspaces', session)
            dst = os.path.join(batch_cohort, 'workspaces', session)
            if os.path.isdir(src) and not os.path.exists(dst):
                os.symlink(os.path.abspath(src), dst)
        cmd = [sys.executable, '-I', INGEST,
               '--cohort', batch_cohort,
               '--tasks', os.path.join(stage, 'tasks'),
               '--answer-key', answer_key,
               '--out', batch_out,
               '--batch', name,
               '--dedup-index', dedup]
        log(f'=== {name}: {spec.get("n_sessions")} sessions, '
            f'{spec.get("n_readings")} readings ===')
        proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
        tail = (proc.stdout or '').strip().splitlines()[-12:]
        for line in tail:
            log('  ' + line)
        if proc.returncode != 0:
            log(f'  ! {name} FAILED rc={proc.returncode}')
            log('  ' + (proc.stderr or '').strip()[-1500:])
        results[name] = {'rc': proc.returncode, 'out': batch_out}
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--prod3000', required=True,
                    help='the frozen v93_prod3000 directory (read only; never modified)')
    ap.add_argument('--out', required=True, help='ingest output root')
    ap.add_argument('--stage', help='staging tree (default: <out>/_stage)')
    ap.add_argument('--answer-key',
                    default='data/v9_3_prod3000/ANSWER_KEY_DO_NOT_SHIP.json')
    ap.add_argument('--batches', nargs='*', help='only these batches (default: all, in order)')
    ap.add_argument('--stage-only', action='store_true',
                    help='stage submissions and packets, then stop')
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()

    prod = os.path.expanduser(a.prod3000)
    out = os.path.abspath(os.path.expanduser(a.out))
    stage = os.path.abspath(os.path.expanduser(a.stage or os.path.join(out, '_stage')))
    os.makedirs(stage, exist_ok=True)
    os.makedirs(out, exist_ok=True)

    log('staging returned submissions ...')
    subs = stage_submissions(prod, stage)
    log('  %(sessions)d sessions | %(submissions)d submissions | '
        '%(meta_sidecars)d meta sidecars left in place' % subs)

    log('recovering task packets from the shipped archives ...')
    tasks = stage_tasks(prod, stage, a.jobs)
    log('  %(archives)d archives | %(packets)d distinct packets' % tasks)

    manifest = {'prod3000': prod, 'stage': stage, 'out': out,
                'submissions': subs, 'tasks': tasks}
    json.dump(manifest, open(os.path.join(out, 'STAGE_MANIFEST.json'), 'w'), indent=1)

    if a.stage_only:
        log('staged only, as asked.')
        return

    key = a.answer_key if os.path.isabs(a.answer_key) else os.path.join(REPO, a.answer_key)
    if not os.path.exists(key):
        sys.exit(f'answer key not found: {key}')
    res = run_batches(prod, stage, out, key, a.batches)
    manifest['batches'] = res
    json.dump(manifest, open(os.path.join(out, 'STAGE_MANIFEST.json'), 'w'), indent=1)
    ok = sum(1 for v in res.values() if v['rc'] == 0)
    log(f'ingest finished: {ok}/{len(res)} batches clean -> {out}')


if __name__ == '__main__':
    main()
