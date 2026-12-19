#!/usr/bin/env python3
"""Normalise the v9.3 validation run's submissions into the layout the FROZEN
export_review_package.py expects (workspaces/*/out/<pid>__a.json).

Why this exists: the run writes out/<doc_id>.json, the frozen exporter globs
out/*__a.json. Editing the exporter would break its manifest hash
(7d... / export_review_package.py is part of the frozen artifact set), so we
adapt the DATA to the tool rather than the tool to the data.

Reads only; writes a new cohort directory. The duplicate readings are routed to
a separate cohort so a paper read twice cannot enter the primary cohort twice.
"""
import argparse, glob, hashlib, json, os, shutil, sys

def sha_dir(root):
    h = hashlib.sha256()
    for f in sorted(glob.glob(os.path.join(root, '**', '*.json'), recursive=True)):
        h.update(os.path.relpath(f, root).encode())
        h.update(open(f, 'rb').read())
    return h.hexdigest()[:16]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='data/v9_3_run')
    ap.add_argument('--out', default='data/v9_3_run_cohort')
    ap.add_argument('--dup-out', default='data/v9_3_run_cohort_dup')
    a = ap.parse_args()

    # A workspace can legitimately hold BOTH kinds for the same pid: that is my
    # dispatch defect (F-R7), where x03 drew doc_99275 as its primary AND as its
    # duplicate under the same packet name. A dict keyed (ws, pid) silently drops
    # one of the two and misroutes the survivor, so keep BOTH and disambiguate by
    # the OUTPUT filename -- a bare name is the primary reading, a dup__ prefix is
    # the duplicate attempt.
    assign = {}
    for f in glob.glob(os.path.join(a.run, 'workspaces/*/ASSIGNMENT.json')):
        ws = os.path.basename(os.path.dirname(f))
        for t in json.load(open(f)):
            pid = os.path.basename(t['packet']).replace('.json', '')
            assign.setdefault((ws, pid), []).append(t)

    n = {'primary': 0, 'duplicate': 0, 'skipped_retired': 0}
    manifest = {'primary': [], 'duplicate': []}
    for d in (a.out, a.dup_out):
        os.makedirs(os.path.join(d, 'workspaces', 'run', 'out'), exist_ok=True)

    for f in sorted(glob.glob(os.path.join(a.run, 'workspaces/*/out/*.json'))):
        if f.endswith('.meta.json') or 'NOT_INDEPENDENT' in f:
            n['skipped_retired'] += 1
            continue
        ws = f.split('/')[-3]
        base = os.path.basename(f).replace('.json', '')
        pid = base.replace('dup__', '')          # x00 wrote dup__doc_36181.json
        cands = assign.get((ws, base)) or assign.get((ws, pid)) or []
        if len(cands) > 1:
            want_dup = base.startswith('dup__')
            picked = [c for c in cands if (c['kind'] == 'duplicate') == want_dup]
            t = picked[0] if picked else cands[0]
            print('  AMBIGUOUS assignment ws=%s pid=%s (%s); resolved by filename -> %s'
                  % (ws, pid, '/'.join(c['kind'] for c in cands), t['kind']), file=sys.stderr)
        else:
            t = cands[0] if cands else {}
        kind = t.get('kind', 'unknown')
        dest_root = a.dup_out if kind == 'duplicate' else a.out
        key = 'duplicate' if kind == 'duplicate' else 'primary'
        # a duplicate must not collide with the primary reading of the same paper
        name = '%s__%s__a.json' % (pid, ws) if key == 'duplicate' else '%s__a.json' % pid
        dest = os.path.join(dest_root, 'workspaces', 'run', 'out', name)
        if os.path.exists(dest):
            print('  COLLISION, not overwriting: %s' % dest, file=sys.stderr)
            continue
        shutil.copy2(f, dest)
        mf = f.replace('.json', '.meta.json')
        if os.path.exists(mf):
            shutil.copy2(mf, dest.replace('__a.json', '__a.meta.json'))
        n[key] += 1
        manifest[key].append({'pid': pid, 'workspace': ws, 'kind': kind,
                              'src': f, 'as': name})

    for root, key in ((a.out, 'primary'), (a.dup_out, 'duplicate')):
        json.dump({'n': len(manifest[key]), 'records': manifest[key]},
                  open(os.path.join(root, 'SAMPLE.json'), 'w'), indent=1)

    print('primary cohort   : %-32s %3d records  sha %s' % (a.out, n['primary'], sha_dir(a.out)))
    print('duplicate cohort : %-32s %3d records  sha %s' % (a.dup_out, n['duplicate'], sha_dir(a.dup_out)))
    print('retired/meta skipped:', n['skipped_retired'])
    if n['primary'] != 100:
        print('WARNING: primary cohort is %d, expected 100 (50 existing + 50 fresh)' % n['primary'],
              file=sys.stderr)

if __name__ == '__main__':
    main()
