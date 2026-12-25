#!/usr/bin/env python3
"""Run the FROZEN checker over every CF-v93-Claude-2K submission, uniformly.

WHY, AND WHAT THIS REPLACES
---------------------------
build_tables.py takes checker status from a `timing_and_status.csv` whose columns the 3k run
produced operationally. The Claude cohort has no such file, and the two Claude-side records
that exist do not cover it:

  * FULL_CHECKER_SWEEP.json covers 1,673 readings (measured 2026-12-24), not all of them;
  * the `.meta.json` sidecars carry `first_attempt_passed` for 2,246 readings, and are the
    EXTRACTOR'S OWN report of its first attempt rather than a uniform re-check.

Mixing a partial sweep with self-reported sidecars would give the Claude cohort a checker
status whose meaning varies by row, against a GPT cohort whose status is uniform. That is
exactly the kind of asymmetry that invalidates the engine comparison, so this re-runs the one
frozen checker over every submission currently on disk and records the result per reading.

The checker is run as a SUBPROCESS, unmodified. Its logic lives inside `main()` and is not
factored into an importable function; refactoring the frozen checker to make it importable
would change the instrument while it is being used, so it is invoked exactly as an extractor
invokes it: `check_my_submission.py <submission.json> <task.json>`.

WHAT THE STATUS MEANS, AND WHAT IT DOES NOT
-------------------------------------------
A `passed` row means the frozen checker found 0 errors. It is NOT a certificate of scientific
validity -- the 3k run's own README says two blinded panels found genuine defects (wrong units,
wrong parents, non-matched pairs) INSIDE mechanically-clean rows, and the Claude cohort's
AUDIT_YIELD.json records 195 errors the frozen checker accepted. Warnings are recorded and
never block.

Output columns are the 3k run's `timing_and_status.csv` columns, so build_tables.py consumes
this file through its existing code path with no change.
"""
import argparse, collections, csv, glob, hashlib, json, os, re, subprocess, sys, datetime
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))

# WHICH CHECKER. All 475 workspaces ship a byte-identical checker
# (`workspaces/*/tools/check_my_submission.py`, md5 62a41d5810900daebff56f1fb8cefc63) and that is
# the instrument the Claude extractors were actually held to. The newer dev copy at
# v9_3_1/check_my_submission.py differs by 950 lines (it adds F-R20/F-R47 and imports
# outcome_semantics + identity_policy). Running the dev copy here scored 1,748 of 2,372 readings
# as failing, against FULL_CHECKER_SWEEP.json's 2 failures in 1,673 -- i.e. it measures a
# CONTRACT THE EXTRACTORS WERE NEVER GIVEN. `checker_status` is an operational record of what the
# cohort was held to, so the shipped checker is used and its md5 is recorded with the result.
DEF_CHECKER = ('data/v93_claude_cohort/workspaces/claude_000/tools/check_my_submission.py')

# The checker's verdict is a LINE it prints -- `0 error(s), 3 warning(s).` -- not its exit code
# and not a line prefix. Its per-finding lines begin `WARN` (four characters, not `WARNING`), so
# counting prefixes undercounts warnings to zero and tells you nothing about errors. Parse the
# verdict the contract specifies.
VERDICT = re.compile(r'(\d+)\s+error\(s\),\s*(\d+)\s+warning\(s\)')


def one(job):
    sub, task, ws, paper, checker = job
    try:
        p = subprocess.run([sys.executable, '-I', checker, sub] + ([task] if task else []),
                           capture_output=True, text=True, timeout=300)
        out = (p.stdout or '') + (p.stderr or '')
        m = None
        for ln in out.splitlines():
            mm = VERDICT.search(ln)
            if mm:
                m = mm                      # last verdict line wins
        if m is None:
            # No verdict printed at all: the checker crashed or refused the file. That is NOT
            # 'passed' and NOT 'has N errors'; it is its own state and is recorded as such.
            return dict(workspace=ws, paper=paper, rc=p.returncode, errors='', warnings='',
                        ok=False, no_verdict=True, timeout=False,
                        tail='\n'.join(out.strip().splitlines()[-6:])[:800])
        errs, warns = int(m.group(1)), int(m.group(2))
        return dict(workspace=ws, paper=paper, rc=p.returncode, errors=errs,
                    warnings=warns, ok=(errs == 0), no_verdict=False, timeout=False,
                    tail='\n'.join(out.strip().splitlines()[-4:])[:600])
    except subprocess.TimeoutExpired:
        return dict(workspace=ws, paper=paper, rc=None, errors='', warnings='', ok=False,
                    no_verdict=True, timeout=True, tail='TIMEOUT after 300s')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohort', default='data/v93_claude_cohort')
    ap.add_argument('--out-csv', default='data/v93_claude_cohort/timing_and_status.csv')
    ap.add_argument('--out-json', default='data/v93_claude_cohort/CHECKER_SWEEP_FULL.json')
    ap.add_argument('--batch', default='claude_1')
    ap.add_argument('--checker', default=DEF_CHECKER,
                    help='the checker the cohort was held to (default: the shipped one)')
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    checker = os.path.abspath(a.checker)
    cmd5 = hashlib.md5(open(checker, 'rb').read()).hexdigest()
    print('checker: %s (md5 %s)' % (checker, cmd5))

    jobs = []
    for sub in sorted(glob.glob(os.path.join(a.cohort, 'workspaces/*/answers/*.json'))):
        if sub.endswith('.meta.json'):
            continue
        ws = sub.split(os.sep)[-3]
        paper = os.path.basename(sub)[:-5]
        task = os.path.join(a.cohort, 'workspaces', ws, 'tasks', paper + '.json')
        if not os.path.exists(task):
            task = ''
        jobs.append((sub, task, ws, paper, checker))
    print('submissions to check: %d' % len(jobs))

    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        res = list(pool.map(one, jobs))

    # ---- the excluded readings, which never produced a submission to check ------
    excluded = {}
    sgp = os.path.join(a.cohort, 'SAFEGUARD_BLOCKED_PAPERS.json')
    if os.path.exists(sgp):
        for c in json.load(open(sgp, encoding='utf-8')).get('cases', []):
            excluded[(c.get('workspace'), c.get('doc_id'))] = 'safeguard_blocked'

    # ---- sidecar attempt counts, recorded BESIDE the uniform re-check -----------
    meta = {}
    for f in glob.glob(os.path.join(a.cohort, 'workspaces/*/answers/*.meta.json')):
        ws = f.split(os.sep)[-3]
        paper = os.path.basename(f)[:-len('.meta.json')]
        try:
            m = json.load(open(f, encoding='utf-8'))
        except Exception:
            continue
        meta[(ws, paper)] = m

    rows = []
    for r in sorted(res, key=lambda x: (x['workspace'], x['paper'])):
        k = (r['workspace'], r['paper'])
        m = meta.get(k, {})
        rows.append(dict(
            archive=r['workspace'], batch=a.batch, paper=r['paper'], position='',
            start='', end='', attempts=m.get('n_attempts', ''),
            first_pass=m.get('first_attempt_passed', ''),
            errors=r['errors'], warnings=r['warnings'],
            passed=bool(r['ok']),
            exhausted=bool(not r['ok'] and not r['no_verdict']),
            elapsed_seconds='', metadata=bool(m), session='', model='claude-opus-4-5',
            effort='', suspended_seconds='', active_seconds='', interruptions='[]',
            operator_interventions='[]', turns='', excluded=False, reason=''))
    for (ws, paper), why in sorted(excluded.items()):
        if any(x['archive'] == ws and x['paper'] == paper for x in rows):
            continue          # it was recovered and did produce a submission
        rows.append(dict(archive=ws, batch=a.batch, paper=paper, position='', start='', end='',
                         attempts='', first_pass='', errors='', warnings='', passed=False,
                         exhausted=False, elapsed_seconds='', metadata=False, session='',
                         model='claude-opus-4-5', effort='', suspended_seconds='',
                         active_seconds='', interruptions='[]', operator_interventions='[]',
                         turns='', excluded=True, reason=why))

    os.makedirs(os.path.dirname(a.out_csv) or '.', exist_ok=True)
    with open(a.out_csv, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    n_pass = sum(1 for r in rows if r['passed'])
    n_fail = sum(1 for r in rows if not r['passed'] and not r['excluded'])
    n_exc = sum(1 for r in rows if r['excluded'])
    summary = dict(
        swept_at=datetime.datetime.now().isoformat(timespec='seconds'),
        command='python experiments/covalentformer/v93_d5k/checker_sweep_claude.py',
        submissions_checked=len(res), rows_written=len(rows),
        passed=n_pass, failed_checker=n_fail, excluded_no_submission=n_exc,
        checker=checker, checker_md5=cmd5,
        timeouts=sum(1 for r in res if r['timeout']),
        no_verdict=sum(1 for r in res if r.get('no_verdict')),
        sidecars_found=len(meta),
        failures={'%s/%s' % (r['workspace'], r['paper']):
                  {'errors': r['errors'], 'rc': r['rc'], 'tail': r['tail']}
                  for r in res if not r['ok']},
        caveat=('passed == the frozen checker found 0 errors. It is NOT scientific validity: '
                'AUDIT_YIELD.json records 195 errors this checker accepted.'))
    json.dump(summary, open(a.out_json, 'w', encoding='utf-8'), indent=1)
    print('passed %d | failed %d | excluded (no submission) %d | no-verdict %d | timeouts %d'
          % (n_pass, n_fail, n_exc, summary['no_verdict'], summary['timeouts']))
    print('-> %s' % a.out_csv)
    print('-> %s' % a.out_json)


if __name__ == '__main__':
    main()
