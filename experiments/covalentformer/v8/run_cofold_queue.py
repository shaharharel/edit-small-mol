"""Run a Boltz cofold queue on one machine. Resumable, one job at a time, writes as it goes.

DESIGN FOR PREEMPTION. These are SPOT A100s and tonight they were preempted once already, so the
script assumes it will be killed mid-run and restarted:

  * a job is SKIPPED if its output directory already holds a .cif, so a restart costs nothing
  * progress is appended to a log after each job, never buffered
  * one job per boltz invocation, so a kill loses at most one structure
  * jobs are attempted longest-first, because the long ones are the ones at risk of not finishing
    and a short job is cheap to pick up later

The queue is a JSONL of {mol_chembl, smiles, target_chembl, sequence, seq_len, n_pairs}; the output
directory name is CHEMBL<mol>__CHEMBL<target>, matching the naming the rest of the pipeline already
indexes complexes by.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import time


def load_failed(path):
    """Tags that failed before and will fail again. Skipped on restart.

    WHY THIS IS NEEDED. A job is skipped when its .cif exists -- but a FAILED job leaves no .cif,
    so every permanently-failing job was re-attempted after each preemption. The two failure modes
    seen are both deterministic: GPU OOM on proteins >=1980 aa, and RDKit ETKDGv3 being unable to
    embed caged morphinan ligands. Neither will succeed on a retry, and A's 23 failures cost about
    37 minutes of GPU per restart -- three restarts in five hours made that worth fixing.

    The ledger is kept rather than discarded: queue minus ledger is exactly the set to re-run on a
    larger card, so nothing is silently lost.
    """
    if not os.path.exists(path):
        return set()
    return {l.split()[0] for l in open(path) if l.strip()}


def record_failed(path, tag, seq_len, reason):
    with open(path, 'a') as fh:
        fh.write('%s %d %s\n' % (tag, seq_len, reason))


def already_done(outdir, tag):
    """A job counts as done only if a .cif actually exists -- not merely a directory."""
    pat = os.path.join(outdir, 'boltz_results_%s' % tag, '**', '*.cif')
    return bool(glob.glob(pat, recursive=True))


def write_yaml(path, seq, smiles, msa=None):
    """Boltz input. `msa` is a path to a cached per-target MSA csv, or None to fetch one."""
    with open(path, 'w') as fh:
        fh.write('version: 1\n')
        fh.write('sequences:\n')
        fh.write('  - protein:\n')
        fh.write('      id: A\n')
        fh.write('      sequence: %s\n' % seq)
        if msa:
            fh.write('      msa: %s\n' % msa)
        fh.write('  - ligand:\n')
        fh.write('      id: B\n')
        fh.write('      smiles: \'%s\'\n' % smiles)


def harvest_msa(outdir, tag, dest):
    """After a --use_msa_server run, copy the generated MSA into the per-target cache.

    THE WHOLE POINT OF THE CACHE. An MSA depends only on the protein, and 2,397 jobs share just
    725 distinct targets -- so fetching per job would make 2,397 calls to an external server for
    725 distinct answers, and rate limiting would dominate the wall clock. Harvesting the first
    one and reusing it cuts that by 70% and makes a restart after preemption nearly free.
    """
    if os.path.exists(dest):
        return True
    for pat in ('**/msa/*.csv', '**/processed/msa/*.csv', '**/*.a3m'):
        hits = glob.glob(os.path.join(outdir, 'boltz_results_%s' % tag, pat), recursive=True)
        if hits:
            src = max(hits, key=os.path.getsize)
            try:
                shutil.copyfile(src, dest)
                return True
            except Exception:
                return False
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--queue', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--log', required=True)
    ap.add_argument('--yaml-dir', default=None)
    ap.add_argument('--devices', default='1')
    ap.add_argument('--recycling', default='3')
    ap.add_argument('--sampling-steps', default='200')
    ap.add_argument('--failed-ledger', default=None,
                    help='file of tags that failed before; they are skipped on restart. Defaults '
                         'to <out>/failed.txt.')
    ap.add_argument('--msa-cache', required=True,
                    help='directory of per-target MSA csvs named CHEMBL<id>.csv. Hits are reused; '
                         'misses are fetched once with --use_msa_server and harvested into here.')
    ap.add_argument('--boltz-bin', default='boltz',
                    help='boltz executable. On these hosts the system python3 has boltz but NOT '
                         'rdkit, so the CLI dies with ModuleNotFoundError after ~25s -- a smoke '
                         'test caught that before 1,199 jobs failed identically. The quris env has '
                         'boltz, rdkit and a CUDA-visible torch, so pass its boltz here.')
    a = ap.parse_args()

    jobs = [json.loads(l) for l in open(a.queue) if l.strip()]
    ydir = a.yaml_dir or os.path.join(a.out, '_yaml')
    os.makedirs(ydir, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.msa_cache, exist_ok=True)

    # Run the jobs whose MSA we ALREADY have first: they need no external call, so a preemption
    # in the first minutes still leaves real structures behind. Within each group, longest first.
    def pri(j):
        return (0 if os.path.exists(os.path.join(a.msa_cache, '%s.csv' % j['target_chembl'])) else 1,
                -j['seq_len'])
    jobs.sort(key=pri)

    ledger = a.failed_ledger or os.path.join(a.out, 'failed.txt')
    known_bad = load_failed(ledger)
    done = skipped = failed = prefailed = 0
    for i, j in enumerate(jobs, 1):
        tag = '%s__%s' % (j['mol_chembl'], j['target_chembl'])
        if already_done(a.out, tag):
            skipped += 1
            continue
        if tag in known_bad:
            prefailed += 1
            continue
        cached = os.path.join(a.msa_cache, '%s.csv' % j['target_chembl'])
        use_cache = os.path.exists(cached)
        y = os.path.join(ydir, '%s.yaml' % tag)
        write_yaml(y, j['sequence'], j['smiles'], cached if use_cache else None)
        t0 = time.time()
        cmd = [a.boltz_bin, 'predict', y, '--out_dir', a.out, '--output_format', 'mmcif',
               '--devices', a.devices, '--recycling_steps', a.recycling,
               '--sampling_steps', a.sampling_steps, '--override']
        if not use_cache:
            cmd.append('--use_msa_server')
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
            ok = already_done(a.out, tag)
        except subprocess.TimeoutExpired:
            ok, r = False, None
        dt = time.time() - t0
        if ok:
            done += 1
            status = 'OK'
            if not use_cache and harvest_msa(a.out, tag, cached):
                status = 'OK+msa'
        else:
            failed += 1
            status = 'FAIL'
            why = 'oom' if j['seq_len'] >= 1900 else 'conformer_or_other'
            record_failed(ledger, tag, j['seq_len'], why)
        with open(a.log, 'a') as fh:
            fh.write('%s %-30s %-5s %5d aa  %6.1fs  (%d/%d done=%d skip=%d fail=%d)\n'
                     % (time.strftime('%H:%M:%S'), tag, status, j['seq_len'], dt,
                        i, len(jobs), done, skipped, failed))
            if not ok and r is not None:
                fh.write('    stderr tail: %s\n' % (r.stderr or '')[-300:].replace('\n', ' '))
    with open(a.log, 'a') as fh:
        fh.write('QUEUE COMPLETE  done=%d skipped=%d failed=%d prefailed=%d of %d\n'
                 % (done, skipped, failed, prefailed, len(jobs)))


if __name__ == '__main__':
    main()
