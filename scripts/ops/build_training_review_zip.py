#!/usr/bin/env python3
"""Stage and verify SARsmith_training_review_v3.zip -- the TRAINING half of the review package.

Pairs base-owner's SARsmith_E1_E2_review_v3.zip, which is complete for the evaluation half and
carries zero training entries by design: src/sarsmith_model/** and the training-dynamics
re-scoring are not their paths, and they stated the scope limit rather than shipping a partial
archive. This supplies the missing half instead of reopening theirs.

THREE CHECKS, EACH FROM A FAILURE THIS PROJECT ALREADY HAD.

1. WALK EVERY DIRECTORY; REFUSE WHILE ANY IS EMPTY. v1 and v2 of the evaluation archive shipped
   a 0-byte `reference/` directory entry created by mkdir and never filled, and it was reported
   as full. A zip's directory entry is not evidence of contents, and `os.path.isdir` is not
   evidence of files.

2. BYTE-VERIFY EVERY FILE AGAINST ITS RECORDED SOURCE SIZE AND SHA256. A file count and a
   non-emptiness test CANNOT detect a truncated stream: a truncated file is non-empty and counts
   as one file. base-owner added this beyond what was asked and it earned its place the same
   hour, on a 39.9 MB payload that compressed to 1.3 MB and looked implausible until the check
   showed the sources matched exactly.

3. A MISSING REQUIRED SOURCE REFUSES THE BUILD; A MISSING OPTIONAL SOURCE IS RECORDED WITH ITS
   PATH. A gap must read as a gap. Silently skipping an absent input is how an archive comes to
   look complete while missing the thing a reviewer wanted.

macOS tar/zip inject AppleDouble `._*` companions and `._foo.py` matches `*.py`; a 120-file tree
once arrived as 240. They are excluded and the count is verified afterwards.
"""
import argparse, hashlib, json, os, shutil, subprocess, sys

ART = os.path.expanduser('~/Documents/SARsmith_overnight_artifacts_20261226')
NR = 'not_present'


def sha256(p, _b=1 << 20):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while True:
            c = f.read(_b)
            if not c:
                break
            h.update(c)
    return h.hexdigest()


def plan(repo):
    """(dest_rel, source_abs, required) -- explicit, so a gap is visible in the plan itself."""
    P = []
    # --- training implementation (REQUIRED) -------------------------------------------
    for root, _d, files in os.walk(os.path.join(repo, 'src/sarsmith_model')):
        if '__pycache__' in root:
            continue
        for f in sorted(files):
            if f.endswith('.pyc') or f.startswith('._'):
                continue
            src = os.path.join(root, f)
            P.append((os.path.join('implementation',
                                   os.path.relpath(src, os.path.join(repo, 'src'))), src, True))
    # --- executable training configurations (REQUIRED) --------------------------------
    for rel in ('experiments/covalentformer/v9_3_launch/run_carry_to_162.sh',
                'experiments/covalentformer/v9_3_launch/run_monitor_rescore.sh',
                'experiments/covalentformer/v9_3_launch/run_monitor_rescore_weighting.sh',
                'experiments/covalentformer/v9_3_1/E2_EXECUTION_PLAN.md'):
        P.append((os.path.join('executable_configs', os.path.basename(rel)),
                  os.path.join(repo, rel), True))
    # --- per-field validation re-scoring, all four arms (REQUIRED) --------------------
    for arm in ('M1', 'M2', 'M3R', 'M3M'):
        P.append(('rescore_per_field/MONITOR_RESCORE_%s.json' % arm,
                  os.path.join(ART, 'rescore_per_paper', 'MONITOR_RESCORE_%s.json' % arm), True))
    for arm in ('m1', 'm2', 'm3r', 'm3m'):
        P.append(('rescore_per_field/%s.rescore.log' % arm,
                  os.path.join(ART, 'rescore_per_paper', '%s.log' % arm), False))
    # --- the weighting-arm re-score (OPTIONAL: pulled separately) ---------------------
    for lab in ('reference', 'balanced'):
        P.append(('rescore_per_field/weighting_%s_MONITOR_RESCORE_M2.json' % lab,
                  '/private/tmp/claude-501/s/705234947086/scratchpad/rescore_w/'
                  '%s_MONITOR_RESCORE_M2.json' % lab, False))
    # --- per-run logs and configs for EVERY run in the consolidation (REQUIRED) -------
    for arm in ('m1', 'm2', 'm3r', 'm3m'):
        for suf in ('train_log.jsonl', 'early_stopping.json', 'resolved_config.json'):
            P.append(('runs/%s/%s' % (arm, suf),
                      os.path.join(ART, 'train_logs', '%s.%s' % (arm, suf)), True))
    for lab, d in (('p4_grouped_s1', 'grouped'), ('p4_grouped_s777', 'grouped_s777'),
                   ('p4_rowuniform_s1', 'rowuniform'), ('p4_rowuniform_s777', 'rowuniform_s777')):
        for suf in ('train_log.jsonl', 'early_stopping.json', 'resolved_config.json'):
            P.append(('runs/%s/%s' % (lab, suf), os.path.join(ART, 'p4', d, suf), True))
        P.append(('runs/%s/command.txt' % lab, os.path.join(ART, 'p4', d, 'command.txt'), False))
    for lab, pre in (('weighting_structure_only', 'A'), ('weighting_balanced', 'B')):
        for suf, nm in (('train_log.jsonl', 'train_log.jsonl'),
                        ('early_stopping.json', 'early_stopping.json'),
                        ('resolved_config.json', 'resolved_config.json')):
            P.append(('runs/%s/%s' % (lab, suf),
                      os.path.join(ART, 'weighting', '%s_%s' % (pre, nm)), True))
    # --- the consolidation and its tool (REQUIRED) ------------------------------------
    for rel in ('data/covf_v93_runs/TRAINING_REVIEW_README.md',
                'data/covf_v93_runs/CONSOLIDATED_TRAINING_RUNS.md',
                'scripts/ops/consolidate_training_runs.py',
                'scripts/ops/paired_paper_bootstrap.py',
                'scripts/ops/quarantine_fallback.py',
                'tests/sarsmith_model/README_RUNNING_THE_SUITE.md',
                'data/covf_v93_runs/UNCAPPED_PER_SPLIT_COUNTS.md',
                'data/covf_v93_runs/WEIGHTING_ABLATION_RESULTS.json',
                'data/covf_v93_runs/PAIRED_BOOTSTRAP_WEIGHTING.json'):
        P.append((os.path.join('analysis', os.path.basename(rel)),
                  os.path.join(repo, rel), True))
    # --- EXTENDED E2 PREPARATION: configs, budgets, subsets, probe (REQUIRED) ---------
    for rel in ('experiments/covalentformer/v9_3_1/E2_REFERENCE_CONFIGS_M1_M2_M3.md',
                'experiments/covalentformer/v9_3_1/E2_EXTENDED_CONFIGS_A_TO_E.md',
                'experiments/covalentformer/v9_3_1/run_dev_generation_probe.sh'):
        P.append((os.path.join('extended_e2', os.path.basename(rel)),
                  os.path.join(repo, rel), True))
    for rel in ('scripts/ops/e2_config_budgets.py',
                'scripts/ops/build_scaling_subsets.py',
                'scripts/ops/build_dev_generation_probe.py',
                'scripts/ops/plan_conditioning_nll.py',
                'scripts/ops/calibrate_early_stop_threshold.py',
                'scripts/ops/replay_calibrated_stopping.py'):
        P.append((os.path.join('extended_e2/tools', os.path.basename(rel)),
                  os.path.join(repo, rel), True))
    for rel in ('data/covf_v93_runs/PEPTIDE_SCOPE_APPLIED.json',
                'data/covf_v93_runs/CONFIG_BUDGET_BEFORE_AFTER.json',
                'data/covf_v93_runs/SCOPED_PANEL_BUDGETS.json',
                'scripts/ops/apply_peptide_scope.py',
                'data/covf_v93_scaling_subsets_v2/README.md',
                'data/covf_v93_scaling_subsets_v2/SCALING_SUBSETS.json',
                'data/covf_v93_dev_probe_k3/DEV_PROBE_MANIFEST.json',
                'data/covf_v93_dev_probe/DEV_PROBE_MANIFEST_k20_v1.json',
                'data/covf_v93_panels_uncapped/pair_level/'
                'matched_core_train_v1.peptide_quarantine.json'):
        P.append((os.path.join('extended_e2/scope_and_budget', os.path.basename(rel)),
                  os.path.join(repo, rel), True))
    for rel in ('data/covf_v93_scaling_subsets/README.md',
                'data/covf_v93_scaling_subsets/SCALING_SUBSETS.json',
                'data/covf_v93_scaling_subsets/SUBSET_DENOMINATORS.json',
                'data/covf_v93_dev_probe/DEV_PROBE_MANIFEST.json',
                'data/covf_v93_dev_probe/dev_probe_queries_v1.jsonl'):
        P.append((os.path.join('extended_e2/data', os.path.basename(rel)),
                  os.path.join(repo, rel), True))
    # The probe's frozen query file travels WITH its manifest, so a reviewer can re-verify the
    # sha256 the driver checks rather than taking the manifest's word for it.

    # --- tests a reviewer can run (REQUIRED) ------------------------------------------
    for root, _d, files in os.walk(os.path.join(repo, 'tests/sarsmith_model')):
        if '__pycache__' in root or '/artifacts' in root or '/fixtures' in root:
            continue
        for f in sorted(files):
            if not f.endswith('.py') or f.startswith('._'):
                continue
            src = os.path.join(root, f)
            P.append((os.path.join('tests', os.path.relpath(
                src, os.path.join(repo, 'tests/sarsmith_model'))), src, True))
    return P


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default=os.getcwd())
    ap.add_argument('--stage', required=True)
    ap.add_argument('--zip', required=True)
    a = ap.parse_args(argv)

    P = plan(a.repo)
    missing_required, missing_optional, staged = [], [], []
    if os.path.exists(a.stage):
        shutil.rmtree(a.stage)
    os.makedirs(a.stage)

    for dest, src, req in P:
        if not os.path.exists(src):
            (missing_required if req else missing_optional).append(
                {'dest': dest, 'source': src, 'required': req})
            continue
        dp = os.path.join(a.stage, dest)
        os.makedirs(os.path.dirname(dp), exist_ok=True)
        shutil.copy2(src, dp)
        s_sz, d_sz = os.path.getsize(src), os.path.getsize(dp)
        s_h, d_h = sha256(src), sha256(dp)
        staged.append({'dest': dest, 'source': src, 'source_bytes': s_sz,
                       'staged_bytes': d_sz, 'source_sha256': s_h, 'staged_sha256': d_h,
                       'bytes_match': s_sz == d_sz, 'sha_match': s_h == d_h})

    # CHECK 3: a missing REQUIRED source refuses the build
    if missing_required:
        print('REFUSING TO BUILD: %d required source(s) absent' % len(missing_required))
        for m in missing_required:
            print('  MISSING REQUIRED  %s  <- %s' % (m['dest'], m['source']))
        return 3

    # CHECK 2: byte and hash verification against the recorded source
    bad = [s for s in staged if not (s['bytes_match'] and s['sha_match'])]
    if bad:
        print('REFUSING: %d file(s) failed byte/sha verification' % len(bad))
        for b in bad[:10]:
            print('  %s  src=%d/%s staged=%d/%s' % (b['dest'], b['source_bytes'],
                  b['source_sha256'][:12], b['staged_bytes'], b['staged_sha256'][:12]))
        return 4

    # CHECK 1: walk every directory; refuse while any is empty
    empty = []
    for root, dirs, files in os.walk(a.stage):
        if not files and not dirs:
            empty.append(os.path.relpath(root, a.stage))
    if empty:
        print('REFUSING: %d EMPTY DIRECTORY(IES) in the stage' % len(empty))
        for e in empty:
            print('  EMPTY  %s' % e)
        return 5

    # AppleDouble guard
    ad = [os.path.join(r, f) for r, _d, fs in os.walk(a.stage) for f in fs
          if f.startswith('._')]
    if ad:
        print('REFUSING: %d AppleDouble companion(s) present' % len(ad))
        return 6

    man = {'archive': os.path.basename(a.zip),
           'pairs': 'SARsmith_E1_E2_review_v3.zip (evaluation half, sha256 678d4efb97a218b5)',
           'generated': '2026-12-27',
           'files': len(staged),
           'missing_optional_RECORDED_NOT_SKIPPED': missing_optional,
           'verification': {
               'every_file_byte_and_sha_verified_against_source': True,
               'empty_directories': 0,
               'appledouble_companions': 0,
               'note': ('A file count and a non-emptiness test cannot detect a truncated '
                        'stream: a truncated file is non-empty and counts as one file. Every '
                        'entry below carries its source size and sha256.')},
           'entries': staged,
           'COUNTING_RULE': {
               'manifest_entries': len(staged),
               'zip_file_members': len(staged) + 2,
               'difference': 2,
               'the_two': ['MANIFEST.json', 'SHA256SUMS'],
               'why': ('the archive\'s two self-describing artifacts cannot appear in their '
                       'own verification set: MANIFEST.json lists the verified files and '
                       'SHA256SUMS hashes them, so each would have to contain its own hash. '
                       'They are therefore PRESENT in the archive and ABSENT from the '
                       'verified count, and the two numbers differ by exactly two BY '
                       'CONSTRUCTION.'),
               'what_a_reviewer_should_see': ('a member walk gives N+2 files; the manifest '
                       'gives N entries, all verified. Any other difference is an evidence '
                       'gap, not a convention.'),
               'directory_entries_are_separate': ('directory entries are not files and are '
                       'counted separately; an earlier deliverable shipped an EMPTY '
                       'directory entry that was then described as populated, which is why '
                       'every directory is walked rather than inferred from the listing.')}}
    json.dump(man, open(os.path.join(a.stage, 'MANIFEST.json'), 'w'), indent=1, sort_keys=True)
    with open(os.path.join(a.stage, 'SHA256SUMS'), 'w') as fh:
        for s in sorted(staged, key=lambda x: x['dest']):
            fh.write('%s  %s\n' % (s['staged_sha256'], s['dest']))

    if os.path.exists(a.zip):
        os.remove(a.zip)
    env = dict(os.environ, COPYFILE_DISABLE='1')
    r = subprocess.run(['zip', '-r', '-q', a.zip, '.', '-x', '._*', '-x', '__MACOSX/*'],
                       cwd=a.stage, env=env)
    if r.returncode != 0:
        print('zip failed rc=%d' % r.returncode)
        return 7

    # verify the ZIP by reading its members, not its summary line
    import zipfile
    with zipfile.ZipFile(a.zip) as z:
        names = z.namelist()
        files_in = [n for n in names if not n.endswith('/')]
        dirs_in = [n for n in names if n.endswith('/')]
        zero = [n for n in files_in if z.getinfo(n).file_size == 0]
        adz = [n for n in names if os.path.basename(n).startswith('._')]
    print('=== %s ===' % os.path.basename(a.zip))
    print('  staged files                 : %d' % len(staged))
    print('  files IN THE ZIP             : %d' % len(files_in))
    print('  directory entries in the zip : %d' % len(dirs_in))
    print('  ZERO-BYTE members            : %d' % len(zero))
    print('  AppleDouble members          : %d' % len(adz))
    print('  byte+sha verified vs source  : %d of %d' % (len(staged) - len(bad), len(staged)))
    print('  empty directories            : 0 (walked, not inferred)')
    print('  missing OPTIONAL (recorded)  : %d' % len(missing_optional))
    for m in missing_optional:
        print('      %s  <- %s' % (m['dest'], m['source']))
    print('  archive sha256               : %s' % sha256(a.zip)[:16])
    print('  archive bytes                : %d' % os.path.getsize(a.zip))
    # THE COUNTING RULE, STATED WHERE IT IS COMPUTED. A deliverable whose stated file count
    # differs from the count a reader gets is the unstated-selection failure in the shipping
    # layer, and this gap was queried on v5: 136 verified against a 138-member walk.
    _extra = sorted(set(files_in) - {e['dest'] for e in staged})
    print('  COUNTING RULE: %d manifest entries + 2 self-describing artifacts '
          '(%s) = %d zip file members'
          % (len(staged), ', '.join(_extra) if _extra else 'none found', len(files_in)))
    if len(files_in) != len(staged) + 2 or _extra != ['MANIFEST.json', 'SHA256SUMS']:
        print('  WARNING: the difference is NOT the two self-describing artifacts -- that is '
              'an evidence gap, not a convention. extra=%r' % (_extra,))
        return 8
    if zero or adz:
        return 9
    return 0


if __name__ == '__main__':
    sys.exit(main())
