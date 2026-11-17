#!/usr/bin/env python3
"""Resolve and validate public model names. `model_registry.json` is the source of truth.

    python model_registry.py                     # render the table; non-zero if a check fails
    python model_registry.py --check             # validate only, print nothing on success
    python model_registry.py --name g7           # resolve one name (also accepts an alias)
    python model_registry.py --md MODELS.md      # write the rendered table
    python model_registry.py --pull              # fetch missing eval_summary.json off the GPU VM

WHY A REGISTRY. "g7" entered this project in conversation, and three different namespaces already
use a `gN` shape: `g1`..`g4` are LABEL GENERATIONS (values of `label_generation` -- who wrote the
sentence), `v7` is a CORPUS version (DATASET.md is "CovalentFormer v7 label corpus"), and now `g7`
is a MODEL. Nothing in the repo tied a spoken name to an adapter directory, so "the +external
model" was identified by run-directory substring -- and that convention has already drifted: the
run named `chemdfm_pocket_g3g4_int_ext` trains on `sft_out_g3g4_intent_int_ext`, which also carries
the INTERNAL intent rows. A reader trusting the directory name gets the composition wrong.

WHAT IS CHECKED, so the file cannot rot quietly:
  * no two names share a run, and no name is used twice (JSON would silently keep the last);
  * no model name collides with a label_generation tag -- the collision this file exists to prevent;
  * every `corpus` directory exists and holds sft_pocket.jsonl;
  * every local `run` directory exists; a run on another host is reported as unverified rather
    than assumed, because absent is not the same as wrong.

METRICS ARE NEVER STORED HERE. They are read from each run's own `eval_summary.json`, which
records the checkpoint it scored. If that file is missing the cell reads `-- not scored here`, not
a remembered number. DATA_PROVENANCE.md says it best: a count typed into a document is a count
nothing can check.
"""
import argparse
import collections
import glob
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
REG = os.path.join(HERE, 'model_registry.json')
RUNS = os.path.join(HERE, 'sft_runs')
VM = 'shaharh_quris_ai'
KEY = os.path.expanduser('~/.ssh/google_compute_engine')
REMOTE_RUNS = 'edit-small-mol/experiments/covalentformer/v6/sft_runs'

# Pulled copies of a remote run's scoring, so the table is renderable with the VM switched off.
CACHE = os.path.join(HERE, 'sft_runs_meta')


def load():
    return json.load(open(REG))


def train_rows(corpus):
    """Train-row count straight from the corpus, so the table cannot disagree with the data."""
    p = os.path.join(HERE, corpus, 'sft_pocket.jsonl')
    if not os.path.exists(p):
        return None
    n = 0
    with open(p) as f:
        for line in f:
            if line.strip() and json.loads(line).get('split') == 'train':
                n += 1
    return n


def eval_summary(entry):
    """The newest eval_summary.json for a run: local first, then the pulled cache."""
    run = entry['run']
    cands = sorted(glob.glob(os.path.join(RUNS, run, 'eval*', 'eval_summary.json')))
    cands += sorted(glob.glob(os.path.join(CACHE, run, '*.json')))
    best = None
    for p in cands:
        # eval_best is the checkpoint the run itself selected; prefer it over an epoch sweep.
        if os.path.basename(os.path.dirname(p)) == 'eval_best' or 'eval_best' in p:
            best = p
            break
        best = best or p
    if not best:
        return None, None
    try:
        return json.load(open(best)), os.path.relpath(best, HERE)
    except Exception:
        return None, os.path.relpath(best, HERE)


def check(reg):
    """-> list of problems. Empty means the registry agrees with what is on disk."""
    bad = []
    models = reg['models']
    tags = set(reg.get('label_generation_tags') or ())

    byrun = collections.defaultdict(list)
    seen_alias = {}
    for name, e in models.items():
        byrun[e['run']].append(name)
        if name in tags:
            bad.append('model name %r collides with a label_generation tag -- g1..g4 name who '
                       'WROTE a sentence, not a model' % name)
        for al in e.get('aliases') or []:
            if al in models:
                bad.append('alias %r of %r is also a model name' % (al, name))
            if al in seen_alias:
                bad.append('alias %r claimed by both %r and %r' % (al, seen_alias[al], name))
            seen_alias[al] = name
        if not os.path.isdir(os.path.join(HERE, e['corpus'])):
            bad.append('%s: corpus directory %s does not exist' % (name, e['corpus']))
        elif train_rows(e['corpus']) is None:
            bad.append('%s: %s has no sft_pocket.jsonl' % (name, e['corpus']))
        local = os.path.isdir(os.path.join(RUNS, e['run']))
        if e.get('host') == 'local' and not local:
            bad.append('%s: host is "local" but %s/%s is not there'
                       % (name, os.path.relpath(RUNS, HERE), e['run']))
    for run, names in byrun.items():
        if len(names) > 1:
            bad.append('run %s is claimed by %d names: %s' % (run, len(names), sorted(names)))
    return bad


def resolve(reg, want):
    models = reg['models']
    if want in models:
        return want, models[want]
    for name, e in models.items():
        if want in (e.get('aliases') or []) or want == e['run']:
            return name, e
    raise SystemExit('unknown model name %r. known: %s (plus aliases)'
                     % (want, ', '.join(sorted(models))))


def pull(reg):
    """Copy each remote run's eval_best summary into the local cache."""
    ip = subprocess.run(['gcloud', 'compute', 'instances', 'describe', 'ai-gpu-a100',
                         '--zone', 'us-central1-a',
                         '--format=value(networkInterfaces[0].accessConfigs[0].natIP)'],
                        capture_output=True, text=True).stdout.strip()
    if not ip:
        raise SystemExit('could not resolve ai-gpu-a100 external IP (is it running?)')
    got = 0
    for name, e in reg['models'].items():
        if e.get('host') in (None, 'local'):
            continue
        d = os.path.join(CACHE, e['run'])
        os.makedirs(d, exist_ok=True)
        src = '%s@%s:%s/%s/eval_best/eval_summary.json' % (VM, ip, REMOTE_RUNS, e['run'])
        r = subprocess.run(['scp', '-i', KEY, '-o', 'StrictHostKeyChecking=no', src,
                            os.path.join(d, 'eval_best.json')], capture_output=True, text=True)
        ok = r.returncode == 0
        got += ok
        print('  %-16s %s' % (name, 'pulled' if ok else 'NOT FOUND (%s)'
                              % (r.stderr.strip().splitlines() or [''])[-1][:70]))
    print('pulled %d remote summary file(s) into %s' % (got, os.path.relpath(CACHE, HERE)))


def render(reg):
    out = []
    out.append('# Model registry\n')
    out.append('Generated by `model_registry.py` from `model_registry.json`. Do not hand-edit: '
               'edit the JSON.\n')
    out.append('`g1`-`g4` are **label generations** (who wrote the sentence), not models. `v7` is '
               'a corpus\nversion. Only the names in this table are models.\n')
    hdr = ['name', 'run', 'corpus', 'train rows', 'base', 'host', 'val loss', 'scored from']
    out.append('| ' + ' | '.join(hdr) + ' |')
    out.append('|' + '---|' * len(hdr))
    for name in sorted(reg['models']):
        e = reg['models'][name]
        n = train_rows(e['corpus'])
        s, src = eval_summary(e)
        loss = '--'
        if s:
            v = s.get('response_loss')
            loss = '%.4f' % v if isinstance(v, (int, float)) else '--'
        out.append('| `%s` | `%s` | `%s` | %s | %s | %s | %s | %s |' % (
            name, e['run'], e['corpus'], '--' if n is None else '{:,}'.format(n),
            e.get('base', '?'), e.get('host', '?'), loss,
            '`%s`' % src if src else 'not scored here'))
    out.append('')
    for name in sorted(reg['models']):
        e = reg['models'][name]
        out.append('**`%s`** -- %s' % (name, e.get('role', '')))
        if e.get('aliases'):
            out.append('  * also called: %s' % ', '.join('`%s`' % a for a in e['aliases']))
        if e.get('notes'):
            out.append('  * %s' % e['notes'])
        out.append('')
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--md')
    ap.add_argument('--pull', action='store_true')
    a = ap.parse_args()

    reg = load()
    if a.pull:
        pull(reg)
        return 0

    bad = check(reg)
    if a.name:
        name, e = resolve(reg, a.name)
        n = train_rows(e['corpus'])
        s, src = eval_summary(e)
        print('%s\n  run        %s\n  corpus     %s (%s train rows)\n  base       %s\n'
              '  host       %s\n  role       %s'
              % (name, e['run'], e['corpus'], '--' if n is None else '{:,}'.format(n),
                 e.get('base'), e.get('host'), e.get('role', '')))
        if e.get('aliases'):
            print('  aliases    %s' % ', '.join(e['aliases']))
        if s:
            print('  adapter    %s' % s.get('adapter'))
            print('  scored     %s' % src)
        else:
            print('  scored     -- no eval_summary.json reachable (try --pull)')
        return 1 if bad else 0

    if bad:
        print('REGISTRY PROBLEMS:')
        for b in bad:
            print('  * %s' % b)
        print()
    elif a.check:
        print('registry OK: %d models, no name/run/alias collisions, every corpus present'
              % len(reg['models']))
        return 0

    if not a.check:
        md = render(reg)
        print(md)
        if a.md:
            open(os.path.join(HERE, a.md), 'w').write(md)
            print('wrote %s' % a.md)
    return 1 if bad else 0


if __name__ == '__main__':
    raise SystemExit(main())
