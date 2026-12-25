"""Build an R training corpus from the v8 answers, so the v8 gate can finally be tested.

THE GATE. Everything we know about v8 is a property of the TEXT: 149 of 149 rationales pass the
forbidden-content gates against v7's 16.1%, 57 opt-outs rescued by series_rule, 13.4% probe-only.
Nobody has fine-tuned R on v8 rows, so we do not know whether the cleaner brief trains better. If
149 clean rationales do not move the same-document null, the whole v8 brief is cosmetic -- and that
has to be settled before paying for the 80 staged papers.

WHICH FIELD IS THE TARGET. `rationale_prospective` only. The v8 design deliberately separates:
  rationale_prospective   what a chemist could say BEFORE the experiment -- the training target
  evidence                the paper's own quote and location -- NEVER trained on, it is the
                          labeller's audit trail and contains exactly the paper-only knowledge
                          the brief exists to exclude
  series_rule             the series-level principle, kept as an ALTERNATIVE target because
                          [[v7_literature_reasons_about_series]] measured 77.4% of literature
                          reasons as series-level and only 11.0% pair-specific, so a pair-only
                          corpus throws away most of what the literature actually says
  hypothesis_contradicted / direction_wrong / not_a_design_pair / no_reason_in_paper
                          exclusion flags

ROWS DROPPED, and why each matters:
  not_a_design_pair      the pair is not a design step at all; training on it teaches noise
  no_reason_in_paper     no rationale exists; the target would be invented
  direction_wrong        the extractor read the narrative backwards, so A->B is inverted
  hypothesis_contradicted KEPT, but flagged: the paper's own hypothesis failed. The rationale is
                          still a valid prospective thought -- that is the point of a prospective
                          brief -- and dropping these would bias the corpus toward hindsight.

Writes the same shape train_sft.py already consumes, so no trainer change is needed.
"""
import argparse
import collections
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--answers', default=os.path.expanduser('~/Downloads/lit_v8_100/answers'))
    ap.add_argument('--tasks', default=os.path.expanduser('~/Downloads/lit_v8_100/tasks'))
    ap.add_argument('--out-dir', default='data/v8/sft_out_v8R')
    ap.add_argument('--target', choices=['pair', 'series', 'both'], default='both',
                    help="'pair' = rationale_prospective only; 'series' = series_rule only; "
                         "'both' emits a row for each, which is the honest default given that "
                         "77.4% of literature reasons are series-level")
    a = ap.parse_args()

    # pair_id -> the task's prompt material, so rows carry the same input the other arms see
    tasks = {}
    for p in sorted(glob.glob(os.path.join(a.tasks, '*.json'))):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        for pr in (d.get('pairs') or []):
            pid = pr.get('pair_id')
            if pid:
                tasks[pid] = {'doc_id': d.get('doc_id') or os.path.basename(p).split('.')[0],
                              'pair': pr}

    rows, drop = [], collections.Counter()
    flags = collections.Counter()
    for f in sorted(glob.glob(os.path.join(a.answers, '*.jsonl'))):
        for l in open(f):
            if not l.strip():
                continue
            try:
                r = json.loads(l)
            except Exception:
                drop['unparseable record'] += 1
                continue
            if r.get('not_a_design_pair'):
                drop['not_a_design_pair'] += 1
                continue
            if r.get('no_reason_in_paper'):
                drop['no_reason_in_paper'] += 1
                continue
            if r.get('direction_wrong'):
                drop['direction_wrong'] += 1
                continue
            if r.get('hypothesis_contradicted'):
                flags['hypothesis_contradicted (KEPT)'] += 1
            pid = r.get('pair_id')
            t = tasks.get(pid)
            if t is None:
                drop['pair_id not in tasks'] += 1
                continue
            targets = []
            if a.target in ('pair', 'both'):
                s = (r.get('rationale_prospective') or '').strip()
                if s:
                    targets.append(('pair', s))
            if a.target in ('series', 'both'):
                s = (r.get('series_rule') or '').strip()
                if s:
                    targets.append(('series', s))
            if not targets:
                drop['no usable target text'] += 1
                continue
            for scope, text in targets:
                rows.append({'pair_id': pid, 'doc_id': t['doc_id'], 'scope': scope,
                             'reason': text, 'applies_to': r.get('applies_to'),
                             'pair': t['pair']})

    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, 'v8_rows.jsonl')
    with open(out, 'w') as g:
        for r in rows:
            g.write(json.dumps(r) + '\n')

    byscope = collections.Counter(r['scope'] for r in rows)
    print('v8 corpus from %d answer files' % len(glob.glob(os.path.join(a.answers, '*.jsonl'))))
    print('  rows written      : %d  -> %s' % (len(rows), out))
    print('  by scope          : %s' % dict(byscope))
    print('  distinct pairs    : %d' % len({r['pair_id'] for r in rows}))
    print('  distinct papers   : %d' % len({r['doc_id'] for r in rows}))
    for k, v in flags.most_common():
        print('  flag %-28s %d' % (k, v))
    print('  DROPPED:')
    for k, v in drop.most_common():
        print('    %-28s %d' % (k, v))
    if len(rows) < 200:
        print('  NOTE: this is a SMALL corpus. A short arm here answers "does the v8 brief train')
        print('        better", not "is v8 enough data" -- those are different questions and only')
        print('        the first is on the table before the 80 staged papers are extracted.')


if __name__ == '__main__':
    main()
