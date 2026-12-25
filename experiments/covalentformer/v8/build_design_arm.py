#!/usr/bin/env python3
"""Keep only the rows whose rationale does NOT state the change: a DESIGN-rationale corpus.

WHY. On 2,895 pairs present in both corpora, v6's rationales name the edited group 35.6% of the
time and v8's name it 79.4%. The v8 contract bought prose that describes the edit. M does not
appear to need that name -- hiding it costs 3 points of exact match, not 57 -- but a corpus where
four rationales in five announce the answer cannot train a model to ARGUE for an edit.

DIRECTION-AWARE, UNLIKE THE FIRST VERSION. An edit can add a group, remove one, or swap one for
another, and all three get described in prose. Classifying additions only left 26.6% of rows in a
"no group added" bucket that was really "unchecked": a removal named in the text would have been
scored as clean. Here both directions are compared against the sentence, so a row is kept only when
NEITHER the added nor the removed group is named. That shrinks the pool but makes it mean what it
says.

WHAT THIS ARM IS NOT. Filtering on "the text does not name the group" also selects for rationales
that are vaguer, and for edits this vocabulary cannot describe. It purifies the training signal in
one specific sense and shifts the distribution in others, so the arm answers "does training only on
non-descriptive rationales produce a better R" -- not "here is a cleaner v8".

VALIDATION IS LEFT WHOLE. Only the train split is filtered. Validation keeps all 2,000 rows so
this arm's eval_loss and every generation metric stay comparable with the unfiltered arms.
"""
import argparse, collections, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rationale_leak import COMPILED, counts          # noqa: E402
from rdkit import RDLogger                            # noqa: E402
RDLogger.DisableLog('rdApp.*')


def classify(r):
    """named / not_named / unparseable, looking at BOTH directions of the edit."""
    ci, ca = counts(r.get('input_smiles')), counts(r.get('analogue_smiles'))
    s = (r.get('sentence') or '').lower()
    if ci is None or ca is None or not s:
        return 'unparseable', [], []
    added = [k for k in COMPILED if ca[k] > ci[k]]
    removed = [k for k in COMPILED if ca[k] < ci[k]]
    named = [g for g in added + removed if any(w in s for w in COMPILED[g][1])]
    if not added and not removed:
        return 'no_edit_seen', added, removed
    return ('named' if named else 'not_named'), added, removed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True, help='corpus dir holding sft_pocket.jsonl')
    ap.add_argument('--dst', required=True)
    ap.add_argument('--keep-unseen', action='store_true',
                    help='also keep rows where no edit was detected at all. Off by default: those '
                         'rows are unchecked, not clean.')
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(os.path.join(a.src, 'sft_pocket.jsonl')) if l.strip()]
    keep, stat = [], collections.Counter()
    for r in rows:
        if r.get('split') != 'train':
            keep.append(r)                      # validation is never filtered
            stat['val_kept'] += 1
            continue
        cls, _, _ = classify(r)
        stat['train_' + cls] += 1
        if cls == 'not_named' or (a.keep_unseen and cls == 'no_edit_seen'):
            keep.append(r)
            stat['train_kept'] += 1

    os.makedirs(a.dst, exist_ok=True)
    with open(os.path.join(a.dst, 'sft_pocket.jsonl'), 'w') as fh:
        for r in keep:
            fh.write(json.dumps(r) + '\n')

    tr = sum(v for k, v in stat.items() if k.startswith('train_') and k != 'train_kept')
    print('%s -> %s' % (a.src, a.dst))
    for k in sorted(stat):
        print('   %-22s %6d' % (k, stat[k]))
    print('   train %d -> %d kept (%.1f%%), val %d untouched'
          % (tr, stat['train_kept'], 100.0 * stat['train_kept'] / max(1, tr), stat['val_kept']))


if __name__ == '__main__':
    main()
