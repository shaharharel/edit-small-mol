"""Self-check for a v7 extraction submission. Ships INSIDE the labeller package.

Runs the same checks we run on receipt, so a submission can be fixed before it is sent rather
than bounced. In an earlier round roughly one submission in nine bounced on a rule the labeller
had no way to test against, which is a tooling failure on our side, not theirs.

    python check_submission.py tasks/ answers/
"""
import json
import os
import re
import sys
import glob
import collections


def main(task_dir, ans_dir):
    fail = collections.Counter()
    ex = collections.defaultdict(list)
    n_pairs = n_ans = n_empty = 0
    answered_files = sorted(glob.glob(os.path.join(ans_dir, 'paper_*.jsonl')))
    if not answered_files:
        print('No answer files found. Expected %s/paper_<doc_id>.jsonl' % ans_dir)
        return 1

    for ap in answered_files:
        doc = os.path.basename(ap)[6:-6]
        tp = os.path.join(task_dir, 'paper_%s.json' % doc)
        if not os.path.exists(tp):
            fail['no matching task file'] += 1
            ex['no matching task file'].append(doc)
            continue
        task = json.load(open(tp))
        text = task.get('paper_text') or ''
        want = {str(p['pair_id']) for p in task['pairs']}
        absent = {str(p['pair_id']) for p in task['pairs'] if p.get('label_absent')}
        n_pairs += len(want)

        rows = []
        for i, line in enumerate(open(ap), 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                fail['line is not valid JSON'] += 1
                ex['line is not valid JSON'].append('%s line %d: %s' % (doc, i, e))

        got = {str(r.get('pair_id')) for r in rows}
        if got != want:
            fail['pair_id set does not match the task'] += 1
            miss, extra = sorted(want - got)[:3], sorted(got - want)[:3]
            ex['pair_id set does not match the task'].append(
                '%s: %d missing %s, %d unexpected %s' % (doc, len(want - got), miss,
                                                         len(got - want), extra))

        series = collections.defaultdict(set)
        for r in rows:
            pid = str(r.get('pair_id'))
            rat = (r.get('rationale') or '').strip()
            q = (r.get('quote') or '').strip()
            n_ans += 1
            if not rat:
                n_empty += 1

            if bool(rat) != bool(q):
                fail['rationale and quote must both be filled or both empty'] += 1
                ex['rationale and quote must both be filled or both empty'].append(pid)
            if q and q not in text:
                fail['quote is not a verbatim substring of paper_text'] += 1
                ex['quote is not a verbatim substring of paper_text'].append(
                    '%s: %r' % (pid, q[:70]))
            if r.get('applies_to') not in (None, '', 'this pair', 'series'):
                fail['applies_to must be "this pair" or "series"'] += 1
                ex['applies_to must be "this pair" or "series"'].append(
                    '%s: %r' % (pid, r.get('applies_to')))
            if r.get('covers') and r.get('applies_to') != 'series':
                fail['covers given without applies_to=series'] += 1
                ex['covers given without applies_to=series'].append(pid)
            for lab in (r.get('covers') or []):
                if not re.search(r'(?<![\w-])%s(?![\w-])' % re.escape(str(lab)), text):
                    fail['covers names a label that is not in the paper'] += 1
                    ex['covers names a label that is not in the paper'].append(
                        '%s: %r' % (pid, lab))
            if pid in absent and rat:
                fail['answered a pair flagged label_absent'] += 1
                ex['answered a pair flagged label_absent'].append(pid)
            bs = r.get('binding_site') or {}
            for res in (bs.get('residues') or []):
                if not re.search(r'\d', str(res)):
                    fail['residue has no number'] += 1
                    ex['residue has no number'].append('%s: %r' % (pid, res))
            if rat and r.get('applies_to') == 'series' and r.get('covers'):
                series[tuple(sorted(map(str, r['covers'])))].add(rat)

        for cov, rs in series.items():
            if len(rs) > 1:
                fail['one series reasoning written more than one way'] += 1
                ex['one series reasoning written more than one way'].append(
                    '%s: %s -> %d phrasings' % (doc, list(cov)[:3], len(rs)))

    print('%d papers | %d pairs in the tasks | %d answered | %d left empty (%.1f%%)\n'
          % (len(answered_files), n_pairs, n_ans, n_empty,
             100 * n_empty / n_ans if n_ans else 0))
    if not fail:
        print('All checks passed. Ready to send.')
        return 0
    print('PROBLEMS TO FIX BEFORE SENDING:\n')
    for k, c in fail.most_common():
        print('  %-52s %d' % (k, c))
        for e in ex[k][:4]:
            print('       %s' % e)
    return 1


if __name__ == '__main__':
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
