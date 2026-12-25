"""Does v8's zero leak survive a test that is not tuned to v7's markers?

WHY THIS EXISTS. shared_pair_quality.py scores v8 at 0.0% leak on every marker -- compound labels,
measured values, author attribution. Those are exactly the tokens the v8 contract forbids, and the
regexes were written from v7's defect, so "0.0%" may measure compliance with the ban rather than
absence of hindsight. A contract can forbid "compound 39 was 3-fold better" and still produce
"stripping this ring back works strongly against potency", which is the same knowledge in the
contract's own register.

TWO TESTS THAT DO NOT DEPEND ON v7's VOCABULARY:
  1. DIRECTION DISCLOSURE -- does the text say whether the edit helps or hurts, in any wording? A
     purely prospective design instruction should not know. Measured against the held-out sign of
     the potency change, this becomes an accuracy, not a word count.
  2. BAD-DIRECTION HANDLING -- for the pairs where the edit measurably LOST potency, does the
     contract still read as "do this"? Training a generator on confident instructions to make
     worse compounds is the failure that no surface-marker audit would catch.

WHICH v8 FLAG IS THE DIRECTION FLAG. Only `hypothesis_contradicted` is: INSTRUCTIONS.md defines it
as "the paper's own data refutes the reasoning you wrote". `not_a_design_pair` means neither
compound is the parent of the other (parallel members of one series, cells of a matrix, separated
isomers) and `probe_only` means the rationale names what is varied without giving a mechanism --
NEITHER says anything about whether potency went up or down. An earlier version of this script
OR-ed the three into one "flagged" rate and found 69.8% on losing pairs against 75.0% on winning
ones, which reads as a broken flag but is really a meaningless composite. Each flag is reported on
its own here, against the winning-pair control, which is the only way the comparison means
anything.
"""
import argparse
import json
import re

# "this edit is good" / "this edit is bad", in ANY register, including the imperative-rule voice
# the v8 contract uses. Deliberately not the v7 marker set.
POS = re.compile(r'\b(improv\w*|increas\w*|boost\w*|gain\w*|better|more potent|enhanc\w*|'
                 r'picks? up|buys?|restor\w*|regain\w*|stronger|tighter|higher affinity)\b', re.I)
NEG = re.compile(r'\b(against potency|loses?|lost|losing|costs?|cost|erod\w*|abolish\w*|kills?|'
                 r'destroy\w*|harm\w*|detriment\w*|poorly tolerated|not tolerated|'
                 r'weaker|worse|less potent|drops?|reduc\w* potency|forfeit\w*|'
                 r'at the expense|penal\w*|unproductive|interferes?)\b', re.I)
# a rule that tells you to KEEP/AVOID something is stating a known outcome, not proposing a test
PRESCRIPTIVE = re.compile(r'\b(keep|retain|preserve|leave .{0,20}intact|do not|don\'t|avoid|never|'
                          r'is required|is essential|must|should not|poorly tolerated)\b', re.I)


def direction(t):
    p, n = bool(POS.search(t)), bool(NEG.search(t))
    if p and not n:
        return 'helps'
    if n and not p:
        return 'hurts'
    if p and n:
        return 'both'
    return 'silent'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--join', default='results/v8/pair_join_v6_v7_v8.json')
    ap.add_argument('--out', default='results/v8/shared_pair_direction_leak.json')
    ap.add_argument('--loss-threshold', type=float, default=-0.5,
                    help='log10 potency change at or below which the edit clearly LOST potency')
    a = ap.parse_args()
    rows = json.load(open(a.join))['rows']

    def delta(r):
        for k in ('potency_change_log10', 'v6_delta'):
            v = r.get(k)
            try:
                return float(v)
            except (TypeError, ValueError):
                continue
        return None

    res = {'n': len(rows), 'arms': {}}
    for arm in ('v6', 'v7', 'v8'):
        d = {'helps': 0, 'hurts': 0, 'both': 0, 'silent': 0}
        correct = total = 0
        prescriptive = 0
        for r in rows:
            t = r[arm]
            k = direction(t)
            d[k] += 1
            prescriptive += bool(PRESCRIPTIVE.search(t))
            dl = delta(r)
            if dl is not None and k in ('helps', 'hurts') and abs(dl) >= 0.3:
                total += 1
                correct += (k == 'helps') == (dl > 0)
        res['arms'][arm] = {
            'direction_disclosed_pct': round(100.0 * (d['helps'] + d['hurts'] + d['both']) / max(1, len(rows)), 1),
            'breakdown': d,
            'prescriptive_pct': round(100.0 * prescriptive / max(1, len(rows)), 1),
            # accuracy of the disclosed direction against the WITHHELD measurement. At chance
            # (~50%) the wording carries no outcome information; well above chance means the text
            # knows the answer however it is phrased.
            'disclosed_direction_accuracy_pct': round(100.0 * correct / max(1, total), 1),
            'disclosed_direction_n': total,
        }

    # Bad-direction handling, ONE FLAG AT A TIME against the winning-pair control.
    losers = [r for r in rows if (delta(r) is not None and delta(r) <= a.loss_threshold)]
    winners = [r for r in rows if (delta(r) is not None and delta(r) >= -a.loss_threshold)]

    def rate(xs, fn):
        return round(100.0 * sum(bool(fn(r)) for r in xs) / max(1, len(xs)), 1)

    flags = {
        # the ONLY v8 flag that is about the outcome refuting the stated reason
        'v8_hypothesis_contradicted': lambda r: r['v8_hypothesis_contradicted'],
        # these two are about pair provenance and rationale type, NOT direction; they are here as
        # specificity controls -- a direction signal should NOT show up in them
        'v8_not_a_design_pair': lambda r: r['v8_not_a_design_pair'],
        'v8_probe_only': lambda r: r['v8_probe_only'],
        'v8_text_says_hurts': lambda r: direction(r['v8']) in ('hurts', 'both'),
        'v8_text_says_helps': lambda r: direction(r['v8']) == 'helps',
        'v7_text_says_hurts': lambda r: direction(r['v7']) in ('hurts', 'both'),
        'v6_text_says_hurts': lambda r: direction(r['v6']) in ('hurts', 'both'),
    }
    res['by_direction'] = {
        'n_losing': len(losers), 'n_winning': len(winners),
        'threshold_log10': a.loss_threshold,
        'rates': {k: {'losing_pct': rate(losers, f), 'winning_pct': rate(winners, f),
                      'gap_pp': round(rate(losers, f) - rate(winners, f), 1)}
                  for k, f in flags.items()},
    }

    json.dump(res, open(a.out, 'w'), indent=1)
    print('%d shared pairs\n' % len(rows))
    print('%-38s %8s %8s %8s' % ('', 'v6', 'v7', 'v8'))
    for k in ('direction_disclosed_pct', 'prescriptive_pct',
              'disclosed_direction_accuracy_pct', 'disclosed_direction_n'):
        print('%-38s %8s %8s %8s' % (k, res['arms']['v6'][k], res['arms']['v7'][k], res['arms']['v8'][k]))
    bd = res['by_direction']
    print('\nlosing pairs n=%d (delta <= %.1f) vs winning n=%d (delta >= %.1f)'
          % (bd['n_losing'], a.loss_threshold, bd['n_winning'], -a.loss_threshold))
    print('%-30s %8s %8s %8s' % ('flag / cue', 'losing', 'winning', 'gap_pp'))
    for k, v in bd['rates'].items():
        print('%-30s %8s %8s %8s' % (k, v['losing_pct'], v['winning_pct'], v['gap_pp']))
    print('\nwrote', a.out)


if __name__ == '__main__':
    main()
