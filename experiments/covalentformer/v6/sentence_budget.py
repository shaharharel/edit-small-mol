#!/usr/bin/env python3
"""The one place the rationale word budget is defined.

Import it; do not restate the number:

    from sentence_budget import WORD_BUDGET_MAX

WHY THIS FILE EXISTS. The cap was written as the literal `35` in four independent places --
`reward_verifiers.py` (the model's reward gate), `gate.py` (rule 6 at label time),
`check_label_rules.py` (audit rule r6) and `make_cohort_packet.py` (prose shown to chemists). Four
copies of a number that is a judgement call drift, and this one did: the gate kept enforcing 35
long after the corpora stopped obeying it.

WHY 70 AND NOT 35. Measured over gold `reference_sentence` fields, i.e. sentences a human wrote and
a reviewer accepted:

    corpus                        n       mean   p50   p95   p99   max   >35 words
    sft_out_g2                 3,494     32.3    33    35    35    35       0%
    sft_out_g3g4              15,908     28.2    28    35    35    35       0%
    sft_out_intent             4,046     49.3    51    59    63    68      87%
    sft_out_intent_external    6,402     47.6    49    53    55    59      92%

g2 and g3g4 were authored against the cap and touch it exactly; every corpus written afterwards
ignores it, 87-92% of their rows breaking it. So 35 described one era's house style, not a standard,
and enforcing it now penalises a model for imitating its own training targets. On the ZAP70 mol1
round that cost the `+external` arm 74 of 235 candidates -- 74 of its 85 zero scores -- which read
off the table as a chemistry collapse (verifier pass 0.99 -> 0.82) and was a word count.

70 is set from that distribution: above the longest accepted gold sentence anywhere (68), so no
training target is self-penalising, while still bounding runaway generation. NOTHING in any corpus
exceeds it, so raising the cap to 70 relabels no existing data as a violation.

RE-MEASURE WHEN A CORPUS IS ADDED. The budget is a property of the data, and a cap that contradicts
the data silently zeroes good work. The table above is reproducible from the corpora in this
directory.

PUBLISHED NUMBERS. Anything computed before 2026-10-29 used 35. Set REWARD_WORD_BUDGET=35 to
reproduce it. Any reward or verifier-pass figure compared across that boundary must say which cap
it used.
"""
import os

WORD_BUDGET_MAX = int(os.environ.get('REWARD_WORD_BUDGET', 70))
