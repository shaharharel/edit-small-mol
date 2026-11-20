#!/usr/bin/env python
"""Rewrite the labeller-facing contract: balanced guidance, no internal run statistics, no asides.

TWO DEFECTS, ONE OF WHICH SHIPPED IN v15 AND ONE OF WHICH I ADDED.

1. THE NUDGE IS ASYMMETRIC. "The best labels in this batch will be the ones where the pocket offers
   an opening" is a superlative followed by four vivid examples; the counterweight, "do not force
   it", is six abstract nouns with no example, arriving second. A labeller working to that wording
   reaches for the pocket. Both kinds of reason are now stated in the same register with the same
   number of worked examples, and neither is called better.

2. THE CONTRACT QUOTES OUR OWN MEASUREMENTS BACK AT THE LABELLER. Seven places in the v15 text do
   this: "92% of an earlier round's labels contained at least one number nobody could source",
   "nobody used `high`", "half the previous round ended that way", "not one label in 24,383 cited
   from it -- 0 of 31,256 residue mentions", "that was our defect, not yours", and two more.
   Every one of them is a statistic about the people doing the job, and it does two kinds of harm:
   it anchors the labeller to the distribution we are trying to measure, and it reads as process
   confession rather than instruction. A rule is worth stating because it is the rule, not because
   of what the last cohort did with it. Each is replaced by the instruction it was decorating --
   nothing a labeller needs to do differently is lost.

   The one borderline case is kept: "19.3% of tasks have such a row somewhere at their edit site,
   but only 0.6% have nothing cleaner to work from" describes the PACKETS, not the labellers, and
   it tells a reader how often to expect the situation. It stays, reworded without the percentages.

WHAT IS DELIBERATELY NOT CHANGED. Rule 1 and the `cited_residues` spec: 98.8% of the residue
mentions in the previous round are a contact partner of an atom at the edit site, so the citation
rules work and the task is unchanged. The contract version therefore stays 15 -- this is a wording
revision, not a new contract, and calling it v16 would imply labels gathered under it are not
comparable with the ones we already have. They are.

    python experiments/covalentformer/w4_rebalance_contract_v16.py --pkg <package dir>
"""
from __future__ import annotations

import argparse
import os
import re
import shutil

# Each entry: (exact text in the v15 contract, replacement, why)
EDITS = [
    (
        """**The best labels in this batch will be the ones where the pocket offers an opening and the edit
takes it.** A donor with nothing to pair with. An open shelf next to a small group. A tight face
that a smaller ring would stop crowding. A polar rim with an apolar group against it. When you can
see that, say it — that is exactly the reasoning we are trying to capture.

**But do not force it.** Plenty of real medicinal chemistry has nothing to do with the pocket:
pre-organisation, a metabolic soft spot, desolvation, lipophilic efficiency, a pKa shift,
intramolecular strain. If that is what you think is going on, say that instead, and say why. **An
answer with no residue in it that names the real reason is worth more than an answer with a residue
in it that explains nothing.** Do not cite a contact just to have cited one.""",

        """**A reason may be structural or it may not. Record whichever one the edit calls for.**

Where the pocket accounts for the edit, say what it is against: a donor with nothing to pair with,
an open shelf beside a small group, a tight face that a smaller ring would stop crowding, a polar
rim meeting an apolar group.

Where the reason lies elsewhere, state it with the same specificity: a para position blocked
because it was the site of oxidative metabolism, a methyl added at a benzylic carbon to disfavour
a rotamer the bound conformation does not use, an ester taken to an amide against plasma esterase
cleavage, a basic centre moved one carbon to lower pKa, a ring closed to pre-organise two groups
that already sit correctly.

Neither kind is preferred. A reason with no residue in it that identifies the real driver is worth
more than one with a residue that explains nothing, so do not cite a contact in order to have cited
one, and do not let a residue in the table draw you into a structural account you would not
otherwise have given.

**`reason_kind`** — one word: `pocket` where the argument rests on the protein, `property` where it
rests on metabolism, physicochemistry, selectivity, conformation or synthesis, `both` where it
genuinely rests on each. Decide it after writing the reason, to describe what you wrote. The field
is optional and its absence does not fail the checker.""",
        'the asymmetric nudge, and reason_kind'),

    ("""**`confidence`** — `high` / `medium` / `low`: how well the evidence supports your reason. Use the
whole range. In the last round nobody used `high` and the field told us nothing.""",
     """**`confidence`** — `high` / `medium` / `low`: how well the evidence supports your reason. Use
the whole range; `high` is the right answer when the packet plainly supports the argument.""",
     'statistic about the previous cohort'),

    ("""**2. Only write numbers you can point at in the table.** Quote a distance as it is printed, or not
at all. 92% of an earlier round's labels contained at least one number nobody could source.""",
     """**2. Only write numbers you can point at in the table.** Quote a distance as it is printed, or
not at all. A number that cannot be sourced to a row makes the whole label unusable.""",
     'statistic about the previous cohort'),

    ("""This matters less often than it sounds: 19.3% of tasks have such a row somewhere at their edit site,
but only **0.6%** have nothing cleaner to work from.""",
     """Such a row appears at the edit site in a minority of tasks, and it is very rare for a task to
offer nothing cleaner to work from.""",
     'packet statistic, kept as guidance without the numbers'),

    ("""**Do not end with a disclaimer.** "The model cannot confirm this" is true of every task in the
batch, so it says nothing about any one of them. Half the previous round ended that way. Hedge
inside the argument, where the hedge carries information — "this is a shape argument, not a contact
one" — and then stop.""",
     """**Do not end with a disclaimer.** "The model cannot confirm this" is true of every task in the
batch, so it distinguishes nothing. Hedge inside the argument, where the hedge carries information
— "this is a shape argument, not a contact one" — and then stop.""",
     'statistic about the previous cohort'),

    (""" Those residues are real and they are often the ones that explain an edit -- what the new group is growing INTO, rather than what one atom touches. In the previous round nobody cited one, because this rule said "the table". It does not any more.""",
     """ Those residues are real and they are often the ones that explain an edit -- what the new group is growing INTO, rather than what one atom touches.""",
     'process aside'),

    ("""**You may now cite a residue that appears only in `pocket_residues`.** Earlier rounds could not, because it was not in the packet. Everything else the contract says about residue claims still holds:""",
     """**A residue that appears only in `pocket_residues` may be cited.** Everything else the contract says about residue claims still holds:""",
     'process aside'),

    ("""WHY THIS CHANGED. The previous round offered the residue block and not one label in 24,383 cited from it -- 0 of 31,256 residue mentions -- because rule 1 still said "the table" and the submission format demanded an atom that a block residue does not have. That was our defect, not yours.

""",
     "",
     'process confession and internal statistics, removed entirely'),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg', required=True)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    p = os.path.join(os.path.expanduser(a.pkg), 'CONTRACT.md')
    c = open(p).read()
    if 'reason_kind' in c:
        raise SystemExit('%s already revised -- refusing to apply twice' % p)

    applied, missing = [], []
    for old, new, why in EDITS:
        if old in c:
            c = c.replace(old, new, 1)
            applied.append(why)
        else:
            missing.append(why)
    if missing:
        raise SystemExit('REFUSING: %d passage(s) not found verbatim, so the edit would silently '
                         'do nothing: %s' % (len(missing), '; '.join(missing)))

    # the duplicated table row and the duplicated "NEW IN THIS ROUND" section, both inherited
    line_re = re.compile(r'\n\| `pocket_residues` \| \*\*NEW\*\*[^\n]*')
    rows = list(line_re.finditer(c))
    if len(rows) > 1:
        c = c[:rows[0].end()] + line_re.sub('', c[rows[0].end():])
    heads = [m.start() for m in re.finditer(r'\n## NEW IN THIS ROUND', c)]
    if len(heads) > 1:
        nxt = c.find('\n## ', heads[1] + 5)
        c = c[:heads[1]] + (c[nxt:] if nxt != -1 else '\n')

    # no statistic about the people doing the job should survive this pass
    left = [m.group(0) for m in re.finditer(
        r'[^.\n]*\b(?:previous round|earlier round|last round|our defect)\b[^.\n]*\.', c)]
    if left:
        raise SystemExit('REFUSING: the contract still refers to earlier rounds:\n  %s'
                         % '\n  '.join(x.strip()[:120] for x in left))

    if a.dry_run:
        print('would apply %d edit(s); result %d chars' % (len(applied), len(c)))
        return 0
    shutil.copy(p, p + '.before_revision')
    open(p, 'w').write(c)
    print('revised %s' % p)
    for w in applied:
        print('  - %s' % w)
    print('  duplicates collapsed; contract_version stays 15 (wording revision, same rules)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
