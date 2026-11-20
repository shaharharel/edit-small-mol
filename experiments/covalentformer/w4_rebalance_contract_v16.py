#!/usr/bin/env python
"""Rebalance the pocket nudge in a shipped v15 contract, and state the expected mix.

THE MEASUREMENT THAT MOTIVATES THIS. Across the 16,011 v15 labels, 91.4% name a residue. Across
18,099 design rationales extracted from 3,573 published papers, 9.3% do. Our labellers name a
residue ten times more often than the authors of the papers we are trying to imitate.

Part of that gap is legitimate and must not be "corrected" away: the task set is SELECTED for it,
with 13,742 of 13,983 tasks (98.3%) having the edit site in contact with the protein, where the
literature corpus is filtered for nothing of the kind. And the labellers are not blind to the
structure -- when the edit site touches nothing at all they drop to 44.7%.

The part that is ours is the asymmetry in the wording. "The best labels in this batch will be the
ones where the pocket offers an opening" is a superlative followed by four vivid examples; the
counterweight, "do not force it", is six abstract nouns with no example and arrives second. A
labeller optimising for "the best labels" reaches for the pocket, which is what 92.3% is. And a
model trained on that over-attributes: M3 names a residue in 96-98% of its generations while
scoring below a zero-parameter "name the nearest table residue" baseline on selectivity -- it
learned that a rationale contains residues, not which residues matter.

WHAT THIS CHANGES, AND WHAT IT DELIBERATELY DOES NOT.
  * the superlative goes; both kinds of reason get the same concrete treatment;
  * the expected mix is stated as a measurement rather than a quota, because a quota per labeller
    would manufacture the distribution we claim to be measuring;
  * `reason_kind` is REQUESTED, not required -- the checker is unchanged, so a submission written
    without it still passes. Same pattern as pdb_ids in the v5.4 literature brief.
  * rule 1 and the `cited_residues` spec are untouched: 98.8% of the 28,068 residue mentions in
    the v15 round are a contact partner of an atom at the edit site, so the citation rules work.
    The problem is the rate, not the correctness.
  * the duplicated "NEW IN THIS ROUND" section and the duplicated `pocket_residues` table row --
    inherited from v15_rest, which shipped them to M3's own labellers -- are collapsed.

    python experiments/covalentformer/w4_rebalance_contract_v16.py --pkg <package dir>
"""
from __future__ import annotations

import argparse
import os
import re
import shutil

OLD_NUDGE = """**The best labels in this batch will be the ones where the pocket offers an opening and the edit
takes it.** A donor with nothing to pair with. An open shelf next to a small group. A tight face
that a smaller ring would stop crowding. A polar rim with an apolar group against it. When you can
see that, say it — that is exactly the reasoning we are trying to capture.

**But do not force it.** Plenty of real medicinal chemistry has nothing to do with the pocket:
pre-organisation, a metabolic soft spot, desolvation, lipophilic efficiency, a pKa shift,
intramolecular strain. If that is what you think is going on, say that instead, and say why. **An
answer with no residue in it that names the real reason is worth more than an answer with a residue
in it that explains nothing.** Do not cite a contact just to have cited one."""

NEW_NUDGE = """**Two kinds of reason, and we want whichever one is true.**

*Sometimes the pocket offers an opening and the edit takes it.* A donor with nothing to pair with.
An open shelf next to a small group. A tight face that a smaller ring would stop crowding. A polar
rim with an apolar group against it. When you can see that, say it, and name what it is against.

*Just as often the reason has nothing to do with the pocket, and those labels are worth exactly as
much.* A para position blocked because that is where the molecule was being hydroxylated. A methyl
added at a benzylic carbon to stop a rotamer the bound form does not use. An ester taken to an
amide because the ester was being cleaved in plasma. A basic amine removed to cut hERG, or kept and
shifted a carbon to drop a pKa a unit. A ring closed to pre-organise two groups that already sit
right in the crystal. None of those needs a residue, and writing one in would be decoration.

**The rate we actually measured, so you can calibrate.** In the last round 91% of labels named a
residue. In 18,099 design sentences taken from 3,573 published medicinal-chemistry papers, 9% do.
Some of that gap is real -- these pairs were chosen so the edit sits in a resolved pocket, which is
not true of the literature at large -- but not ten-fold's worth of it. **If a third of your packet
comes back with no residue in it, that is a healthy round and not a lazy one.** An answer with no
residue that names the real reason beats an answer with a residue that explains nothing. Do not
cite a contact just to have cited one, and do not let a residue in the table talk you into a
structural story you would not have told without it.

**`reason_kind`** -- one word per task, so we can see the mix rather than guess at it:
`pocket` (the argument is about the protein), `property` (metabolic, physicochemical, selectivity,
synthetic, conformational) or `both`. Optional: a submission without it still passes the checker.
Choose it AFTER writing the reason, describing what you wrote; never pick it first and then write
to fit."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg', required=True)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    p = os.path.join(os.path.expanduser(a.pkg), 'CONTRACT.md')
    c = open(p).read()
    if 'reason_kind' in c:
        raise SystemExit('%s already rebalanced -- refusing to apply twice' % p)
    if OLD_NUDGE not in c:
        raise SystemExit('REFUSING: the nudge paragraph was not found verbatim in %s, so the '
                         'replacement would silently do nothing. Check the text.' % p)
    c = c.replace(OLD_NUDGE, NEW_NUDGE, 1)

    # the duplicated table row: two identical `| pocket_residues | **NEW** ...` lines
    rows = [m.start() for m in re.finditer(r'\n\| `pocket_residues` \| \*\*NEW\*\*', c)]
    if len(rows) > 1:
        line_re = re.compile(r'\n\| `pocket_residues` \| \*\*NEW\*\*[^\n]*')
        first = line_re.search(c)
        c = c[:first.end()] + line_re.sub('', c[first.end():])

    # the duplicated "NEW IN THIS ROUND" section: keep the first, drop the later near-copy
    heads = [m.start() for m in re.finditer(r'\n## NEW IN THIS ROUND', c)]
    dropped_section = False
    if len(heads) > 1:
        nxt = c.find('\n## ', heads[1] + 5)
        c = c[:heads[1]] + (c[nxt:] if nxt != -1 else '\n')
        dropped_section = True

    if a.dry_run:
        print('would write %s (%d chars)' % (p, len(c)))
        return 0
    shutil.copy(p, p + '.v15')
    open(p, 'w').write(c)
    print('rebalanced %s (previous kept as CONTRACT.md.v15)' % p)
    print('  duplicate pocket_residues table row removed: %s' % (len(rows) > 1))
    print('  duplicate NEW IN THIS ROUND section removed:  %s' % dropped_section)
    print('  reason_kind requested (optional, checker unchanged)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
