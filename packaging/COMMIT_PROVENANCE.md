# Commit provenance corrections

Five agents shared one working tree and one git index during execution order 02.
`git commit` commits the whole INDEX, not the paths named to `git add`, so a commit
by one agent absorbed whatever another had already staged. Where that happened the
content is intact and nothing was lost from the tree — but the commit message
describes only part of what the commit contains, and the absorbed work's own message
never reached the history. This file is the correction; the commits are not rewritten,
because rewriting shared history under four concurrent agents is worse than an
inaccurate message.

## 2c8d30a — "Shipped JSON must parse under someone else's reader, not Python's"

Written by the coordinator for ONE file: `packaging/verify_package.py` (+39/-1),
adding `check_json_strict`.

**The other 24 files in that commit are the data and sampling owner's complete panel
build**, staged but not yet committed when the coordinator committed. Their own commit
message was lost. It carried a finding that belongs in the record, restated here by
its author:

> `Series.map(dict)` returns `np.nan` for an unmatched key, and **nan is truthy**, so
> `groups.py`'s `if par:` accepted it and every unresolved structure fell into one
> bucket: 161,573 shared_parent edges, largest component 1,181 publications (25% of
> the corpus), split dragged to 0.677 / 0.028 / 0.295. The independent bound was 2,158
> possible edges. After the fix: largest component 50 papers (1.06%), train 0.7501 /
> validation 0.0999 / test 0.1501, no component broken.

Those 24 files are: `data/covf_v93_panels/*` (17 artifacts),
`src/covalentformer_model/data/{__init__,cli,loader,manifest,panels,splits}.py`, and
`tests/covalentformer_model/test_panels.py` (583 lines, 59 tests).

## 79b6466 — "The seventh costume of the trap is the first that is not a string"

Written by the data and sampling owner for ONE append to
`experiments/covalentformer/v9/DATA_GENERATION_AUDIT.md`: the ~294-line
`## 2026-12-25 — Training panels materialised from D5K` entry.

The commit shows **1,647 insertions**. The other ~1,350 lines are entries by other
owners that were sitting UNCOMMITTED in that same file — the 2026-12-20 682-pair entry,
the 2026-12-21 pipeline entry, the 2026-12-24 eval-suite v2/v4, FGFR4-widening, W3
Shared300 and A100-B entries, and the 2026-12-25 W1/W6 and W5 entries. They are now
committed under one author's message and co-author line. Nothing is lost; the
provenance is wrong.

This is the same failure as `2c8d30a` arriving from the other direction, and it is why
the rule below has two halves rather than one.

## The rule that prevents it

Stage and commit by explicit pathspec in one operation, so the index's other contents
cannot ride along:

    git -c core.hooksPath=/dev/null commit -F MSG -- path/one path/two

`git add <paths> && git commit` is NOT sufficient: the second command commits the
whole index, including anything another agent staged in between.

**And a pathspec is only half of it.** It protects other *files*; it does not protect
other people's uncommitted changes to the *same* file. Before committing, check the
paths you are about to name:

    git status --short <paths>
    git diff --stat <paths>

If someone else's work is in there, either commit it first under its own attribution,
or say in your message that your commit carries it. A shared file — this project's
`DATA_GENERATION_AUDIT.md` above all, which every owner is told to maintain
continuously — needs this check every time, not only when you have been warned.


## 2026-12-25 — the rule is sound and cannot protect you; verified

Three further incidents today: `da65f6b` and `17f6d4e` each swept another owner's source into
a commit whose message describes different work. Both victims were using explicit pathspecs.

Tested in a scratch repository rather than reasoned about. With one file staged by another agent
and one modified by me:

```
git commit -m msg -- mine.txt      -> commits ONLY mine.txt; theirs.txt still staged
git commit --only mine.txt -m msg  -> identical
```

**So the documented form works, and it protects against YOU sweeping OTHERS. There is no form
that protects you from being swept.** The sweep happens only when someone runs `git add -A` (or
`git commit -a`) and then commits WITHOUT a pathspec — by then the other agent's content is
already in their index and the pathspec discipline of the victim is irrelevant.

This is why the rule keeps failing while everyone follows it: **the people following it are
protected and the one who is not causes every incident.** It is a rule each agent keeps for
everyone else's benefit, not its own, which is the hardest kind to sustain and the easiest to
believe you are exempt from.

The only recourse for a victim is the one both owners took unprompted: **commit the record of the
correction separately**, so a retraction is not filed under a message about unrelated work.
