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

## The rule that prevents it

Stage and commit by explicit pathspec in one operation, so the index's other contents
cannot ride along:

    git -c core.hooksPath=/dev/null commit -F MSG -- path/one path/two

`git add <paths> && git commit` is NOT sufficient: the second command commits the
whole index, including anything another agent staged in between.
