# Running the SARsmith model suite — read the invocation, not just the count

## The two numbers, both true, at the same commit

    686 passed,  77 skipped, 0 failed      no tokenizer DISCOVERABLE  (a fresh clone)
    755 passed,   9 skipped, 0 failed      a tokenizer discoverable

**A fresh clone of this repository silently skips 68 tests and reports green.** Both numbers
are honest; neither is comparable to the other unless the condition is stated with it.

**The discriminator is DISCOVERABILITY, not the environment variable**, and getting this
wrong is easy: the first draft of this file said "no environment variables" against
"SARSMITH_CHEMDFM_TOKENIZER set". Unsetting the variable on a tree that carries a
repo-staged copy still gives 755/9, because `conftest.py` searches three candidates and the
staged copy is the second. So the variable is ONE of three ways to satisfy the fixture, and
a reviewer who already has a staged copy does not need it at all.

    discoverable if ANY of:
      1. $SARSMITH_CHEMDFM_TOKENIZER            (if set AND populated)
      2. data/covf_v93_runs/_tokenizer/ChemDFM-v2.0-14B   repo-staged, gitignored
      3. a known host backbone path             (A or B, see below)

The 686/77 figure was measured in a clean `git worktree` at the same commit with no `data/`
staging -- i.e. what a reviewer actually gets -- not by unsetting the variable here. **Check
which condition your tree is in before comparing your count to anyone's.**

## Why: a fixture whose default path is gitignored

`conftest.py` needs the real ChemDFM tokenizer. Its default location is under `data/`, which
is gitignored, so the path exists only where somebody ran the copy by hand. **The skip is in
the DEFAULT, so those guards are invisible everywhere until someone opts in** — which is not
the ordinary environmental skip of a missing dataset. A test that skips everywhere is a test
nobody has.

Among the 68 is `test_a_partial_adapter_restore_is_refused`, which guards a partial adapter
restore being a silently different model. A reviewer who runs the suite bare gets 686/77/0,
reads it as green, and never executes it.

## How to tell which condition you are in

    PYTHONPATH=src python -c "import sys;sys.path.insert(0,'tests/sarsmith_model');\
      import conftest;print(conftest._staged_tokenizer())"

A path means 755/9 is available to you; `None` means your run will be 686/77 and 68 guards
will not execute.

## The invocation to use

    SARSMITH_CHEMDFM_TOKENIZER=/path/to/ChemDFM-v2.0-14B \
      CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python -m pytest tests/sarsmith_model/ -q

`CUDA_VISIBLE_DEVICES=""` is not decoration: without it a CPU test can claim a training GPU.

**The variable needs no download.** Any host holding the backbone already carries the five
files the tests touch (`tokenizer_config.json`, `special_tokens_map.json`, `added_tokens.json`,
`vocab.json`, `merges.txt`), so pointing the variable at the backbone directory replaces a
seven-file copy:

    SARSMITH_CHEMDFM_TOKENIZER=/mnt/covfout/sarsmith_e1/ckpt/OpenDFM__ChemDFM-v2.0-14B   # A
    SARSMITH_CHEMDFM_TOKENIZER=/mnt/bescratch/_lm_ckpt/OpenDFM__ChemDFM-v2.0-14B         # B

`conftest.py` searches the variable first, then a repo-staged copy, then the known host
paths, and its skip message names the staging path explicitly rather than by list index — an
earlier version built that path from `CANDIDATES[1]`, whose position shifts when the variable
is set, so it told laptop users to stage into a mount they do not have.

## The 9 remaining skips are genuine absences, each naming its file

    test_panels.py:75    panels not built: MATCHED_CORE.json absent
    test_panels.py:75    panels not built: SPLIT_ASSIGNMENT.json absent
    test_panels.py:75    panels not built: DEV_REGRESSION_PANEL.json absent
    test_panels.py:592   manifest.csv absent
    test_writer_bridge.py:1154   this fixture does not score

These are gitignored `data/` inputs. They are environmental, they state their own reason, and
they are not hidden in a default.

## Report passed, skipped and failed together — always

A pass count without its skip count is a rate without its denominator. After the December
repository loss the suite read green while being 84 tests worse, because missing `data/` moved
tests from PASSING to SKIPPING:

    before   1,621 passed,  1 skipped
    after    1,537 passed, 87 skipped, 1 failed

Two people's numbers are not comparable unless the selection is stated. **State the invocation
with the count.**

## One trap in this very directory

`pytest tests/` unqualified reports "1 error in 2.45s" and runs NOTHING: a module outside this
directory dies at import on a missing data file, which interrupts collection for the whole
suite. Scope to `tests/sarsmith_model/`.

## A narrow `-k` run is not a cheap substitute for the full one

Adding a module-level name can collide with an existing one. A helper added here once shadowed
another defined 145 lines above and broke two unrelated tests; the targeted `-k` run of the new
test PASSED and only the full suite caught it. Run the full suite before claiming green.
