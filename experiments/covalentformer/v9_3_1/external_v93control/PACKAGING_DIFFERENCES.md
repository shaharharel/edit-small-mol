# Packaging differences — v9.3 control arm

The scientific content of this arm is the frozen v9.3 process, unmodified:

- `instructions/RULES.md` is **byte-identical** to `experiments/covalentformer/v9_3/CONTRACT.md`.
- `tools/check_my_submission.py` is **byte-identical** to the frozen v9.3 checker.
- The packets, PDFs, page renders, paper assignment and the ten duplicated papers are **identical
  to those used in the completed v9.3.1 external run**, so the two arms differ only in the
  instructions and the checker.

Unavoidable differences, all of them about delivery rather than science:

1. **Paths.** The original brief told extractors to read the contract at
   `experiments/covalentformer/v9_3/CONTRACT.md` and to write into
   `data/v9_3_run/workspaces/<ID>/out/`. Standalone, those paths do not exist: the contract is
   `instructions/RULES.md` and submissions go in `answers/`. No requirement changed.
2. **Isolation is physical, not promised.** The original run relied on extractors not reading one
   another's workspaces in a shared repo. Here each extractor receives only its own folder, so the
   boundary is the archive itself.
3. **No worked example folder.** The v9.3 process shipped no example submission; the v9.3.1 run
   added one. It is omitted here rather than carried over, because a v9.3.1 example would import
   v9.3.1 guidance into a v9.3 arm.
4. **This file and `START_HERE.md`** did not exist in the original run. They contain no scientific
   rule, and they are the only documents in this arm that we wrote.

Nothing from v9.3.1 — not its extraction guide, its vocabulary reference, its task documents, its
checklist, its schema document or its worked example — appears in this arm.
