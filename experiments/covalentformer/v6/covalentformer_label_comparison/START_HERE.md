# START HERE

Three chemists and one cohort reader. 240 cases.

1. Read `README.md`, then `briefs/JUDGE.md` **in full**. The brief is the contract.
2. Check the environment and the objective axis before you score anything:

   ```
   python tools/check_citations.py --self-test
   python tools/check_citations.py
   ```

3. Score **all 240 cases** in `batches/batch_0001.txt` .. `batch_0004.txt`. One JSON object keyed
   by case id, to `judge_out/judge_<A|B|C>.json`. Four axes per case, each `"1"`, `"2"` or `"tie"`,
   plus `why`, plus `errors` for anything you mark down as factually wrong.
4. Gate your own file, then hand it in:

   ```
   python tools/check_my_submission.py judge_out/judge_A.json
   ```

Do not read another judge's file. Your disagreement with the other two is a measurement; your
anticipation of them would destroy it.

The cohort reader starts after all three are in, from `briefs/COHORT.md`.

**Which team wrote LABEL 1 varies case by case and carries no meaning.** The key is not in this
folder.
