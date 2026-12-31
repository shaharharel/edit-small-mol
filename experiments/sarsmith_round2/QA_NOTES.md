# Development review, 31 December 2026

## What passed

Every arm completed the controlled and rotating ten-update checks using real ChemDFM weights. All 13 reduced product NLL on the repeated batch and on the four-record rotating-run validation fixture. Independent checkpoint reload reproduced product NLL for all 13, with zero observed absolute difference. The first C1 reload had already verified the loss but failed on the assumption that its training fixture contained at least one fully labelled GHS row. Its six strategy substitutions displaced the only complete rows. The corrected probe uses a real objective-bearing G-S row and exposes its label pattern. No labels were imputed.

The original ten-update screen has 156 product slots, 86 strictly parsed, 71 chemically valid under strict parsing and 40 valid non-parent products. These slots include a K=10 example, one long-input example and one absent-objective example per arm. Count all 239 actual model calls when auditing termination. Two hypothesis, two strategy and two product calls reached their limits. Hierarchical plan failures consume their product slots.

The repeatability check restores model, optimizer, schedule and RNG and compares the next update. It does not prove bitwise reproducibility of all independent GPU processes. The 30-update A4 and C1 runs used identical sampled IDs and zero active negatives. The gradient norms first differed at update eight and the final four-record validation product NLL differed by 0.00054. Treat small differences as unresolved. GPU numerical nondeterminism is plausible but unproven.

## What did not pass

At 30 updates A4, B1, B2, C1, C2 and D1 had lower validation product loss than step zero. All six produced a strictly parsed and chemically valid non-parent product. Only 18 of 72 slots were strictly parsed valid molecules, of which 15 differed from the parent. Of 72 calls, 31 reached 384 tokens. The last recognizable opening or closing tag suggested 7 limits in hypothesis, 19 in strategy, 4 in product and 1 after the product. Fifteen completions contained an exact ellipsis field. This is a generation failure even when XML field extraction succeeds. The separate prompt diagnostic holds the checkpoint, X, G, candidate seeds and token budgets fixed. No modification to production prompts or budgets is inferred from these examples.

The natural 480-row sequence had no active pair for either C arm. The matched ten-step stress fixture deliberately puts all eleven selected epoch-one anchors in each repeated batch, keeping their clean masks and sample IDs. Repeated updates are not independent evidence. The arm-specific anchors differ, so a head-to-head efficacy comparison cannot be inferred from these batches. See v3 for the blinded counterfactual materials. The independent publication sample for the critic is too small. Reciprocal controls remove the single-channel marginal shortcut, but only five distinct transitions from three papers contribute to held-out calibration.

Thirty-update independent reload, 32 validation examples, default evaluation batch budget of 1,024 tokens. Lower values are better.

| Arm | Query-mean Y NLL | Alignment | Training-mean alignment |
|---|---:|---:|---:|
| A4 | 0.42951 | — | — |
| B1 | 0.42817 | 0.33670 | 0.32133 |
| B2 | 0.42325 | 1.12008 | 1.09817 |
| C1 | 0.42785 | — | — |
| C2 | 0.42916 | — | — |
| D1 | 0.42513 | 0.38493 | 0.32133 |

The graph and descriptor objectives have different scales. None beat the corresponding constant predictor. The heads have nonzero prediction variance, but shrinkage toward the training mean remains a concern. D1 is deferred. Do not select an architecture using this table. A larger evaluation batch was about 1.31–1.33 times faster but shifted query-mean NLL by up to 0.00174. Keep the original evaluation batch size.

## Resources and gates

The 30-update K=10 samples ran at 9.88–11.93 queries per A100-hour. Naive extrapolation gives about 44–53 GPU-hours per 520-query inference run for these six arms. These are unbatched single-query extrapolations with unusually long completions and cannot establish a 24–48 hour wall deadline. Separately, the five-epoch A4 extrapolation is about 11 training hours plus 28 monitoring hours and 1.2 Extended validation hours. No early stop is assumed. The two validation panels and their timing assumptions are described in README.md.

The 30-update developer adapters are preserved under the corresponding arm on the GCP persistent volume in /mnt/covfout/sarsmith/round2/2a0b10900c. Verify the SHA-256 receipts before reuse. Never use these diagnostic adapters as production checkpoints. The A evidence volume has only 2.9 GiB free. A separate persistent path under /mnt/aigpu/be passed a write, sync and rename probe with 15.47 GiB free. B had 12.55 GiB free under /mnt/covfout/sarsmith. Reserve dedicated directories and recheck capacity at launch. No BIU capability or scheduling assumption was tested remotely during this development cycle.

No new official test generation, baseline work, production jobs or BIU submissions. A 308-query qualification run, the 1% truncation requirement, production model selection, independent review and explicit authorization are outstanding. Keep the conditional critic blocked. The review archive is a development snapshot and contains no release authorization.

## Matched-rate training stress check

The training sampler yields eleven eligible C1 anchors and 43 C2 anchors in the first epoch. The development check concentrates the eleven selected anchors per arm into a sixteen-record batch. The other five rows preserve their own masks. The margin uses identical gold product tokens on both paths, with only the strategy replaced. Each of ten updates used all eleven negative terms. Before and after measurements were in evaluation mode.

| Arm | Starting hinge | Ending hinge | Correct product likelihood higher with true context, before | After |
|---|---:|---:|---:|---:|
| C1 | 0.038694 | 0.007847 | 10/11 | 11/11 |
| C2 | 0.047731 | 0.025103 | 10/11 | 10/11 |

These are training sanity checks. They do not establish transfer to unseen publications or prove that sparse natural supervision is sufficient. The weak initial margin headroom also limits conclusions. Detailed per-pair differences appear in the workbook.

## Prompt sensitivity on new validation contexts

Use matched_summary.csv and matched_prompts.csv for comparisons at fixed checkpoint, parent, objective, method, draw position, seed and decoding budget. The six arms share the same four queries, with two calls per query. Treat the 48 attempts as repeated observations. Do not pool these data with the earlier 72 slots. The second and third prompts are development diagnostics, excluded from the test pipeline.

The original prompt had 23 token-limit events, ten literal ellipsis completions, 19 strictly parsed answers and nine valid changed molecules. The concise prompt had zero limit events, zero ellipsis completions, 29 strictly parsed answers and 28 valid changed molecules. It requested short explanations without a literal XML template. All six methods still failed to yield a strictly parsed valid changed molecule for the plasmepsin query. Zero truncations in this sample does not establish a rate below 1%. The third prompt added literal XML tag boundaries while retaining the concise wording. The separate protocol IDs prevent accidental reuse.

Chemical validity does not establish that reasoning is executed. For validation query c366af89c8bd7e171d8a15e9c95a9fc1, B2 concise draw zero hypothesized that covalent attachment to Cys366 was unimportant. Its strategy proposed removing the potential for a thioenol ether linkage. The generated product removes both aryl chlorines but retains the exocyclic double bond and the sulfur-containing ring. This edit alone does not demonstrate removal of the proposed reaction pathway. See the full prompt, hypothesis, strategy, decoded product and token IDs under evidence/b/ff9b38e135/B2/outputs/B2.

The explicit-boundary diagnostic completed 42/48 strictly, produced 40 chemically valid and 36 changed molecules, and reached the token limit five times. It improved schema compliance on these draws but failed the truncation gate. No protocol was promoted. Independent token, prompt, seed, context, checkpoint and trajectory replay covered 384 product slots and 467 calls across 38 development arm-stage combinations without generation. The fixed-batch traces and teacher-forced interventions are separate. The final regression log records 1,870 passes, 19 skips and one warning. Review the skip reasons in review5-full.log.
