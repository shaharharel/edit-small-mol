# Native extraction reproducibility review, 1 January 2027

**Decision** Keep new batches stopped. The reader changes have not demonstrated interchangeable scientific coverage. No contract, checker or prompt text was edited. Do not merge partially checked readings or use historical counts as extraction targets.

## Design

The original panel consists of GPT-3K workspaces 000–003. Each has a single historical GPT submission per paper in the original timing ledger. Only doc_107267 also occurs in the Claude shared set. Its historical GPT/Claude directed-label Jaccard is 0.800. A second historical GPT comparison for this entire panel would be fabricated.

A separate panel was fixed before looking at confirmation outputs. Among papers with two accepted historical GPT submissions, sort by SHA-256 of UTF-8 "dual-v93-confirm-20270101-" followed by the doc identifier, take the first 20 and pack four fresh groups of five, ordered within each by document identifier. The two historical readings follow ledger order. New workers saw the original scientific assets, not the answer key. The panel measures repeatability conditional on two historical passes.

Historical Codex 0.162.1 and current 0.180.0 reported gpt-6.1-terra, high effort. Historical execution allowed unrestricted writes and new execution used workspace-write. The first 20 initial prompts matched archived logs, including the same instruction to follow the frozen files. Five papers per thread, maximum three checker turns per paper. Correction feedback depends on actual errors. The historic service revision, hidden context and complete cached-token breakdown cannot be recovered from console logs.

The initial replay took 1,676 active seconds versus 3,542. Its 160 command events and 68 tool-call events are nested and not additive. The original logs show 221 exec events. Original final session token banners sum to 856,900. New cumulative session totals were 16,878,677 input, 16,352,172 cached and 71,614 output tokens including 10,368 reasoning tokens. These counters do not establish billing or decoding speed. Five historical papers logged hex-encoded commands, but the other 15 also ran much longer (2,472 versus 1,181 seconds). Less work, different tooling and unobserved serving speed cannot be disentangled.

## Context intervention

All four initial readers received the completeness instruction in rule 4. In two contexts portions of the contract around lines 392–424 could not be found in returned tool text, including table handling. Increasing the tool output limit to 50,000 did not prevent clipping. A separate experimental presentation supplied the same START_HERE, brief, rules and clarifications verbatim in order directly in the developer context, retaining the user prompt. All eight full-context threads (repeat and confirmation) contained the entire contract. This changes presentation and has not been adopted for production.

Across the 17 papers passing all three new arms, the historical / initial / limit repeat / direct context counts were 456 / 331 / 376 / 369 pairs, 898 / 539 / 711 / 594 outcomes and 25 / 11 / 13 / 19 hypothesis-bearing episodes. Across all 20 papers, initial / limit repeat / direct context passed 18 / 20 / 19. Direct context still failed doc_105418 on directions for incomparable observations. Treat this as a diagnostic, not proof that context explains the differences.

## Independent confirmation

The checker accepted 20 drafts. Worker checkers crashed for doc_17565 and doc_57903 before the draft existed. Coordinator fallback rechecking could accept the later files without confirming worker completion. Both are quarantined. A receipt check now prevents automatic promotion of such native Codex drafts. Original artifacts remain available for sensitivity analysis.

On 18 receipt-confirmed papers, distinct directed label pair Jaccard was 0.737 historical versus historical and 0.613 / 0.594 against the new readings. Historical coverage was 65.4% / 60.8%. The paired differences from historical agreement were −12.4 and −14.3 percentage points with 95% paper-bootstrap intervals [−26.6, 3.8] and [−27.1, 6.0] from 10,000 draws. Neither establishes equivalence or a statistically resolved decline. Hypothesis presence Jaccard on shared pairs was 0.370, 0.621 and 0.256 respectively. Text overlap is a lexical proxy only. The new readings contain 402 pairs, 1,082 outcomes and 17 hypothesis-bearing episodes versus 541 / 1,704 / 32 and 625 / 1,975 / 29.

## Review and disposition

On the first matched 18, 250 historical outcomes belonged to absent label pairs, 27 new outcomes to new-only pairs, and shared pairs lost a net 134 outcomes. The resulting shortfall is 357. Inspect the source before assigning fault. For example doc_49694 explicitly compares 13 with 24a and 14 with 24b. Both are absent in the initial reading. In doc_13401 rigidity moved into strategy. In doc_45352 the published rationale about the bicyclic core was missed. Multiple doc_99259 episodes use one histidine rationale. Censored intervals with the same bound are not evidence of numerical equality.

Use the separate outcome review flags to triage uncertain comparisons, with independent source adjudication for missing decisions, table coverage, parent choice, units and assay direction. Keep original readings and disagreements separately, without count quotas, silently inferring unsupported edges, or overwriting raw answers. The reviewer has not adjudicated every pair and outcome. A change to scientific instructions or direction rules requires separate versioning and approval.
