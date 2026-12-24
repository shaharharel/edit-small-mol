# CovalentFormer evaluation

> **THIS REPORT CONTAINS FIXTURE DATA.** Tables marked [FIXTURE] or [PARTLY FIXTURE] are produced from synthetic inputs to exercise the pipeline and are NOT experimental results.

### T0: [FIXTURE - NOT A REAL RESULT] Per-query scores (audit trail)

| query_id | method | checkpoint | mode | split | condition | seed | n_attempts | n_unique | uniqueness | hit_D | hit_E | hit_S | hit_P | maxtan | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| q1 | m_echo | mock_ck | B | test | primary | 20261223 | 5 | 0 | 0.000 | 0 | 0 | -- | 0 | 0.000 | scored |
| q1 | m_full | mock_ck | B | test | primary | 20261223 | 5 | 4 | 0.800 | 1 | 1 | -- | 1 | 1.000 | scored |
| q1 | m_partial | mock_ck | B | test | primary | 20261223 | 5 | 2 | 1.000 | 1 | 1 | -- | 1 | 1.000 | scored |
| q2 | m_echo | mock_ck | B | test | primary | 20261223 | 5 | 0 | 0.000 | 0 | 0 | -- | 0 | 0.000 | scored |
| q2 | m_full | mock_ck | B | test | primary | 20261223 | 5 | 3 | 0.600 | 1 | 1 | -- | 1 | 1.000 | scored |
| q2 | m_partial | mock_ck | B | test | primary | 20261223 | 5 | 2 | 1.000 | 0 | 0 | -- | 0 | 0.515 | scored |

> Unscoreable cells render as '--'; a measured zero renders as 0.000.
> T1-T5 are aggregates of these rows and must reconcile against them.
> status='missing' is a cell the method was SCHEDULED for and did not produce: it is scored as a real zero and stays in every denominator. status='unsupported' is a task the method cannot express: it is held out of the denominator and is never counted as a miss.
> checkpoint and seed are columns, not footnotes: two checkpoints or two seeds are two streams and are never aggregated into one row.

### T1: [FIXTURE - NOT A REAL RESULT] Generation quality

| method | checkpoint | mode | split | condition | seed | result_class | n_queries | attempts | validity | uniqueness | novelty | distinct_non_parent_yield | diversity | median_parent_distance_iqr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m_echo | mock_ck | B | test | primary | 20261223 | primary | 2 | 10 | 1.000 | 0.000 | -- | 0.000 | -- | -- |
| m_full | mock_ck | B | test | primary | 20261223 | primary | 2 | 10 | 1.000 | 0.700 | -- | 0.700 | 0.648 | 0.587 [--] |
| m_partial | mock_ck | B | test | primary | 20261223 | primary | 2 | 10 | 0.400 | 1.000 | -- | 0.400 | 0.708 | 0.506 [--] |

> Validity and yield are computed against the SCHEDULED attempt budget. A method that returns fewer attempts gets a worse score, not a smaller denominator.
> Novelty is against the training set and is '--' when no training set was supplied, never 0.
> Every rate here is the mean of the T0 per-query values for this group, not an independent recomputation: an aggregate that cannot be reconstructed from T0 is wrong by definition.
> One row per method x checkpoint x mode x split x condition x seed. result_class='intervention' rows are NOT primary results and are never pooled with them.

### T2: [FIXTURE - NOT A REAL RESULT] Historical literature recovery at k=5

| k | method | checkpoint | mode | split | condition | seed | result_class | n | n_missing | n_unsupported | hit_direct | recall_direct | hit_episode | recall_episode | hit_series | recall_series | hit_paper | recall_paper | incremental_series_hits | incremental_paper_hits | maxtan |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5 | m_echo | mock_ck | B | test | primary | 20261223 | primary | 2 | 0 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | -- | -- | 0.000 | 0.000 | -- | 0.000 | 0.000 |
| 5 | m_full | mock_ck | B | test | primary | 20261223 | primary | 2 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | -- | -- | 1.000 | 1.000 | -- | 0.000 | 1.000 |
| 5 | m_partial | mock_ck | B | test | primary | 20261223 | primary | 2 | 0 | 0 | 0.500 | 0.250 | 0.500 | 0.250 | -- | -- | 0.500 | 0.167 | -- | 0.000 | 0.758 |

> An unavailable reference level renders '--' and is kept out of the denominator; a generation failure is kept in it.
> Incremental hits require BOTH levels to be available, otherwise '--': an unavailable level must never read as 'no hit there'.
> MaxTan is a nearest-neighbour diagnostic and never decides a hit.
> n is the SCHEDULED population: a query a method was scheduled for and produced nothing on is counted in n with a hit of 0 (see n_missing). n_unsupported is held out of n entirely -- a task a method cannot express is not a miss.
> One row per method x checkpoint x mode x split x condition x seed at this k. result_class='intervention' rows measure a disturbed prompt and MUST NOT be read as, or pooled into, the primary result.

### T3: [FIXTURE - NOT A REAL RESULT] Reasoning and pocket interventions

> T3 is reported as two subpanels. T3a disturbs the stated REASONING in the prompt; T3b substitutes the STRUCTURAL input. They are different experiments on different evidence, they are never pooled with each other, and neither is ever pooled into the primary results in T1/T2.
> scheduled_attempts, matched_queries and seeds are three distinct denominators, named separately and carrying the same meaning in both subpanels. The single 'n' column they replace meant scheduled attempts on a case row and matched query pairs on a pocket row.

### T3a: [FIXTURE - NOT A REAL RESULT] Reasoning interventions

| case_group | scheduled_attempts | matched_queries | seeds | matched_yield | crossed_yield | redirection_pp | paraphrase_drift | erroneous_edit_rise | challenge_rate | plan_quality |
|---|---|---|---|---|---|---|---|---|---|---|
| mock_case_1 | 5 | 1 | 1 | 0.400 | 0.000 | 40.000 | 0.200 | 0.200 | 1 | -- |

> Redirection is 0.5*[(p(A|A)-p(A|B))+(p(B|B)-p(B|A))] over SCHEDULED attempts. A generator emitting one edit family regardless of the hypothesis scores 0.
> Rows marked [diagnostic] are donor-swap and generic conflicting-premise arms. They measure robustness to a disturbed prompt, NOT chemical reasoning, and must not be pooled with the case redirection scores.
> Paraphrase drift bounds how much of any redirection can be called chemical: if the paraphrase moves output as much as a real hypothesis change, the model is keying on surface form.
> Susceptibility to a mistaken premise and detection of it are reported separately and never summed. Abstention is counted only when explicitly stated.
> scheduled_attempts, matched_queries and seeds are three different denominators and are printed separately. Three seeds on one query is an n of one query, not of three.
> This is an INTERVENTION panel. Its rows are never pooled into the primary results (T1/T2) and never into T3b.

### T3b: [FIXTURE - NOT A REAL RESULT] Pocket interventions

| contrast | control | arm | scheduled_attempts | matched_queries | seeds | n_eligible | n_ineligible | n_unscored | appropriate_edits_control | appropriate_edits_arm | mean_diff | ci | p_value | edit_set_redirection |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| consensus_versus_absent_gain | pocket_omitted | consensus_geometry | 5 | 2 | 1 | 2 | 0 | 0 | 0.100 | 0.300 | 0.200 | [0.200, 0.200] | 0.501 | 0.667 |
| alternative_pose_robustness | pocket_given | alternative_pose | 5 | 2 | 1 | 2 | 0 | 0 | 0.200 | 0.300 | 0.100 | [0.000, 0.200] | 1.000 | 0.500 |
| counterfactual_redirection | pocket_given | counterfactual_pocket | 5 | 2 | 1 | 2 | 0 | 0 | 0.200 | 0.100 | -0.100 | [-0.200, 0.000] | 1.000 | 0.500 |
| [secondary MaxTan] pocket_omitted | pocket_given | pocket_omitted | 5 | 2 | 1 | 2 | -- | 0 | 1.000 | 0.515 | -0.485 | -- | -- | -- |
| [secondary MaxTan] consensus_geometry | pocket_given | consensus_geometry | 5 | 2 | 1 | 2 | -- | 0 | 1.000 | 1.000 | 0.000 | -- | -- | -- |
| [secondary MaxTan] alternative_pose | pocket_given | alternative_pose | 5 | 2 | 1 | 2 | -- | 0 | 1.000 | 1.000 | 0.000 | -- | -- | -- |
| [secondary MaxTan] counterfactual_pocket | pocket_given | counterfactual_pocket | 5 | 2 | 1 | 2 | -- | 0 | 1.000 | 0.515 | -0.485 | -- | -- | -- |

> PRIMARY MEASURE: appropriate unique directional edits per SCHEDULED attempt, against each query's own prespecified approved edit. Unique is canonical identity (one molecule drawn five times is one edit); the denominator stays the schedule (five draws).
> MaxTan rows are SECONDARY and labelled. MaxTan cannot tell the direction of an edit, and the measured pocket ablation on this corpus moves it by about 0.013 Tc against the true_b noise floor. It is a nearest-neighbour diagnostic and decides nothing here.
> Every predicate has an explicit OPPOSITE, reported in the detail. A generator that makes every molecule larger scores 1.0 on 'grow_into_pocket' with no pocket information at all, so the opposed arm is what distinguishes direction from monotonicity.
> Intervals are PAIRED: the arms are matched per query (same parent, same budget, one input changed). An unpaired interval would be wider than the design earns and would let a genuine null read as lack of power. A null is the expected result here and has to stay reportable as one.
> n_eligible counts queries carrying a prespecified approved edit; n_ineligible counts those that do not and n_unscored those with no usable denominator. Both are COUNTED, not dropped: a contrast computed on three queries of a forty-query subset is a different experiment from one computed on forty.
> counterfactual_redirection is the FALSIFICATION arm. If a pocket from a different protein redirects the chemistry no more than removing the pocket does, the model is not reading the pocket and no gain in the other contrasts is evidence of structural reasoning.
> The three contrasts are never averaged into one 'pocket effect'.
> This is an INTERVENTION panel. Its rows are never pooled into the primary results (T1/T2) and never into T3a.
> Falsification verdict: not_reading_pocket - a pocket from a DIFFERENT protein changes the approved-edit yield by an amount whose paired interval includes zero: the model is not reading the pocket, and no gain in the other contrasts is evidence of structural reasoning.

### T4: [FIXTURE - NOT A REAL RESULT] Historical covalent programmes

| programme | protocol | method | k | n_support_excluded | n_support_identity_conflicts | n_known | n_future | n_improved | n_unsuccessful | n_unknown | known_hit_at_k | known_recall_at_k | future_hit_at_k | future_recall_at_k | improved_hit_at_k | improved_recall_at_k | unsuccessful_hit_at_k | unsuccessful_recall_at_k | best_measured_recovered_improvement | improvement_criterion | evidence_coverage | comparable_evidence_coverage | maxtan_at_k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mock_programme | chronological_replay | m_full | 1 | 0 | 0 | 1 | 3 | 1 | 1 | 1 | 0.000 (0/1) | 0.000 | 1.000 (1/1) | 0.333 | 1.000 (1/1) | 1.000 | 0.000 (0/1) | 0.000 | 10.000 | IC50_nM lower_is_better >=2.0x, prespecified 2025-12-01 | 1.000 | 1.000 | 1.000 |
| mock_programme | chronological_replay | m_full | 5 | 0 | 0 | 1 | 3 | 1 | 1 | 1 | 1.000 (1/1) | 1.000 | 1.000 (1/1) | 1.000 | 1.000 (1/1) | 1.000 | 1.000 (1/1) | 1.000 | 10.000 | IC50_nM lower_is_better >=2.0x, prespecified 2025-12-01 | 1.000 | 1.000 | 1.000 |
| mock_retrospective_fgfr4 | retrospective_analogue_recovery | m_full | 1 | 1 | 1 | -- | -- | 1 | 1 | 1 | -- | -- | -- | -- | 1.000 (1/1) | 1.000 | 0.000 (0/1) | 0.000 | 10.000 | IC50_nM lower_is_better >=2.0x, prespecified 2025-12-01 | -- | 1.000 | 1.000 |
| mock_retrospective_fgfr4 | retrospective_analogue_recovery | m_full | 3 | 1 | 1 | -- | -- | 1 | 1 | 1 | -- | -- | -- | -- | 1.000 (1/1) | 1.000 | 1.000 (1/1) | 1.000 | 10.000 | IC50_nM lower_is_better >=2.0x, prespecified 2025-12-01 | -- | 1.000 | 1.000 |

> Echoes (the input molecule returned) are excluded from hits. A high hit rate beside a high echo rate means the model is copying, not designing.
> TWO PROTOCOLS, read per row from its own 'protocol' cell. 'chronological_replay' scores against a dated cutoff and reports n_known/n_future. 'retrospective_analogue_recovery' has NO cutoff: publication dates are not read, not required and never inferred, and the chronological cells render '--' because the category does not exist for that row -- not because it measured zero. The two protocols are never pooled, and the retrospective one never falls back to the chronological path when dates are missing: an order derived from list position or identifier would manufacture the very thing the chronological experiment tests.
> n_support_excluded counts the programme's own context compounds, which are served to the model and are therefore held OUT of every recovery reference set. Scoring recovery against compounds the model was shown measures transcription, not design.
> Support exclusion is per MOLECULE and task-wide, on canonical identity: a molecule marked support anywhere in a programme card cannot be recovered anywhere in it, whatever its other records say or how they are spelled. n_support_identity_conflicts counts records that are not themselves marked support but whose molecule is -- a legitimate card shape (one compound, several measurement records) and also what a duplication bug looks like, so it is reported rather than hidden behind a silently smaller reference set.
> CHRONOLOGICAL REPLAY: a step is scored against successors published AFTER its as_of date, which are the hidden future answers and never appear in model inputs. Compounds already public at the cutoff are 'known' recovery, reported separately and never pooled.
> FOUR INDEPENDENT CATEGORIES. 'known' and 'future' are CHRONOLOGY -- when a compound was published. 'improved' and 'unsuccessful' are EXPERIMENT -- whether comparable evidence (same endpoint, same assay context, both values present) meets a criterion prespecified before scoring. A compound published later is not thereby a better compound.
> n_unknown counts future successors whose outcome the evidence does not settle. It is reported, never assigned to either outcome arm: improved + unsuccessful is NOT the future set, and reading it as such would credit or debit the model for compounds the literature does not resolve.
> Every rate is labelled with the K it was computed at. Several prefix budgets appear as separate rows carrying their own k.
> Mol1 is NOT averaged into these rows; it is T5.
> Every cell is recomputed from the programme card (dated steps, dated successors, their measurements) and the generated candidates by programs.historical.score_step. A manifest that supplies a finished hit, recall, coverage or improvement figure is REFUSED, not preferred -- including a reference that asserts its own 'successful'/'improvement'.
> Geometry thresholds (C3/C4) are PROVISIONAL and not yet validated against reference complexes; verdicts resting on them may move.

### T5: [FIXTURE - NOT A REAL RESULT] ZAP70 Mol1

| method | attempts | c1 | c2 | c3 | c4 | distinct_c4_proposals | unscored | unscored_no_pose | unscored_imposed_bond | unscored_pose_mismatch | pose_adduct | pose_coverage | cost | blinded_examples |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m_posed | 5 | 1.000 | 0.800 | 0.667 | 1.000 | 1 | 3 | 1 | 1 | 0 | 0 | 0.800 | -- | 2 |
| m_echo | 3 | 0.000 | -- | -- | -- | 0 | 0 | 0 | 0 | 0 | 0 | -- | -- | 2 |

> A SINGLE case. Never averaged into T4: one case has no sampling distribution, and folding it into a programme mean would give it the weight of a population.
> Anchor residue is CYS346. Anything labelled Cys560 predates the May-2026 correction.
> The 0.469 MAE figure is RETRACTED (one-leg pair leakage worth 0.163 MAE). The honest rebuild is 0.723.
> C4 is pre-reaction geometry and remains UNVALIDATED: crystallography cannot observe it. A covalent bond imposed during complex construction never earns productive geometry.
> c1-c4 are recomputed from the candidate structures by scoring.cascade.run_cascade, with any supplied pose (molblock + anchor coordinate + declared bond) passed through. Without a pose C3 and C4 are UNSCORED, not failed: 'unscored_no_pose' carries that count and is a statement about the EVIDENCE. 'unscored_imposed_bond' is a pose whose covalent bond was fixed during complex construction, which can never earn productive geometry. A manifest that supplies a finished c1-c4 figure is REFUSED, not preferred.
> Geometry thresholds (C3/C4) are PROVISIONAL and not yet validated against reference complexes; verdicts resting on them may move.
> The row above is the FULL candidate stream and stays the headline result. T5-prefix below reports the same stream cut at each approved prefix; the largest prefix reproduces this row by construction.

### T5-prefix: [FIXTURE - NOT A REAL RESULT] ZAP70 Mol1 at each approved prefix

| method | k | n_attempts | n_delivered_short_of_k | n_qualified | n_failed | n_unscored | distinct_c4_proposals | c1 | c2 | c3 | c4 | unscored_no_pose | unscored_imposed_bond | unscored_pose_mismatch | pose_adduct | pose_coverage |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m_posed | 1 | 1 | no | 1 | 0 | 0 | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 0 | 1.000 |
| m_posed | 3 | 3 | no | 1 | 1 | 1 | 1 | 1.000 | 1.000 | 0.667 | 1.000 | 0 | 1 | 0 | 0 | 1.000 |
| m_posed | 5 | 5 | no | 1 | 2 | 2 | 1 | 1.000 | 0.800 | 0.667 | 1.000 | 1 | 1 | 0 | 0 | 0.800 |
| m_echo | 1 | 1 | no | 0 | 1 | 0 | 0 | 0.000 | -- | -- | -- | 0 | 0 | 0 | 0 | -- |
| m_echo | 3 | 3 | no | 0 | 3 | 0 | 0 | 0.000 | -- | -- | -- | 0 | 0 | 0 | 0 | -- |
| m_echo | 5 | 3 | yes | 0 | 3 | 0 | 0 | 0.000 | -- | -- | -- | 0 | 0 | 0 | 0 | -- |

> Each row is the FIRST N of one ordered candidate stream, cut by AttemptStream.prefix(k) -- the same single mechanism T1/T2 and T3b use. No prefix caused a generation, a docking or a cofold; every K is a view of candidates that were already produced and already scored.
> n_unscored is NOT n_failed. A candidate that was never scored (no pose, a pose of another molecule, a bond imposed during complex construction) has not failed, and a denominator that merged the two would report a pass rate about a population that does not exist. n_qualified + n_failed + n_unscored = n_attempts at every K.
> c1-c4 are CONDITIONAL rates: each divides by the candidates actually scored at that stage within the prefix, never by the unscored ones.
> n_delivered_short_of_k = true means the method returned fewer candidates than this K. The row is computed over what was delivered and n_attempts states it; the budget is never met by generating more.
> The whole-stream row in T5 above is PRESERVED and is the headline result. The largest prefix reproduces it by construction, so the two agree.
