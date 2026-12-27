"""Registry of findings for the consolidated advisor package.

ONE ENTRY PER CLAIM. The registry declares WHERE a number comes from; it never holds the
number itself, so the package cannot drift from the artifact the way a hand-copied table does.
The assembler reads the artifacts and refuses to publish a figure it cannot source.

TIERS, as scoped by the user:
  established          measured, with its controls, on a complete population
  exploratory          measured but under-powered, policy-dependent, or confounded
  awaiting_experiments the experiment that would settle it has not been run

MECHANICAL RULES the assembler enforces rather than trusting an author to honour:
  * every figure carries denominator, population, parse policy and fingerprint, or the field
    reads `not_recorded` -- never a guess, and `not_recorded` is listed as a gap
  * the four populations (381 panel / 353 small-molecule / 360 reference-filtered / 337 strict)
    are NEVER pooled; an entry declares exactly one
  * a source resting on a PARTIAL panel is excluded unless explicitly labelled partial, because
    four partial figures failed to survive completion on 2026-12-27, the last landing BELOW its
    own final tick (M0-Y permissive Hit@50 went 7.8% -> 9.4% -> 8.9% -> 9.4% across 128/192/
    224/256 queries and the shards are STRIDED, not a prefix)
  * series recovery is UNOBTAINABLE and may never render as 0
  * nothing may be sourced from the sealed final test set
"""

# Panel populations. An entry names one key; the assembler refuses an unknown one and refuses
# to add two together.
POPULATIONS = {
    "e2dev_381": dict(n=381, desc="E2Dev full panel, all queries"),
    "e2dev_353": dict(n=353, desc="E2Dev small-molecule subset (28 peptide-scale queries excluded "
                                 "by the approved backbone-bond rule)"),
    "e2dev_360": dict(n=360, desc="E2Dev reference-level unexposed subset (23 mixed queries sit in "
                                  "BOTH strata; the query-level rule would give 337)"),
    "e2dev_337": dict(n=337, desc="E2Dev strict unexposed subset (query-level rule: any exposed "
                                  "reference marks the whole query exposed)"),
    "e1dev_46":  dict(n=46,  desc="E1Dev panel, all queries"),
    "frozen_100": dict(n=100, desc="E2Dev reasoning panel, 100 queries in scope (reasoning-owner's "
                                   "structural-strategy population; parents resolved 381 of 381)"),
    "probe_8":   dict(n=8,   desc="load-separation probe slice, prompt-length octiles -- "
                                  "a TIMING measurement, never a scientific result"),
}

# TRAINING-SIDE population. DELIBERATELY NOT IN `POPULATIONS`: the evaluation five are E2Dev
# query subsets and this is a row/publication count over the training corpus. Keeping it in a
# separate namespace is what makes it STRUCTURALLY un-addable -- an evaluation finding cannot
# name it, and the assembler refuses if one tries. Adding a training count to an evaluation
# count is exactly the kind of sum that would look plausible in a table.
TRAINING_POPULATION = {
    "key": "training_split_v1",
    "status": "PROVISIONAL -- THE PARTITION IS DISPUTED AND IS NOT FINAL",
    "proxy_filtered_and_complete": {"train": 9659, "validation": 1174, "test": 1656,
                                    "total": 12489},
    "built_panel": {"rows": 9271, "publications": 882,
                    "derivation": "9,659 - 177 peptide - 211 monitor-overlap = 9,271"},
    "dispute": ("Our manifest column and SPLIT_ASSIGNMENT.json agree on all 12,489 rows; the "
                "reviewer's parse gives 9,398 / 1,124 / 1,967. EVERY other numeric difference "
                "between the two accounts traces to this single cause, so it is one disagreement "
                "and not many. Recorded as provisional with the disagreement NAMED, never as "
                "settled."),
    "test_side": ("COUNTS ONLY, derived from hashes, NEVER SCORED. Test-Full and Test-Clean "
                  "remain sealed and nothing in this package is derived from them."),
    "owner": "train-owner (section E)",
}

# Arms whose E2Dev generation is INCOMPLETE as of the stated read. Any figure involving one of
# these on E2Dev is partial. Verified per shard from the scoreable stream, never from a
# directory listing: a running shard has a directory from the moment it starts.
ARM_COVERAGE_E2DEV = {
    "M0-HSY": dict(shards_complete=7, of=12, queries=224, complete=False,
                   read_at="2026-12-27T16:41Z", note="7x1600 rows; shard07 RUNNING, 5 PENDING"),
    "M0-Y":   dict(shards_complete=12, of=12, queries=381, complete=True,
                   read_at="2026-12-27T16:41Z",
                   note="9x1600 + 3x1550 = 19,050 rows = 381x50; nothing left in the queue"),
    "M2":     dict(shards_complete=8, of=12, queries=256, complete=False,
                   read_at="2026-12-27T18:21Z", status="PAUSED AT A SHARD BOUNDARY",
                   boundary_recorded="stopped_between_shards_by_request, shards_done=8, "
                                     "next_shard=shard08_of12 -- the loop's OWN record, which is "
                                     "a different claim from 'the artifact looks complete'",
                   continuation_spec="data/advisor_package/M2_PAUSE_CONTINUATION_SPEC.md",
                   note="8 artifacts = 256 queries = 2,560 attempts at K=10, each verified off-host "
                        "by per-file hash (8 files == 8 distinct hashes, and the SOURCE itself "
                        "reports 8 shards with an artifact, so omission is checked from the other "
                        "side of the connection rather than from our own pass). Paused by a COOPERATIVE "
                        "stop checked only between shards so the running shard finished untouched; "
                        "no kill, nothing deleted, nothing overwritten. Outstanding: shard08-11 "
                        "(shard09-11 carry 31 queries, not 32). THIS IS A PAUSE, NOT A RESULT: no "
                        "zero, rate or comparison involving M2 on E2Dev is a panel figure, and the "
                        "gap is outstanding shards rather than a measurement. Artifacts predate "
                        "revision 229d4e3, so tokens_generated and runtime_s were NEVER MEASURED "
                        "for this arm -- absent, not zero."),
    "M1":     dict(shards_complete=12, of=12, queries=381, complete=True, read_at="2026-12-27"),
    "M3":     dict(shards_complete=12, of=12, queries=381, complete=True,
                   read_at="2026-12-27T11:22Z", note="32x9 + 31x3 = 381"),
    "mol2mol": dict(shards_complete=None, of=None, queries=381, complete=True, read_at="2026-12-27"),
    "rules_frequent": dict(queries=381, complete=True, read_at="2026-12-27"),
    "rules_random":   dict(queries=381, complete=True, read_at="2026-12-27"),
    "drugassist":     dict(queries=381, complete=True, read_at="2026-12-27",
                           note="3,810 rows = 381 x exactly 10"),
}

# A claim's `source` is a repo-relative artifact path. `arms` lets the assembler check
# completeness itself. `applies` names the provenance fields that are MEANINGFUL for this
# finding: a TIMING probe has no fingerprint and no parse policy, so reporting those as
# "not_recorded" would be an absence presented as a gap and would send a reader hunting for a
# field that does not exist. Three states, not two: recorded / not_recorded / not_applicable.
ALL_PROV = ("denominator", "parse_policy", "fingerprint", "budget")
# A FINGERPRINT IS NOT UNIVERSAL. Exact recovery and tag closure are string comparisons on
# canonical SMILES and use no fingerprint at all, so demanding one of them is the same error as
# demanding a parse policy from a timing probe. Similarity-based metrics (MaxTan, diversity,
# scaffold strata) DO use one and must declare it: an undeclared fingerprint already reversed a
# stratified conclusion in this project rather than moving a decimal.
TIMING_PROV = ("denominator",)   # a timing probe: no parse policy, no fingerprint, no budget
FINDINGS = [
    # ---------------------------------------------------------------- established
    dict(applies=("denominator", "parse_policy"), id="contract_installed", tier="established", section="baseline_comparison",
         # NO NUMBERS IN THIS TEXT. The first version of this entry carried "2,132 scorable
         # molecules against 0", written from memory, while its source artifact -- the FULL 381
         # panel -- says 3,292 against 19. The "against 0" came from the 160/224/256-query
         # partials: a zero that stopped being zero when the denominator grew, for the fourth
         # time in this project. Figures are now EXTRACTED from the artifact (see `figures`), so
         # the prose cannot drift from the number.
         claim="Training installs the output contract: the trained arm emits a closed, parseable "
               "product tag where the matched frozen control essentially does not, so its score "
               "is parser-invariant while the frozen arm's is not.",
         figures=[("queries compared", ["n_common"]),
                  ("prompts byte-identical", ["prompt_identical"]),
                  ("M1 molecules, contract policy", ["molecules", "m1_contract"]),
                  ("M0-Y molecules, contract policy", ["molecules", "m0y_contract"]),
                  ("M0-Y molecules, permissive policy", ["molecules", "m0y_permissive"]),
                  ("Hit@10 M1 contract", ["k", "FULL intersection", "10", "m1_contract"]),
                  ("Hit@10 M0-Y contract", ["k", "FULL intersection", "10", "m0y_contract"]),
                  ("Hit@10 M0-Y permissive", ["k", "FULL intersection", "10", "m0y_permissive"])],
         source="data/baselines/E2DEV_M0Y_VS_M1_FULL381.json",
         population="e2dev_381", arms=["M1", "M0-Y"],
         caveats=["Closure and molecular validity are DIFFERENT quantities and must be reported "
                  "as a 2x2, not as two marginal rates that happen to round alike.",
                  "This is an ENGINEERING result about parseability, not a chemistry result.",
                  "ON THE FULL PANEL THE FROZEN ARM OUTSCORES THE TRAINED ONE UNDER RECOVERY: "
                  "M0-Y permissive beats M1 at K=10 on the figures extracted below. The contract "
                  "result is about PARSEABILITY and must never be read as a chemistry win.",
                  "M0-Y's contract-policy molecule count is small but NOT zero on 381 queries, so "
                  "a contract-policy comparison is near-silence rather than silence, and a "
                  "paired test over it carries almost no population."]),

    dict(applies=TIMING_PROV, id="seed_determinism", tier="established", section="training_optimization",
         claim="The decode path is seed-deterministic: two independent runs over the same 8 "
               "queries produced byte-identical generations, differing only in wall clock.",
         source="data/LOAD_SEPARATION_probe_M3R.json",
         population="probe_8", arms=[],
         caveats=["Measured on task M3-R at a 256-token budget.",
                  "This is the property per-attempt reseeding buys and exactly what batching "
                  "destroys; it is why batched equivalence was declined rather than tuned."]),

    dict(applies=TIMING_PROV, id="backbone_load", tier="established", section="training_optimization",
         claim="Model load is 22-23 s, 2.5% of wall, so backbone residency across shards is not "
               "worth restructuring the write loop: 60 loads total 0.38 GPU-hours.",
         source="data/LOAD_SEPARATION_probe_M3R.json",
         population="probe_8", arms=[],
         caveats=["WARM page cache. buff/cache was 33 G against a 28 G backbone and a sibling "
                  "shard had just read the same file. Warm IS the campaign's operating condition "
                  "for 58 of 60 loads; a COLD first load is NOT measured and may be far larger "
                  "(331 s on the V100)."]),


    # ------------------------------------------------- increment 2: established
    dict(applies=("denominator", "fingerprint", "budget"), id="frozen_backbone_parity",
         tier="established", section="baseline_comparison", leads_section=True,
         claim="THE HEADLINE RESULT, not a caveat: the frozen UNTRAINED backbone is level with or "
               "above both trained arms on independent measurements at K=10 on the full panel. It "
               "ties the best scaffold-ALL column, BEATS both trained arms on the parent-copy-proof "
               "NOVEL stratum, and is second on same-paper recovery. Training's demonstrated "
               "benefit on this panel is a parseable output contract, not better design.",
         source="data/baselines/E2DEV_FULL_TABLE_WITH_M0Y.json",
         population="e2dev_381", arms=["M1", "M3", "mol2mol", "rules_frequent"],
         figures=[("M0-Y frozen: scaffold ALL", ["arms", "M0-Y_perm", "k", "10", "scaffold_hits"]),
                  ("M1 trained: scaffold ALL", ["arms", "M1", "k", "10", "scaffold_hits"]),
                  ("M3 trained: scaffold ALL", ["arms", "M3", "k", "10", "scaffold_hits"]),
                  ("M0-Y frozen: NOVEL", ["arms", "M0-Y_perm", "k", "10", "novel_scaffold_hits"]),
                  ("M1 trained: NOVEL", ["arms", "M1", "k", "10", "novel_scaffold_hits"]),
                  ("M3 trained: NOVEL", ["arms", "M3", "k", "10", "novel_scaffold_hits"]),
                  ("mol2mol: NOVEL", ["arms", "mol2mol", "k", "10", "novel_scaffold_hits"]),
                  ("NOVEL denominator", ["arms", "M1", "k", "10", "novel_n"]),
                  ("series recovery", ["arms", "M1", "k", "10", "series_recovery"])],
         caveats=["The frozen arm's figures are under the PERMISSIVE policy; its CONTRACT-policy "
                  "row is near-silence and no zero in it may be characterised.",
                  "mol2mol still leads reference recovery by a wide margin; this finding is about "
                  "TRAINED-versus-FROZEN, not about who wins the panel.",
                  "Scaffold ALL must never be read alone -- the aggregate rewards conservatism; "
                  "NOVEL is the parent-copy-proof column and is the one that separates."]),

    dict(applies=("denominator", "budget"), id="zero_of_36_intervals", tier="established",
         section="baseline_comparison",
         claim="No paired interval separates any trained arm from the untrained backbone on "
               "contamination-free references, across every K and every population tested.",
         source="data/baselines/E2DEV_DEP_FOUR_POPULATIONS.json",
         # This finding genuinely SPANS the four populations -- that is its point, since the
         # verdict is unchanged across all of them. Declaring one was my error. Spanning is not
         # POOLING: each population is reported separately and none is added to another.
         population="e2dev_360",
         spans_populations=["e2dev_381", "e2dev_353", "e2dev_360", "e2dev_337"],
         arms=["M1", "M3"],
         count_intervals=True,
         caveats=["THE 36 ARE NOT INDEPENDENT: four populations are nested subsets and the K "
                  "values are nested prefixes of one ordered stream, so the family-wise "
                  "expectation (~1.80 at alpha 0.05) is an UPPER bound on what chance would give "
                  "and the tests cannot be treated as 36 trials.",
                  "claim_level in the artifact is published_corpus_overlap; checkpoint membership "
                  "is recorded as UNKNOWN because the prior ships no pair list."]),

    dict(applies=("denominator", "fingerprint", "budget"), id="exploration_not_binding",
         tier="established", section="reasoning_quality",
         claim="Exploration is NOT the trained arms' binding constraint: they yield the most "
               "unique non-parent molecules and carry the highest internal diversity while sitting "
               "below both the frozen arm and mol2mol on recovery. So the remedy is operation "
               "specificity, not more search -- which is where reasoning-owner's rationale "
               "classes point as well.",
         source="data/baselines/E2DEV_FULL_TABLE_WITH_M0Y.json",
         population="e2dev_381", arms=["M1", "M3", "mol2mol"],
         figures=[("M1 unique non-parent (median)", ["arms", "M1", "k", "10", "unique_non_parent_median"]),
                  ("M3 unique non-parent (median)", ["arms", "M3", "k", "10", "unique_non_parent_median"]),
                  ("mol2mol unique non-parent (median)", ["arms", "mol2mol", "k", "10", "unique_non_parent_median"]),
                  ("M1 internal diversity", ["arms", "M1", "k", "10", "internal_diversity_median"]),
                  ("mol2mol internal diversity", ["arms", "mol2mol", "k", "10", "internal_diversity_median"]),
                  ("M1 references recovered", ["arms", "M1", "k", "10", "references_recovered"]),
                  ("mol2mol references recovered", ["arms", "mol2mol", "k", "10", "references_recovered"])],
         caveats=["Internal diversity must be read beside parent-copy rate: handing back the input "
                  "is not exploration.",
                  "The rationale-class share that states a goal and no operation is "
                  "reasoning-owner's measurement and is cited, never recomputed here."]),

    dict(applies=("denominator",), id="structure_cannot_adjudicate", tier="established",
         section="reasoning_quality",
         claim="Structure alone CANNOT adjudicate whether a stated strategy was implemented. A "
               "structural rule settles only a small minority of attempts unambiguously and every "
               "one of those is a REFUTATION, because a global atom count can refute a claim and "
               "never confirm one. NO IMPLEMENTATION RATE EXISTS, and that absence is a finding "
               "rather than a gap: a rate computed from refutations alone would be an artefact of "
               "what the rule can see.",
         source="data/e2dev_reasoning_panel/E2DEV_STRUCTURAL_STRATEGY_100.json",
         population="frozen_100", arms=[],
         figures=[("queries in scope", ["n_queries_in_scope"]),
                  ("claim read from", ["claim_source_primary"]),
                  ("parents resolved", ["parents_resolved_in_panel"]),
                  ("arms covered", ["arms"])],
         caveats=["This is reasoning-owner's artifact, CITED not recomputed. The full reasoning "
                  "tables are their deliverable and appear here as pending columns.",
                  "A chemist reading the sentence against the transformation is what a "
                  "confirmation would require; a deterministic split would invent a measurement."]),

    dict(applies=("denominator", "budget"), id="representative_examples", tier="exploratory",
         section="chemical_examples",
         claim="Representative chemical examples are selected by a FROZEN, seeded rule committed "
               "before the cases were drawn, so the illustrative case is the MEDIAN of its "
               "category rather than a tail. This exists because selecting an example by sorting "
               "descending on similarity twice picked a fingerprint-indistinguishable pair and "
               "presented it as typical.",
         source="data/baselines/E2DEV_REPRESENTATIVE_EXAMPLES.json",
         population="e2dev_381", arms=[],
         figures=[("cases", ["status"]), ("selection rule", ["rule"]),
                  ("rule commit", ["rule_commit"]), ("seed", ["seed"]),
                  ("parent null in the same cell", ["parent_null"])],
         caveats=["EXPLORATORY: examples illustrate, they do not measure. No rate, ranking or "
                  "claim may rest on a case.",
                  "The parent null travels in the same cell as any similarity figure, because an "
                  "arm earns roughly the null simply by returning its input."]),

    # ---------------------------------------------------------------- exploratory
    dict(applies=("denominator", "parse_policy"),
     upstream_provenance={"fingerprint": "data/baselines/E2DEV_EXPOSURE_SPLIT.json"},
     id="exposure_unexposed_split", tier="exploratory", section="baseline_comparison",
         claim="On contamination-free references the arms are mutually indistinguishable: every "
               "paired publication-clustered interval spans zero.",
         source="data/baselines/E2DEV_EXPOSURE_STRATIFIED_RECOVERY.json",
         population="e2dev_360", arms=["mol2mol", "M1", "rules_frequent", "drugassist"],
         caveats=["EXPLORATORY because our own training population overlaps the same published "
                  "corpus at 11.4% (415 of 3,647 pairs); only the chain to the EVALUATION "
                  "distinguishes the arms, and ours does not reach either panel (0 of 1,379).",
                  "The claim level is PUBLISHED-CORPUS OVERLAP, never verified checkpoint "
                  "membership: that prior ships no pair list.",
                  "The unexposed subset is a LOWER BOUND on contamination removal, not a clean "
                  "room -- an arm may be exposed through a source we cannot see."]),

    dict(applies=("denominator", "fingerprint", "budget"), id="scaffold_strata", tier="exploratory", section="benchmark_construction",
         claim="Scaffold Hit@K must never be reported as a single number: the aggregate column "
               "ranks a trained arm and DrugAssist first while they recover 15 and 2 of 381, "
               "because 85% of trivial-pass queries are hit by every arm.",
         source="data/baselines/E2DEV_SCAFFOLD_STRATA.json",
         population="e2dev_381", arms=["mol2mol", "M1", "rules_frequent", "drugassist"],
         caveats=["The NOVEL stratum is parent-copy-proof BY CONSTRUCTION and is the only column "
                  "that tracks recovery.",
                  "Per-stratum counts are small; no ranking is claimed from them."]),

    # ---------------------------------------------------- awaiting experiments
    dict(applies=ALL_PROV, id="reasoning_improves_design", tier="awaiting_experiments",
         section="reasoning_quality",
         claim="Whether reasoning improves molecular design is NOT established. On "
               "contamination-free references five arms sit within 2.2 points and one of them is "
               "an untrained frozen backbone.",
         source=None, population="e2dev_360", arms=[],
         caveats=["The objective-derangement experiment is the test and is eligible for M1, M2, "
                  "M3-R and M3-M only; mol2mol, both rule arms and P-XY are structurally "
                  "ineligible because they never receive an objective.",
                  "A real-vs-real same-objective different-seed replicate is REQUIRED as the "
                  "floor: without it a real-vs-deranged difference has no bar at all.",
                  "The shuffled-QUERY control passes for every arm and hardest for a GOAL-BLIND "
                  "one, so it measures parent-anchoring and NOT objective-conditioning."]),

    dict(applies=ALL_PROV, id="capped_exposure_control", tier="awaiting_experiments",
         section="dataset_scale",
         claim="Whether the 512-episode cap limited the trained arms is not established.",
         source=None, population="e2dev_381", arms=[],
         caveats=["The matched evidence inside a single arm points the other way: M1's exposure "
                  "doubled between its selected and next checkpoint (432 -> 849 records, 419 -> "
                  "805 products) and held-out loss got WORSE, 0.2370 -> 0.2410.",
                  "A fresh-data learning curve is the experiment; the 12,489-record archive is "
                  "an untested extrapolation, not a demonstrated cause."]),
]

# Figures that MUST carry a prominent framing rather than a footnote, per the user's scope.
PROMINENT = [
    "The frozen untrained backbone is doing more analytic work than any trained arm: three "
    "apparent trained-arm advantages dissolved against it in a single day. That is a RESULT, "
    "not a caveat.",
    "Our own corpus exposure is the LEAST bounded of any arm. ChemDFM v2.0 publishes no cutoff "
    "across 12M documents and 30M molecules, where mol2mol's corpus is pinned to ChEMBL 28. A "
    "package that reports a baseline's contamination without this sentence is partisan.",
]

# Columns this package DISPLAYS but does not produce. Named with their owner so a reader knows
# the column is pending rather than missing, and so nobody here is tempted to compute it: a
# second implementation of someone else's metric can disagree with the finding it displays.
PENDING_FROM_OWNERS = [
    dict(section="reasoning_quality", column="C: rationale-class table (goal-vs-operation shares)",
         owner="reasoning-owner", status="PENDING -- owner's deliverable, not computed here"),
    dict(section="reasoning_quality", column="D: strategy-implementation adjudication",
         owner="reasoning-owner", status="PENDING -- owner's deliverable; the structural-rule "
                                        "finding above is CITED from their committed artifact"),
    dict(section="training_optimization", column="E: expanded-training curves",
         owner="train-owner",
         status="LIVE, not pending -- M3-R training with resolved budgets, first optimizer "
                "updates recorded and a step-0 frozen monitor reproducing the production value "
                "to four decimals. Curves hand over when the run reaches its evaluation points."),
    dict(section="baseline_comparison", column="twelve-metric recovery table",
         owner="base-owner", status="PENDING -- owner's deliverable, not computed here"),
]

UNOBTAINABLE = {
    "series_recovery": "No series field exists in the authoritative panel. Series-level recovery "
                       "is UNOBTAINABLE and must never render as 0.",
    "same_target_recovery": "target_chembl_id, target, assay_id and uniprot are each present on "
                            "0 of 381 queries: there is no attribution to group by.",
}
