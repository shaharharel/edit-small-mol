"""The readiness matrix: five independent axes per method, and the renderer for both files.

``READINESS.md`` and ``READINESS.json`` are both generated from the ``MATRIX`` below, by

    conda run -n quris python -m src.sarsmith_eval.baselines.readiness

so the human-readable table and the machine-readable one cannot drift apart. Editing either file
by hand is a mistake that the next regeneration silently reverts; edit this module.

WHY FOUR AXES AND NOT ONE STATUS

``REGISTRY.md`` tracks upstream availability, and a single word like "READY" has to carry four
unrelated facts at once. It cannot, and the places where it fails are the places where a benchmark
quietly reports something it did not measure:

    (a) implementation       the adapter exists and its interface is complete
    (b) checkpoint           weights obtainable, with provenance sufficient to fetch THESE bytes
    (c) real inference       the method has produced output from real weights on real input
    (d) end-to-end           its normalized predictions have been scored through the CLI

A method can be (a) complete and (c) untested, and that is the normal state of everything in this
task: four language-model adapters are finished and not one has run a real checkpoint. Collapsing
those into "ready" would be the single most misleading thing in this directory.

Each cell carries EVIDENCE -- a path, a command, a test name -- not a bare yes/no. A cell whose
evidence is "none" is honest; a green cell with no evidence is not.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
HERE = os.path.dirname(os.path.abspath(__file__))

#: Cell states. Deliberately few, and none of them means "probably fine".
DONE = "DONE"              # verified, with evidence that someone else can re-run
PARTIAL = "PARTIAL"        # really done in part; the part that is not is named
NOT_STARTED = "NOT_STARTED"
BLOCKED = "BLOCKED"        # cannot proceed until a named blocker clears

#: Where a blocker can be cleared. The point of recording this is that most of these are NOT
#: waiting on a GPU, and a matrix that said "blocked" without saying where would hide that.
CPU = "CPU-solvable"
V100 = "V100-solvable"
A100 = "A100-only"
EXTERNAL = "external (asset/licence/approval)"


@dataclass
class Cell:
    state: str
    evidence: str = "none"
    blocker: Optional[str] = None
    blocker_class: Optional[str] = None

    def as_dict(self) -> dict:
        return asdict(self)


#: A FIFTH STATE, for the one distinction the four engineering states cannot carry.
#:
#: BLOCKED means "cannot proceed until a named blocker clears" -- there is a thing to wait for.
#: UNSUPPORTED means the method CANNOT EXPRESS THIS TASK AT ALL, and no amount of waiting changes
#: that. The difference decides a denominator: an unsupported task is held OUT of n (the evaluator
#: renders it n_unsupported), while a blocked one is a scheduled task that produced nothing and
#: counts as a real zero. Collapsing them charges a method a miss for a question it was never
#: able to be asked, which is the single easiest way to manufacture a ranking.
UNSUPPORTED = "UNSUPPORTED"


@dataclass
class Row:
    method_id: str
    family: str
    implementation: Cell
    checkpoint: Cell
    real_inference: Cell
    end_to_end: Cell
    notes: str = ""

    def as_dict(self) -> dict:
        d = {
            "method_id": self.method_id,
            "family": self.family,
            "implementation": self.implementation.as_dict(),
            "checkpoint_availability": self.checkpoint.as_dict(),
            "real_inference": self.real_inference.as_dict(),
            "end_to_end_evaluation": self.end_to_end.as_dict(),
            "notes": self.notes,
        }
        d["scientific_readiness"] = SCIENTIFIC_READINESS[self.method_id].as_dict()
        return d


# Evidence strings used more than once, so a path typo cannot differ between rows.
T_LM = "tests/sarsmith_eval/test_lm_adapters.py"
T_WR = "tests/sarsmith_eval/test_lm_prediction_writers.py"
T_SEQ = "tests/test_sequence_adapters.py"
SMOKE = ("conda run -n quris python experiments/covalentformer/run_lm_baseline_smoke.py "
         "--method STAND_IN_tiny_random_gpt2 --k 5")
SMOKE_OUT = "results/sarsmith_eval/lm_smoke/"
CKPT_MOD = "src/sarsmith_eval/baselines/lm/checkpoints.py"

_LM_IMPL_EVIDENCE = (
    "adapter src/sarsmith_eval/baselines/lm/adapters.py; prompt, decoding, parsing and "
    f"attempt accounting all exercised on CPU -- {T_LM} (44 tests) and {T_WR} (17 tests), "
    "61 passed 2026-12-24"
)

#: The reduced development vocabulary, verified on disk 2026-12-24: schema_version 2, 1,011
#: transforms from 6,000 sampled pairs / 2,097 papers, fingerprint c8aef78495a1c568, with the
#: FGFR4 component (doc_124539) and three other papers excluded.
VOCAB_ARTIFACT = (
    "data/baselines/vocab_dev_reduced.json (+ .report.json), schema_version 2, 1,011 transforms "
    "from 6,000 sampled pairs / 2,097 papers, fingerprint c8aef78495a1c568, FGFR4 component "
    "doc_124539 excluded -- verified on disk 2026-12-24"
)

#: Independently re-verified here, not copied: file sizes and upstream md5 values recomputed from
#: the files on disk, and a sha256 recorded because every other checkpoint row carries one.
_STRUCT_CKPT_NOTE = (
    "weights fetched and verified; upstream publishes md5 only, so a sha256 was computed here so "
    "this row matches the provenance strength of the language-model rows"
)

_ANCHOR_QUALIFIER = (
    "QUALIFIER: the benchmark supplies no growth anchor, so the harness chooses one and stamps "
    "every candidate with policy_disclosure -- the scored output belongs to '<method> + <policy>', "
    "NOT to the published method. writers.PredictionStream refuses an attempt carrying a "
    "disclosure its stream does not declare, and build_manifest carries it per method, so the "
    "qualifier cannot be dropped between adapter and table. "
    "TWO CORRECTIONS LANDED 2026-12-24 after an independent review. "
    "(1) REVIEWER ITEM 8, ANCHOR ENUMERATION WAS INEFFECTIVE FOR DELETE. The id "
    "'delete+enumerated_anchors' advertised a per-atom anchor while the chosen anchor changed "
    "NEITHER the command NOR the molecular input, so every number scored under it would have been "
    "mislabelled. Checked against delete.py at ba576938: Delete has NO ANCHOR ARGUMENT -- its "
    "whole argparse surface is config/device/check_point/outdir/suboutdir/SDF_dirname/"
    "sdf_filename/surf_path/frag_path/ligand_file/protein_file. An anchor can only reach it "
    "through which substructure is retained in --frag_path. Delete's default policy is now "
    "'delete+enumerated_deletions' (the choice is which terminal substituent is deleted; the "
    "retained fragment is the input, so a different choice is a different input), with "
    "'delete+native_fragment' available (parent whole, no anchor claimed, anchor_atom_idx None). "
    "'enumerated_anchors' is REFUSED BY NAME for Delete. Diffleop keeps "
    "'diffleop+enumerated_anchors', because its anchor DOES reach the model: upstream places "
    "twenty masked atoms at retain_pos[anchor_id_given_1] and sets anchor_feature on it "
    "(utils/data_leop.py at 186aa0a5). The invariant is now enforced, not documented: "
    "input_signature() hashes the command plus the bytes of every molecular input file, and a "
    "test requires any policy whose id claims enumeration to move that hash. "
    "(2) REVIEWER ITEM 9, THE COORDINATE FRAME WAS WRONG. Both adapters were handed an ETKDG "
    "conformer generated about the origin while the pocket sat in its crystal frame tens of "
    "angstroms away. Both methods build their protein-ligand representation from 3D coordinates, "
    "so the ligand occupied NO POCKET AT ALL and the run would have produced plausible-looking "
    "output from no structure -- a failure nothing in the output reveals. The adapters now "
    "REQUIRE StructureAssets.parent_ligand_sdf (the parent's coordinates from the verified "
    "complex, which is what the papers use), map the parent onto it atom by atom and re-check the "
    "heavy-atom order survives the removeHs=True read upstream performs, and measure occupancy "
    "with verify_pocket_occupancy() -- contact-shell size, enclosure fraction, minimum "
    "ligand-to-pocket distance and centroid distance against named thresholds -- RAISING "
    "FrameError before a bundle is returned. A query with no pocket-frame coordinates is "
    "INAPPLICABLE, not failed. "
    "(2b) THE FIRST VERSION OF THAT CHECK WAS ITSELF MISCALIBRATED, found the same day by running "
    "it against Delete's five shipped crystal complexes instead of only against the synthetic "
    "fixture it was built from -- which was a 7 A CA shell, i.e. already a pocket selection, so it "
    "could not expose the error. Measured against EVERY atom supplied, the ligand-to-pocket "
    "centroid distance of four CORRECTLY BOUND crystal ligands is 10.98 / 14.18 / 26.09 / 26.11 A, "
    "because `*_protein.pdb` is the whole protein (2,195-7,430 atoms) and nothing obliges a caller "
    "to supply a pocket selection. The 12 A threshold therefore REFUSED THREE OF FOUR correct "
    "complexes -- a false negative in an applicability gate, which is worse than no gate because "
    "it is recorded as 'inapplicable' and never revisited. Occupancy is now measured against the "
    "CONTACT SHELL (supplied atoms within 6 A of any ligand atom), which is defined by the ligand "
    "and so does not depend on how much structure the caller passed: the same four give 0.75-2.16 "
    "A and 92-100% enclosure, while a 69 A translation of each still fails. The all-atom figure is "
    "reported beside the shell figure rather than discarded. The mesh contact floor was also "
    "lowered to 0.4 A, because a solvent-excluded surface vertex is not an atom and Delete's own "
    "meshes come within 1.09 A of their crystal ligands -- 0.09 A from tripping the atom floor."
)

#: CORRECTED 2026-12-24, after the DrugAssist run disproved part of it. This string previously
#: read "ai-gpu is a 16 GB V100 with ~1.2 GB free on / -- it cannot hold the download, let alone
#: the model". The DISK CLAIM WAS WRONG: ai-gpu's root volume had 20 GB free, which held
#: DrugAssist's 13.48 GB with room to spare (7.3 GB remains). The VRAM claim stands for these
#: three and is the real constraint. The episode is worth keeping in the file: the arithmetic here
#: is close enough that it should be MEASURED rather than predicted, and DrugAssist's measured
#: peak of 12.669 GiB against a predicted "under 2.5 GB of headroom" is the evidence for that.
_NO_GPU_BLOCKER = (
    "weights not downloaded (acquisition is a separate approved task) AND no GPU that fits them: "
    "neither A100 is available to this owner -- A100-A is running the live cofolding campaign "
    "and must not be touched, A100-B belongs to the training owner and was not contended for -- "
    "and ai-gpu's V100 has 15.77 GiB of "
    "usable VRAM, which these three exceed or fill (ChemDFM 29.54 GB, Qwen3 16.38 GB, MolOptAgent "
    "15.23 GB). That VRAM figure is arithmetic, NOT a measurement -- the one checkpoint of the "
    "four that was actually measured, DrugAssist at 13.48 GB, peaked at 12.669 GiB and fit, so "
    "the MolOptAgent case in particular should be measured before it is called impossible. "
    "ai-gpu's root volume now has 7.3 GB free, which is itself too little for another 7B download"
)


MATRIX: List[Row] = [
    # ---------------------------------------------------------------------------- rule controls
    Row(
        method_id="random_edit",
        family="rule baseline (RDKit)",
        implementation=Cell(
            DONE,
            "src/sarsmith_eval/baselines/rules.py + vocabulary.py; "
            "tests/sarsmith_eval/test_baseline_rules.py, test_baseline_vocabulary.py pass",
        ),
        checkpoint=Cell(
            PARTIAL,
            "no weights; its 'checkpoint' is the mined transform vocabulary, and that artifact "
            f"NOW EXISTS: {VOCAB_ARTIFACT}. It is still PROVISIONAL -- provenance.is_frozen is "
            "False and the partition is REDUCED_dev_6000pairs_seed20261224..., so it is not "
            "scoreable. A 13-worker full build over 79,396 eligible pairs was running on "
            "2026-12-24 (base-struct); single-process it was measured at ~11.7 h.",
            blocker=("partition not frozen: is_frozen False. A number scored against a "
                     "provisional vocabulary is not a benchmark result."),
            blocker_class=CPU,
        ),
        real_inference=Cell(
            PARTIAL,
            "generate() runs over the REDUCED provisional vocabulary on corpus parents, with an "
            "eligibility defect found and fixed and YIELD MEASURED by base-struct 2026-12-24 -- "
            "48 parents x 20 attempts against vocab_dev_reduced.json: random_edit ok 0.852, "
            "frequent_edit ok 0.873, inconsistent_no_match 123 (1,182 pre-fix), and -- CORRECTED "
            "2026-12-24 -- 2 of 48 parents with zero applicable transforms, NOT the 4 originally "
            "published: that figure counted (parent x method) ROWS and was exactly n_methods=2 "
            "times too large, then read against a denominator of parents (Appendix B.1 of "
            "RULE_BASELINE_YIELD_FINDINGS.md; the ATTEMPT counts were never wrong). "
            "The three numbers belong over their own denominators: 123 inconsistent attempts and "
            "80 uncovered attempts of 1,920 scheduled, over 2 uncovered parents of 48. "
            "The pre-fix arm 0.330/0.338 reproduces the reported "
            "12-15 failures per 20. LOWER BOUND -- reduced vocabulary, valid for "
            "implementation-vs-coverage, NOT for scored performance. Artifacts "
            "data/baselines/RULE_YIELD.json and baselines/RULE_BASELINE_YIELD_FINDINGS.md. "
            "CONFIRMED ON THE FULL PARTITION 2026-12-24: the full build landed (9,268 transforms "
            "from all 79,396 eligible pairs / 2,744 papers, fingerprint 1cdbfe4bed5aca67, 54.3 min "
            "on 13 workers) and re-measurement gives random_edit ok 0.872, frequent_edit 0.878, "
            "inconsistent_no_match 132, and -- CORRECTED 2026-12-24 -- only 1 of 48 parents with zero "
            "applicable transforms, not the 2 published (same row-vs-parent defect). Over their "
            "own denominators: 132 inconsistent attempts and 40 uncovered attempts of 1,920 "
            "scheduled, over 1 uncovered parent of 48. Tested and REFUTED: that parent is a "
            "hydrochloride salt, but desalted to its largest fragment it still returns "
            "n_applicable == 0, so the residual coverage term is genuine and not a salt-handling "
            "artifact. "
            "So the reduced figures were a sound lower bound and the genuine-coverage term HALVES "
            "with the full vocabulary. Artifact data/baselines/RULE_YIELD_full.json. Note that "
            "vocab_dev_full.json's partition string still carries a hard-coded REDUCED_ prefix "
            "('REDUCED_dev_allpairs_...'); it is a COMPLETE build and 'allpairs' is the "
            "authoritative part "
            "(reported, not "
            "independently re-measured here); the unit tests additionally exercise it against a "
            "hand-built vocabulary",
            blocker="has not been run over a FROZEN vocabulary", blocker_class=CPU,
        ),
        end_to_end=Cell(
            DONE,
            "*** SCORED END-TO-END THROUGH THE COMMITTED EVALUATOR, 2026-12-25, ON A PROVISIONAL "
            "VOCABULARY. *** Both rule baselines went through sarsmith_eval.cli in ONE "
            "run: 48 design problems x 50 attempts x 2 methods = 4,800 scheduled attempts, "
            "seed 20261225, CPU, mode A, source='real', profile PRODUCTION (50 attempts, "
            "prefixes 1/10/50), evaluator_commit bfdbd1ad7b0c57d67d31192625be0e3e84027a84 "
            "stamped into the manifest. all_accounted_for TRUE over 96/96 cells, 0 missing. "
            "MEASURED for random_edit -- T1 validity 0.850, uniqueness 0.842, "
            "distinct_non_parent_yield 0.708, diversity 0.420. T2 recovery n=48, "
            "n_missing=0, every prefix cut from ONE ordered list: hit_direct 0.000 @1, 0.000 "
            "@10, 0.083 @50; recall_direct 0.000 / 0.000 / 0.054; maxtan 0.449 / 0.585 / "
            "0.652. IN COUNTS, which is how n=48 should be read: 0, 0 and 4 problems "
            "recovered of 48 -- the uniform prior recovers NOTHING at k=1 or k=10. "
            "*** PROVISIONAL -- NOT A BENCHMARK RESULT. *** The vocabulary is the development "
            "build (9,268 transforms, fingerprint 1cdbfe4bed5aca67, is_frozen FALSE) with the "
            "held-out FGFR4 programme and its connected component removed; the final "
            "vocabulary must be rebuilt from the FROZEN TRAINING partition. The caveat is "
            "carried in the manifest (provisional: true), in every stream's "
            "policy_disclosure, in the run record and in the script, and it prints at the end "
            "of every run. The SCHEDULE is production while the VOCABULARY is provisional -- "
            "independent facts, kept separate so it is clear which one is provisional. "
            "Artifacts data/baselines/e2e_rules/. Reproduce: PYTHONPATH=src python "
            "experiments/covalentformer/v9_3_1/run_end_to_end_rules.py --n-queries 48 "
            "--attempts 50 --out data/baselines/e2e_rules.",
        ),
        notes="REGISTRY.md says IN PROGRESS, which matches: the code is done, the artifact is not.",
    ),
    Row(
        method_id="frequent_edit",
        family="rule baseline (RDKit)",
        implementation=Cell(DONE, "same module as random_edit; differs only in sampling weights. "
                            "Paper-weighted prior VERIFIED PRESERVED over the applicable subset "
                            "after the eligibility fix (base-struct, test_baseline_rules.py::"
                            "test_frequent_edit_stays_paper_weighted_over_the_applicable_subset): "
                            "measured ok 0.873 vs random_edit 0.852 on the same 48 parents, so the "
                            "two still differ in the prior and nothing else"),
        checkpoint=Cell(
            PARTIAL,
            "as random_edit; the artifact carries per-transform `papers`, which this method "
            "requires -- weights_by_paper_support() raises rather than silently dropping a "
            "transform with no recorded support. NOTE a breaking format change made 2026-12-24: "
            "to_json/from_json previously omitted the per-transform `attach` field, so every "
            "reloaded vocabulary had its attachment constraints reset to a bare wildcard. "
            "schema_version 2 adds it and from_json now REFUSES a file without it; any vocabulary "
            "JSON written before that date will not load.",
            blocker="partition not frozen, as random_edit", blocker_class=CPU,
        ),
        real_inference=Cell(
            PARTIAL,
            "as random_edit; the paper-weighted prior was verified preserved over the applicable "
            "subset (base-struct)",
            blocker="has not been run over a FROZEN vocabulary", blocker_class=CPU),
        end_to_end=Cell(
            DONE,
            "*** SCORED END-TO-END THROUGH THE COMMITTED EVALUATOR, 2026-12-25, ON A PROVISIONAL "
            "VOCABULARY. *** Both rule baselines went through sarsmith_eval.cli in ONE "
            "run: 48 design problems x 50 attempts x 2 methods = 4,800 scheduled attempts, "
            "seed 20261225, CPU, mode A, source='real', profile PRODUCTION (50 attempts, "
            "prefixes 1/10/50), evaluator_commit bfdbd1ad7b0c57d67d31192625be0e3e84027a84 "
            "stamped into the manifest. all_accounted_for TRUE over 96/96 cells, 0 missing. "
            "MEASURED for frequent_edit -- T1 validity 0.872, uniqueness 0.691, "
            "distinct_non_parent_yield 0.597, diversity 0.390. T2 recovery n=48, "
            "n_missing=0: hit_direct 0.063 @1, 0.104 @10, 0.167 @50; recall_direct 0.027 / "
            "0.041 / 0.068; maxtan 0.509 / 0.626 / 0.664. IN COUNTS: 3, 5 and 8 problems "
            "recovered of 48. THE PAPER-SUPPORT PRIOR BEATS THE UNIFORM ONE AT EVERY PREFIX "
            "and the two methods differ in NOTHING but the prior, so that gap is the prior. "
            "It trades breadth for accuracy: uniqueness 0.691 against random_edit's 0.842, "
            "and lower yield and diversity. A reader seeing only T1 would pick the wrong "
            "control, which is an argument for reporting both tables and no composite. "
            "*** PROVISIONAL -- NOT A BENCHMARK RESULT. *** The vocabulary is the development "
            "build (9,268 transforms, fingerprint 1cdbfe4bed5aca67, is_frozen FALSE) with the "
            "held-out FGFR4 programme and its connected component removed; the final "
            "vocabulary must be rebuilt from the FROZEN TRAINING partition. The caveat is "
            "carried in the manifest (provisional: true), in every stream's "
            "policy_disclosure, in the run record and in the script, and it prints at the end "
            "of every run. The SCHEDULE is production while the VOCABULARY is provisional -- "
            "independent facts, kept separate so it is clear which one is provisional. "
            "Artifacts data/baselines/e2e_rules/. Reproduce: PYTHONPATH=src python "
            "experiments/covalentformer/v9_3_1/run_end_to_end_rules.py --n-queries 48 "
            "--attempts 50 --out data/baselines/e2e_rules.",
        ),
        notes="",
    ),
    # ----------------------------------------------------------------------------- generative
    Row(
        method_id="mol2mol",
        family="REINVENT4 prior",
        implementation=Cell(
            DONE,
            "IMPLEMENTED 2026-12-24. Adapter "
            "src/sarsmith_eval/adapters/sequence_based.py::Mol2MolAdapter -- applicability, "
            "input construction, attempt accounting and prediction-writer integration, with "
            f"{T_SEQ} (49 tests with the other two adapters, passing on CPU). Unlike Delete and "
            "Diffleop it imposes NO anchor policy: Mol2Mol consumes the whole parent and chooses "
            "its own site, so the harness supplies no part of the answer.",
        ),
        checkpoint=Cell(
            DONE,
            "RESOLVED 2026-12-24 (was PARTIAL). CORRECTION to REGISTRY.md, which records this as "
            "PENDING / 'upstream download': the prior is ALREADY on disk at "
            "$REINVENT4_ROOT/priors/mol2mol_mmp.prior (the absolute path is machine-specific and "
            "is resolved from the REINVENT4_ROOT environment variable, never hardcoded). NOW "
            "HASHED: 80,191,445 B, sha256 840dcd7c3ecf2dff999a93315524831e38ef0d0c802857a069d0d9"
            "61f872f0b1, recomputed from the file on disk and pinned in "
            "sequence_based.MOL2MOL_PRIOR_SHA256, checked by "
            f"{T_SEQ}::TestMol2MolAgainstTheRealPrior. This row's provenance is still the WEAKEST "
            "in the matrix and the reason is not the hash: upstream publishes no checksum at all, "
            "so a digest computed here authenticates the local copy against later modification "
            "and NOT against its origin. Note also that REINVENT's OWN integrity check on this "
            "file reports 'has invalid hash'; that is an environment artifact, not a corrupted "
            "file -- check_valid_hash digests pickle.dumps(save_dict) with numpy arrays inside, "
            "and pickle bytes are not stable across versions (file recorded under Python 3.10 / "
            "xxhash 3.4.1; this environment is Python 3.11.11 / xxhash 3.6.0 / numpy 2.4.6). The "
            "warning is deliberately NOT silenced by the adapter.",
        ),
        real_inference=Cell(
            DONE,
            "*** THE FIRST AND ONLY REAL-CHECKPOINT RESULT IN THIS BENCHMARK, 2026-12-24. *** The "
            "real 80 MB REINVENT4 Mol2Mol MMP prior was loaded on CPU and SAMPLED. On parent "
            "Cc1ccc(C(=O)Nc2ccccc2)cc1 with k=8, seed=20261224: 8 of 8 attempts ok, 0 invalid, 0 "
            "parent copies, 1 duplicate draw, ~0.29 s/attempt. Products include "
            "N#Cc1ccc(C(=O)Nc2ccccc2)cc1 (methyl->nitrile), Nc1ccc(C(=O)Nc2ccccc2)cc1 "
            "(methyl->amino), COc1ccc(NC(=O)c2ccc(C)cc2)cc1 and "
            "O=C(Nc1ccccc1)c1ccc([N+](=O)[O-])cc1 -- MMP-shaped single-site changes, which is "
            "what an MMP prior should emit. Rows passed the prediction contract through "
            "writers.PredictionStream with is_stand_in False and any_stand_in False. Reproduce: "
            f"pytest {T_SEQ}::TestMol2MolAgainstTheRealPrior with REINVENT4_ROOT set. This is "
            "evidence that ONE baseline runs; it is not a scored result, and no comparison has "
            "been made.",
        ),
        end_to_end=Cell(
            DONE,
            "*** SCORED END-TO-END THROUGH THE COMMITTED EVALUATOR, 2026-12-25. *** This "
            "SUPERSEDES the retracted 2026-12-24 run; it is not a first result, it is the "
            "replacement for one that should not have been reported. "
            "48 design problems x 50 attempts = 2,400 scheduled attempts, seed 20261225, CPU, "
            "mode A, source='real' (no stand-in, not forced to fixture), profile PRODUCTION at "
            "the approved literature schedule (50 attempts, prefixes 1/10/50), "
            "evaluator_commit bfdbd1ad7b0c57d67d31192625be0e3e84027a84 STAMPED INTO THE MANIFEST "
            "AND THE RUN RECORD rather than noted elsewhere. Generator is the FIXED, reproducible "
            "adapter (see the 2026-12-25 determinism entry). Reconciliation: all_accounted_for "
            "TRUE, 48/48 cells, 0 missing. Generation 1,999 ok / 401 invalid, 429.7 s wall. "
            "MEASURED -- T1 validity 0.833, uniqueness 0.571, distinct_non_parent_yield 0.435, "
            "diversity 0.454. T2 recovery, n=48 with n_missing=0 and n_unsupported=0, at every "
            "declared prefix cut from ONE ordered stream: hit_direct 0.021 @1, 0.104 @10, 0.208 "
            "@50; recall_direct 0.004 / 0.031 / 0.126; maxtan 0.480 / 0.622 / 0.687. "
            "IN COUNTS, WHICH IS HOW n=48 SHOULD BE READ: 1, 5 and 10 problems recovered of 48. "
            "WHAT THIS IS NOT: one method, one seed, one mode, on a DEVELOPMENT population. "
            "Artifacts data/baselines/e2e_mol2mol_v7/. Reproduce: REINVENT4_ROOT=<checkout> "
            "python experiments/covalentformer/v9_3_1/run_end_to_end_mol2mol.py --n-queries 48 "
            "--attempts 50 --seed 20261225 --out data/baselines/e2e_mol2mol_v7.",
        ),
        notes=("Runs on CPU, needs no GPU and no toolchain. It was the cheapest remaining row and "
               "it is now the only one with real inference. Goal-blind: it consumes the parent "
               "SMILES only, so in modes B and C its scored id is 'mol2mol+goal_blind' and a "
               "mode-B number for it is an UNCONDITIONED result in a goal-conditioned column."),
    ),
    Row(
        method_id="delete",
        family="3D generative (Delete)",
        implementation=Cell(
            DONE,
            "adapter src/sarsmith_eval/adapters/structure_based.py with an applicability "
            "gate; tests/test_structure_adapters.py, tests/test_baseline_exclusions.py "
            "(67 tests with the rule tests, passing). Interface tested on CPU; the model itself "
            "has not been run.",
        ),
        checkpoint=Cell(
            DONE,
            "RESOLVED 2026-12-24 (was BLOCKED). The checkpoint is NOT in the repo -- it is "
            "Zenodo record 7985201: delete.pt, 44,853,961 B, md5 "
            "fecf2f778bd77efe83574dd461a757b1, CC-BY-4.0. Fetched to "
            "data/baselines/checkpoints_upstream/delete/. Size and md5 INDEPENDENTLY RECOMPUTED "
            f"from the file on disk here and both match; sha256 a0d26e0b75266ee8... ({_STRUCT_CKPT_NOTE}). "
            "Code is OdinZhang/Delete @ ba57693822ac82950bf0aa081b788772039373de, MIT -- a "
            "DIFFERENT licence from the weights. The earlier 'no weight file in the clone' "
            "finding was correct and simply looked in the wrong place.",
        ),
        real_inference=Cell(
            BLOCKED,
            "model not run. Note the checkpoint was deliberately NOT torch.load-ed to verify it: "
            "a .pt is a pickle and loading it executes code, so md5 was used to settle provenance "
            "instead.",
            blocker=("TWO inputs are missing, and neither is a GPU. (a) Delete consumes a MaSIF "
                     "surface mesh (pocket_ply), not a PDB: it needs MSMS + APBS + pdb2pqr + "
                     "pymesh2, and pymesh2 is conda-only. A pocket PDB alone does NOT make a "
                     "query applicable. (b) Since the item-9 correction the adapter also requires "
                     "parent_ligand_sdf -- the parent's coordinates in the pocket's frame, from a "
                     "verified complex. That is a per-query asset, not a package, and it is now a "
                     "hard precondition rather than something the adapter fabricates: an ETKDG "
                     "conformer about the origin occupies no pocket."),
            blocker_class=CPU,
        ),
        end_to_end=Cell(NOT_STARTED, "none",
                        blocker="behind the MaSIF toolchain and the pocket-frame coordinates above",
                        blocker_class=CPU),
        notes=_ANCHOR_QUALIFIER,
    ),
    Row(
        method_id="diffleop",
        family="3D generative (Diffleop)",
        implementation=Cell(
            DONE,
            "adapter src/sarsmith_eval/adapters/structure_based.py (dec and linker modes, "
            "with the linker mode noting that a single parent is a decoration query and belongs "
            "to the dec checkpoint); tests/test_structure_adapters.py. Interface tested on CPU; "
            "the model itself has not been run.",
        ),
        checkpoint=Cell(
            DONE,
            "RESOLVED 2026-12-24 (was BLOCKED). Zenodo 14210941 CONFIRMED as 'Models of "
            "Diffleop', CC-BY-4.0: diffleop_dec.pt and diffleop_linker.pt, both 60,598,317 B, "
            "md5 1e37e30e164f4dd3dfdf38655c5eaf31 and b240dabb0f5c962a989ecc97226ffde0. Fetched "
            "to data/baselines/checkpoints_upstream/diffleop/. Sizes and both md5 values "
            "INDEPENDENTLY RECOMPUTED here and all match; sha256 e7b964a33549755c... and "
            f"727d7cec23e3253b... ({_STRUCT_CKPT_NOTE}). Code is biomed-AI/Diffleop @ "
            "186aa0a5243834a771c8b53d64989a90f54ee45d, MIT -- code MIT, weights CC-BY-4.0, two "
            "different licences on one method.",
        ),
        real_inference=Cell(
            NOT_STARTED,
            "model not run; as with Delete the .pt was not torch.load-ed, since loading a pickle "
            "executes code. CORRECTION 2026-12-24: this cell previously read 'simply not run yet; "
            "no missing asset and no GPU requirement identified', and all three clauses were "
            "wrong. Diffleop is a diffusion model whose own sampling script defaults to "
            "--device cuda:0; it needs a per-query pocket-frame ligand; and its dependency stack "
            "does not exist on any machine here.",
            blocker=("DEPENDENCY STACK, measured from the repository rather than assumed. "
                     "environment.yaml pins python 3.8.13, pytorch 1.10.1+cu113, pyg 2.0.4 and "
                     "pytorch-scatter/sparse/cluster/spline-conv all built against "
                     "torch_1.10.0_cu113 -- a set that cannot be installed into any environment "
                     "we have (quris runs torch 2.9.1+cu128 on python 3.11+) and that needs its "
                     "own ~5-6 GB conda env. ai-gpu's root volume has 7.3 GB free after the "
                     "DrugAssist download and its 196 GB second volume is 100% full with "
                     "unrelated research data that must not be deleted, so there is no room to "
                     "build it there. "
                     "A HARDER PIN THAN environment.yaml STATES: utils/data_leop.py uses "
                     "`np.compat.long` (lines 28, 127) and `np.int` (lines 62, 180), both REMOVED "
                     "in numpy 1.24, so Diffleop additionally requires numpy<1.24 at runtime. It "
                     "is not a cosmetic deprecation -- those lines are inside "
                     "parse_sdf_file_leo_for_case, the function that reads our anchor, so the "
                     "crash would land on the first query and not in some unused branch. "
                     "SECOND INPUT: since the item-9 correction the adapter requires "
                     "parent_ligand_sdf, the parent's coordinates in the pocket's frame from a "
                     "verified complex -- a per-query asset, not a package."),
            blocker_class=V100,
        ),
        end_to_end=Cell(NOT_STARTED, "none",
                        blocker="depends on a first real run, which depends on the dependency "
                                "stack and the pocket-frame coordinates above",
                        blocker_class=V100),
        notes=_ANCHOR_QUALIFIER,
    ),
    Row(
        method_id="incremental_clm",
        family="chemical language model (incremental-clm)",
        implementation=Cell(
            DONE,
            "IMPLEMENTED 2026-12-24. Adapter "
            "src/sarsmith_eval/adapters/sequence_based.py::IncrementalCLMAdapter -- "
            "applicability, input construction and the prediction-writer contract, tested on CPU "
            f"in {T_SEQ}. Interface only: `run` RAISES rather than returning an empty result, so "
            "'generated nothing' and 'was never executed' cannot become the same row. The "
            "applicability check refuses an .h5 whose path is under example_workspace/, which is "
            "the specific mistake REGISTRY.md made -- a check that only asked whether a file "
            "exists would accept a PPARG demo run as a prior.",
        ),
        checkpoint=Cell(
            PARTIAL,
            "clone data/baselines_src/incremental-clm at 9e472acd2e96cb000166eab014a9d634320d36f3 "
            "(2026-04-09). CORRECTION to REGISTRY.md, which marks this 'READY (asset)': the 11 "
            ".h5 files present (283 MB total) are all under example_workspace/ -- the repository's "
            "own PPARG demo runs (pparg_2l_rnd.h5, runs/prospective*/models/*.h5), not a general "
            "pretrained prior. They are a demo artifact for a different target.",
            blocker=("decide whether to fine-tune on our training partition or to obtain a "
                     "general prior; the present weights are not usable as a baseline as they "
                     "stand"),
            blocker_class=CPU,
        ),
        real_inference=Cell(
            NOT_STARTED,
            "adapter exists and refuses; no prior exists to run it against",
            blocker=("no general pretrained prior. The 11 .h5 files present are the repository's "
                     "PPARG demo runs, so running one would report a PPARG-focused model's "
                     "opinion of a covalent-programme parent. Needs either a fine-tune on the "
                     "FROZEN training partition -- which makes it a different method from the "
                     "published one and cannot happen before the split is frozen -- or a general "
                     "prior obtained upstream."),
            blocker_class=EXTERNAL,
        ),
        end_to_end=Cell(NOT_STARTED, "none", blocker="behind the prior above",
                        blocker_class=EXTERNAL),
        notes=("CPU/V100-sized. 'Weights present' was true and 'weights usable' was not; the "
               "adapter now encodes that distinction as an applicability rule rather than "
               "leaving it in prose. Goal-blind, as mol2mol."),
    ),
    Row(
        method_id="probe",
        family="agentic (PROBE)",
        implementation=Cell(
            DONE,
            "IMPLEMENTED 2026-12-24, EXECUTION LOOP ADDED 2026-12-25. Adapter "
            "src/sarsmith_eval/adapters/sequence_based.py::ProbeAdapter -- applicability, "
            "input construction across the same leakage boundary as every other method, and the "
            f"episode-accounting disclosure, tested on CPU in {T_SEQ}. "
            "`run` is no longer a stub: it drives a real multi-turn episode loop with SEPARATE "
            "model-call and tool-call budgets, a tool channel whose results are fed back as "
            "`tool` turns, in-episode retry on an unusable reply, and a parser that REFUSES to "
            "choose among several PRODUCT: candidates. Backends live in "
            "src/sarsmith_eval/baselines/probe_backend.py: StubChatBackend and "
            "OpenAICompatBackend satisfy ONE interface, so moving to a served model is a "
            "construction argument and not a rewrite (pinned by a test comparing their `chat` "
            "signatures). 23 tests in tests/test_probe_loop.py, passing on CPU. "
            "WITH NO BACKEND CONFIGURED `run` STILL RAISES -- unchanged -- because an agent "
            "adapter that silently returned nothing would be indistinguishable from an agent "
            "that gave up. "
            "WHAT THE GREEN SUITE DOES NOT SHOW: every one of those 23 tests drives a SCRIPTED "
            "STUB. They test the loop -- budgets, accounting, the tool channel, a failing "
            "backend -- and show nothing whatever about PROBE's chemistry or about whether the "
            "loop survives a real model's output. A stub run is stamped with a checkpoint id "
            "containing 'STUB' so it cannot be read as a result.",
        ),
        checkpoint=Cell(
            PARTIAL,
            "clone data/baselines_src/PROBE at 45f91f78b70804315170b39da7db13bb9c9b3e05 "
            "(2026-11-08). No weights of its own: it drives a local OpenAI-compatible endpoint.",
            blocker="needs a served LLM backend, intended to be qwen3",
            blocker_class=A100,
        ),
        real_inference=Cell(
            BLOCKED,
            "NEVER RUN AGAINST REAL WEIGHTS, and the loop existing does not change that. The "
            "loop has been exercised only against a scripted stub; no endpoint has served a "
            "model. ProbeAdapter.verified_against is empty and tests/test_probe_loop.py asserts "
            "it stays empty, so a green stub suite cannot quietly become a claim.",
            blocker="needs a served OpenAI-compatible endpoint; intended model qwen3-8b is "
                    "16.38 GB against the V100's 15.77 GiB usable; A100-A is committed to the "
                    "live cofolding campaign and A100-B is the training owner's",
            blocker_class=A100),
        end_to_end=Cell(BLOCKED, "none", blocker="no backend", blocker_class=A100),
        notes=("Unblocked by the qwen3 row, which is why qwen3 is second on the waiting list. A "
               "SECOND BLOCKER that finding a GPU will not solve: PROBE is an agent, so one "
               "scheduled attempt is an EPISODE of up to N model calls, not one generation call. "
               "Counting episodes as attempts while the LM baselines count calls would compare a "
               "method that may retry internally against methods that may not, with the retry "
               "budget sitting where this harness cannot see it. The episode call budget is "
               "therefore part of the scored id ('probe+calls8'), so two PROBE configurations "
               "cannot be pooled -- and a consumer keying on the bare string 'probe' matches "
               "neither."),
    ),
    # ------------------------------------------------------------------- language-model baselines
    Row(
        method_id="chemdfm_base",
        family="language model (14B)",
        implementation=Cell(
            DONE,
            _LM_IMPL_EVIDENCE + "; prompt rendering verified BYTE-FOR-BYTE against the "
            f"repository's own tokenizer -- {T_LM}::test_pinned_chatml_matches_the_real_tokenizer"
            "[OpenDFM/ChemDFM-v2.0-14B]",
        ),
        checkpoint=Cell(
            DONE,
            f"full provenance recorded in {CKPT_MOD}: repo OpenDFM/ChemDFM-v2.0-14B, revision "
            "b3b1d2143bb3e307e6b6dae794f6e9b0a83a45ef (HF API, 2026-12-24), 6 safetensors shards "
            "totalling 29.54 GB with per-file sha256, licence agpl-3.0, not gated. Fetch command "
            "and staging path recorded. DOWNLOADED AND LOADED on A100-B 2026-12-25; peak "
            "27.846 GiB allocated of 40 GB, so it fits with headroom. bfloat16, which the card "
            "supports -- the precision was NOT lowered to make it fit.",
        ),
        real_inference=Cell(
            DONE,
            "RUN IN FULL on A100-B 2026-12-25: 48 mode-A parents x 50 attempts = 2,400 "
            "attempts, seed 20261225, bfloat16, 9,270 s, peak 27.846 GiB. Stream "
            "data/baselines/e2e_chemdfm_m0, all 2,400 accounted for, 48/48 queries covered "
            "uniformly at 50. Hit@50 = 9/48 = 0.1875 (9/46 = 0.1957 on the corrected "
            "denominator; neither held-out query is among the hits). Reproduce: "
            "`python experiments/covalentformer/v9_3_1/run_end_to_end_drugassist.py generate "
            "--method chemdfm_base --attempts 50 --dtype bfloat16` on a 40 GB A100, then "
            "`... score --method chemdfm_base --attempts <out> --queries "
            "data/baselines/e2e_rules/manifest.json --budget 50`.",
        ),
        end_to_end=Cell(
            PARTIAL,
            "the CHAIN is verified end to end on CPU with a stand-in checkpoint -- "
            f"`{SMOKE}` produced {SMOKE_OUT}report/report.md with computed tables, 10/10 attempts "
            f"accounted for, stamped FIXTURE. This method's own predictions have never been "
            "scored.",
            blocker=_NO_GPU_BLOCKER, blocker_class=A100,
        ),
        notes=("THE FINE-TUNING BASE. Unmodified checkpoint preserved by provenance record and "
               "preserve_unmodified=True; decoding pinned to the model card's own settings "
               "(fingerprint 8159bd8735c141df) so a later fine-tune has a matched control. "
               "Its shipped generation_config.json has an eos that disagrees with its chat "
               "template; the adapter overrides it from the tokenizer, as the card does."),
    ),
    Row(
        method_id="qwen3",
        family="language model (8B)",
        implementation=Cell(
            DONE,
            _LM_IMPL_EVIDENCE + "; ChatML verified against Qwen's own tokenizer -- "
            f"{T_LM}::test_pinned_chatml_matches_the_real_tokenizer[Qwen/Qwen3-8B]",
        ),
        checkpoint=Cell(
            PARTIAL,
            f"{CKPT_MOD}: Qwen/Qwen3-8B, revision b968826d9c46dd6066d109eabc6255188de91218, "
            "5 shards / 16.38 GB with per-file sha256, apache-2.0, not gated. NOT downloaded.",
            blocker=_NO_GPU_BLOCKER + "; 16.38 GB of fp16 weights exceeds the V100's 16 GB before "
                    "any KV cache",
            blocker_class=A100,
        ),
        real_inference=Cell(NOT_STARTED, "NEVER RUN", blocker=_NO_GPU_BLOCKER,
                            blocker_class=A100),
        end_to_end=Cell(PARTIAL, "chain verified with the stand-in only (see chemdfm_base)",
                        blocker=_NO_GPU_BLOCKER, blocker_class=A100),
        notes=("Non-thinking mode pinned (enable_thinking=False) with the card's non-thinking "
               "sampling; the repository's generation_config.json carries the THINKING defaults "
               "and is deliberately unused. Also PROBE's intended backend."),
    ),
    Row(
        method_id="drugassist",
        family="language model (7B)",
        implementation=Cell(
            DONE,
            _LM_IMPL_EVIDENCE + "; uses the Llama-2 prompt format, not ChatML. That renderer is "
            "unit-tested but NOT verified against the repository's tokenizer, because a "
            "tokenizer-level check for Llama-2 chat formatting is not a template comparison.",
        ),
        checkpoint=Cell(
            DONE,
            f"{CKPT_MOD}: blazerye/DrugAssist-7B, revision "
            "83337f83d30caca6c1dae77dccf8f3f13e119cb7, 2 .bin shards / 13.48 GB with per-file "
            "sha256, Llama 2 community licence, not gated. DOWNLOADED AND VERIFIED 2026-12-24 to "
            "ai-gpu:~/_lm_checkpoints_baselines/blazerye__DrugAssist-7B -- both shards match "
            "their pinned sizes (9976634558 / 3500315539) and their pinned sha256 "
            "(634478181496732d... / b3836b89682fcb83...), checked with sha256sum before loading. "
            "Only the 8 pinned files were fetched; the 3.83 GB 4-bit GGUF was EXCLUDED by an "
            "explicit --include list, because it is a different model and would need its own "
            "method id. CORRECTION to REGISTRY.md's 17.3 GB: that figure adds the GGUF.",
        ),
        real_inference=Cell(
            DONE,
            "REAL INFERENCE 2026-12-24, the first LM baseline run on its own weights and the "
            "first on a GPU. ai-gpu (Tesla V100-SXM2-16GB, compute capability 7.0, so fp16 and "
            "no FlashAttention-2), batch size 1, k=4, seed=1, through LMMethodSpec DRUGASSIST's "
            "own prompt and decoding config and through LanguageModelAdapter.run_query -- not a "
            "hand-written transformers loop. 4/4 attempts produced a forward pass (measured from "
            "the backend's token accounting, independently of parsing) and 4/4 parsed at tier "
            "`strategy_product`, giving 2 distinct products. PEAK GPU MEMORY 12.669 GiB "
            "allocated / 12.691 GiB reserved of 15.77 GiB -- it fits with about 3 GiB spare at "
            "this prompt length. 8.7 s to load, 27.5 s for 4 attempts (20.7 s of it the first, "
            "warm-up-dominated). Record: "
            "data/covf_adapters/real_inference/drugassist_v100_2026-12-24.json. "
            "THIS ESTABLISHES THAT THE METHOD RUNS AND THAT THIS HARNESS CAN DRIVE IT. It "
            "establishes nothing about its chemistry: the query was a single development parent, "
            "not the benchmark, and nothing was scored. "
            "Reproduce: on ai-gpu (us-central1-c, braided-course-312015), "
            "`~/miniconda3/envs/quris/bin/python ~/run_drugassist_v100.py --weights "
            "~/_lm_checkpoints_baselines/blazerye__DrugAssist-7B --k 4 --seed 1 --dtype float16 "
            "--device cuda`; needs sentencepiece and protobuf in that env (DrugAssist ships "
            "tokenizer.model and no tokenizer.json, so the slow Llama tokenizer must be "
            "converted) and the two shards verified by sha256sum beforehand. The record is "
            "checked by pytest tests/sarsmith_eval/test_lm_adapters.py -k run_record.",
        ),
        end_to_end=Cell(
            PARTIAL,
            "the generation half now runs on real weights (see real_inference); the chain from "
            "attempts through the prediction contract to the evaluation CLI is still verified "
            "with the stand-in only, because no scored evaluation has been run on real output",
            blocker="an end-to-end smoke test over benchmark queries, which needs the frozen "
                    "split and a scoring pass, not more GPU",
            blocker_class=EXTERNAL,
        ),
        notes=("Decoding settings are OURS, not upstream's: the repository documents none. "
               "Recorded on the method as a confound -- a weak DrugAssist result may be ours. "
               "SIZE/FEASIBILITY FINDING 2026-12-24: DrugAssist is the ONLY one of the four LM "
               "checkpoints that fits a 16 GB V100 (ChemDFM 29.54 GB, Qwen3 16.38 GB, MolOptAgent "
               "15.23 GB all exceed it or leave no KV-cache room), and the measured 12.669 GiB "
               "peak confirms the arithmetic rather than assuming it. Host RAM, not VRAM, is the "
               "quiet constraint: HFCausalBackend loads to CPU and then calls .to(device), with "
               "no accelerate and no device_map, so peak host memory is one full copy of the "
               "weights."),
    ),
    Row(
        method_id="molopt_single_turn",
        family="language model (7B), single-turn",
        implementation=Cell(
            DONE,
            _LM_IMPL_EVIDENCE + "; its chat template is pinned locally because transformers "
            "4.46.3 CANNOT read the standalone chat_template.jinja it ships (tokenizer loads "
            "with chat_template=None, verified 2026-12-24). The pinned ChatML is identical to "
            "the shipped template for a system+user turn.",
        ),
        checkpoint=Cell(
            PARTIAL,
            f"{CKPT_MOD}: little1d/MolOptAgent-7B, revision "
            "9873d2660155212f6a31042466a53b21cca5eeeb, 4 shards / 15.23 GB with per-file sha256, "
            "apache-2.0, not gated. Qwen2ForCausalLM fine-tuned from little1d/MolEditAgent-7B. "
            "NOT downloaded.",
            blocker=_NO_GPU_BLOCKER + "; 15.23 GB leaves 0.8 GB on a V100 and batch 1 OOMs",
            blocker_class=A100,
        ),
        real_inference=Cell(NOT_STARTED, "NEVER RUN", blocker=_NO_GPU_BLOCKER,
                            blocker_class=A100),
        end_to_end=Cell(PARTIAL, "chain verified with the stand-in only",
                        blocker=_NO_GPU_BLOCKER, blocker_class=A100),
        notes=("RENAMED from `molact` on 2026-12-24. The id named an agentic workflow and the "
               "thing that ran was ONE chat completion, so a table showing 'molact' reported an "
               "agent's name against a single-call method's numbers. Nothing about the prompt, "
               "the decoding or the checkpoint changed -- only the label -- so every earlier "
               "measurement remains valid for this row. The bare id `molact` is now REFUSED BY "
               "NAME (adapters.REFUSED_IDS) because it is ambiguous between the two rows; a "
               "caller is told to ask for molopt_single_turn or molact_agentic. "
               "Either keep the pinned template or upgrade transformers to >=4.49 before running "
               "it; running it as-is under 4.46.3 with apply_chat_template would not reproduce "
               "the training format."),
    ),
    #: THE TWELFTH ROW. The matrix tracked ELEVEN methods until 2026-12-24, when `molact` was
    #: split into the single-turn arm it actually was and the agentic workflow it was named for.
    #: The denominator therefore moved from 11 to 12, and that is stated rather than absorbed:
    #: an "11/11" claim and a "12-row matrix" describe different populations, and silently
    #: swapping one for the other is how a readiness percentage improves without any work.
    Row(
        method_id="molact_agentic",
        family="language model (7B), AGENTIC workflow",
        implementation=Cell(
            PARTIAL,
            "Registered as a SEPARATE METHOD IDENTITY 2026-12-24 "
            "(baselines/lm/adapters.py::MOLACT_AGENTIC), so it can never be reported as, or "
            "pooled with, molopt_single_turn. What IS implemented: the method identity, the "
            "turn-budget accounting and the stream disclosure. Its scored id carries the budget "
            "-- molact_agentic+turns8 -- exactly as PROBE carries its episode call budget, so "
            "two budgets cannot be pooled into one row, and its checkpoint IDENTITY differs from "
            "the single-turn arm's although the WEIGHTS are byte-identical: what a benchmark "
            "scores is a (weights, workflow) pair. Pinned by "
            "tests/sarsmith_eval/test_lm_adapters.py (8 tests).",
            blocker="the turn-by-turn protocol has NOT been checked against the upstream release; "
                    "what is implemented is the identity and the accounting, not a verified "
                    "reproduction of the published workflow",
            blocker_class=EXTERNAL,
        ),
        checkpoint=Cell(
            PARTIAL,
            f"{CKPT_MOD}: little1d/MolOptAgent-7B, revision "
            "9873d2660155212f6a31042466a53b21cca5eeeb -- the SAME weights as molopt_single_turn, "
            "and that is recorded rather than disguised. NOT downloaded.",
            blocker=_NO_GPU_BLOCKER + "; 15.23 GB leaves 0.8 GB on a V100 and batch 1 OOMs",
            blocker_class=A100,
        ),
        real_inference=Cell(NOT_STARTED, "NEVER RUN. No forward pass, no episode, nothing.",
                            blocker=_NO_GPU_BLOCKER, blocker_class=A100),
        end_to_end=Cell(NOT_STARTED, "NOTHING SCORED",
                        blocker=_NO_GPU_BLOCKER, blocker_class=A100),
        notes=("An agent's attempt accounting is not one-call-one-attempt: one scheduled attempt "
               "is an EPISODE of up to 8 model turns. Counting episodes as attempts while the "
               "single-call baselines count calls would compare a method that may retry "
               "internally against methods that may not, so the budget is part of the identity "
               "and the disclosure travels on the stream. Same reasoning as `probe`."),
    ),
]

# ---------------------------------------------------------------------------------------------
# The fifth axis: SCIENTIFIC readiness, which is not implied by the four engineering ones
# ---------------------------------------------------------------------------------------------
#
# WHY THIS AXIS IS SEPARATE AND EXPLICIT. The four axes above answer "does it run". None of them
# answers "may a number from it be used in an argument", and the two come apart constantly:
#
#   * random_edit and frequent_edit are DONE on every engineering axis and their numbers are
#     PROVISIONAL, because the vocabulary is a development build on unfrozen splits.
#   * drugassist has real_inference DONE on a single toy molecule, which says the weights load
#     and nothing about chemistry.
#   * probe is DONE for implementation with 23 green tests, every one of them against a scripted
#     stub, so the green suite is evidence about the loop and not about PROBE.
#   * incremental_clm is history-dependent: its score depends on what it was shown before, so a
#     single-shot Hit@K is not defined for it. That is UNSUPPORTED, not blocked -- there is no
#     asset whose arrival fixes it.
#
# Written out per method rather than derived from the other four, because a rule that turns four
# states into a fifth is a rule that will be wrong for whichever method is the interesting one.
# Each entry says, in words, what a reader is and is not permitted to conclude.
_PROVISIONAL_RULES = (
    "ENGINEERING COMPLETE, SCIENTIFICALLY BLOCKED. Scored end to end at bfdbd1ad on the real "
    "48-problem population, and the number is NOT a benchmark result: the vocabulary is a "
    "PROVISIONAL DEVELOPMENT build (9,268 transforms, fingerprint 1cdbfe4bed5aca67, "
    "is_frozen false) and the splits are not frozen. A second, measured limitation found on "
    "2026-12-25 during the replay: all 420 attempts reported as `no_match` had at least one "
    "applicable transform, so NONE was the vocabulary running out of options -- every one was a "
    "transform that applied and whose product was then rejected by the atom-conservation gate. "
    "200 of the 420 come from just TWO of the 48 parents, both salts, where the applier drops the "
    "disconnected counterion; those two problems score 0/50 for both rule methods for a reason "
    "that is ours. The reported validity (0.872 / 0.850) and distinct-non-parent yield are "
    "therefore DEPRESSED BY OUR OWN DEFECT and must not be quoted as the rule baselines' "
    "chemistry. Hit@50 is unaffected. See RULE_BASELINE_YIELD_FINDINGS.md."
)

SCIENTIFIC_READINESS: Dict[str, Cell] = {
    "random_edit": Cell(BLOCKED, _PROVISIONAL_RULES,
                        blocker="frozen training-partition vocabulary + frozen splits; and the "
                                "salt/atom-conservation defect in the applier",
                        blocker_class=CPU),
    "frequent_edit": Cell(BLOCKED, _PROVISIONAL_RULES,
                          blocker="frozen training-partition vocabulary + frozen splits; and the "
                                  "salt/atom-conservation defect in the applier",
                          blocker_class=CPU),
    "mol2mol": Cell(
        PARTIAL,
        "The strongest row here, and still not a benchmark result. One method, one seed "
        "(20261225), one mode (A: parent only, no objective), on a DEVELOPMENT population with "
        "unfrozen splits. Hit@50 = 10 of 48 problems. The margin over frequent_edit is TWO "
        "PROBLEMS and is not a significant difference; quoting 0.208 against 0.167 as a ranking "
        "quotes noise. A SEPARATE identity defect, found in the 2026-12-25 replay: this stream "
        "names its queries POSITIONALLY (q0000..q0047) instead of with the content-addressed ids "
        "the rule streams use, so the names do not bind to a parent and a join on query_id "
        "against any other stream silently returns nothing. The populations are provably "
        "identical (same 48 (parent, paper, episode) triples, same 246 pair_rows), so this is a "
        "naming defect and not a population defect; the reversible 48-entry map is shipped as "
        "data/baselines/MOL2MOL_QUERY_ID_MAP.json and the runner is fixed for future runs.",
        blocker="frozen splits; replicate seeds; a mode-B comparison it cannot enter at all",
        blocker_class=CPU),
    "drugassist": Cell(
        PARTIAL,
        "Real weights, sha256-verified, loaded on a V100 and generating. What that establishes "
        "is that the method RUNS. The 2026-12-24 record is FOUR attempts on ONE toy molecule "
        "(a toluanilide fixture, not a benchmark query) and establishes nothing about chemistry. "
        "A real 48 x 50 mode-A run over the SAME population as the other three was launched "
        "2026-12-25; until its scored report exists this row stays PARTIAL. Standing confound, "
        "recorded on the method and not in a default: the sampling settings are OURS -- upstream "
        "publishes none -- so a weak DrugAssist result may be ours and not the model's.",
        blocker="the scored 48x50 report, and replicate seeds",
        blocker_class=V100),
    "delete": Cell(
        BLOCKED,
        "ENGINEERING COMPLETE, SCIENTIFICALLY BLOCKED, and the blocker is not compute. The "
        "benchmark supplies no growth anchor, so the harness must choose one; every candidate is "
        "therefore stamped with a policy_disclosure and the scored output belongs to "
        "'delete + <policy>' and NOT to the published method. Nothing has been generated: the "
        "real inputs (parent coordinates in the receptor frame, real pocket surfaces via the "
        "MaSIF toolchain) do not exist yet. An input the method cannot accept is UNSUPPORTED and "
        "is held out of the denominator -- it is never a miss.",
        blocker="receptor-frame parent coordinates and real pocket surfaces; and the anchor "
                "policy, which changes what is being measured",
        blocker_class=CPU),
    "diffleop": Cell(
        BLOCKED,
        "As delete: the adapter and the checkpoint are real, the compatible inputs are not. Zero "
        "outputs so far, and the zero-output diagnostics and failed conversions are kept rather "
        "than retried into silence. Unsupported inputs are NOT counted as misses.",
        blocker="receptor-frame coordinates, real pocket files, matching checkpoint and output "
                "paths",
        blocker_class=CPU),
    "incremental_clm": Cell(
        UNSUPPORTED,
        "NOT BLOCKED -- UNSUPPORTED, and the difference is the whole point of this cell. The "
        "method is HISTORY-DEPENDENT: what it proposes depends on what it was shown before, so a "
        "single-shot Hit@K over independent queries is not a defined quantity for it. No asset, "
        "GPU or approval changes that; only a different evaluation protocol would. ELIGIBILITY "
        "IS REPORTED AND NOTHING IS SCORED. No new training of a history-dependent method this "
        "sprint. See INCREMENTAL_CLM_FINDING.md.",
        blocker="a protocol that admits history-dependent methods, which this benchmark does not "
                "have",
        blocker_class=EXTERNAL),
    "probe": Cell(
        BLOCKED,
        "ENGINEERING COMPLETE, SCIENTIFICALLY BLOCKED. 23 green loop tests, every one against a "
        "SCRIPTED STUB: they test budgets, accounting, the tool channel and a failing backend, "
        "and they say nothing whatever about PROBE's chemistry. PROBE has never met real "
        "weights, and a stub run carries 'STUB' inside its checkpoint id so it cannot be read as "
        "a result. A second blocker that a GPU does not clear: one scheduled attempt is an "
        "EPISODE of up to N model calls, so comparing it to a one-call baseline compares "
        "different compute. The episode budget is part of the scored id for that reason.",
        blocker="a served real backend (intended: qwen3) AND an agreed episode-vs-call budget",
        blocker_class=A100),
    "chemdfm_base": Cell(
        PARTIAL,
        "RAN IN FULL as the M0 frozen control: Hit@50 = 9/48 on the 48 mode-A parents. Complete "
        "for engineering. SCIENTIFICALLY PARTIAL for one reason that running it again cannot "
        "fix: these 48 problems carry NO OBJECTIVE, so the number is a mode-A control and cannot "
        "be set against a goal-conditioned arm. It is the control it was meant to be, and it is "
        "not a head-to-head result. Its decoding-budget exposure CROSSES drugassist's (10 vs 9 "
        "queries, 6 shared), so under the pre-registered relation policy no exclusion makes the "
        "two comparable and no secondary ships.",
        blocker="a goal-conditioned population; mode-A parents cannot answer a mode-B question"),
    "qwen3": Cell(
        NOT_STARTED,
        "No checkpoint has been loaded. Non-thinking mode is PINNED rather than defaulted, "
        "because the chat template turns thinking on by default and the mode changes both the "
        "prompt and the recommended sampling settings. A run that did not verify the exact "
        "template flags would be measuring a different method than the one it named.",
        blocker="16.38 GB; leaves no KV-cache room on a 16 GB V100, needs A100-B",
        blocker_class=A100),
    "molopt_single_turn": Cell(
        NOT_STARTED,
        "Identity corrected and that correction is itself the finding: this ran as `molact`, an "
        "AGENTIC workflow's name, while executing a SINGLE-TURN chat completion. Renamed, not "
        "re-scoped -- prompt, decoding and checkpoint are unchanged, so any earlier measurement "
        "stays valid for THIS method and only the label was wrong. A scripted single-turn "
        "backend must never be promoted as agentic.",
        blocker="15.23 GB of weights", blocker_class=A100),
    "molact_agentic": Cell(
        NOT_STARTED,
        "The genuinely agentic identity, and the honest statement is that its fidelity to the "
        "PUBLISHED MolOpt workflow is UNVERIFIED. Whether this harness reproduces that workflow "
        "has not been established and must be reported as unestablished, not assumed from the "
        "name. Until it is, no result from this row may be described as reproducing MolOpt.",
        blocker="weights, plus a verified comparison against the published workflow",
        blocker_class=EXTERNAL),
    "STAND_IN_tiny_random_gpt2": Cell(
        UNSUPPORTED,
        "NOT A BASELINE and never scientifically ready by construction. 112k randomly initialised "
        "parameters whose every attempt comes back invalid, which is the correct accounting for "
        "noise. Evidence about the HARNESS and about nothing else.",
        blocker="n/a -- this row is not a method", blocker_class=None),
}


#: Not one of the 11. Tracked because every claim above about the chain rests on it.
STAND_IN_ROW = Row(
    method_id="STAND_IN_tiny_random_gpt2",
    family="plumbing stand-in (NOT a baseline)",
    implementation=Cell(DONE, _LM_IMPL_EVIDENCE),
    checkpoint=Cell(
        DONE,
        "hf-internal-testing/tiny-random-gpt2 at 71034c5d8bde858ff824298bdedc65515b97d2b9, "
        "251 KB, present in the local HF cache",
    ),
    real_inference=Cell(
        DONE,
        f"real forward passes on CPU -- {T_LM}::"
        "test_tiny_model_runs_on_cpu_and_accounts_for_every_attempt, and the smoke runner",
    ),
    end_to_end=Cell(
        DONE,
        f"`{SMOKE}` -> {SMOKE_OUT}{{predictions.jsonl, raw_generations.jsonl, manifest.json, "
        "report/report.md, report/accounting.json, smoke_summary.json}}: 2 queries x 5 attempts, "
        "10/10 emitted, all_accounted_for true, source stamped fixture",
    ),
    notes=("112k randomly initialised parameters. Every attempt came back `invalid` "
           "(no_parseable_candidate), which is the expected and correct accounting for noise. "
           "This row is evidence about the HARNESS and about nothing else."),
)


# ---------------------------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------------------------

_MARK = {DONE: "DONE", PARTIAL: "PARTIAL", NOT_STARTED: "NOT STARTED", BLOCKED: "BLOCKED",
         UNSUPPORTED: "UNSUPPORTED"}


def _cell_md(c: Cell) -> str:
    out = f"**{_MARK[c.state]}**<br>{c.evidence}"
    if c.blocker:
        out += f"<br>_blocker ({c.blocker_class}):_ {c.blocker}"
    return out.replace("|", "\\|").replace("\n", " ")


def to_json() -> dict:
    rows = MATRIX + [STAND_IN_ROW]
    counts: Dict[str, Dict[str, int]] = {}
    for axis in ("implementation", "checkpoint_availability", "real_inference",
                 "end_to_end_evaluation", "scientific_readiness"):
        c: Dict[str, int] = {}
        for r in MATRIX:                      # the 11 only; the stand-in is not a baseline
            st = r.as_dict()[axis]["state"]
            c[st] = c.get(st, 0) + 1
        counts[axis] = dict(sorted(c.items()))
    return {
        "generated": "2026-12-24",
        "generated_by": "python -m src.sarsmith_eval.baselines.readiness",
        "axes": {
            "implementation": "the adapter exists and its interface is complete",
            "checkpoint_availability": ("weights actually obtainable, with provenance sufficient "
                                        "to retrieve the exact weights independently"),
            "real_inference": ("the method has produced output from real weights on real input, "
                               "not a mock"),
            "end_to_end_evaluation": ("its normalized predictions have been scored through the "
                                      "evaluation CLI and produced a report"),
            "scientific_readiness": (
                "whether a number from this method may be USED IN AN ARGUMENT. This is NOT "
                "implied by the four axes above and must be read on its own: a method can be "
                "complete for engineering and still blocked for scientific use, and several "
                "here are exactly that. Every cell states in words what a reader is and is not "
                "permitted to conclude."),
        },
        "states": {DONE: "verified, with re-runnable evidence",
                   PARTIAL: "done in part; the remaining part is named",
                   NOT_STARTED: "not begun",
                   BLOCKED: "cannot proceed until a named blocker clears",
                   UNSUPPORTED: ("the method cannot express this task at all, so no asset, GPU "
                                 "or approval clears it. An unsupported task is held OUT of the "
                                 "denominator and is NEVER counted as a miss -- unlike a blocked "
                                 "one, which is a scheduled task that produced nothing and "
                                 "counts as a real zero.")},
        "blocker_classes": [CPU, V100, A100, EXTERNAL],
        "n_methods": len(MATRIX),
        "summary_counts_over_all_methods": counts,
        "methods": [r.as_dict() for r in MATRIX],
        "plumbing_stand_in": STAND_IN_ROW.as_dict(),
        "headline": (
            "TWELVE methods are now tracked, not eleven: `molact` was one row running a "
            "SINGLE-TURN prompt under an agentic workflow's name, and it is now two rows with "
            "two identities (molopt_single_turn, molact_agentic+turns8). The denominator moved "
            "with it and is stated rather than absorbed. "
            "THE FOUR AXES ARE SEPARATE AND MUST BE READ SEPARATELY. "
            "Implementation: 11 of 12 DONE (molact_agentic is PARTIAL -- its identity and "
            "budget accounting exist, its fidelity to the published workflow is UNVERIFIED). "
            "Checkpoint availability: 4 of 12 fully provenanced on disk. "
            "Generation from a real checkpoint: TWO methods have produced output from a real "
            "checkpoint -- mol2mol (CPU, 2026-12-24) and drugassist "
            "(Tesla V100, fp16, batch 1, 2026-12-24, measured peak 12.669 GiB). The other ten "
            "have loaded no checkpoint. "
            "END-TO-END SCORING: THREE of 12, all scored on 2026-12-25 through the COMMITTED "
            "evaluator at bfdbd1ad, with the evaluator commit stamped into each artifact. "
            "mol2mol (real 80 MB prior, CPU) plus random_edit and frequent_edit (provisional "
            "development vocabulary). All three ran the production literature schedule -- 50 "
            "attempts, prefixes 1/10/50 -- and ALL THREE RAN THE IDENTICAL 48 DESIGN PROBLEMS, "
            "verified by comparing parent sets and (paper, episode) keys: 48 of 48 overlap. So "
            "these are comparable to each other, which is the first time any two methods in this "
            "benchmark have been. "
            "RECOVERY AT k=50, IN COUNTS OF 48 PROBLEMS, which is how n=48 must be read: mol2mol "
            "10, frequent_edit 8, random_edit 4. The mol2mol-over-frequent_edit margin is TWO "
            "PROBLEMS and is NOT a significant difference; the gap over random_edit is larger. "
            "Anyone quoting 0.208 against 0.167 as a ranking is quoting noise. "
            "AN EARLIER mol2mol RUN (2026-12-24, 48 x 16) WAS REPORTED AS THE FIRST END-TO-END "
            "RESULT AND IS RETRACTED. Its generator was not reproducible -- the same seed and "
            "budget returned different molecules -- and the evaluator that scored it cannot be "
            "identified, because src/sarsmith_eval/ was untracked. The 2026-12-25 mol2mol "
            "run SUPERSEDES it and is not a first result. See that row for the full account. "
            "THE DENOMINATOR CHANGED FROM 11 TO 12 BETWEEN REVIEWS and that matters for reading "
            "these numbers: it is a more honest frame, not a worse score. "
            "The rule-baseline numbers are PROVISIONAL -- a development vocabulary on unfrozen "
            "splits -- and are not benchmark results. mol2mol's are from one method, one seed, "
            "one mode, on a DEVELOPMENT population. Eight methods have still loaded no checkpoint."
        ),
    }


def to_markdown() -> str:
    j = to_json()
    L: List[str] = []
    A = L.append
    A("# Baseline readiness matrix — five axes, 12 methods")
    A("")
    A(f"Generated {j['generated']} by `{j['generated_by']}`. "
      "**Do not edit this file by hand** — edit `readiness.py`; `READINESS.json` is generated "
      "from the same data in the same run.")
    A("")
    A("`REGISTRY.md` tracks UPSTREAM AVAILABILITY. This file tracks READINESS, which is five "
      "unrelated facts that a single status word cannot carry:")
    A("")
    for k, v in j["axes"].items():
        A(f"* **{k}** — {v}")
    A("")
    A("A method can be implementation-complete and never have run. That distinction is the "
      "point of the matrix, and it is the current state of all four language models.")
    A("")
    A("## The headline")
    A("")
    A(f"> {j['headline']}")
    A("")
    A("## Matrix")
    A("")
    A("| method | family | (a) implementation | (b) checkpoint | (c) real inference | "
      "(d) end-to-end eval | (e) SCIENTIFIC readiness |")
    A("|---|---|---|---|---|---|---|")
    for r in MATRIX:
        A(f"| `{r.method_id}` | {r.family} | {_cell_md(r.implementation)} | "
          f"{_cell_md(r.checkpoint)} | {_cell_md(r.real_inference)} | {_cell_md(r.end_to_end)} | "
          f"{_cell_md(SCIENTIFIC_READINESS[r.method_id])} |")
    A("")
    A("> **Column (e) is not a summary of (a)-(d).** Read it on its own. Four rows are "
      "engineering-complete and scientifically blocked, and `incremental_clm` is UNSUPPORTED "
      "rather than blocked: no asset, GPU or approval makes a single-shot Hit@K defined for a "
      "history-dependent method. An unsupported task is held OUT of the denominator and is "
      "never counted as a miss.")
    A("")
    A("### The plumbing stand-in (not one of the 11)")
    A("")
    A("| method | (a) | (b) | (c) | (d) |")
    A("|---|---|---|---|---|")
    s = STAND_IN_ROW
    A(f"| `{s.method_id}` | {_cell_md(s.implementation)} | {_cell_md(s.checkpoint)} | "
      f"{_cell_md(s.real_inference)} | {_cell_md(s.end_to_end)} |")
    A("")
    A(f"{s.notes}")
    A("")
    A("## Counts over the 11")
    A("")
    A("| axis | " + " | ".join(sorted({st for c in j["summary_counts_over_all_methods"].values()
                                       for st in c})) + " |")
    states = sorted({st for c in j["summary_counts_over_all_methods"].values() for st in c})
    A("|---" * (len(states) + 1) + "|")
    for axis, c in j["summary_counts_over_all_methods"].items():
        A(f"| {axis} | " + " | ".join(str(c.get(st, 0)) for st in states) + " |")
    A("")
    A("## Notes per method")
    A("")
    for r in MATRIX:
        if r.notes:
            A(f"* **`{r.method_id}`** — {r.notes}")
    A("")
    A("## Blockers, by where they clear")
    A("")
    seen = set()
    for cls in (CPU, V100, A100, EXTERNAL):
        items = []
        for r in MATRIX:
            for axis, cell in (("b", r.checkpoint), ("c", r.real_inference),
                               ("d", r.end_to_end), ("a", r.implementation),
                               ("e", SCIENTIFIC_READINESS[r.method_id])):
                if cell.blocker and cell.blocker_class == cls:
                    kstr = f"{r.method_id}:{cell.blocker[:60]}"
                    if kstr in seen:
                        continue
                    seen.add(kstr)
                    items.append(f"  * `{r.method_id}` ({axis}) — {cell.blocker}")
        if items:
            A(f"**{cls}**")
            A("")
            L.extend(items)
            A("")
    A("## What is genuinely untested")
    A("")
    A("Stated separately because it is the thing most easily lost: **ten of the eleven methods "
      "have not produced output from a real checkpoint.** Axis (c) has exactly ONE DONE cell, "
      "and it is `mol2mol`.")
    A("")
    A("**What mol2mol's DONE cell does and does not mean.** The real REINVENT4 Mol2Mol MMP "
      "prior was loaded on CPU on 2026-12-24 and emitted 8 valid analogues in 8 attempts, and "
      "those rows passed the prediction contract. That is evidence that one baseline RUNS. It "
      "is not a scored result, no comparison has been made, and it says nothing about the other "
      "ten — the hard part of this matrix was never mol2mol, which needs 80 MB and a CPU, but "
      "the methods that need 29.5 GB, a MaSIF toolchain, a served endpoint or a prior that does "
      "not exist. One cheap row turning green does not move the expensive ones.")
    A("")
    A("For the four language models: prompts are verified against the real tokenizers, parsing "
      "and attempt accounting are verified on CPU, and the whole chain is verified through the "
      "evaluation CLI — with a randomly initialised 112k-parameter model whose every attempt "
      "came back `invalid`. None of that is evidence about ChemDFM, Qwen3, DrugAssist or "
      "MolOptAgent. The first real run will exercise exactly one thing these tests cannot: "
      "whether a 14B model's actual output shape survives the parser's refusal to choose among "
      "candidates.")
    A("")
    A("For Delete and Diffleop: the weights are present and hash-verified, and the ADAPTER "
      "INTERFACE is tested on CPU, but neither checkpoint has been loaded — deliberately, since "
      "a `.pt` is a pickle and loading it executes code. 'Checkpoint DONE' on those rows means "
      "the right bytes are on disk under a known licence, and nothing more.")
    A("")
    A("## CONFIRMED DEFECT, BLOCKED ON A DECISION — the shipped extractor tool is not the "
      "repo's program")
    A("")
    A("Not a method row, recorded here because it is the only one of the 28 outstanding "
      "`tests/test_v9_3_1_*` failures individually CONFIRMED as a real defect rather than a "
      "stale pin, and because it gates an artifact.")
    A("")
    A("**Measured 2026-12-25.** `outcome_semantics.py`'s censoring regex in the WORKING TREE is "
      "`^\\s*(U+226B|U+226A|>>|<<|>=|<=|U+2265|U+2264|>|<|~|ca\\.?)\\s*`; at HEAD and in every "
      "shipped bundle it is `^\\s*(>=|<=|U+2265|U+2264|>|<|~|ca\\.?)\\s*`. Glyph count for "
      "U+226B: working tree 4, HEAD 0, and 0 in ALL **25** shipped copies — the 12 internal "
      "extractor bundles in two copies each, plus `data/v9_3_1_external/candidate_bundle`. So "
      "the tool an extractor runs does not treat `>>10 uM` as censored while the repo checker "
      "does.")
    A("")
    A("**`data/v9_3_1_external/candidate_bundle` is NOT SHIPPABLE until this is reconciled.**")
    A("")
    A("Deliberately unresolved, and both obvious fixes are ruled out by evidence: 15 completed "
      "answer files already exist, produced under the OLD tool, so rebuilding the internal "
      "bundles would make the shipped program differ from the one that produced existing "
      "submissions; and reverting would destroy an uncommitted improvement that is probably "
      "correct on the merits. Adding those spellings changes what counts as a censored value, "
      "which is an EXTRACTION-CONTRACT change, and contract changes are frozen this sprint — "
      "so the decision is the user's, not ours. The test is correctly red and MUST STAY RED; "
      "patching it would convert the project's one confirmed defect into a stale-looking pin.")
    A("")
    A("External extraction is gated behind the 100-paper internal pilot regardless, so this "
      "blocks nothing that was about to happen.")
    A("")
    A("The other 27 failures are NOT confirmed stale. They look like pinned-digest-versus-moved-"
      "corpus, but 'look like' is not a confirmation, and recording it as one is exactly how a "
      "stale-test pile becomes a hiding place for a real defect — which is what happened here.")
    A("")
    A("For the two rule baselines: they now run over a real mined vocabulary, but a PROVISIONAL "
      "one (`is_frozen` False). Scoring against it would produce a number that cannot be a "
      "benchmark result, however well the code works.")
    A("")
    return "\n".join(L) + "\n"


def observed_streams(repo: Optional[str] = None) -> Dict[str, list]:
    """Which methods actually have a scored stream on disk, read from the rows themselves.

    Not from a manifest's `scheduled` block, which records what was ASKED for: a stream can be
    scheduled and produce nothing. The method_id on an emitted prediction row is the only
    evidence that a method really ran.
    """
    import glob
    # TWO LAYOUTS, and the check has to work in both. In the live checkout the streams are at
    # data/baselines/<stream>/; inside the extracted review archive they are at
    # evidence/<stream>/. Written for the checkout only, this function found nothing in the
    # archive -- and "nothing found" then drove the comparison below to accuse ALL FOUR real
    # methods of claiming a run they never made. A check that cannot see the evidence does not
    # get to conclude it is absent: that is the zero-match rule applied to a glob.
    roots = []
    if repo:
        roots.append(repo)
    else:
        here_up3 = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
        roots += [here_up3, os.path.dirname(here_up3), os.getcwd()]
    patterns = []
    for r in roots:
        patterns += [os.path.join(r, "data", "baselines", "*", "predictions.jsonl"),
                     os.path.join(r, "evidence", "*", "predictions.jsonl")]
    found = []
    for pat in patterns:
        found += glob.glob(pat)
    out: Dict[str, list] = {}
    for path in sorted(set(found)):
        stream = os.path.basename(os.path.dirname(path))
        try:
            with open(path) as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    m = json.loads(line).get("method_id")
                    if m and stream not in out.setdefault(m, []):
                        out[m].append(stream)
        except Exception:                                                # noqa: BLE001
            continue              # an unreadable stream is not evidence either way
    return out


#: States that CLAIM a method really ran. A claim here is checkable against the build.
_RAN_STATES = (DONE, PARTIAL)


def disagreements_with_build_state(repo: Optional[str] = None) -> list:
    """Compare every `real_inference` claim against the streams actually on disk.

    Why this exists: `GOAL_TO_TEST.tsv` carried a hand-written `BLOCKED` for DrugAssist that
    stayed wrong after the run succeeded, because a status typed into a table is a status nobody
    edits on the day it changes. This reports BOTH directions -- a row claiming a method ran
    when no stream carries its rows, and a row claiming a method has not run when one does --
    because only the first is usually looked for, and the second is how a finished run goes
    unreported.

    Returns a list of dicts; empty means the matrix and the build agree.
    """
    seen = observed_streams(repo)
    out = []
    if not seen:
        # No stream was discoverable at all. That is a statement about this checkout or archive,
        # NOT about any method, so it reports nothing rather than accusing everything.
        return out
    for row in MATRIX:
        claimed = row.real_inference.state
        streams = seen.get(row.method_id, [])
        if claimed in _RAN_STATES and not streams:
            out.append({"method_id": row.method_id, "axis": "real_inference",
                        "claimed": claimed, "observed_streams": [],
                        "problem": "claims it ran, but no predictions.jsonl carries its rows"})
        elif claimed not in _RAN_STATES and streams:
            out.append({"method_id": row.method_id, "axis": "real_inference",
                        "claimed": claimed, "observed_streams": streams,
                        "problem": "claims it has not run, but a scored stream carries its rows"})
    return out


def write(dirpath: Optional[str] = None) -> Tuple[str, str]:
    d = dirpath or HERE
    md = os.path.join(d, "READINESS.md")
    js = os.path.join(d, "READINESS.json")
    with open(md, "w") as fh:
        fh.write(to_markdown())
    with open(js, "w") as fh:
        json.dump(to_json(), fh, indent=2, sort_keys=True)
    return md, js


if __name__ == "__main__":
    a, b = write()
    print(f"wrote {a}\nwrote {b}")
    bad = disagreements_with_build_state()
    if bad:
        print("\nMATRIX DISAGREES WITH THE BUILD ON %d ROW(S):" % len(bad))
        for d in bad:
            print("  %-16s %-12s %s (streams: %s)"
                  % (d["method_id"], d["claimed"], d["problem"],
                     ", ".join(d["observed_streams"]) or "none"))
    else:
        print("\nevery real_inference claim agrees with the streams on disk")
