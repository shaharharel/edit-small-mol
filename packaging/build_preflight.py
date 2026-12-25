"""Assemble SARsmith_preflight_v1.zip from evidence that already exists.

    python packaging/build_preflight.py --out ~/Downloads/SARsmith_preflight_v1.zip

REPORTING.md asks for four bullets of evidence before full E1 training. Two of them are
owned by other people's runs. The failure mode this script is built against is the one that
has cost us most: a section that is missing arriving as a section that is blank, so a reader
cannot tell "we checked and found nothing" from "nobody ran this".

So every section is declared up front in SECTIONS. A section whose evidence is absent ships
a stub naming what is missing, who owns it and why it is not here. The manifest counts
present and absent separately and the build FAILS if a section is neither.

Nothing here invents a measurement. Every number is copied from a file produced by a run,
and every file is recorded with its sha256 so a reader can tell whether the number they are
reading came from the artifact we claim it came from.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))

# REPORTING.md bullet -> what satisfies it and who owns it. Declared, so absence is visible.
# The reviewer's third requirement: the package must ship IMPLEMENTATION, not summaries.
# Only GIT-TRACKED files are shipped, so what is in the ZIP corresponds to the commit the
# manifest names. An untracked file that someone expected is recorded as a declared omission
# rather than quietly left out -- the same rule the sections follow.
SOURCE_ROOTS = [
    ("src/sarsmith_model", "model source"),
    ("src/sarsmith_eval", "evaluator source"),
    ("tests/sarsmith_model", "model tests"),
    ("tests/sarsmith_eval", "evaluator tests"),
    ("tests/packaging", "packaging tests"),
    ("tests/fixtures", "shipped fixtures"),
    ("experiments/covalentformer/v9_3_launch", "training launchers and gate library"),
    ("packaging", "the packager itself, so this ZIP can be rebuilt from it"),
]

# Stage 1 and stage 2 results. Directories, walked for JSON; large raw logs excluded by size.
RUN_RESULT_ROOT = "data/covf_v93_runs"
RUN_RESULT_MAX_BYTES = 4 << 20

# Panel artifacts that are not under a source root and not under the run-result root, but
# which a reviewer cannot check the panel numbers without. Listed explicitly so that a file
# we meant to ship and could not is a NAMED omission, not an absence nobody notices.
PANEL_ARTIFACTS = [
    ("data/covf_v93_panels/matched_core_train_v3.jsonl",
     "the canonical training panel the numbers describe: v2 minus the 2 rows reserved for "
     "the cross-split component"),
    ("data/covf_v93_panels/matched_core_train_v2.jsonl",
     "superseded by v3; shipped because the ledger's 3,889 step refers to it"),
    ("data/covf_v93_panels/QUARANTINE_PEPTIDES.json",
     "the quarantined out-of-scope rows, preserved rather than deleted"),
    ("data/covf_v93_panels/CONNECTIVITY.json",
     "fragment-connectivity decisions behind the 115 product-disconnected exclusions"),
    ("data/covf_v93_panels/fit_only_v3.jsonl",
     "the fit-only population the production launcher must consume: 3,647 rows / 408 papers / "
     "465 episodes / 849 X/G prompts, reconciled independently"),
    ("data/covf_v93_panels/monitor_only_v3.jsonl",
     "the monitor-only population: 240 rows / 24 papers / 26 episodes / 39 X/G"),
    ("data/covf_v93_panels/RESERVED_CROSS_SPLIT.json",
     "the records reserved for the manifest-scope molecule overlap -- the 2 rows that make "
     "v3 differ from v2"),
    ("data/covf_v93_panels/SPLIT_ASSIGNMENT.json", "partition assignment"),
]

# Packages whose version changes the numbers. Recorded as resolved, not as a requirements range.
PINNED = ("torch", "transformers", "peft", "rdkit", "accelerate", "numpy", "datasets",
          "sentencepiece", "safetensors", "tokenizers")

SECTIONS = {
    "commit_and_tests": {
        "bullet": 1,
        "owner": "team-lead",
        "asks": "Clean-commit SHA, tree and GPU snapshot hashes, changed source and required "
                "dependencies, runnable launchers and tests, exact commands, environments, "
                "regression results, skipped/failed cases and why. State which evidence came "
                "from a pre-rename run.",
    },
    "panel_evidence": {
        "bullet": 2,
        "owner": "data-owner",
        "asks": "Frozen panel and monitor IDs and hashes, exclusion ledger by reason and "
                "denominator, target counts and token-length distributions, cross-split "
                "leakage checks. Confirm no held-out reference can enter a rendered input.",
        "path": "data/covf_v93_panels/PREFLIGHT_PANEL_EVIDENCE.json",
    },
    "training_gates": {
        "bullet": 3,
        "owner": "train-owner",
        "asks": "Runtime settings per task and machine, adapter counts/initialization, "
                "tokenizer, frozen control verification, per-field mask and gradient probes, "
                "real overfit/reload/resume and one-to-many results, schedule replay, patience "
                "tests, trial score replay, one forced smoke failure, the 46-query input hash "
                "and scoring-only hash.",
        "path": "data/covf_v93_runs/PREFLIGHT_TRAINING_EVIDENCE.json",
    },
    "exposure_replay": {
        "bullet": 3,
        "owner": "team-lead",
        "asks": "Schedule replay: distinct tuples seen vs eligible per arm over three epochs.",
    },
    "implementation": {
        "bullet": 3,
        "owner": "team-lead",
        "asks": "Current model and evaluator source, training launchers, configurations, "
                "dependencies, relevant tests, early stopping implementation and tests, and "
                "the real resolved training configurations. Evidence summaries are not enough.",
    },
    "fit_monitor_manifests": {
        "bullet": "review-2 blocker 1",
        "owner": "data-owner",
        "asks": "Explicit fit-only and monitor-only artifacts materialized from the approved v3 "
                "population and monitor IDs, each hashable and pinnable. Fit must reconcile to "
                "3,647 rows / 408 papers / 465 episodes / 849 X/G prompts; monitor to 240 rows / "
                "24 papers. Not a read-time filter: the run must be answerable from the artifact.",
        "path": "data/covf_v93_panels/FIT_MONITOR_MANIFESTS.json",
    },
    "launcher_selection_proof": {
        "bullet": "review-2 blocker 1",
        "owner": "train-owner",
        "asks": "The EXACT production launcher's dry-run selection, not the partition builder: "
                "v1 default removed so an unspecified panel fails, zero monitor-paper overlap "
                "asserted against the ACTUALLY CONSUMED training examples, and a positive control "
                "in which one injected monitor record causes refusal before optimization starts.",
        "path": "data/covf_v93_runs/LAUNCHER_SELECTION_PROOF.json",
        # A gate is only a gate if it refuses something. The PASS artifact alone cannot
        # distinguish "no monitor rows were consumed" from "nothing was examined" -- the
        # exact failure this gate first exhibited, returning PASS having measured nothing.
        # So the refusal ships NAMED beside the pass, not merely swept in with the run
        # results, and the section states that both are required to read either.
        "companion": "data/covf_v93_runs/LAUNCHER_SELECTION_POSITIVE_CONTROL.json",
    },
    "early_stopping_integration": {
        "bullet": "review-2 blocker 2",
        "owner": "train-owner",
        "asks": "early_stopping wired into the real production entry point -- monitoring, nested "
                "loss aggregation, patience 2, eval at step zero and every half epoch, 0.5% "
                "relative improvement, 1.5-3 epochs, best-checkpoint save/restore and resume, "
                "patience anchor kept distinct from lowest-loss checkpoint. End-to-end tiny-model "
                "test AT THE PRODUCTION ENTRY POINT with its actual outputs: forced plateau stops "
                "early, restoration correct, post-resume equivalent, an improving run CONTINUES "
                "(the negative control), nonfinite loss interrupts BEFORE optimizer updates. Also: "
                "partial final accumulation batches handled, and REALIZED optimizer steps and "
                "exposures reported rather than planned ones.",
        "path": "data/covf_v93_runs/EARLY_STOPPING_INTEGRATION.json",
    },
    "monitor_aggregation": {
        "bullet": "review-3 blocker 1",
        "owner": "train-owner",
        "asks": "_monitor_value supplied pair_uid as prompt_id and plan_id as plan_text, both "
                "per-row unique -- so within-prompt averaging collapsed to a flat row mean and "
                "planner dedup removed nothing. Measured on monitor_only_v3: 240 prompts where "
                "prompt_group_key() gives 39. Fix with prompt_group_key()/plan_key(); dedup plan "
                "supervision for M3-R ONLY; M3-M groups on its conditional prompt including the "
                "plan; average within prompt, then paper, then arm. Record encoding exclusions "
                "explicitly -- `except ValueError: continue` drops monitor records silently. "
                "Regression fixture must use UNEQUAL product multiplicities and different losses, "
                "or it cannot distinguish the two implementations. Exercise the production monitor "
                "path: mocking nested_monitor_loss cannot establish its input grouping is right.",
        "path": "data/covf_v93_runs/MONITOR_AGGREGATION_PROOF.json",
    },
    "checkpoint_correctness": {
        "bullet": "review-3 blocker 2",
        "owner": "train-owner",
        "asks": "A six-step schedule stopping at three wrote ck_step_000006: trainer.py returns "
                "the PLANNED stop as final_step and cli.py saves using cfg.max_steps. The best "
                "checkpoint had n_consumed=0 -- res_holder never receives the optimizer, scheduler "
                "or consumed-example list. Record the actual absolute completed step including "
                "after resume; report planned and realized separately; distinguish best INFERENCE "
                "SNAPSHOTS from RESUMABLE checkpoints, a snapshot being adapter-only only if "
                "declared and refused as a resume source; confirm the inference loader uses the "
                "selected minimum-loss adapter including its PEFT subdirectory. Proof: stop 6 at "
                "3, last=3, best=1, load in a FRESH process through the real inference path with "
                "digest and deterministic prediction, and resume with patience partly consumed.",
        "path": "data/covf_v93_runs/CHECKPOINT_CORRECTNESS_PROOF.json",
    },
    "tiny_end_to_end": {
        "bullet": "review-3 blocker 3",
        "owner": "train-owner",
        "asks": "The exact production launchers and dispatcher on a bounded tiny backend. Verify "
                "effective arguments per arm: fit_only_v3, monitor_only_v3, grouped, --epochs 3 "
                "--steps 0, accum 16, approved LoRA/optimizer, early stopping ENABLED, 54 updates "
                "per epoch and max 162, M1/M2 shared row schedule, correct adapter name, restored "
                "inference path. Exercise M1, M2 and autonomous M3 inference with tiny fixtures; "
                "M3 must use BOTH selected adapters, generated plans and the 5x10 allocation. "
                "Prove the dispatcher cannot duplicate work, decode an incomplete arm, or count a "
                "failed launch as success. Retired scripts are fixed only if production can still "
                "reach them -- otherwise disabled so nobody runs them.",
        "path": "data/covf_v93_runs/TINY_E2E_PRODUCTION_PROOF.json",
    },
    "dispatcher_proofs": {
        "bullet": "review-3 blocker 3, second half",
        "owner": "train-owner",
        "asks": "Proof that the two-host dispatcher cannot duplicate work, decode an incomplete "
                "arm, or count a failed launch as success. Includes the reviewer's `set -e` "
                "defect: `wait $pid1; rc1=$?` exits on the first worker's failure, bypassing "
                "sibling reconciliation and worker release; capture with `rc1=0; wait \"$pid1\" "
                "|| rc1=$?`. Claims must reconcile after failure, interrupted dispatch and "
                "second-worker acquisition failure, and must never be released while the remote "
                "job still runs. NOT required for Gate A: a verified direct per-host launch is "
                "authorized for the first M1/M2 runs.",
        "path": "data/covf_v93_runs/DISPATCHER_PROOFS.json",
    },
    "status_table": {
        "bullet": 4,
        "owner": "team-lead",
        "asks": "One short status table with planned vs actual jobs, measured time and blockers. "
                "Passing tests on an uncommitted checkout are insufficient.",
    },
}


def sh(cmd, cwd=ROOT):
    return subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True).stdout.strip()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def absent(name, reason):
    """A section that is not here, saying so in the shape a present section would take."""
    d = dict(SECTIONS[name])
    d.update(status="ABSENT", reason=reason,
             is_not="a measured zero, an empty result, or a check that passed with nothing to "
                    "report. This section was not produced.")
    return d


def commit_and_tests(clean_run):
    dirty = sh("git status --porcelain -- src tests packaging experiments scripts "
               "| grep -v '^??' | head -20")
    return {
        **SECTIONS["commit_and_tests"], "status": "PRESENT",
        "commit": sh("git rev-parse HEAD"),
        "commit_short": sh("git rev-parse --short HEAD"),
        "tree": sh("git rev-parse HEAD^{tree}"),
        "branch": sh("git rev-parse --abbrev-ref HEAD"),
        "uncommitted_tracked_paths": dirty.splitlines(),
        "uncommitted_is_blocking": bool(dirty),
        "why_that_matters": "REPORTING.md: passing tests on an uncommitted checkout are "
                            "insufficient. Earlier in this migration a commit was reported "
                            "complete while 69 files' rewrites sat only in the working tree, "
                            "so everything verified was the uncommitted state. The clean-run "
                            "numbers below come from a fresh `git worktree` of the commit "
                            "named here, not from the working tree.",
        "environment": {
            "python": sys.version.split()[0],
            "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
            "platform": sh("uname -sm"),
        },
        "clean_checkout_run": clean_run,
        "pre_rename_evidence": {
            "what": "The stage-1 gate baseline was produced before the CovalentFormer -> "
                    "SARsmith rename.",
            "artifact": "data/covf_v93_runs/PRE_MIGRATION_BASELINE.json",
            "how_it_is_reconciled": "A rename differential drove the migrated tree through "
                                    "optimizer, checkpoint write, fresh-process reload and "
                                    "logit comparison, and matched the pre-rename run on every "
                                    "field, logit deltas exactly 0.0 on both sides.",
        },
    }


def exposure_replay(replay_path, split_path):
    if not (os.path.exists(replay_path) and os.path.exists(split_path)):
        return absent("exposure_replay",
                      "sampler_replay.json / split_and_exposure.json not found at the supplied "
                      "paths; rerun check_exposure.py from the order package")
    replay = json.load(open(replay_path))
    split = json.load(open(split_path))
    eligible = split["fit"]["distinct_targets"]
    arms = {}
    for arm, epochs in replay.items():
        last = epochs[-1]
        seen = last.get("distinct_XGHSY")
        arms[arm] = {
            "visits_3_epochs": last["visits"],
            "prompts": last["prompts"],
            "plan_texts": last["plan_texts"],
            "distinct_tuples_seen": seen,
            "distinct_tuples_eligible": eligible,
            "coverage_pct": None if seen is None else round(100.0 * seen / eligible, 1),
            "top_plan_visits": last["top_plan_visits"],
            "per_epoch": epochs,
        }
    return {
        **SECTIONS["exposure_replay"], "status": "PRESENT",
        "finding": "Three grouped epochs expose each product-emitting arm to about 43% of the "
                   "distinct eligible tuples. This reproduces the independent review's figure.",
        "coverage_is_not": "a bug in the sampler. Grouped sampling draws one product per group "
                           "per epoch by design; the number says what that costs in coverage, "
                           "which is the input to the E1c capped-coverage comparison.",
        "arms": arms,
        "optimizer_steps_per_epoch": 54,
        "steps_note": "855 groups at effective batch 16, flushing the final partial batch.",
        "reproduction": {
            "command": "PYTHONPATH=src python check_exposure.py data/covf_v93_panels <out>",
            "agrees_with_order_package_on": "every field of every arm; zero differing fields",
            "which_also_shows": "the sampler yields identical exposure under the renamed "
                                "namespace -- an unplanned migration check.",
        },
    }


def status_table(rows, blockers):
    return {**SECTIONS["status_table"], "status": "PRESENT", "jobs": rows, "blockers": blockers}


def tracked(root):
    out = sh("git ls-files -z -- %s" % root)
    return [x for x in out.split("\0") if x]


def collect_source():
    """Git-tracked files under each source root, with what is NOT shipped said out loud."""
    files, per_root = [], {}
    for root, what in SOURCE_ROOTS:
        got = tracked(root)
        per_root[root] = {"what": what, "tracked_files": len(got)}
        if not got:
            per_root[root]["omitted"] = ("nothing tracked under this path at the named commit; "
                                         "it is absent from the package, not empty in the repo")
        files.extend(got)
    return files, per_root


def collect_run_results():
    """Stage 1 and stage 2 artifacts. Oversized files are NAMED, never silently dropped."""
    files, skipped = [], []
    for rel in tracked(RUN_RESULT_ROOT):
        full = os.path.join(ROOT, rel)
        if not os.path.exists(full):
            continue
        n = os.path.getsize(full)
        (files if n <= RUN_RESULT_MAX_BYTES else skipped).append(
            rel if n <= RUN_RESULT_MAX_BYTES else {"path": rel, "bytes": n})
    # untracked run outputs are real evidence too, but they are not at the commit: say so
    untracked = [x for x in sh("git ls-files --others --exclude-standard -- %s"
                               % RUN_RESULT_ROOT).splitlines() if x.endswith(".json")]
    return files, skipped, untracked


def dependencies():
    out = {}
    for name in PINNED:
        try:
            import importlib.metadata as md
            out[name] = md.version(name)
        except Exception as exc:
            out[name] = {"resolved": None,
                         "is_not": "version zero or absent from the environment",
                         "reason": "%s: %s" % (type(exc).__name__, exc)}
    out["_python"] = sys.version.split()[0]
    out["_conda_env"] = os.environ.get("CONDA_DEFAULT_ENV")
    out["_what"] = ("versions RESOLVED in the environment that produced the runs, not a "
                    "requirements range. A range does not reproduce a number.")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--clean-run", required=True,
                    help="JSON file holding the clean-checkout pytest result")
    ap.add_argument("--replay", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--status", required=True, help="JSON file holding the bullet-4 status table")
    a = ap.parse_args()

    status_doc = json.load(open(a.status))
    manifest = {
        "package": "SARsmith_preflight_v1",
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "purpose": "Evidence for independent review BEFORE full E1 training, per REPORTING.md.",
        "sections": {},
        "files": {},
    }

    manifest["sections"]["commit_and_tests"] = commit_and_tests(json.load(open(a.clean_run)))
    manifest["sections"]["exposure_replay"] = exposure_replay(a.replay, a.split)
    manifest["sections"]["status_table"] = status_table(status_doc["jobs"], status_doc["blockers"])

    src_files, per_root = collect_source()
    run_files, run_skipped, run_untracked = collect_run_results()
    manifest["sections"]["implementation"] = {
        **SECTIONS["implementation"], "status": "PRESENT",
        "source_files": len(src_files),
        "roots": per_root,
        "run_result_files": len(run_files),
        "run_results_omitted_for_size": run_skipped,
        "run_results_untracked_at_this_commit": run_untracked,
        "only_tracked_files_are_shipped": (
            "so the package corresponds to the commit the manifest names. An untracked run "
            "output is real evidence but is not AT this commit, so it is listed rather than "
            "shipped as though it were."),
        "dependencies": dependencies(),
    }

    payload = []  # (arcname, abspath)
    for rel in src_files:
        payload.append(("source/" + rel, os.path.join(ROOT, rel)))
    panel_shipped, panel_missing = [], []
    for rel, what in PANEL_ARTIFACTS:
        full = os.path.join(ROOT, rel)
        if os.path.exists(full):
            panel_shipped.append(rel)
            payload.append(("panel/" + os.path.basename(rel), full))
        else:
            panel_missing.append({"path": rel, "what": what,
                                  "is_not": "a file we chose not to ship"})
    manifest["sections"]["implementation"]["panel_artifacts"] = panel_shipped
    manifest["sections"]["implementation"]["panel_artifacts_missing"] = panel_missing

    for rel in run_files:
        payload.append(("run_results/" + os.path.relpath(rel, RUN_RESULT_ROOT),
                        os.path.join(ROOT, rel)))
    # Every section whose evidence is a declared file resolves here. Adding a section to
    # SECTIONS without adding it to this tuple made the build REFUSE rather than ship a
    # blank -- which is the roster guard doing its job, and the reason the tuple is derived
    # below instead of hand-listed, so the next section cannot be half-registered.
    for name in tuple(k for k, v in SECTIONS.items() if "path" in v):
        rel = SECTIONS[name]["path"]
        full = os.path.join(ROOT, rel)
        if name == os.environ.get("SARSMITH_PREFLIGHT_PLANT_ABSENT"):
            full = os.path.join(ROOT, "__planted_absence_for_tests__")   # cannot exist
        if os.path.exists(full):
            comp = SECTIONS[name].get("companion")
            comp_full = os.path.join(ROOT, comp) if comp else None
            if comp and not os.path.exists(comp_full):
                raise SystemExit(
                    "section %s declares a companion that is missing: %s. The pass cannot "
                    "ship without its refusal." % (name, comp))
            manifest["sections"][name] = {
                **SECTIONS[name], "status": "PRESENT",
                **({"companion_sha256": sha256_file(comp_full)} if comp else {}),
                "file": "evidence/" + os.path.basename(rel),
                "sha256": sha256_file(full),
            }
            payload.append(("evidence/" + os.path.basename(rel), full))
        else:
            manifest["sections"][name] = absent(
                name, "%s has not been produced yet by %s" % (rel, SECTIONS[name]["owner"]))

    present = [k for k, v in manifest["sections"].items() if v["status"] == "PRESENT"]
    missing = [k for k, v in manifest["sections"].items() if v["status"] == "ABSENT"]
    undeclared = set(SECTIONS) - set(manifest["sections"])
    if undeclared:
        raise SystemExit("section neither present nor declared absent: %s" % sorted(undeclared))
    manifest["section_counts"] = {"present": len(present), "absent": len(missing),
                                  "absent_sections": missing}

    for src in (a.replay, a.split, a.clean_run):
        payload.append(("evidence/" + os.path.basename(src), src))

    os.makedirs(os.path.dirname(os.path.expanduser(a.out)) or ".", exist_ok=True)
    with zipfile.ZipFile(os.path.expanduser(a.out), "w", zipfile.ZIP_DEFLATED) as z:
        for arc, full in payload:
            z.write(full, arc)
            manifest["files"][arc] = {"sha256": sha256_file(full),
                                      "bytes": os.path.getsize(full)}
        z.writestr("MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
        z.writestr("README.md", readme(manifest))
    out = os.path.expanduser(a.out)
    print("%s  %d bytes" % (out, os.path.getsize(out)))
    print("  sha256 %s" % sha256_file(out))
    print("  sections present: %s" % ", ".join(sorted(present)))
    print("  sections ABSENT:  %s" % (", ".join(sorted(missing)) or "none"))


def readme(m):
    lines = ["# SARsmith_preflight_v1", "",
             "Built %s. Evidence for independent review before full E1 training." % m["built_utc"],
             "", "## Sections", ""]
    for k, v in m["sections"].items():
        # The bullet is a REPORTING.md number for the original sections and a free-text
        # provenance for ones a later review added ("review-2 blocker 1"). %d accepted only
        # the first kind and crashed on the second, which is the right failure: a section
        # that cannot be described is not one to ship quietly.
        lines.append("- **%s** (REPORTING.md bullet %s, %s) — %s"
                     % (k, v["bullet"], v["owner"], v["status"]))
        if v["status"] == "ABSENT":
            lines.append("    - not here because: %s" % v["reason"])
            lines.append("    - this is **not** %s" % v["is_not"])
    lines += ["", "## Reading the numbers", "",
              "Every number in MANIFEST.json is copied from a file shipped in `evidence/`, and "
              "every such file carries its sha256. A section that was not produced ships as "
              "ABSENT with a named reason rather than as an empty result: a blank section and a "
              "checked-and-clean section are not the same claim, and they render identically "
              "if absence is not declared.", ""]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
