#!/usr/bin/env python3
"""Collect the TRAINING-side artifacts of the E1 arms, as paths, for package_runs.py to stage.

The seam between two owners
---------------------------
The baselines owner's ``package_runs.py`` stages, hashes, manifests and VERIFIES. It is good at
that and it is the only verifier, so the shipped artifact and the verified artifact cannot
diverge. What it cannot do is know what a training artifact MEANS: that a best snapshot is
adapter-only, that ``anchor_and_restore_agree`` is the field that matters rather than
``best_value`` alone, that the earlystop trajectory lives in ``console.log`` and not in the
JSON. Guessing any of those ships a confident archive built on the wrong field.

So this half is written by the owner who knows the training artifacts, and it returns PATHS
ONLY -- never contents, never hashes, no copying, no side effects. One verifier, two authors,
and the seam is a plain function rather than a shared file.

The absence rule
----------------
**Nothing is omitted silently.** A missing artifact is a key whose value is ``None`` and a
sibling ``*_absent_because`` string. An archive that drops a key reads as a run that had no
such artifact; an archive that says "absent, because the process has not flushed stdout" reads
as what it is. This is the same form the morning report uses for an unflushed monitor value:
state the fact, name its source, withhold the value you do not have.

In particular ``console.log`` is block-buffered while a run is live, so a RUNNING arm's
trajectory is legitimately unavailable for minutes after the eval happened. That returns None
with the reason AND the snapshot-derived steps, because a snapshot is written only on a new
minimum -- so the steps are known even when the values are not.
"""
import glob
import json
import os
import re
import time

STEP_RE = re.compile(r"step_0*(\d+)")
EARLYSTOP_RE = re.compile(r"\[earlystop\] step (\d+) epoch ([\d.]+) monitor ([\d.]+)"
                          r"(\s+NEW MIN)?(\s+STOP)?")


def _rel(root, path):
    return os.path.relpath(path, root)


def _checkpoints(arm_dir, root):
    """Every checkpoint directory, with its OWN declaration of whether it may be resumed.

    `resumable` is read from CHECKPOINT_KIND.json and reported as the checkpoint declares it.
    It is deliberately NOT inferred from the directory's contents here: the caller asserts the
    declaration against the contents, and a collector that quietly 'corrected' the declaration
    would destroy the very disagreement that assertion exists to find.
    """
    out = []
    for p in sorted(glob.glob(os.path.join(arm_dir, "ck_step_*"))
                    + glob.glob(os.path.join(arm_dir, "snapshot_best_step_*"))):
        if not os.path.isdir(p):
            continue
        kind_path = os.path.join(p, "CHECKPOINT_KIND.json")
        rec = {"path": _rel(root, p), "kind_json": None, "kind_json_absent_because": None,
               "kind": None, "resumable": None, "directory_total_bytes": 0,
               "trainer_state_pt_bytes": None, "adapter_dir_bytes": None}
        total = 0
        for dirpath, _dirs, files in os.walk(p):
            for fn in files:
                try:
                    total += os.path.getsize(os.path.join(dirpath, fn))
                except OSError:
                    pass
        rec["directory_total_bytes"] = total
        ad = os.path.join(p, "adapter")
        if os.path.isdir(ad):
            asz = 0
            for dirpath, _d, files in os.walk(ad):
                for fn in files:
                    try:
                        asz += os.path.getsize(os.path.join(dirpath, fn))
                    except OSError:
                        pass
            rec["adapter_dir_bytes"] = asz
        ts = os.path.join(p, "trainer_state.pt")
        if os.path.exists(ts):
            rec["trainer_state_pt_bytes"] = os.path.getsize(ts)
        if os.path.exists(kind_path):
            rec["kind_json"] = _rel(root, kind_path)
            try:
                with open(kind_path, encoding="utf-8") as fh:
                    k = json.load(fh)
                rec["kind"] = k.get("kind")
                rec["resumable"] = k.get("resumable")
            except Exception as exc:                          # noqa: BLE001
                rec["kind_json_absent_because"] = (
                    "present but unreadable (%s); NOT treated as resumable"
                    % exc.__class__.__name__)
        else:
            # The caller refuses this case rather than shipping it. Said plainly here so the
            # refusal has a reason to quote: the declaration is the only thing in the artifact
            # that separates a generation source from a resume source.
            rec["kind_json_absent_because"] = (
                "no CHECKPOINT_KIND.json; the declaration is the only thing distinguishing a "
                "generation source from a resume source, so this checkpoint cannot be shipped "
                "without implying it is resumable")
        out.append(rec)
    return out


def _trajectory(console_path):
    """The earlystop trajectory, or None with the reason it is unavailable."""
    if not os.path.exists(console_path):
        return None, "console.log does not exist"
    try:
        with open(console_path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError as exc:
        return None, "console.log unreadable (%s)" % exc.__class__.__name__
    rows = [{"step": int(m.group(1)), "epoch": float(m.group(2)),
             "monitor": float(m.group(3)), "new_min": bool(m.group(4)),
             "stop": bool(m.group(5))} for m in EARLYSTOP_RE.finditer(text)]
    if not rows:
        return None, ("no [earlystop] lines yet; stdout is block-buffered, so a running arm's "
                      "evals are invisible here for minutes after they happen")
    return rows, None


def _compute(arm_dir, train_log):
    """Wall time from the artifacts themselves, and GPU-hours only if wall time is real.

    gpu_hours assumes ONE GPU held for the whole wall time, which is true for these arms and
    is stated rather than hidden: a run sharing a GPU would make this an overestimate.
    """
    rec = {"wall_seconds_estimated_from_mtimes": None,
           "wall_seconds_absent_because": None,
           "gpu_hours_estimated": None, "gpu_hours_basis": None, "host": None}
    cfg = os.path.join(arm_dir, "resolved_config.json")
    if os.path.exists(cfg):
        try:
            with open(cfg, encoding="utf-8") as fh:
                rec["host"] = json.load(fh).get("host")
        except Exception:                                     # noqa: BLE001
            pass
    if not os.path.exists(train_log):
        rec["wall_seconds_absent_because"] = "no train_log.jsonl to measure between"
        return rec
    start = os.path.getmtime(cfg) if os.path.exists(cfg) else None
    end = os.path.getmtime(train_log)
    if start is None:
        rec["wall_seconds_absent_because"] = (
            "no resolved_config.json, so there is no recorded start time; train_log mtime "
            "alone gives an end without a beginning")
        return rec
    rec["wall_seconds_estimated_from_mtimes"] = round(end - start, 1)
    rec["gpu_hours_estimated"] = round(
        rec["wall_seconds_estimated_from_mtimes"] / 3600.0, 3)
    rec["gpu_hours_basis"] = (
        "ESTIMATE, not a measurement: one GPU assumed held for the whole span, "
        "and the span itself is resolved_config.json mtime to train_log.jsonl "
        "mtime. Overestimates a shared GPU; a crashed-and-resumed run counts "
        "the gap as compute.")
    return rec


def collect_training_arms(run_root: str) -> dict:
    """Per arm id: the training artifacts, as paths relative to ``run_root``.

    Returns paths, never contents. Omits nothing silently: a missing artifact is a key with
    None and a sibling reason string.
    """
    if not os.path.isdir(run_root):
        raise ValueError("REFUSED: run_root is not a directory: %r. Collecting from a path "
                         "that does not exist would return {}, which reads as 'no arms ran'."
                         % run_root)

    arms = {}
    for arm_dir in sorted(glob.glob(os.path.join(run_root, "*"))):
        if not os.path.isdir(arm_dir):
            continue
        train_log = os.path.join(arm_dir, "train_log.jsonl")
        cfg = os.path.join(arm_dir, "resolved_config.json")
        # An arm is a directory carrying a resolved_config; a bare output directory is not one.
        if not os.path.exists(cfg):
            continue
        arm = os.path.basename(arm_dir)

        rec = {}
        for key, path in (("train_log", train_log),
                          ("early_stopping", os.path.join(arm_dir, "early_stopping.json")),
                          ("resolved_config", cfg),
                          ("excluded_examples", os.path.join(arm_dir,
                                                             "excluded_examples.jsonl"))):
            if os.path.exists(path) and os.path.getsize(path) > 0:
                rec[key] = _rel(run_root, path)
                rec[key + "_absent_because"] = None
            else:
                rec[key] = None
                rec[key + "_absent_because"] = (
                    "file is absent" if not os.path.exists(path) else
                    "file exists but is empty, which is not the same as a run with no rows")

        console = os.path.join(arm_dir, "console.log")
        traj, why = _trajectory(console)
        rec["console_log"] = _rel(run_root, console) if os.path.exists(console) else None
        rec["console_log_absent_because"] = why
        rec["monitor_trajectory"] = traj

        rec["checkpoints"] = _checkpoints(arm_dir, run_root)

        # When the trajectory is unavailable, the snapshots still name the improving steps:
        # one is written ONLY on a new minimum. The steps are known even when the values
        # are not, and saying so is strictly more honest than returning None alone.
        snap_steps = sorted({int(m.group(1)) for c in rec["checkpoints"]
                             if "snapshot_best_step_" in c["path"]
                             for m in [STEP_RE.search(os.path.basename(c["path"]))] if m})
        rec["new_min_steps_from_snapshots"] = snap_steps or None

        rec["compute"] = _compute(arm_dir, train_log)
        rec["n_steps"] = None
        rec["n_steps_absent_because"] = "no train_log.jsonl"
        if rec["train_log"]:
            try:
                with open(train_log, encoding="utf-8") as fh:
                    rec["n_steps"] = sum(1 for line in fh if line.strip())
                rec["n_steps_absent_because"] = None
            except OSError as exc:
                rec["n_steps_absent_because"] = ("train_log.jsonl unreadable (%s)"
                                                 % exc.__class__.__name__)
        arms[arm] = rec

    return {"run_root": run_root,
            "collected_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "n_arms": len(arms),
            "arms": arms}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_root")
    ap.add_argument("--json", action="store_true", help="dump the full structure")
    a = ap.parse_args()
    res = collect_training_arms(a.run_root)
    if a.json:
        print(json.dumps(res, indent=2))
        raise SystemExit(0)
    print("run_root: %s   arms: %d" % (res["run_root"], res["n_arms"]))
    for arm, r in res["arms"].items():
        print("\n%s" % arm)
        print("  steps: %s" % (r["n_steps"] if r["n_steps"] is not None
                               else "ABSENT (%s)" % r["n_steps_absent_because"]))
        print("  early_stopping: %s" % (r["early_stopping"] or
                                        "ABSENT (%s)" % r["early_stopping_absent_because"]))
        if r["monitor_trajectory"]:
            print("  trajectory: %s" % " -> ".join(
                "%.4f@s%d%s" % (t["monitor"], t["step"], "*" if t["new_min"] else "")
                for t in r["monitor_trajectory"]))
        else:
            print("  trajectory: ABSENT (%s)" % r["console_log_absent_because"])
            print("    new min at step(s) %s, from snapshots"
                  % (r["new_min_steps_from_snapshots"] or "unknown"))
        for c in r["checkpoints"]:
            print("  ckpt %-28s kind=%-10s resumable=%-5s %s B dir%s"
                  % (os.path.basename(c["path"]), c["kind"], c["resumable"], f'{c["directory_total_bytes"]:,}',
                     "" if c["kind_json"] else "  <-- NO DECLARATION: " +
                     (c["kind_json_absent_because"] or "")[:60]))
        cp = r["compute"]
        print("  compute: %s" % (("~%.1fs, ~%.3f GPU-hours (ESTIMATED from mtimes)"
                                  % (cp["wall_seconds_estimated_from_mtimes"],
                                     cp["gpu_hours_estimated"]))
                                 if cp["wall_seconds_estimated_from_mtimes"] is not None
                                 else "ABSENT (%s)" % cp["wall_seconds_absent_because"]))
