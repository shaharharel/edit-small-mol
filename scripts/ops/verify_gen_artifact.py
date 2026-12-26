#!/usr/bin/env python3
"""Refuse a generation artifact that was decoded by the FROZEN BACKBONE under an adapter's name.

Why this exists
---------------
`inference.py:534-542` resolves a checkpoint id in three branches:

    if adapter in ids:            return f"{backbone}+{adapter}@{ids[adapter]}"   # step NNN
    if adapter in self._loaded:   return f"{backbone}+{adapter}@UNSTATED"
    raise InferenceError("... would silently fall through to the frozen backbone ...")

The third branch is the guard, and it is UNREACHABLE for the case that actually happens.
Run `cli.py infer --tasks M1` WITHOUT `--adapter-path` and `build_arm` attaches a FRESH
LoRA: `_loaded == ['M1']`, `_attached_ids == {}`. The second branch fires. A freshly
initialised LoRA has B = 0 and is mathematically the identity, so every token comes from
the frozen backbone -- and the artifact is complete, well-formed, correctly row-counted,
parses at the normal rate, and is filed under method `M1`.

`@UNSTATED` reads as "the step was not recorded". It actually means "no trained weights
were ever loaded". Those are opposite in meaning and identical in every other observable:
file size, row count, parse rate, Hit@50 shape. Nothing downstream can tell them apart.

So the invariant is stated here, ahead of the measurement, and the artifact is quarantined
rather than scored. An absent value must not present as a measurement.

Exit codes
----------
0  verified: a trained adapter demonstrably produced this artifact
3  QUARANTINED: frozen-backbone output under an adapter's name
4  cannot decide (file missing, unreadable, or carries no checkpoint id at all)

A file this cannot read is NOT a pass. Silence is exit 4, never exit 0.
"""
import argparse
import json
import os
import re
import sys

UNSTATED = "@UNSTATED"
# "step27" as op_infer actually writes it, beside the "@step27" form this was
# built for. fullmatch, not a substring: "step27_SUPERSEDED" must not read clean.
_BARE_STEP = re.compile(r"step0*\d+")
STEP_RE = re.compile(r"@?step0*(\d+)")   # op_infer writes "step27"; the
# frozen-control path writes "+M1@UNSTATED", so BOTH forms must be recognised or a
# good artifact reads as undecidable and a reader concludes nothing ran.
LOADED_RE = re.compile(r"\[infer\] loaded adapter (\S+) from (\S+) at step (\d+)")


def _checkpoint_ids(obj):
    """Every checkpoint-id-looking string anywhere in the artifact."""
    found = []

    def walk(o, path="$"):
        if isinstance(o, dict):
            for k, v in o.items():
                # The real artifact writes adapter_checkpoint_ids as a DICT of
                # {adapter: "step27"}, with NO "@" prefix. This tuple was written against a
                # guessed shape and matched neither the key nor the value form, so the check
                # returned CANNOT DECIDE on a perfectly good artifact. It refused rather than
                # passed, which is the only reason this is a fix and not a retraction.
                if k in ("checkpoint", "checkpoint_id", "ckpt", "adapter_checkpoints",
                         "adapter_checkpoint_ids"):
                    if isinstance(v, str):
                        found.append((f"{path}.{k}", v))
                    elif isinstance(v, dict):
                        for ak, av in v.items():
                            if isinstance(av, str):
                                found.append((f"{path}.{k}.{ak}", av))
                walk(v, f"{path}.{k}")
        elif isinstance(o, list):
            for i, v in enumerate(o[:200]):
                walk(v, f"{path}[{i}]")
        elif isinstance(o, str) and ("@step" in o or UNSTATED in o or _BARE_STEP.fullmatch(o)):
            found.append((path, o))

    walk(obj)
    # The key match and the string walk both see the same value, so an artifact
    # with one id reported "checkpoint ids found: 2". Dedupe on (path, value):
    # a count that double-reports cannot be read as a count.
    return sorted(set(found))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("artifact", help="infer_<task>.json to verify")
    ap.add_argument("--log", default=None,
                    help="the run's stdout log; the '[infer] loaded adapter' line is the "
                         "cheapest independent tripwire and is checked when given")
    ap.add_argument("--expect-step", type=int, default=None,
                    help="require this exact training step (e.g. 27 for M1's best snapshot)")
    ap.add_argument("--require-adapters", default=None,
                    help="comma-separated adapter names that must EACH carry the expected "
                         "step, e.g. M3-R,M3-M. A single-key check passes a run where only "
                         "one adapter path was supplied and the other attached fresh.")
    ap.add_argument("--quarantine", action="store_true",
                    help="rename a failing artifact to .QUARANTINED so nothing scores it")
    a = ap.parse_args()

    if not os.path.exists(a.artifact):
        print(f"CANNOT DECIDE: no such file: {a.artifact}")
        return 4
    if os.path.getsize(a.artifact) == 0:
        print(f"CANNOT DECIDE: empty file: {a.artifact}")
        return 4
    try:
        with open(a.artifact, encoding="utf-8") as fh:
            obj = json.load(fh)
    except Exception as exc:                                  # noqa: BLE001
        print(f"CANNOT DECIDE: unreadable ({exc.__class__.__name__}: {exc})")
        return 4

    # The artifact states its own readability, and this tool used to ignore it: shards 0 and 1
    # both passed the checkpoint check while carrying abort=True and
    # verdict=RAISE_MAX_NEW_TOKENS_AND_RERUN, whose own action text says "before reading any
    # number from this run". A checkpoint-identity pass is not a licence to score. When the
    # state of an artifact is a DECISION, read the record -- the counts cannot tell you.
    tb = obj.get("truncated_by_our_token_budget")
    if isinstance(tb, dict):
        if tb.get("abort") is True:
            print("ABORT DECLARED BY THE ARTIFACT: %s" % tb.get("verdict"))
            print("  %s" % str(tb.get("action"))[:300])
            print("  regime: %s" % str(tb.get("regime"))[:160])
            print("  n_queries in THIS artifact: %s  (the regime is chosen from this number,"
                  % tb.get("n_queries"))
            print("  so a SHARD of a larger panel can trip a zero-tolerance rule that the run")
            print("  as a whole would not. Check the scope before changing any budget.)")
            return 3
        if tb.get("abort") is None:
            print("CANNOT DECIDE: the artifact's abort field is None -- the decision was not")
            print("recorded, which is not the same as not aborting.")
            return 4

    ids = _checkpoint_ids(obj)
    # A FROZEN CONTROL has no adapter by design, so an empty checkpoint map is its correct
    # state, not a missing one. Without this branch M0-HSY and M0-Y -- correct artifacts --
    # read CANNOT DECIDE, which invites somebody to "fix" the artifact rather than the
    # checker. The positive evidence for a control is the backbone, not an absence: the run
    # records frozen_backbone, an EMPTY adapters_attached, and a realized dtype census.
    # Note the asymmetry that keeps this from becoming a loophole -- all three must agree,
    # and a run claiming frozen while carrying attached adapters is a contradiction and is
    # refused rather than passed either way.
    if not ids:
        be = obj.get("backbone_evidence")
        attached = obj.get("adapters_attached")
        frozen = obj.get("frozen_backbone")
        counts = (be or {}).get("dtype_realized_counts") or {}
        n_tensors = sum(v for v in counts.values() if isinstance(v, int))
        if frozen is True and attached == [] and n_tensors > 0:
            print("VERIFIED AS A FROZEN CONTROL: no adapter by design.")
            print(f"  frozen_backbone=True, adapters_attached=[], {n_tensors} realized tensors")
            print(f"  dtype census: {counts}")
            print("  This is NOT the trained-adapter check passing -- that check does not apply")
            print("  to a control. Do not compare this artifact against a trained arm without")
            print("  carrying the task and token budget with it.")
            return 0
        if frozen is True and attached:
            print(f"CONTRADICTION: frozen_backbone=True but adapters_attached={attached}.")
            print("Refusing to decide: the artifact disagrees with itself about what ran.")
            return 4

    if not ids:
        # No id at all is not a pass. It means this check could not run, which is exactly
        # the state that must never be reported as success.
        print("CANNOT DECIDE: artifact carries no checkpoint id; this check did not run")
        return 4

    bad = [(p, v) for p, v in ids if UNSTATED in v]
    good = [(p, v) for p, v in ids if STEP_RE.search(v)]

    print(f"checkpoint ids found: {len(ids)}")
    for p, v in ids[:6]:
        print(f"  {p} = {v}")

    if bad:
        print(f"\nQUARANTINE: {len(bad)} checkpoint id(s) carry {UNSTATED}.")
        print("A fresh LoRA has B=0 and is the identity, so this artifact is FROZEN BACKBONE")
        print("output filed under an adapter's method id. It is not a weak result; it is")
        print("not a result. Do not score it, do not report its Hit@50.")
        if a.quarantine:
            dst = a.artifact + ".QUARANTINED"
            os.rename(a.artifact, dst)
            print(f"renamed -> {dst}")
        return 3

    if not good:
        print("\nCANNOT DECIDE: no id matched @stepNNN and none said UNSTATED either.")
        return 4

    steps = sorted({int(m.group(1)) for _, v in good for m in [STEP_RE.search(v)] if m})
    print(f"\ntrained steps present: {steps}")

    if a.expect_step is not None and a.expect_step not in steps:
        print(f"QUARANTINE: expected step {a.expect_step}, artifact carries {steps}.")
        print("A real adapter loaded, but not the one this job was supposed to generate from.")
        if a.quarantine:
            dst = a.artifact + ".QUARANTINED"
            os.rename(a.artifact, dst)
            print(f"renamed -> {dst}")
        return 3

    # A one-adapter M3 run is the silent-frozen case that survives every check above.
    # --tasks M3 attaches M3-R and M3-M together; supply only one --adapter-path and the
    # other attaches FRESH -- B=0, mathematically the identity -- and checkpoint_for returns
    # a stamp for the one that loaded rather than raising. `good` is then non-empty, the
    # expected step IS present, and the artifact is complete and plausible with half the
    # pipeline running as the frozen backbone. Presence of a step stamp is therefore not
    # enough: each named adapter must carry it in its OWN key.
    if a.require_adapters:
        want = [x.strip() for x in a.require_adapters.split(",") if x.strip()]
        by_name = {}
        for pth, v in good:
            leaf = pth.rsplit(".", 1)[-1]
            mm = STEP_RE.search(v)
            if mm:
                by_name[leaf] = int(mm.group(1))
        missing = [w for w in want if w not in by_name]
        wrong = [(w, by_name[w]) for w in want
                 if w in by_name and a.expect_step is not None
                 and by_name[w] != a.expect_step]
        print(f"required adapters: {want}")
        for w in want:
            print(f"  {w}: {by_name.get(w, 'ABSENT -- attached FRESH, i.e. frozen')}")
        if missing or wrong:
            print("")
            if missing:
                print(f"QUARANTINE: {len(missing)} required adapter(s) carry no step of their")
                print(f"own: {missing}. Half of this pipeline is the frozen backbone, and the")
                print("artifact looks complete anyway. This is NOT a weak result.")
            if wrong:
                print(f"QUARANTINE: adapter(s) at the wrong step: {wrong}, expected "
                      f"{a.expect_step}.")
            if a.quarantine:
                dst = a.artifact + ".QUARANTINED"
                os.rename(a.artifact, dst)
                print(f"renamed -> {dst}")
            return 3

    if a.log:
        if not os.path.exists(a.log):
            print(f"CANNOT DECIDE: --log given but absent: {a.log}")
            return 4
        with open(a.log, encoding="utf-8", errors="replace") as fh:
            hits = LOADED_RE.findall(fh.read())
        if not hits:
            print("CANNOT DECIDE: no '[infer] loaded adapter ... at step N' line in the log.")
            print("The artifact's id says a step, so the two disagree. Resolve before scoring.")
            return 4
        print(f"log confirms: {len(hits)} adapter load(s)")
        for name, path, step in hits[:4]:
            print(f"  {name} <- {path} at step {step}")

    print("\nVERIFIED: a trained adapter produced this artifact.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
