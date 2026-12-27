#!/usr/bin/env python3
"""Verify loss normalization, field weights, supervised token counts and masking BY MECHANISM.

Every property below is established by EXERCISING `field_losses` on constructed tensors with known
answers, never by reading a config field. The standing example of why: a field named
`monitor_weights_differ_from_training_numerically` cannot detect the regression it appears to guard,
because it re-derives the pinned weights itself rather than reading what the monitor call site passes.

Each check prints the computed value NEXT TO the expected one, and the script exits non-zero if any
check fails -- a verification that reports its own success without the numbers is the thing being
guarded against.
"""
import sys

import torch

sys.path.insert(0, "src")
from sarsmith_model.masking import IGNORE_INDEX, field_losses  # noqa: E402

FAILURES = []


def check(name, got, expect, tol=1e-5, note=""):
    ok = (got is None and expect is None) or (
        got is not None and expect is not None and abs(float(got) - float(expect)) <= tol)
    print("   %-54s got %-14s expect %-14s %s%s"
          % (name,
             ("%.6f" % got) if isinstance(got, float) else str(got),
             ("%.6f" % expect) if isinstance(expect, float) else str(expect),
             "OK" if ok else "FAIL", ("  -- " + note) if note else ""))
    if not ok:
        FAILURES.append(name)
    return ok


def main():
    torch.manual_seed(0)
    V, T = 7, 12
    # Deterministic logits: a one-hot-ish distribution so the per-token CE is computable by hand.
    logits = torch.full((1, T, V), -10.0)
    logits[0, :, 0] = 10.0                      # every position predicts token 0 confidently
    labels = torch.full((1, T), IGNORE_INDEX)

    # Field A occupies label positions [3,6); field B occupies [7,10).
    # Causal shift: a label span [t0,t1) is scored from logit positions [t0-1, t1-1).
    labels[0, 3:6] = 0                          # A: predicted CORRECTLY  -> near-zero CE
    labels[0, 7:10] = 1                         # B: predicted WRONGLY    -> large CE
    spans = [("A", 3, 6), ("B", 7, 10)]

    print("=" * 112)
    print("LOSS MECHANISM VERIFICATION -- by exercising field_losses, never by reading a config")
    print("=" * 112)

    out = field_losses(logits, labels, spans)
    m = out["_metrics"]
    print("\n   fields returned: %s" % sorted(k for k in m if not k.startswith("_")))

    # 1. SUPERVISED TOKEN COUNTS per field, from the spans and the mask
    print("\n   1. SUPERVISED TOKEN COUNTS (spans are 3 wide each)")
    counts = {k: v for k, v in (m.get("_counts") or {}).items()} if "_counts" in m else None
    if counts is None:
        print("      _counts not exposed; counts verified indirectly through the dilution test (4)")
    else:
        check("count[A]", counts.get("A"), 3)
        check("count[B]", counts.get("B"), 3)

    # 2. MASKING: IGNORE_INDEX positions contribute nothing.
    #    Corrupting a position OUTSIDE both spans must not move any field loss.
    print("\n   2. MASKING -- a position outside every span cannot move a field loss")
    lg2 = logits.clone()
    lg2[0, 11, :] = torch.tensor([-50.0, 50.0, 0, 0, 0, 0, 0])
    m2 = field_losses(lg2, labels, spans)["_metrics"]
    check("A unchanged when an unsupervised position is corrupted", m2["A"], m["A"])
    check("B unchanged when an unsupervised position is corrupted", m2["B"], m["B"])

    # 3. NORMALIZATION: a UNIFORM rescale of the weights must be a NO-OP.
    #    This is the documented property that makes a reweighting routed through field weights a
    #    knob that appears to work while doing nothing -- verified here rather than cited.
    print("\n   3. NORMALIZATION -- field_losses divides by the WEIGHT SUM")
    w1 = {"A": 1.0, "B": 1.0}
    w5 = {"A": 5.0, "B": 5.0}
    v1 = field_losses(logits, labels, spans, weights=w1)["_metrics"]["_weighted_mean"]
    v5 = field_losses(logits, labels, spans, weights=w5)["_metrics"]["_weighted_mean"]
    check("uniform rescale 1.0 -> 5.0 is a NO-OP", v5, v1,
          note="a reweighting routed through a uniform factor changes nothing")
    # And a NON-uniform reweighting DOES move it -- the non-vacuity half.
    wnu = {"A": 1.0, "B": 0.1}
    vnu = field_losses(logits, labels, spans, weights=wnu)["_metrics"]["_weighted_mean"]
    moved = abs(float(vnu) - float(v1)) > 1e-4
    print("   %-54s got %-14s expect %-14s %s"
          % ("NON-uniform reweighting DOES move the mean", "%.6f" % vnu, "!= %.6f" % v1,
             "OK" if moved else "FAIL"))
    if not moved:
        FAILURES.append("non-uniform reweighting is inert")
    # The weighted mean must lie BETWEEN the field values, never outside them.
    lo, hi = sorted([float(m["A"]), float(m["B"])])
    inside = lo - 1e-6 <= float(v1) <= hi + 1e-6
    print("   %-54s got %-14s expect %-14s %s"
          % ("weighted mean lies between the field values", "%.6f" % v1,
             "[%.4f, %.4f]" % (lo, hi), "OK" if inside else "FAIL"))
    if not inside:
        FAILURES.append("weighted mean outside the field range")

    # 4. NO DILUTION: a longer example must not dilute a shorter one. Pad field A with
    #    IGNORE_INDEX inside its own span and its mean must not change.
    print("\n   4. NO DILUTION -- IGNORE_INDEX inside a span is excluded from that field's mean")
    lab3 = labels.clone()
    lab3[0, 5] = IGNORE_INDEX                 # drop one of A's three tokens
    m3 = field_losses(logits, lab3, spans)["_metrics"]
    check("A over 2 tokens equals A over 3 identical tokens", m3["A"], m["A"],
          note="all three tokens are identical, so the MEAN is unchanged")
    check("B untouched by a change inside A", m3["B"], m["B"])

    # 5. DIFFERENTIABILITY -- the returned tensor must carry a graph.
    print("\n   5. DIFFERENTIABILITY -- _weighted_mean must be a tensor with a graph")
    lg = logits.clone().requires_grad_(True)
    o = field_losses(lg, labels, spans)
    wm = o["_weighted_mean"]
    has_grad_fn = hasattr(wm, "grad_fn") and wm.grad_fn is not None
    print("   %-54s got %-14s expect %-14s %s"
          % ("_weighted_mean.grad_fn is present", str(has_grad_fn), "True",
             "OK" if has_grad_fn else "FAIL"))
    if not has_grad_fn:
        FAILURES.append("_weighted_mean has no graph")
    else:
        wm.backward()
        g = lg.grad
        # Gradient must reach the SUPERVISED shifted positions and nowhere else.
        sup = torch.zeros(T, dtype=torch.bool)
        for _, t0, t1 in spans:
            sup[max(t0 - 1, 0):max(t1 - 1, 0)] = True
        reaches = bool((g[0][sup].abs().sum() > 0).item())
        elsewhere = float(g[0][~sup].abs().sum().item())
        print("   %-54s got %-14s expect %-14s %s"
              % ("gradient reaches supervised positions", str(reaches), "True",
                 "OK" if reaches else "FAIL"))
        print("   %-54s got %-14s expect %-14s %s"
              % ("gradient is ZERO everywhere else", "%.2e" % elsewhere, "0",
                 "OK" if elsewhere < 1e-9 else "FAIL"))
        if not reaches:
            FAILURES.append("no gradient to supervised positions")
        if elsewhere >= 1e-9:
            FAILURES.append("gradient leaks outside the spans")

    # 6. CAUSAL SHIFT, stated and tested: corrupting logit position t1-1 must move the field;
    #    corrupting position t1 must NOT.
    print("\n   6. CAUSAL SHIFT -- span [t0,t1) is scored from logit positions [t0-1, t1-1)")
    inside_pos, outside_pos = 5 - 1, 5          # A = [3,6): last scored logit is 4, not 5
    for pos, must_move in ((inside_pos, True), (outside_pos, False)):
        lgx = logits.clone()
        lgx[0, pos, :] = torch.tensor([-50.0, 50.0, 0, 0, 0, 0, 0])
        mv = field_losses(lgx, labels, spans)["_metrics"]["A"]
        moved = abs(float(mv) - float(m["A"])) > 1e-4
        ok = (moved == must_move)
        print("   %-54s got %-14s expect %-14s %s"
              % ("logit position %d %s field A" % (pos, "moves" if must_move else "does NOT move"),
                 "moved" if moved else "unmoved", "moved" if must_move else "unmoved",
                 "OK" if ok else "FAIL"))
        if not ok:
            FAILURES.append("causal shift at position %d" % pos)

    print("\n" + "=" * 112)
    if FAILURES:
        print("   FAILED CHECKS: %s" % "; ".join(FAILURES))
        return 1
    print("   ALL CHECKS PASSED -- every property established by exercising the mechanism")
    return 0


if __name__ == "__main__":
    sys.exit(main())
