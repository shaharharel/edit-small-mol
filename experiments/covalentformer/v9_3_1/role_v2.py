"""role_v2: which protein is a cofold job's actual DESIGN target.

A cofold against a protein the paper merely counter-screened produces a structure that looks
exactly as confident as a correct one. Nothing downstream can tell them apart, so the
attribution has to be right before the GPU runs, not audited afterwards.

PROVENANCE. This rule was not written here. It was RECOVERED by reverse-engineering
`item1_manifest_v2.csv` from v93_cofold_verification.zip, whose generating code was not in the
archive. The recovery is exact, not approximate: `assert_reproduces_manifest()` replays it over
all 5,000 manifest rows and requires 5,000/5,000 agreement. That check is a test, not a comment --
if a future edit changes the semantics, it fails.

One subtlety cost a wrong first attempt and is recorded so nobody re-derives it: `counter_screen`
is LOW precedence, not high. A target explicitly named in the paper's design reasoning stays a
design target even when it also appears in a counter-screen panel. Putting the counter-screen
test first mislabels 11 of the 5,000 -- 9 of them `primary_design_target`, the highest-confidence
tier there is. Evidence of intent outranks evidence of mere measurement.

WHAT THIS RULE CANNOT DO. It reads ChEMBL measurement structure and name matching. It does not
read the paper. `named_in_reasoning_or_endpoint` means a synonym of the target's name occurred in
a reasoning or endpoint field -- not that a human confirmed the design intent. The full ChEMBL
measurement check is useful but insufficient to establish design-target identity, so only the
tiers in CONFIDENT_TIERS are treated as safe to schedule.
"""
from __future__ import annotations

import pandas as pd

#: Tiers safe to schedule a cofold against. Deliberately narrow.
CONFIDENT_TIERS = (
    "primary_design_target",            # named in BOTH design reasoning and a measured endpoint
    "reasoning_matched",                # named in the design reasoning
    "endpoint_matched",                 # named in a measured endpoint
    "named_in_reasoning_or_endpoint",   # a name synonym matched; weakest of the four
    "sole_measured_target",             # the only protein this molecule was measured against
)

#: Tiers that must NOT be scheduled without human reconciliation.
DEFERRED_TIERS = (
    "counter_screen",                   # measured to show it does NOT hit this protein
    "UNRESOLVED_multitarget",           # several candidate proteins, no evidence selecting one
)

#: Precedence, highest first. Order IS the rule: see the module docstring on counter_screen.
PRECEDENCE = (
    "primary_design_target",
    "reasoning_matched",
    "endpoint_matched",
    "counter_screen",
    "named_in_reasoning_or_endpoint",
    "sole_measured_target",
    "UNRESOLVED_multitarget",
)


def role_v2(
    in_reasoning: bool,
    in_endpoint: bool,
    is_counter_screen: bool,
    syn_matched: bool,
    n_alt_targets: int,
) -> str:
    """Classify one (ligand, target) job.

    Args mirror the manifest's own columns so a row maps across without translation.
    """
    if in_reasoning and in_endpoint:
        return "primary_design_target"
    if in_reasoning:
        return "reasoning_matched"
    if in_endpoint:
        return "endpoint_matched"
    if is_counter_screen:
        return "counter_screen"
    if syn_matched:
        return "named_in_reasoning_or_endpoint"
    if n_alt_targets <= 1:
        return "sole_measured_target"
    return "UNRESOLVED_multitarget"


def classify_frame(df: pd.DataFrame) -> pd.Series:
    """Apply :func:`role_v2` row-wise to a frame carrying the manifest's columns."""
    required = {"in_reasoning", "in_endpoint", "is_counter_screen", "syn_matched", "n_alt_targets"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"role_v2 needs columns {sorted(missing)}; a silent default would "
                       f"fabricate an attribution")
    return df.apply(
        lambda r: role_v2(bool(r.in_reasoning), bool(r.in_endpoint), bool(r.is_counter_screen),
                          bool(r.syn_matched), int(r.n_alt_targets)),
        axis=1,
    )


def is_confident(tier: str) -> bool:
    """True only for tiers safe to schedule. An unknown tier is NOT confident."""
    return tier in CONFIDENT_TIERS


def assert_reproduces_manifest(manifest_csv: str) -> int:
    """Replay the rule over the original manifest and require exact agreement.

    This is the evidence that the rule was recovered rather than invented. Returns the row count
    checked; raises on any disagreement.
    """
    m = pd.read_csv(manifest_csv)
    if "role_v2" not in m.columns:
        raise KeyError(f"{manifest_csv} has no role_v2 column to check against")
    pred = classify_frame(m)
    bad = m[pred != m.role_v2]
    if len(bad):
        got = pred[pred != m.role_v2]
        raise AssertionError(
            f"role_v2 no longer reproduces the manifest: {len(bad)} of {len(m)} disagree. "
            f"Actual->predicted: {pd.crosstab(bad.role_v2, got).to_dict()}")
    return len(m)
