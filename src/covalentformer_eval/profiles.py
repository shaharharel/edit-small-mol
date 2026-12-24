"""Production run profiles: the SCHEDULED attempt budgets and prefix grids, enforced.

These values are the ruling of 2026-12-24 and they close v4's open question. v4's
``cli.py::_prefix_budgets`` was built to enforce membership in "the approved prefix budgets" and
then had nothing to enforce: no grid of K values was documented anywhere in the repository, so the
check accepted whatever the manifest declared as long as it was nested and achievable. The grid
now exists.

+----------------------+---------------------------------------+------------------------+
| experiment           | scheduled attempts                    | prefixes               |
+======================+=======================================+========================+
| T1/T2 literature     | 50                                    | 1, 10, 50              |
| T3 interventions     | 50, x 3 matched seeds per condition   | 50                     |
| T4 historical        | 100                                   | 10, 50, 100            |
| FGFR4 pilot          | 100                                   | 1, 10, 50, 100         |
| T5 ZAP70             | 1024                                  | 1,10,50,100,256,512,1024|
+----------------------+---------------------------------------+------------------------+

TWO RULES, and the second is the substantive one.

**Enforced in production, relaxed for fixtures.** A review package has to carry small deterministic
fixtures -- three attempts, two queries -- or it cannot be run on a laptop in a clean directory,
and the dry run is the reproducibility check. So the profile is DECLARED, per manifest, and a
manifest that declares ``production`` is held to the table exactly. What is never allowed is an
undeclared profile: a fixture-sized run that does not say so reads as a production result.

**A PREFIX IS THE FIRST N OF ONE ORDERED STREAM.** Hit@10 and Hit@50 must be the same generation
run truncated at two points, not two runs at two budgets. Two runs would make Hit@K non-monotone
in K -- @10 could beat @50 -- and every "incremental hits at the larger budget" figure would be
measuring the difference between two samples rather than what the extra forty attempts bought.
``assert_single_ordered_stream`` refuses evidence that supplies a separate candidate list per K.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

PRODUCTION = "production"
FIXTURE = "fixture"
PROFILE_NAMES = (PRODUCTION, FIXTURE)

#: PINNED 2026-12-24, superseding the earlier "as previously specified". v5 shipped this as
#: ``None`` because no prior specification existed in the package and inventing a ladder would have
#: put an unapproved number in a results table. The grid has now been given.
ZAP70_PREFIXES: Tuple[int, ...] = (1, 10, 50, 100, 256, 512, 1024)


class ProfileError(ValueError):
    """Raised when a run's schedule does not match the profile it declares."""


@dataclass(frozen=True)
class Profile:
    experiment: str
    scheduled_attempts: int
    prefixes: Optional[Tuple[int, ...]]        # None: not pinned (see PREFIXES_UNPINNED)
    seeds: int = 1
    matched_seeds: bool = False
    note: str = ""

    def as_dict(self) -> Dict[str, object]:
        return {"experiment": self.experiment, "scheduled_attempts": self.scheduled_attempts,
                "prefixes": list(self.prefixes) if self.prefixes else None,
                "seeds": self.seeds, "matched_seeds": self.matched_seeds, "note": self.note}


PRODUCTION_PROFILES: Dict[str, Profile] = {
    "literature": Profile(
        "T1/T2 literature", 50, (1, 10, 50),
        note="the primary recovery result; three nested prefixes of one 50-attempt stream"),
    "interventions": Profile(
        "T3 interventions", 50, (50,), seeds=3, matched_seeds=True,
        note="3 MATCHED seeds per condition. Matched means the same seeds across conditions, so "
             "the arms differ by the intervention and not by their sampling. Three seeds on one "
             "query remain an n of ONE query: seeds are a column, never a denominator."),
    "historical": Profile(
        "T4 historical", 100, (10, 50, 100),
        note="chronological replay over the covalent programmes"),
    "fgfr4_pilot": Profile(
        "FGFR4 pilot", 100, (1, 10, 50, 100),
        note="the retrospective analogue-recovery pilot; carries a prefix of 1 that T4 does not"),
    "mol1_zap70": Profile(
        "T5 ZAP70", 1024, ZAP70_PREFIXES,
        note="seven nested prefixes of ONE ordered 1024-attempt stream (pinned 2026-12-24, "
             "superseding the earlier unspecified grid)"),
}


def check_profile(experiment: str, scheduled_attempts: Optional[int],
                  prefixes: Sequence[int], seeds: Optional[int] = None,
                  profile: str = PRODUCTION) -> Dict[str, object]:
    """Check one experiment's schedule against its production profile.

    Returns the profile record on success. Raises with EVERY mismatch listed, not just the first:
    a schedule is usually wrong in more than one place and fixing them one error at a time wastes a
    run per attempt.
    """
    if profile not in PROFILE_NAMES:
        raise ProfileError(f"profile must be one of {PROFILE_NAMES}, got {profile!r}")
    if experiment not in PRODUCTION_PROFILES:
        raise ProfileError(
            f"unknown experiment {experiment!r}; profiled experiments are "
            f"{sorted(PRODUCTION_PROFILES)}")
    prof = PRODUCTION_PROFILES[experiment]
    ks = sorted({int(k) for k in prefixes})
    problems = []

    # Nesting and achievability apply under EVERY profile, fixture included: they are properties of
    # what a prefix means, not of how large the run was.
    cap = int(scheduled_attempts) if scheduled_attempts else None
    for k in ks:
        if k < 1:
            problems.append(f"prefix {k} is not a budget")
        elif cap is not None and k > cap:
            problems.append(
                f"prefix {k} exceeds the scheduled attempt budget of {cap}: a metric labelled @{k} "
                f"cannot be computed over {cap} attempts, and reporting it anyway states a budget "
                f"this run never had")

    if profile == PRODUCTION:
        if cap != prof.scheduled_attempts:
            problems.append(
                f"scheduled_attempts is {scheduled_attempts!r}; the production profile for "
                f"{prof.experiment} is {prof.scheduled_attempts}")
        if prof.prefixes is not None and tuple(ks) != tuple(sorted(prof.prefixes)):
            problems.append(
                f"prefixes are {ks}; the production profile for {prof.experiment} is "
                f"{list(prof.prefixes)}")
        if prof.seeds > 1 and (seeds or 1) != prof.seeds:
            problems.append(
                f"seeds is {seeds!r}; the production profile for {prof.experiment} is "
                f"{prof.seeds} matched seeds per condition")
    if problems:
        raise ProfileError(
            f"{prof.experiment} does not match its {profile} profile:\n  - "
            + "\n  - ".join(problems)
            + ("\n\nBudgets are REJECTED, never clamped: silently truncating a schedule relabels "
               "the result at a budget nobody asked for."))
    return {"profile": profile, **prof.as_dict(), "prefixes_checked": ks,
            "prefixes_pinned": prof.prefixes is not None}


def assert_single_ordered_stream(evidence: Dict[str, object], what: str) -> None:
    """Refuse evidence that supplies a SEPARATE candidate list per prefix budget.

    Every prefix comes from the same ordered generation stream. Per-K lists would make Hit@K
    non-monotone in K -- @10 could beat @50 -- and every incremental-hits figure would measure the
    gap between two samples instead of what the extra attempts bought. One ordered list per cell,
    truncated at each K.
    """
    offenders = sorted(k for k in evidence
                       if isinstance(k, str)
                       and (k.startswith("generated_at_") or k.startswith("candidates_at_")
                            or k.startswith("generated_k") or k.startswith("candidates_k")))
    if offenders:
        raise ProfileError(
            f"{what} supplies per-budget candidate list(s) {offenders}. A prefix is the FIRST N of "
            f"ONE ordered stream, not a separate run at that budget: separate runs make Hit@K "
            f"non-monotone in K and turn every incremental-hits figure into a comparison of two "
            f"samples. Supply one ordered list and let each K truncate it.")
