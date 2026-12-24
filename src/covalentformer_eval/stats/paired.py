"""Section 6: paired comparisons, confidence intervals and failure accounting.

Every comparison in this suite is PAIRED: the same query scored under two conditions. Paired
tests are used because the across-query variance (some papers are simply harder) dwarfs the
effect being measured, and an unpaired test would drown a real difference in it.

Three rules are enforced mechanically here, because each has silently corrupted a result before:

1. **Failures stay in the denominator.** A method that returns nothing for hard queries looks
   better than it is if those queries vanish from the mean. ``score_or_zero`` makes the policy
   explicit at the call site, and ``paired_vector`` refuses to drop a query that one method
   answered and the other did not.
2. **NA is not zero.** A query with no reference set CANNOT be scored by anyone; it is removed
   from BOTH arms symmetrically, and the count is reported. A failure to generate IS zero.
3. **Equal budgets.** Comparing k=10 against k=100 measures budget, not method. Any comparison
   carries the budget and refuses to run on mismatched ones.

Bootstrap CIs are used rather than normal-theory intervals: these scores are bounded, skewed and
often zero-inflated, so a symmetric interval around the mean would routinely extend past 1 or
below 0. The permutation test makes no distributional assumption either.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence, Tuple

#: Seed for every resampling procedure, so a reported interval is reproducible.
STATS_SEED = 20261223
DEFAULT_BOOTSTRAP = 10000
DEFAULT_PERMUTATIONS = 10000
DEFAULT_ALPHA = 0.05


class StatsError(ValueError):
    """Raised when a comparison would be invalid rather than merely uncertain."""


@dataclass(frozen=True)
class PairedResult:
    n_pairs: int
    mean_a: float
    mean_b: float
    mean_diff: float
    ci_low: float
    ci_high: float
    p_value: float
    n_na_dropped: int
    n_failures_scored_zero: int
    n_wins_a: int
    n_wins_b: int
    n_ties: int
    alpha: float
    method: str

    def as_row(self) -> Dict[str, object]:
        return asdict(self)

    @property
    def significant(self) -> bool:
        """The interval excludes zero. Reported, never used to hide the interval itself."""
        return (self.ci_low > 0) or (self.ci_high < 0)


def score_or_zero(score: Optional[float], na: bool) -> Optional[float]:
    """Resolve a raw score into the value that enters the mean.

    ``na=True`` -> None: the query is unscoreable for EVERY method (no reference set), so it is
    dropped symmetrically. ``score is None`` with ``na=False`` -> 0.0: the method was asked and
    produced nothing, which is a failure and belongs in the denominator.
    """
    if na:
        return None
    if score is None:
        return 0.0
    return float(score)


def paired_vector(a: Dict[str, Optional[float]], b: Dict[str, Optional[float]],
                  na: Optional[Dict[str, bool]] = None) -> Tuple[List[float], List[float], int, int]:
    """Align two methods' scores on their query ids.

    The union of ids is used, not the intersection: a query one method answered and the other did
    not is a REAL difference, and intersecting would delete exactly the evidence that matters.
    """
    na = na or {}
    ids = sorted(set(a) | set(b))
    va: List[float] = []
    vb: List[float] = []
    n_na = 0
    n_fail = 0
    for qid in ids:
        if na.get(qid):
            n_na += 1
            continue
        xa = a.get(qid)
        xb = b.get(qid)
        if xa is None:
            n_fail += 1
            xa = 0.0
        if xb is None:
            n_fail += 1
            xb = 0.0
        va.append(float(xa))
        vb.append(float(xb))
    return va, vb, n_na, n_fail


def bootstrap_ci(diffs: Sequence[float], alpha: float = DEFAULT_ALPHA,
                 n_boot: int = DEFAULT_BOOTSTRAP,
                 seed: int = STATS_SEED) -> Tuple[float, float]:
    """Percentile bootstrap over the PAIRED differences."""
    if not diffs:
        return (float("nan"), float("nan"))
    if len(diffs) == 1:
        return (diffs[0], diffs[0])
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[max(0, int(math.floor((alpha / 2) * n_boot)))]
    hi = means[min(n_boot - 1, int(math.ceil((1 - alpha / 2) * n_boot)) - 1)]
    return (lo, hi)


def permutation_test(diffs: Sequence[float], n_perm: int = DEFAULT_PERMUTATIONS,
                     seed: int = STATS_SEED) -> float:
    """Two-sided exact-style sign-flip test on paired differences.

    Under the null the two conditions are exchangeable within a pair, so flipping the sign of a
    difference is as likely as not. Uses the (b+1)/(n+1) estimator, which cannot return 0 -- a
    p-value of exactly zero would overstate what a finite resample can show.
    """
    if not diffs:
        return float("nan")
    obs = abs(sum(diffs) / len(diffs))
    rng = random.Random(seed)
    n = len(diffs)
    count = 0
    for _ in range(n_perm):
        s = 0.0
        for d in diffs:
            s += d if rng.random() < 0.5 else -d
        if abs(s / n) >= obs - 1e-15:
            count += 1
    return (count + 1) / (n_perm + 1)


def compare(a: Dict[str, Optional[float]], b: Dict[str, Optional[float]],
            na: Optional[Dict[str, bool]] = None,
            budget_a: Optional[int] = None, budget_b: Optional[int] = None,
            alpha: float = DEFAULT_ALPHA, n_boot: int = DEFAULT_BOOTSTRAP,
            n_perm: int = DEFAULT_PERMUTATIONS, seed: int = STATS_SEED,
            method: str = "paired_bootstrap+signflip") -> PairedResult:
    """Compare method A against method B on the same queries.

    ``budget_a``/``budget_b`` are the attempt budgets (k). Supplying unequal budgets raises:
    the result would measure the budget, not the method.
    """
    if budget_a is not None and budget_b is not None and budget_a != budget_b:
        raise StatsError(
            f"unequal budgets ({budget_a} vs {budget_b}): a comparison at different k measures "
            "the budget, not the method. Re-score at a common k.")
    va, vb, n_na, n_fail = paired_vector(a, b, na)
    if not va:
        raise StatsError("no scoreable paired queries remain after removing NA")
    diffs = [x - y for x, y in zip(va, vb)]
    lo, hi = bootstrap_ci(diffs, alpha=alpha, n_boot=n_boot, seed=seed)
    p = permutation_test(diffs, n_perm=n_perm, seed=seed)
    return PairedResult(
        n_pairs=len(diffs),
        mean_a=sum(va) / len(va),
        mean_b=sum(vb) / len(vb),
        mean_diff=sum(diffs) / len(diffs),
        ci_low=lo, ci_high=hi, p_value=p,
        n_na_dropped=n_na, n_failures_scored_zero=n_fail,
        n_wins_a=sum(1 for d in diffs if d > 0),
        n_wins_b=sum(1 for d in diffs if d < 0),
        n_ties=sum(1 for d in diffs if d == 0),
        alpha=alpha, method=method)


def proportion_ci(successes: int, n: int, alpha: float = DEFAULT_ALPHA) -> Tuple[float, float]:
    """Wilson interval for a rate.

    Wilson rather than normal-approximation because hit rates here are often near 0 or 1, where
    the normal interval produces impossible bounds outside [0, 1].
    """
    if n <= 0:
        return (float("nan"), float("nan"))
    z = 1.959963984540054 if abs(alpha - 0.05) < 1e-9 else _z(alpha)
    p = successes / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def _z(alpha: float) -> float:
    """Inverse normal CDF at 1-alpha/2 (Acklam-style rational approximation)."""
    p = 1 - alpha / 2
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    pl = 0.02425
    if p < pl:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > 1 - pl:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


def holm_bonferroni(pvalues: Dict[str, float], alpha: float = DEFAULT_ALPHA) -> Dict[str, Dict]:
    """Holm-Bonferroni across a family of comparisons.

    Reported alongside raw p-values, never instead of them: the raw value is the evidence, the
    adjustment is the decision rule. Holm rather than Bonferroni because it is uniformly more
    powerful at the same family-wise error rate.
    """
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out: Dict[str, Dict] = {}
    prev = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, (m - i) * p))
        prev = adj
        out[k] = {"p_raw": p, "p_adjusted": adj, "reject": adj <= alpha,
                  "rank": i + 1, "family_size": m}
    return out


def failure_accounting(per_method: Dict[str, Dict[str, Optional[float]]],
                       na: Optional[Dict[str, bool]] = None) -> Dict[str, Dict[str, int]]:
    """Per-method accounting of answered, failed and unscoreable queries.

    Reported with every table, so a method's mean can never be read without knowing how many
    queries it declined to answer.
    """
    na = na or {}
    all_ids = sorted({q for m in per_method.values() for q in m} | set(na))
    out: Dict[str, Dict[str, int]] = {}
    for name, scores in per_method.items():
        answered = failed = unscoreable = absent = 0
        for qid in all_ids:
            if na.get(qid):
                unscoreable += 1
            elif qid not in scores:
                absent += 1
            elif scores[qid] is None:
                failed += 1
            else:
                answered += 1
        out[name] = {"queries": len(all_ids), "answered": answered,
                     "failed_scored_zero": failed, "absent_scored_zero": absent,
                     "na_excluded": unscoreable}
    return out


# ---------------------------------------------------------------------------
# Macro aggregation and clustered confidence intervals (spec §6, item 9)
# ---------------------------------------------------------------------------
"""Queries from one paper are not independent observations.

A paper contributes many parents, many episodes and often several readings of the same chemical
series. Treating each query as independent inflates the effective sample size and narrows every
interval, so a difference driven by a handful of prolific papers can look well-established. The
corpus is strongly unbalanced -- the paper grouping runs to 23 papers in one component -- so this
is not a small correction.

Two defences, reported together and never mixed:
  * MACRO aggregation: score each paper (or programme), then average the paper scores. Every paper
    then counts once regardless of how many queries it contributed. The micro average is still
    reported alongside, because the two answer different questions, and a large gap between them
    is itself the finding -- it says the effect lives in a few heavily-sampled papers.
  * CLUSTERED resampling: the bootstrap resamples PAPERS with replacement, not queries, and the
    permutation test flips the sign of a whole paper at once. A paper is the unit that repeats.
"""


def macro_by_cluster(per_query: Dict[str, Optional[float]],
                     cluster_of: Dict[str, str]) -> Dict[str, Optional[float]]:
    """Average within each cluster. ``None`` (unavailable) is excluded, not read as zero.

    A cluster whose every query is unavailable yields ``None``: it is unmeasured, not a zero.
    """
    acc: Dict[str, List[float]] = defaultdict(list)
    seen: Dict[str, int] = defaultdict(int)
    for qid, v in per_query.items():
        c = cluster_of.get(qid)
        if c is None:
            raise StatsError(f"query {qid!r} has no cluster; refusing to drop it silently")
        seen[c] += 1
        if v is not None:
            acc[c].append(float(v))
    return {c: (sum(acc[c]) / len(acc[c]) if acc.get(c) else None) for c in seen}


def clustered_bootstrap_ci(per_query_diff: Dict[str, float],
                           cluster_of: Dict[str, str],
                           alpha: float = DEFAULT_ALPHA,
                           n_boot: int = DEFAULT_BOOTSTRAP,
                           seed: int = STATS_SEED) -> Tuple[float, float]:
    """Percentile CI for the macro mean difference, resampling CLUSTERS with replacement.

    Resampling queries would treat two readings of one paper's series as two independent facts.
    """
    by_c: Dict[str, List[float]] = defaultdict(list)
    for qid, d in per_query_diff.items():
        c = cluster_of.get(qid)
        if c is None:
            raise StatsError(f"query {qid!r} has no cluster")
        by_c[c].append(float(d))
    clusters = sorted(by_c)
    if len(clusters) < 2:
        raise StatsError(
            f"clustered bootstrap needs at least 2 clusters, got {len(clusters)}. With one "
            f"cluster there is no between-paper variation to estimate.")
    rng = random.Random(seed)
    means = []
    k = len(clusters)
    for _ in range(n_boot):
        pick = [clusters[rng.randrange(k)] for _ in range(k)]
        vals = [sum(by_c[c]) / len(by_c[c]) for c in pick]
        means.append(sum(vals) / len(vals))
    means.sort()
    lo = means[max(0, int((alpha / 2) * n_boot) - 1)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (lo, hi)


def clustered_permutation_test(per_query_diff: Dict[str, float],
                               cluster_of: Dict[str, str],
                               n_perm: int = DEFAULT_PERMUTATIONS,
                               seed: int = STATS_SEED) -> float:
    """Two-sided p for the macro mean, flipping the sign of whole CLUSTERS.

    Flipping individual queries would assume each query could independently have gone the other
    way; in practice a method tends to win or lose a whole paper at once.
    """
    by_c: Dict[str, List[float]] = defaultdict(list)
    for qid, d in per_query_diff.items():
        c = cluster_of.get(qid)
        if c is None:
            raise StatsError(f"query {qid!r} has no cluster")
        by_c[c].append(float(d))
    clusters = sorted(by_c)
    if len(clusters) < 2:
        raise StatsError("clustered permutation needs at least 2 clusters")
    cmeans = [sum(by_c[c]) / len(by_c[c]) for c in clusters]
    obs = abs(sum(cmeans) / len(cmeans))
    rng = random.Random(seed)
    hits = 0
    for _ in range(n_perm):
        v = [m if rng.random() < 0.5 else -m for m in cmeans]
        if abs(sum(v) / len(v)) >= obs:
            hits += 1
    return (hits + 1) / (n_perm + 1)


def compare_clustered(a: Dict[str, Optional[float]], b: Dict[str, Optional[float]],
                      cluster_of: Dict[str, str],
                      alpha: float = DEFAULT_ALPHA,
                      n_boot: int = DEFAULT_BOOTSTRAP,
                      n_perm: int = DEFAULT_PERMUTATIONS,
                      seed: int = STATS_SEED) -> dict:
    """Paired comparison reported both micro and macro, with cluster-aware interval and p.

    The micro figures are included deliberately. Reporting only the macro would hide how much of
    the effect came from a few prolific papers, and reporting only the micro would overstate the
    evidence. The gap between them is a result in its own right.
    """
    # Aligned here rather than through paired_vector, which substitutes 0.0 for a missing score.
    # That substitution is right for a generation FAILURE and wrong for an UNAVAILABLE reference,
    # and macro_by_cluster treats None as unavailable. Mixing the two conventions inside one
    # statistic would average a zero against an exclusion. Callers that mean "failure" should
    # pass 0.0 explicitly, which score_or_zero already does.
    ids = sorted(set(a) | set(b))
    diffs = {q: float(a[q]) - float(b[q]) for q in ids
             if a.get(q) is not None and b.get(q) is not None}
    micro = (sum(diffs.values()) / len(diffs)) if diffs else None
    n_unavailable = len(ids) - len(diffs)

    ma = macro_by_cluster({q: a.get(q) for q in ids}, cluster_of)
    mb = macro_by_cluster({q: b.get(q) for q in ids}, cluster_of)
    both = [c for c in ma if ma[c] is not None and mb.get(c) is not None]
    macro = (sum(ma[c] - mb[c] for c in both) / len(both)) if both else None

    out = {
        "n_queries": len(diffs),
        "n_queries_unavailable_in_one_arm": n_unavailable,
        "n_clusters": len(set(cluster_of[q] for q in ids)),
        "n_clusters_scored": len(both),
        "micro_mean_diff": micro,
        "macro_mean_diff": macro,
        "alpha": alpha,
    }
    try:
        out["clustered_ci"] = clustered_bootstrap_ci(diffs, cluster_of, alpha, n_boot, seed)
        out["clustered_p"] = clustered_permutation_test(diffs, cluster_of, n_perm, seed)
    except StatsError as e:
        out["clustered_ci"] = None
        out["clustered_p"] = None
        out["clustered_unavailable_reason"] = str(e)
    out["note"] = (
        "Clustered on paper. Queries within a paper are not independent; a query-level interval "
        "would be too narrow. Micro and macro are both reported and must not be mixed."
    )
    return out
