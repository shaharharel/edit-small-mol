#!/usr/bin/env python3
"""W4: interval estimates that respect clustering, for the S2d semantic results.

The S2d cases are 60 distinct hypothesis combinations drawn from 379, sitting in 50 publications.
Two cases from one publication are not independent observations: the same authors, the same
prose style and the same extraction difficulties drive both. So the interval is produced by a
cluster bootstrap that resamples PUBLICATIONS, not cases -- the nominal +/-13 pp a 60-case
binomial would give is too narrow.

Two estimands are reported from the one draw, and they answer different questions:
  * per COMBINATION -- of the distinct rationale pairings the two engines produce, what share is
    equivalent? This is the question "do the engines read a paper the same way".
  * per PAIR -- weighting each combination by how many pairs carry it, what share of the 1,611
    pairs sits under an equivalent rationale? This is the question "how much of the data is
    affected". Weights come from the recorded multiplicity, so no second draw is needed.

A finite-population correction applies to the per-combination estimate (60 of 379 drawn) and is
included; without it the interval is conservative, which is the safe direction but overstated.
"""
from __future__ import annotations
import math, random
from collections import Counter, defaultdict


def wilson(k, n, z=1.96):
    """Wilson score interval -- the UNCLUSTERED reference, for comparison only."""
    if n == 0:
        return (None, None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(p, 4), round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


def cluster_bootstrap(units, cluster_of, indicator, weight=None, n_boot=10000, seed=20261225,
                      fpc_n=None, fpc_N=None):
    """Percentile interval for a proportion, resampling CLUSTERS with replacement.

    units       -- the observations (one per drawn case)
    cluster_of  -- unit -> cluster id (the publication)
    indicator   -- unit -> 1/0, the thing being estimated
    weight      -- unit -> weight (pair multiplicity) for the pair-weighted estimand; None = 1
    fpc_n/fpc_N -- drawn / frame size, to shrink the interval for finite-population sampling
    """
    by = defaultdict(list)
    for u in units:
        by[cluster_of(u)].append(u)
    keys = sorted(by)
    if not keys:
        return {"point": None, "lo": None, "hi": None, "n_units": 0, "n_clusters": 0}
    w = weight or (lambda u: 1.0)

    def est(groups):
        num = den = 0.0
        for g in groups:
            for u in g:
                ww = w(u)
                den += ww
                num += ww * indicator(u)
        return (num / den) if den else None

    point = est([by[k] for k in keys])
    rng = random.Random(seed)
    draws = []
    for _ in range(n_boot):
        e = est([by[rng.choice(keys)] for _ in keys])
        if e is not None:
            draws.append(e)
    draws.sort()
    lo, hi = draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws)) - 1]
    if fpc_n and fpc_N and fpc_N > fpc_n:
        # shrink the half-widths toward the point estimate by sqrt(1 - n/N)
        f = math.sqrt(1.0 - fpc_n / fpc_N)
        lo, hi = point - (point - lo) * f, point + (hi - point) * f
    return {"point": round(point, 4), "lo": round(max(0.0, lo), 4), "hi": round(min(1.0, hi), 4),
            "half_width_pp": round(100 * (hi - lo) / 2, 1),
            "n_units": len(units), "n_clusters": len(keys),
            "fpc_applied": bool(fpc_n and fpc_N and fpc_N > fpc_n)}


def taxonomy_table(cases, verdict_of, paper_of, mult_of, categories, frame_size):
    """Per-category clustered estimates, per-combination and per-pair, plus the naive Wilson."""
    n = len(cases)
    counts = Counter(verdict_of(c) for c in cases)
    out = {"n_cases": n, "n_papers": len({paper_of(c) for c in cases}),
           "n_pairs_represented": sum(mult_of(c) for c in cases),
           "frame_size_combinations": frame_size, "categories": {}}
    for cat in categories:
        k = counts.get(cat, 0)
        p, lo, hi = wilson(k, n)
        out["categories"][cat] = {
            "count": k,
            "naive_wilson_IGNORES_CLUSTERING": {"point": p, "lo": lo, "hi": hi},
            "per_combination_clustered": cluster_bootstrap(
                cases, paper_of, lambda c, cat=cat: 1 if verdict_of(c) == cat else 0,
                fpc_n=n, fpc_N=frame_size),
            "per_pair_weighted_clustered": cluster_bootstrap(
                cases, paper_of, lambda c, cat=cat: 1 if verdict_of(c) == cat else 0,
                weight=mult_of),
        }
    unexpected = sorted(set(counts) - set(categories))
    if unexpected:
        out["UNEXPECTED_VERDICT_VALUES"] = {u: counts[u] for u in unexpected}
    return out


def _selftest():
    """Controls that must fire. A statistics helper nobody checked is a liability."""
    # 1. Wilson against a known value: 50/100 -> about 0.404-0.596
    p, lo, hi = wilson(50, 100)
    assert p == 0.5 and abs(lo - 0.4038) < 0.002 and abs(hi - 0.5962) < 0.002, (p, lo, hi)
    # 2. Clustering must WIDEN relative to the naive interval when outcomes are
    #    perfectly correlated inside clusters: 20 papers, 3 cases each, all-or-nothing.
    cases = [{"paper": f"P{i}", "v": "A" if i < 10 else "B", "m": 1}
             for i in range(20) for _ in range(3)]
    nai = wilson(30, 60)
    clu = cluster_bootstrap(cases, lambda c: c["paper"], lambda c: 1 if c["v"] == "A" else 0)
    naive_hw = (nai[2] - nai[1]) / 2
    assert clu["half_width_pp"] / 100 > naive_hw * 1.4, (clu["half_width_pp"], naive_hw)
    # 3. Weighting must move the estimate when weights differ by group.
    cs = [{"paper": "P1", "v": "A", "m": 100}, {"paper": "P2", "v": "B", "m": 1}]
    unw = cluster_bootstrap(cs, lambda c: c["paper"], lambda c: 1 if c["v"] == "A" else 0)
    wtd = cluster_bootstrap(cs, lambda c: c["paper"], lambda c: 1 if c["v"] == "A" else 0,
                            weight=lambda c: c["m"])
    assert abs(unw["point"] - 0.5) < 1e-9 and wtd["point"] > 0.98, (unw["point"], wtd["point"])
    # 4. FPC must shrink, never widen.
    a = cluster_bootstrap(cases, lambda c: c["paper"], lambda c: 1 if c["v"] == "A" else 0)
    b = cluster_bootstrap(cases, lambda c: c["paper"], lambda c: 1 if c["v"] == "A" else 0,
                          fpc_n=60, fpc_N=120)
    assert b["half_width_pp"] < a["half_width_pp"], (a["half_width_pp"], b["half_width_pp"])
    # 5. An unexpected verdict value must be surfaced, not silently dropped.
    t = taxonomy_table([{"p": "P1", "v": "TYPO", "m": 1}], lambda c: c["v"], lambda c: c["p"],
                       lambda c: c["m"], ["EQUIVALENT"], 10)
    assert t.get("UNEXPECTED_VERDICT_VALUES") == {"TYPO": 1}, t
    print("cluster_stats self-test: PASS (5 controls)")
    print(f"  correlated-cluster widening: naive +/-{naive_hw*100:.1f} pp -> "
          f"clustered +/-{clu['half_width_pp']} pp")


if __name__ == "__main__":
    _selftest()
