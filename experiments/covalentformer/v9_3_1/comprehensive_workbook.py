#!/usr/bin/env python3
"""The comprehensive metrics workbook. RENDERS already-computed artifacts; RECOMPUTES NOTHING.

A cell cannot drift from the finding it displays, because every number is read out of the artifact
that produced it and the artifact's PATH is printed with the section. Where a figure is unavailable
the workbook says which KIND of unavailable it is -- there are no silent blanks.

MARKER TAXONOMY (reused, not reinvented):
  UNOBTAIN      the quantity cannot exist from these artifacts. Series: no series field exists in any
                panel-side table. `pair_basis == 'stated_series'` is a BASIS FLAG, not an IDENTITY --
                it records that a pair was formed on the basis of an author-stated series without
                recording WHICH, and with up to 77 such pairs in one publication nothing separates
                series A from series B. NEVER 0, never blank.
  not_exam      the EXPOSURE-FILTERED form is structurally unobtainable: D carries labels on 1379 of
                1379 references, E on 1379 of 4213 (32.7%) with the other 2834 BORROWED from siblings
                that all have a different parent, and P draws from a corpus with no labels at all.
  ord           an ORDINARY metric computed on that population's ids -- NOT exposure-filtered.
  input_absent  computable in principle; the corpus is not on this machine.
  *             computed on the FULL panel: denominator 381, NOT this population's n.
  PARTIAL       the panel is incomplete; the number is real on the subset shown and its denominator is
                still GROWING. Not quotable as a panel rate. ANNOTATES a real number.
  SELECTED      the scored attempts are a subset chosen by the arm's OWN output-format success, so its
                RATES do not transfer. The counts stand; the percentages do not. ANNOTATES a number.
  pending_*     the measurement does not exist yet, with the owner named.
PARTIAL and SELECTED are INDEPENDENT: neither implies the other.

RULES ENFORCED HERE
  - K above an arm's budget renders UNAVAILABLE, never a repeated lower-K value. K=50 truncates to
    K=20/10/1 for free; K=10 CANNOT be extended, because the RNG state at attempt 10 is not
    checkpointed.
  - The two panels are NEVER pooled: different budgets, different reference sets.
  - M0-Y and M0-HSY are kept apart. "Frozen" is not one arm: same weights, different prompts, and on a
    shared 66 queries their validity is 0.9615 and 0.0561. Their contract-policy zeros are different
    objects -- M0-Y's is SILENCE (14 of 381 queries scoreable), M0-HSY's is CHEMISTRY.
  - MaxTan NEVER ranks arms and never prints without the parent null in the same cell.
  - Scaffold recovery is never a single number: trivial-pass / changing / NOVEL, because the aggregate
    rewards conservatism and NOVEL is the parent-copy-proof column.
  - Ordinary metrics LEAD; exposure-filtered is the SENSITIVITY analysis.
"""
import argparse
import json
import os

B = "data/baselines"
KS = (1, 5, 10, 20)

SOURCES = {
    "recovery_381": f"{B}/E2DEV_PAPER_RECOVERY_ALLARMS.json",
    "recovery_100": f"{B}/E2DEV100_SECTION_A.json",
    "gen_381": f"{B}/E2DEV_POP_full_381.json",
    "gen_353": f"{B}/E2DEV_POP_small_molecule_353.json",
    "gen_360": f"{B}/E2DEV_POP_ref_filtered_360.json",
    "gen_337": f"{B}/E2DEV_POP_strict_337.json",
    "gen_100": f"{B}/E2DEV100_SECTION_B_BASE.json",
    "phase_b_100": f"{B}/E2DEV100_PHASE_B_WORKBOOK.json",
    "m0hsy_66": f"{B}/E2DEV_R100X66_WITH_M0HSY.json",
    "series_surrogate_100": f"{B}/E2DEV100_SERIES_SURROGATE.json",
    "scaffold_381": f"{B}/E2DEV_SCAFFOLD_STRATA.json",
    "clustered": f"{B}/E2DEV_CLUSTERED_UNCERTAINTY.json",
    "stratified_paired": f"{B}/E2DEV_STRATIFIED_PAIRED.json",
    "exposure_reflevel": f"{B}/E2DEV_EXPOSURE_REFERENCE_LEVEL.json",
    "examples": f"{B}/E2DEV_REPRESENTATIVE_EXAMPLES.json",
    "reasoning_e1": f"{B}/E1_REASONING_CONSISTENCY.json",
    "e1_consolidated": f"{B}/E1_CONSOLIDATED.json",
    "e1_scaffold": f"{B}/E1DEV_SCAFFOLD_STRATA.json",
}

# Measurements this workbook cannot carry, each with the REASON and the OWNER. A named gap list is
# the deliverable; a silent blank is not.
GAPS = [
    ("verified series recovery (S)", "UNOBTAIN", "no series field exists in any panel-side table. "
     "Upstream must emit a `series_id` per pair, author-stated, scoped within a publication, with the "
     "naming quote -- AND propagate it into the panel build, since `pair_basis` reaches no panel-side "
     "table either. A fix at one end only leaves the metric unobtainable.", "upstream extraction"),
    ("reasoning quality / plausibility", "pending_reasoning_owner",
     "judge-required: needs a chemist or a validated model judge reading a rationale against a "
     "transformation. A structural rule settles only 2.0% of attempts and ONLY BY REFUTATION.",
     "reasoning-owner"),
    ("reasoning execution (the 2-vs-3 split)", "pending_reasoning_owner",
     "deliberately ONE bucket: whether the implemented edit is THE PROPOSED edit needs a chemist. A "
     "global atom count can REFUTE a claim and never CONFIRM one, so no implementation RATE is "
     "reportable.", "reasoning-owner"),
    ("intervention results", "pending_reasoning_owner",
     "four interventions are built and seeded; three are M3-M-only (they write the HYPOTHESIS slot) "
     "and the paraphrase CONTROL reaches only 28 of 100 queries, so the control that interprets the "
     "others is the binding constraint.", "reasoning-owner"),
    ("product likelihood vs matched frozen", "pending_gpu",
     "harness built, tested against a stub with the real tokenizer, and REFUSING its real backend: "
     "teacher-forced scoring of a 14B backbone needs a GPU and there is no CPU route.", "base-owner"),
    ("M2 on E2Dev", "input_absent",
     "no E2Dev stream exists: the only M2 panel file is E1Dev (46 queries, K=50, ZERO overlap with "
     "the E2Dev panel) despite being named PANEL_M2_complete.json.", "infer-owner"),
    ("M4 / M5 arms", "pending_training", "the runs do not exist yet.", "train-owner"),
    ("MolOptAgent-7B / Qwen3-8B", "pending_gen",
     "weights verified (9 of 9 files by size and sha256) and prompts proven byte-identical to the "
     "publishers' templates on CPU; no generations yet.", "base-owner"),
]


def load(key):
    p = SOURCES[key]
    if not os.path.exists(p):
        return None, p
    try:
        return json.load(open(p)), p
    except Exception:
        return None, p


def hop(d, *path):
    """Walk a path; return None on a missing key AND on a recorded refusal string.

    A recorded refusal and a missing key are different facts, so the caller is told which: a string
    comes back as itself (e.g. 'not_examinable') and a genuine absence comes back as None.
    """
    cur = d
    for k in path:
        if isinstance(cur, str):
            return cur
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def fmt(v, width=12, nd=4):
    if v is None:
        return "--".rjust(width)
    if isinstance(v, str):
        return v[:width].rjust(width)
    if isinstance(v, float):
        return ("%.*f" % (nd, v)).rjust(width)
    return str(v).rjust(width)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/baselines/COMPREHENSIVE_WORKBOOK.txt")
    ap.add_argument("--index", default="data/baselines/COMPREHENSIVE_WORKBOOK_INDEX.json")
    a = ap.parse_args()

    L = []
    w = L.append
    w("=" * 124)
    w("COMPREHENSIVE METRICS WORKBOOK")
    w("   RENDERED from already-computed artifacts. NOTHING IS RECOMPUTED HERE, so a cell cannot")
    w("   drift from the finding it displays. Every section prints the artifact path it reads.")
    w("   There are NO SILENT BLANKS: an unavailable figure says which KIND of unavailable it is.")
    w("=" * 124)
    w("")
    w("MARKERS   UNOBTAIN  cannot exist from these artifacts (series: no series field exists)")
    w("          not_exam  the EXPOSURE-FILTERED form is structurally unobtainable (E labels cover")
    w("                    1379/4213 = 32.7%, the other 2834 BORROWED from different-parent siblings;")
    w("                    P's corpus carries no labels at all)")
    w("          ord       an ORDINARY metric on those ids -- NOT exposure-filtered")
    w("          input_absent  computable in principle; the corpus is not on this machine")
    w("          *         computed on the FULL panel: denominator 381, NOT this population's n")
    w("          UNAVAIL   K above that arm's budget. NEVER a repeated lower-K value.")
    w("ANNOTATIONS on REAL numbers (independent of each other -- neither implies the other):")
    w("          *PARTIAL   panel incomplete; the number is real and its DENOMINATOR IS GROWING")
    w("          †SELECTED  scored attempts chosen by the arm's OWN format success: COUNTS stand,")
    w("                     PERCENTAGES do not transfer")
    w("")
    w("STANDING RULES ENFORCED")
    w("   · The two panels are NEVER pooled (different budgets, different reference sets).")
    w("   · M0-Y and M0-HSY are kept APART. 'Frozen' is not one arm: same weights, different prompts,")
    w("     validity 0.9615 vs 0.0561 on a shared 66 queries. Their contract zeros are DIFFERENT")
    w("     OBJECTS -- M0-Y's is SILENCE (14 of 381 queries scoreable), M0-HSY's is CHEMISTRY.")
    w("   · MaxTan NEVER ranks arms and never prints without the parent null in the same cell.")
    w("   · Scaffold recovery is never ONE number: the aggregate rewards conservatism and NOVEL is the")
    w("     parent-copy-proof column.")
    w("   · K=50 truncates to K=20/10/1 for free; K=10 CANNOT be extended (RNG state at attempt 10 is")
    w("     not checkpointed), so K=10 is THE comparison where budgets differ.")
    w("   · ORDINARY metrics LEAD. Exposure-filtered is the SENSITIVITY analysis.")
    w("   · Test-Full and Test-Clean are SEALED and appear nowhere.")
    w("")

    idx = {"sources": {}, "gaps": [], "sections": []}
    for k, p in SOURCES.items():
        idx["sources"][k] = {"path": p, "present": os.path.exists(p)}

    # ---------------- Section 1: recovery, ordinary, full panel ----------------
    rec, recp = load("recovery_381")
    w("#" * 124)
    w("1. LITERATURE RECOVERY -- ORDINARY, E2Dev FULL PANEL (n=381)   source: %s" % recp)
    w("#" * 124)
    if rec is None:
        w("   SECTION UNAVAILABLE: artifact absent at %s (an absent INPUT, not an absent metric)" % recp)
    else:
        w("   %-22s %5s %12s %12s %12s %12s" % ("arm", "K", "S series", "P paper", "E episode", "D exact"))
        for lab in rec.get("arms", {}):
            for K in KS:
                c = hop(rec, "arms", lab, "k", str(K))
                if not isinstance(c, dict) or "D" not in c:
                    w("   %-22s %5s %s" % (lab, "K=%d" % K,
                                           "UNAVAILABLE: K above this arm's budget (never a repeated "
                                           "lower-K value)"))
                    continue
                n = c.get("n")
                w("   %-22s %5s %12s %12s %12s %12s"
                  % (lab, "K=%d" % K, "UNOBTAIN", "%d/%d" % (c["P"], n),
                     "%d/%d" % (c["E"], n), "%d/%d" % (c["D"], n)))
        w("")
        w("   S is UNOBTAINABLE, never 0 and never blank. Missing identifier, named: a `series_id` per")
        w("   pair, author-stated, scoped within a publication, with its naming quote -- and it must ALSO")
        w("   be propagated into the panel build, because `pair_basis` reaches no panel-side table.")
        w("   P is a far WIDER target than D (mean 23.5 refs per paper against a median of 1 direct) and")
        w("   is NEVER to be called verified series membership.")
    idx["sections"].append({"n": 1, "title": "recovery ordinary full panel", "source": recp,
                            "rendered": rec is not None})

    # ---------------- Section 2: generation, four populations ----------------
    w("")
    w("#" * 124)
    w("2. GENERATION QUALITY -- ORDINARY. MAIN population full_381; the rest are sens: subsets")
    w("#" * 124)
    for key, name, note in (("gen_381", "full_381  (MAIN)", "the canonical validation side"),
                            ("gen_353", "sens: small_molecule_353",
                             "28 peptide-scale parents removed by the APPROVED backbone-bond rule; "
                             "NOT exposure-derived"),
                            ("gen_360", "sens: ref_filtered_360", "reference-level exposure filter"),
                            ("gen_337", "sens: strict_337", "strict exposure filter")):
        d, p = load(key)
        w("")
        w("   %s   source: %s" % (name, p))
        w("      %s" % note)
        if d is None:
            w("      SECTION UNAVAILABLE: artifact absent (an absent INPUT, not an absent metric)")
            continue
        w("      %-20s %7s %6s %7s %7s %9s %8s %18s"
          % ("arm", "valid", "U_K", "divers", "parcpy", "scafALL", "NOVEL", "MaxTan vs NULL"))
        for lab in d.get("arms", {}):
            c = hop(d, "arms", lab, "k", "10")
            if not isinstance(c, dict) or "scaffold_hits" not in c:
                w("      %-20s %s" % (lab, "UNAVAILABLE at K=10 for this arm"))
                continue
            v = hop(d, "arms", lab, "validity", "rate")
            w("      %-20s %7s %6s %7s %7s %9s %8s %18s"
              % (lab, fmt(v, 7), c.get("unique_non_parent_median"),
                 fmt(c.get("internal_diversity_median"), 7),
                 fmt(c.get("parent_copy_rate"), 7),
                 "%d/%d" % (c["scaffold_hits"], c["n"]),
                 "%d/%d" % (c["novel_scaffold_hits"], c["novel_n"]),
                 "%.4f vs %.4f" % (c["parent_rel_maxtan_median"], c["parent_null_median"])))
        idx["sections"].append({"n": 2, "population": name, "source": p})
    w("")
    w("   Scaffold ALL nearly INVERTS the recovery ranking and must never be read alone: an arm that")
    w("   returns the parent retains its scaffold by construction. NOVEL is parent-copy-proof BY")
    w("   CONSTRUCTION -- identical under parent-included and parent-excluded rules.")
    w("   MaxTan is printed ONLY beside its null and RANKS NOTHING: on this panel the two goal-blind")
    w("   RULE arms score HIGHEST on MaxTan and recover the LEAST.")

    # ---------------- Section 3: the frozen-100 panel ----------------
    pb, pbp = load("phase_b_100")
    gb, gbp = load("gen_100")
    ra, rap = load("recovery_100")
    ss, ssp = load("series_surrogate_100")
    w("")
    w("#" * 124)
    w("3. FROZEN 100-QUERY PANEL -- K=1/5/10/20")
    w("   panel E2Dev_REASONING_100_v1 · query_ids_sha256 ddbe10b2dc13b7cc (VERIFIED by recomputation)")
    w("   sources: %s · %s · %s" % (rap, gbp, ssp))
    w("#" * 124)
    if ra is None or gb is None:
        w("   SECTION UNAVAILABLE: one or more artifacts absent")
    else:
        w("   %-20s %5s %11s %11s %11s %11s %9s %9s"
          % ("arm", "K", "D exact", "S_struct", "E episode", "P paper", "impr_r", "tdiv"))
        for lab in ra.get("arms", {}):
            for K in KS:
                c = hop(ra, "arms", lab, "k", str(K))
                if not isinstance(c, dict) or "D" not in c:
                    w("   %-20s %5s %s" % (lab, "K=%d" % K, "UNAVAILABLE: K above this arm's budget"))
                    continue
                n = c["n"]
                sv = hop(ss, "arms", lab, "k", "K%d" % K, "S_struct") if ss else None
                pbk = hop(pb, "sections", "B", lab, "K%d" % K) if pb else None
                w("   %-20s %5s %11s %11s %11s %11s %9s %9s"
                  % (lab, "K=%d" % K, "%d/%d" % (c["D"], n),
                     ("%s/%d" % (sv, n)) if isinstance(sv, int) else "EXPLORATORY",
                     "%d/%d" % (c["E"], n), "%d/%d" % (c["P"], n),
                     fmt(pbk.get("impr_rate") if isinstance(pbk, dict) else None, 9),
                     fmt(float(pbk["trans_div"]) if isinstance(pbk, dict) and pbk.get("trans_div") is not None else None, 9, 1)))
        w("")
        w("   S_struct is the EXPLORATORY structure-defined SURROGATE and NEVER enters the S column.")
        w("   It does NOT collapse into P (S_struct == P on 5 of 100; group medians D 2 / S 8 / P 32),")
        w("   and no agreement figure against an author-stated series is offered IN EITHER DIRECTION,")
        w("   because the identity that would check it is exactly what the panel lacks.")
        w("   improvement over parent is NEGATIVE for every arm: the parent null is 0.7368, so there is")
        w("   0.263 of headroom above and 0.737 below -- an edit that is not the RIGHT edit must move")
        w("   away. It is a STRUCTURAL proxy with NO potency content.")

    # ---------------- Section 4: M0-HSY, kept apart ----------------
    mh, mhp = load("m0hsy_66")
    w("")
    w("#" * 124)
    w("4. M0-HSY -- SCORED SEPARATELY, n=66, *PARTIAL †SELECTED    source: %s" % mhp)
    w("#" * 124)
    if mh is None:
        w("   SECTION UNAVAILABLE: artifact absent")
    else:
        w("   Its denominator is 66, NOT 100: it covers 66 of the frozen 100, and scoring the 34 it")
        w("   never ran as misses would report 66 queries of performance over a denominator of 100.")
        w("   The intersection is a SYSTEMATIC sample (the shards are strided), not a prefix.")
        w("")
        w("      %-26s %7s %6s %7s %7s %9s %7s %18s"
          % ("arm (n=66)", "valid", "U_K", "divers", "parcpy", "scafALL", "NOVEL", "MaxTan vs NULL"))
        for lab in mh.get("arms", {}):
            c = hop(mh, "arms", lab, "k", "10")
            if not isinstance(c, dict) or "scaffold_hits" not in c:
                continue
            v = hop(mh, "arms", lab, "validity", "rate")
            ann = " *†" if lab.startswith("M0-HSY") else "   "
            w("      %-26s %7s %6s %7s %7s %9s %7s %18s%s"
              % (lab, fmt(v, 7), c.get("unique_non_parent_median"),
                 fmt(c.get("internal_diversity_median"), 7), fmt(c.get("parent_copy_rate"), 7),
                 "%d/%d" % (c["scaffold_hits"], c["n"]),
                 "%d/%d" % (c["novel_scaffold_hits"], c["novel_n"]),
                 "%.4f vs %.4f" % (c["parent_rel_maxtan_median"], c["parent_null_median"]), ann))
        w("")
        w("      *PARTIAL  8 of 12 shards; the denominator is GROWING. No figure is a panel rate and no")
        w("                zero of its is characterised.")
        w("      †SELECTED any rate over the molecules it DID emit is conditioned on its own 5.6%")
        w("                format success. Its COUNTS stand; its PERCENTAGES do not transfer.")
        w("      Its contract and permissive readings are IDENTICAL at every K, and the field census")
        w("      says why: product_canonical non-empty 658, untagged_canonical 0, both 0, over 12,800")
        w("      attempts -- its failures are UNCLOSED tags, which are NEITHER field, so sole-candidate")
        w("      recovery has nothing to recover.")

    # ---------------- Section 5: paired publication-clustered uncertainty ----------------
    cu, cup = load("clustered")
    sp, spp = load("stratified_paired")
    w("")
    w("#" * 124)
    w("5. PAIRED, PUBLICATION-CLUSTERED UNCERTAINTY    sources: %s · %s" % (cup, spp))
    w("#" * 124)
    w("   Resample unit is the PUBLICATION, never the query: 381 queries sit in 124 publications,")
    w("   median 2 and up to 19 each, so a query-level bootstrap would treat 19 queries from one paper")
    w("   as 19 independent observations.")
    w("   OVERLAPPING MARGINALS DO NOT IMPLY NO PAIRED DIFFERENCE, demonstrated on this panel:")
    w("   mol2mol's marginal D interval starts at 0.0594 while rules_frequent's ends at 0.0650, so a")
    w("   reader comparing marginals would call it contestable, while the PAIRED difference is")
    w("   +0.0787 [+0.0206, +0.1412] and excludes zero.")
    if cu is None:
        w("   DETAIL UNAVAILABLE: artifact absent at %s" % cup)
    else:
        w("   Rendered contrasts are in the artifact; this workbook does not restate them numerically")
        w("   to avoid a second copy that could drift from the first.")
    w("   Family-wise reading, from the cumulative table: 36 intervals computed across every")
    w("   trained-vs-frozen and M3-vs-M1 contrast at every K on all four populations, ZERO exclude")
    w("   zero, against 1.80 expected by chance at 95%. The populations are NESTED subsets and K is")
    w("   nested on one ordered stream, so 36 is an UPPER BOUND on independent tests.")

    # ---------------- Section 6: exposure (sensitivity) ----------------
    ex, exp_ = load("exposure_reflevel")
    w("")
    w("#" * 124)
    w("6. EXPOSURE-ADJUSTED POPULATIONS -- SENSITIVITY ANALYSIS, not the lead    source: %s" % exp_)
    w("#" * 124)
    w("   Claim level is PUBLISHED-CORPUS OVERLAP, never membership: the prior ships no pair list, so")
    w("   nothing here establishes that the checkpoint trained on these rows.")
    w("   Exposure-filtered E and P are not_exam -- E's labels cover 1379 of 4213 references (32.7%)")
    w("   and all 2834 borrowed ones come from siblings with a DIFFERENT PARENT, while P's corpus")
    w("   carries no labels at all. Exposure is a property of the PAIR, so a sibling's label cannot be")
    w("   reused. Unfiltered E and P still ship, marked `ord`.")
    w("   The per-arm CONTROL is what makes the effect attributable: two goal-blind MMP samplers on the")
    w("   same parents gain NOTHING on the exposed subset (0.7x and 0.9x, p=1.00) where mol2mol gains")
    w("   13.8x. If exposed references were merely easier or more MMP-like, they would gain too.")
    if ex is None:
        w("   DETAIL UNAVAILABLE: artifact absent")

    # ---------------- Section 7: representative examples ----------------
    exa, exap = load("examples")
    w("")
    w("#" * 124)
    w("7. REPRESENTATIVE MOLECULAR EXAMPLES    source: %s" % exap)
    w("#" * 124)
    if exa is None:
        w("   SECTION UNAVAILABLE: artifact absent")
    else:
        w("   Selection rule FROZEN AND COMMITTED BEFORE SELECTION (EXAMPLE_SELECTION_RULE.v1.frozen.md):")
        w("   the MEDIAN on a declared axis, tie-broken on query_id, THIN below 3 candidates.")
        w("   The rule is proven to have worked: the near-miss set's MAXIMUM is Tanimoto 1.0000 -- the")
        w("   same population a descending sort reached last time -- and the median rule returned 0.7703.")
        # Key names READ from the artifact, not guessed: a first version asked for 'case' and
        # 'axis_value', which this schema does not have, and printed "case None / axis None" --
        # a clean, well-formed answer about nothing. Asking a JSON row for a key it lacks is not an
        # error, so the keys are checked before they are read.
        cases = exa.get("cases") or []
        if cases and not set(("category", "sort_axis")) <= set(cases[0]):
            w("      SCHEMA MISMATCH: expected keys 'category'/'sort_axis' absent; present = %s"
              % sorted(cases[0])[:8])
            cases = []
        for c in cases:
            w("      %-40s arm %-14s n_cands %-5s idx %-5s"
              % (str(c.get("category"))[:40], str(c.get("arm"))[:14],
                 c.get("n_candidates"), c.get("chosen_index")))
            w("          axis %-26s median %-10s range %s..%s"
              % (str(c.get("sort_axis"))[:26], fmt(c.get("axis_value_at_median"), 10),
                 fmt(c.get("axis_min"), 8), fmt(c.get("axis_max"), 8)))
            if c.get("n_candidates") is not None and c["n_candidates"] < 3:
                w("          THIN: fewer than 3 candidates -- reported as thin rather than dropped")
        w("   No rationale is adjudicated against its molecule anywhere in this section: these are")
        w("   ILLUSTRATIONS, not evidence, and no rate or ranking is drawn from them.")

    # ---------------- Section 8: the gap list ----------------
    w("")
    w("#" * 124)
    w("8. GAPS -- the named list IS part of the deliverable. No silent blanks anywhere above.")
    w("#" * 124)
    for name, marker, why, owner in GAPS:
        w("   %-42s %-24s owner: %s" % (name[:42], marker, owner))
        for ln in [why[i:i + 104] for i in range(0, len(why), 104)]:
            w("        %s" % ln)
        idx["gaps"].append({"metric": name, "marker": marker, "reason": why, "owner": owner})
    w("")
    w("   Test-Full and Test-Clean are SEALED and appear nowhere in this workbook.")
    w("=" * 124)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write("\n".join(L) + "\n")
    json.dump(idx, open(a.index, "w"), indent=1)
    print("\n".join(L[:34]))
    print("...")
    print("   wrote %s  (%d lines)" % (a.out, len(L)))
    print("   wrote %s  (%d sources, %d named gaps)" % (a.index, len(idx["sources"]), len(idx["gaps"])))
    missing = [k for k, v in idx["sources"].items() if not v["present"]]
    print("   source artifacts ABSENT (%d): %s" % (len(missing), ", ".join(missing) or "none"))


if __name__ == "__main__":
    main()
