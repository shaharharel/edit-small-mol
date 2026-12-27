#!/usr/bin/env python3
"""The cumulative E2Dev table: every arm, K=1/5/10, twelve metrics, FOUR named populations.

THIS SCRIPT RECOMPUTES NOTHING. It renders two already-computed artifact families --
`E2DEV_POP_<pop>.json` (chemistry metrics, from e2dev_full_table.py) and
`E2DEV_DEP_FOUR_POPULATIONS.json` (D/E/P, from exposure_three_strata.py) -- so a table cannot drift
from the finding it displays and cannot become a second implementation of a metric that already
exists.

FOUR POPULATIONS, defined here and printed with every number:

    full_381            every query; no filter.
    small_molecule_353  full MINUS the 28 parents matching the approved peptide backbone-bond rule
                        (SMARTS [NX3][CX4H1,CX4H2][CX3](=[OX1])[NX3], >= 10 matches,
                        src/sarsmith_model/data/preflight.py). ORDINARY population, NOT exposure-
                        derived, scored against ALL its references.
    ref_filtered_360    queries carrying >= 1 UNEXPOSED direct reference; MIXED queries INCLUDED.
    strict_337          queries carrying NO exposed reference anywhere; the 23 mixed queries are
                        dropped wholesale WITH their unexposed references. Conservative, and NOT
                        more correct -- a reader must not take the strictest for the truest.

THE DISTINCTION MOST EASILY LOST IN A TWELVE-METRIC TABLE, and the reason it is marked in the cell:
for the 360 and 337 populations there are TWO different numbers per level, and only one is
exposure-filtered.

    D   exposure-filtered IS examinable        -- labels cover 1379 of 1379 references (100%)
    E   exposure-filtered is NOT examinable    -- labels cover 1379 of 4213 (32.7%); the other
                                                  2834 are BORROWED from sibling queries, and all
                                                  2834 of those siblings have a DIFFERENT PARENT.
                                                  Exposure is a property of the (parent, reference)
                                                  PAIR, so a sibling's label cannot be reused.
    P   exposure-filtered is NOT examinable    -- P draws from the 91,073-row production corpus,
                                                  a different reference population carrying no
                                                  exposure labels at all.

So an E or P figure on the 360/337 query IDs is an ORDINARY metric restricted to those ids, NOT an
exposure-filtered metric, and it is rendered `ord` to say so. The exposure-filtered cell renders
`not_exam`. A blank would conflate the two.

FOUR STANDING RULES THIS TABLE MUST NOT BREAK:
  S (verified series) is UNOBTAINABLE on both panels -- no series field exists in
    matched_core_dev_v1.jsonl. It renders UNOBTAIN, never 0 and never blank.
  Scaffold recovery is NEVER a single number. ALL and NOVEL ship together; NOVEL is the
    parent-copy-proof column by construction. The ALL column ranked DrugAssist second while it
    recovered 2 of 381, and parent-excluded it fell to last.
  Parent-corrected similarity never appears without the parent NULL in the same cell and never
    ranks arms -- it put both rule arms highest (0.8333) against a 0.7170 null while they recover
    least.
  The contract row carries its MOLECULE CENSUS in the cell: a 0/381 over 14 scoreable queries is a
    format refusal, not a chemistry defeat.

ELIGIBILITY IS DERIVED, NOT LISTED. An arm that cannot read the objective is marked goal-blind from
`TASK_SPECS` where it is one of our tasks, and from the baseline runner's own recorded
`goal_blind` field otherwise -- never from a hand-written list, because a derived rule caught an arm
nobody remembered (P-XY) when the plan intervention was specified. Objective- and reasoning-shaped
metrics are NOT in this table: they belong to reasoning-owner's lane. Nothing here is scored against
a rationale.

DISTRIBUTIONAL METRICS ARE WITHHELD ON A THIN CELL. Below MIN_MOLS molecules, diversity, maxTan and
unique-yield render `thin` while COUNTS stay exact -- a median over 71 molecules from 14 queries is
not a rate, and an empty cell would be indistinguishable from an arm that produced nothing.
"""
import argparse
import json
import os
import sys

MIN_MOLS = 100
# The reasoning columns belong to reasoning-owner's lane. They are PRINTED AS PENDING rather than
# omitted, so the gap is visible in the table itself and the two halves join on a named column
# instead of someone discovering later that a column was silently absent.
REASONING_HDR = "%-9s %-9s %-10s" % ("plaus", "coher", "strat_impl")
REASONING_PENDING = "%-9s %-9s %-10s" % ("pending", "pending", "pending")
POPS = ["full_381", "small_molecule_353", "ref_filtered_360", "strict_337"]
POP_TO_STRATUM = {"full_381": "full", "small_molecule_353": "small_mol",
                  "ref_filtered_360": "ref_level", "strict_337": "strict"}
# populations whose definition is exposure-derived; only on these does the ord/not_exam split bite
EXPOSURE_DERIVED = {"ref_filtered_360", "strict_337"}
# The canonical train/validation/test split is the MAIN population. E2Dev's 381 queries ARE the
# canonical split's validation side (built from the 470 validation publications), so full_381 is
# labelled as the main population rather than as a peer of the exposure strata. The 360 and 337
# populations are SENSITIVITY analyses and are labelled as such, not as separate datasets.
# TEST OUTCOMES STAY SEALED: nothing here scores the canonical split's test side.
POP_LABEL = {"full_381": "MAIN (canon. dev)",
             "small_molecule_353": "sens: small-mol",
             "ref_filtered_360": "sens: ref-filtered",
             "strict_337": "sens: strict"}


def goal_blind_map(arm_labels):
    """Derived, never listed. Our own tasks come from TASK_SPECS; baselines from their artifacts."""
    out = {}
    try:
        sys.path.insert(0, "src")
        from sarsmith_model.tasks import TASK_SPECS
        task_of = {"M1": "M1", "M2": "M2", "M3": "M3-M", "M0-Y_perm": "M1",
                   "M0-Y_contract": "M1"}
        for lab in arm_labels:
            t = task_of.get(lab)
            if t and t in TASK_SPECS:
                out[lab] = "objective" not in TASK_SPECS[t][0]
    except Exception as e:                                   # noqa: BLE001
        print("   NOTE: TASK_SPECS unreadable (%s); our arms' eligibility is UNDETERMINED "
              "rather than assumed" % e)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop-dir", default="data/baselines")
    ap.add_argument("--dep", default="data/baselines/E2DEV_DEP_FOUR_POPULATIONS.json")
    ap.add_argument("--defs", default="data/baselines/e2dev_populations/DEFINITIONS.json")
    ap.add_argument("--out")
    a = ap.parse_args()

    pops = {}
    for p in POPS:
        f = os.path.join(a.pop_dir, "E2DEV_POP_%s.json" % p)
        if not os.path.exists(f):
            raise SystemExit("REFUSED: %s absent. A missing population would render as a blank "
                             "column and read as a metric that is unavailable, which is a "
                             "different fact from one that was never computed." % f)
        pops[p] = json.load(open(f))
    dep = json.load(open(a.dep))
    PAPER = {}
    # full_381 prefers the ALL-ARMS artifact, computed on the d5k two-cohort corpus recovered from
    # SARsmith_recovery_20261225.zip -> archives/CovalentFormer_D5K_review_v1.zip -> tables/.
    # Its comparability is PROVEN, not assumed: the waterfall reproduces 157,468 -> 150,677 ->
    # 150,656 -> 4,785 papers exactly, and every arm present in both artifacts gives an IDENTICAL
    # P at every K (9 of 9 checks). A P computed on a differently-built reference set would not be
    # comparable to the numbers already in this table.
    for pop, f in (("full_381", "E2DEV_PAPER_RECOVERY_ALLARMS.json"),
                   ("small_molecule_353", "E2DEV_SMALLMOL_RECOVERY.json")):
        fp_ = os.path.join(a.pop_dir, f)
        if os.path.exists(fp_):
            PAPER[pop] = json.load(open(fp_))
    defs = json.load(open(a.defs))

    arms = list(pops["full_381"]["arms"].keys())
    gb = goal_blind_map(arms)

    print("=" * 128)
    print("E2Dev CUMULATIVE TABLE -- every arm, K=1/5/10, twelve metrics, FOUR populations")
    print("   fingerprint: %s" % pops["full_381"]["policies"]["fingerprint"])
    print("   scaffold   : %s" % pops["full_381"]["policies"]["scaffold"])
    print("=" * 128)
    print("POPULATIONS (a figure without its definition is a rate without its denominator)")
    for p in POPS:
        print("   %-20s n=%-4d %s" % (p, pops[p]["n_queries_panel"],
                                      defs["definitions"][POP_TO_STRATUM.get(p) and
                                                          {v: k for k, v in
                                                           POP_TO_STRATUM.items()}.get(p, p)]
                                      if p in defs["definitions"] else defs["definitions"].get(p, "")))
    print("   strict_337 is CONSERVATIVE, not more correct. Do not read it as the truest column.")
    print()
    print("   MAIN POPULATION vs SENSITIVITY ANALYSES -- they are NOT separate datasets.")
    print("   full_381 IS the canonical split's validation side (its 124 publications come from the")
    print("   470 validation publications), so it is the MAIN population. The other three are")
    print("   SENSITIVITY columns on subsets of it. TEST OUTCOMES STAY SEALED: the canonical")
    print("   split's test side is counts only and is scored nowhere in this table.")
    print("   ORDINARY METRICS LEAD; exposure-adjusted figures are the sensitivity analysis. The")
    print("   ordinary table was never delayed waiting for exposure labels.")
    print()
    print("BUDGETS (ragged K grid -- a blank beside a real number is a DIFFERENT BUDGET)")
    for lab, b in sorted(pops["full_381"]["budgets"].items()):
        print("   %-16s K=%-3s %s" % (lab, b, "goal-blind by construction" if gb.get(lab) else ""))
    print("   K=50 truncates to K=10 for free; K=10 CANNOT be extended (RNG state at attempt 10 is")
    print("   not checkpointed). K=10 is THE comparison and leads every reading below.")
    print()

    doc = {"populations": {p: pops[p]["n_queries_panel"] for p in POPS},
           "definitions": defs["definitions"], "arms": {},
           "exposure_filter_examinability": {
               "D": "examinable -- 1379/1379 references labelled (100%)",
               "E": "NOT examinable -- 1379/4213 (32.7%); 2834 borrowed from siblings with a "
                    "DIFFERENT parent; exposure is a property of the (parent, reference) pair",
               "P": "NOT examinable -- different reference population (91,073-row corpus), "
                    "no exposure labels",
               "S": "UNOBTAINABLE -- no series field exists on either panel"}}

    for K in (10, 5, 1):
        print("#" * 128)
        print("K=%d" % K)
        print("#" * 128)
        # COLUMN ORDER: same-paper, series, episode, recall, scaffold, novel scaffold and
        # chemical quality LEAD. Exact recovery is a SECONDARY column at the right-hand end.
        # This is substantive, not cosmetic: the arms rank differently in these columns than in
        # exact recovery -- scaffold ALL puts M1 and the FROZEN arm joint first while mol2mol
        # leads NOVEL, and exact recovery puts mol2mol 42 against M1's 15. A reader who sees
        # exact recovery first reads the whole matrix through it.
        hdr = ("   %-15s %-22s %8s %9s %7s %7s %8s %8s %7s %6s %6s %16s %8s"
               % ("arm", "population", "P(paper)", "S(series)", "E(epis)", "recall",
                  "scafALL", "NOVEL", "valid", "parcpy", "U_K", "maxTan vs NULL",
                  "| D exact") + "  " + REASONING_HDR)
        print(hdr)
        print("   " + "-" * 124)
        for lab in arms:
            for p in POPS:
                m = pops[p]["arms"][lab]["k"][str(K)]
                st = POP_TO_STRATUM[p]
                KK = "K%d" % K
                lv = dep["levels"]

                def cell(level):
                    # Every hop may be a STRING ("not_examinable") rather than a dict: a refusal
                    # recorded at the level it applies to. Treating it as missing would turn a
                    # recorded refusal into an absent measurement, which are different facts.
                    c = lv.get(level)
                    for hop in (KK, lab, st):
                        if not isinstance(c, dict):
                            return None
                        c = c.get(hop)
                    return c if isinstance(c, dict) and "hits" in c else None

                dd, pp = cell("D"), cell("P")
                # E carries NO stratum level in the artifact: unfiltered E was computed on the
                # FULL panel only. So on any other population its denominator is 381, not that
                # population's n. It is rendered WITH ITS OWN DENOMINATOR and a `*` rather than
                # relabelled, because silently reprinting a 381-denominator figure under a
                # 353-query column is a rate wearing the wrong denominator.
                eraw = lv.get("E", {})
                ee = eraw.get(KK, {}).get(lab) if isinstance(eraw, dict) else None
                ee = ee if isinstance(ee, dict) and "hits" in ee else None
                # D's exposure labels cover 100% of references, so the filtered D is examinable
                # on every population.
                dcell = "%d/%d" % (dd["hits"], dd["n"]) if dd else "--"
                # E and P: on an EXPOSURE-DERIVED population the filtered metric is not
                # examinable, and any number on those ids is an ORDINARY metric restricted to
                # them. Marking it `ord` is the whole point: a blank would conflate the two.
                if p in EXPOSURE_DERIVED:
                    ecell = ("ord %d/%d" % (ee["hits"], ee["n"])) if ee else "not_exam"
                    pcell = ("ord %d/%d" % (pp["hits"], pp["n"])) if pp else "not_exam"
                else:
                    if not ee:
                        ecell = "--"
                    elif ee["n"] == pops[p]["n_queries_panel"]:
                        ecell = "%d/%d" % (ee["hits"], ee["n"])
                    else:
                        ecell = "%d/%d*" % (ee["hits"], ee["n"])
                    # ORDINARY same-paper recovery comes from the paper-set artifacts. Its corpus
                    # (d5k/tables) is NOT on this machine, so an arm absent from those artifacts
                    # is `input_absent`: computable in principle, input unavailable here. That is a
                    # THIRD state, distinct from `not_exam` (structurally unobtainable) and from 0.
                    pa = PAPER.get(p, {}).get("arms", {}).get(lab, {}).get("k", {}).get(str(K))
                    pcell = ("%d/%d" % (pa["P"], pa["n"])) if pa else "input_absent"
                thin = m["attempts"] and (m.get("unique_non_parent_median") or 0) == 0 \
                    and m["validity_valid"] < MIN_MOLS if "validity_valid" in m else False
                nmol = pops[p]["arms"][lab]["validity"]["valid"]
                thin = nmol < MIN_MOLS
                div = "thin" if thin else ("%.4f" % m["internal_diversity_median"]
                                           if m.get("internal_diversity_median") is not None else "--")
                mt = ("thin" if thin else "%.4f vs %.4f"
                      % (m["parent_rel_maxtan_median"], m["parent_null_median"]))
                uk = "thin" if thin else str(m["unique_non_parent_median"])
                print("   %-15s %-22s %8s %9s %7s %7.4f %8s %8s %7.4f %6.4f %6s %16s %8s  %s"
                      % (lab, POP_LABEL.get(p, p), pcell, "UNOBTAIN", ecell,
                         m["reference_recall"],
                         "%d/%d" % (m["scaffold_hits"], m["n"]),
                         "%d/%d" % (m["novel_scaffold_hits"], m["novel_n"]),
                         pops[p]["arms"][lab]["validity"]["rate"],
                         m["parent_copy_rate"], uk, mt,
                         "| " + dcell, REASONING_PENDING))
                doc["arms"].setdefault(lab, {}).setdefault(p, {})["K%d" % K] = {
                    "D": dcell, "E": ecell, "S": "UNOBTAINABLE", "P": pcell,
                    "scaffold_all": [m["scaffold_hits"], m["n"]],
                    "novel_scaffold": [m["novel_scaffold_hits"], m["novel_n"]],
                    "reference_recall": m["reference_recall"],
                    "validity": pops[p]["arms"][lab]["validity"]["rate"],
                    "parent_copy_rate": m["parent_copy_rate"],
                    "unique_non_parent_median": uk, "internal_diversity_median": div,
                    "parent_rel_maxtan_median": m["parent_rel_maxtan_median"],
                    "parent_null_median": m["parent_null_median"],
                    "molecules_valid": nmol, "thin_cell": thin}
            print("   " + "-" * 124)
        print("   ord      = an ORDINARY metric on that population's query ids, NOT exposure-filtered")
        print("   *        = computed on the FULL panel, so its denominator is 381 and NOT this")
        print("              population's n. Printed with its own denominator, never relabelled.")
        print("   not_exam = the EXPOSURE-FILTERED metric is not examinable (see the header)")
        print("   UNOBTAIN = verified series recovery; no series field exists. Never 0, never blank.")
        print("   input_absent = ORDINARY same-paper recovery, computable in principle but its corpus")
        print("              (d5k/tables) is not on this machine. A THIRD state, distinct from")
        print("              not_exam and from 0.")
        print("   thin     = fewer than %d valid molecules; distributional medians WITHHELD, counts"
              % MIN_MOLS)
        print("              exact. The contract arm's census is its own answer.")
        print("   maxTan NEVER ranks arms: the NULL is the parent's own similarity to its references.")

    # ---- FAMILY-WISE DISCIPLINE over the interval grid.
    # Inherited from widened_k_table.py, which stopped printing a bare p<0.05 asterisk because a
    # bare marker over a K-grid marks chance BY CONSTRUCTION. The grid here is pairs x K x
    # populations, so the count of intervals excluding zero must be read against how many would be
    # expected to exclude it by chance.
    pr = dep.get("pairs", {})
    cells = []
    for pair, byk in pr.items():
        for key, c in byk.items():
            if isinstance(c, dict) and "lo" in c:
                cells.append((pair, key, c))
    n_int = len(cells)
    excl = [t for t in cells if not (t[2]["lo"] <= 0 <= t[2]["hi"])]
    print()
    print("FAMILY-WISE READING OF THE INTERVAL GRID (never a bare marker)")
    print("   intervals computed                         %d" % n_int)
    print("   intervals EXCLUDING zero                   %d" % len(excl))
    print("   expected to exclude by chance at 95%%        %.2f   <- compare to the line above"
          % (0.05 * n_int))
    if n_int:
        print("   Bonferroni-equivalent level for the grid   %.4f (0.05 / %d)"
              % (0.05 / n_int, n_int))
    for a_, b_, c in excl:
        print("      EXCLUDES 0: %-18s %-16s %+.4f [%+.4f, %+.4f]"
              % (a_, b_, c["point"], c["lo"], c["hi"]))
    if not excl:
        print("      none. With %d intervals and %.2f expected by chance, the cleanest possible"
              % (n_int, 0.05 * n_int))
        print("      reading is that no contrast in this grid separates.")
    print("   THE TESTS ARE NOT INDEPENDENT and the level above treats them as if they were: the")
    print("   four populations are nested subsets (337 inside 360, both inside 381) and K is nested")
    print("   on ONE ordered stream, so K=1 sits inside K=5 inside K=10. The interval count is an")
    print("   UPPER bound on independent tests, making the implied correction conservative.")
    doc["family_wise"] = {"intervals_computed": n_int, "intervals_excluding_zero": len(excl),
                          "expected_by_chance_at_95pct": 0.05 * n_int,
                          "bonferroni_equivalent_level": (0.05 / n_int) if n_int else None,
                          "excluding": [{"pair": a_, "cell": b_, **c} for a_, b_, c in excl],
                          "independence": "NOT independent: nested populations and nested K on one "
                                          "ordered stream; the count is an upper bound"}

    # ---- contract census, in the cell rather than a footnote
    print()
    print("CONTRACT ARM CENSUS -- the number and what produced it, together")
    for lab in arms:
        if "contract" not in lab:
            continue
        for p in POPS:
            v = pops[p]["arms"][lab]
            print("   %-15s %-20s valid molecules %5d of %6d attempts (rate %.4f)"
                  % (lab, p, v["validity"]["valid"], v["validity"]["attempts"],
                     v["validity"]["rate"]))
    print("   A 0/381 produced over this census is a FORMAT REFUSAL, not a chemistry defeat.")

    if a.out:
        json.dump(doc, open(a.out, "w"), indent=1)
        print("\n   wrote %s" % a.out)


if __name__ == "__main__":
    main()
