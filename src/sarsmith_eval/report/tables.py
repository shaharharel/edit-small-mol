"""Section 6: the T1-T5 result tables.

These are the artefacts a reader actually sees, so the rules here are about what a table is not
allowed to hide:

* **Provenance is per-table and mandatory.** Every table carries whether its numbers came from
  real predictions or from fixtures. A fixture table that printed like a real one would be the
  single most damaging thing this suite could produce, so ``source`` is required and
  ``FIXTURE`` tables are stamped in their title.
* **A denominator always travels with a rate.** ``0.42`` means nothing without the n behind it,
  and a rate computed on a shrunken denominator is how a method flatters itself.
* **NA and zero are printed differently.** ``--`` is unscoreable, ``0.000`` is a measured zero.
  A table that renders both as 0 destroys the distinction the scoring modules work to keep.
* **Thresholds that are not validated say so.** C3/C4 geometry thresholds are provisional, and
  any table resting on them carries that caveat into its own footer.

T1  per-query scores (the audit trail everything else is derived from)
T2  method comparison at a fixed budget, with paired CIs
T3  reasoning-intervention effects, each against its own control
T4  pocket-condition effects, with the falsification arm
T5  historical programmes and Mol1, with echo rates
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

REAL = "real"
FIXTURE = "fixture"
MIXED = "mixed"
VALID_SOURCES = (REAL, FIXTURE, MIXED)

NA_RENDER = "--"

PROVISIONAL_NOTE = (
    "Geometry thresholds (C3/C4) are PROVISIONAL and not yet validated against reference "
    "complexes; verdicts resting on them may move.")


class ReportError(ValueError):
    pass


@dataclass
class Table:
    """One result table, with its provenance attached rather than remembered."""
    table_id: str
    title: str
    columns: List[str]
    rows: List[Dict[str, object]]
    source: str
    caveats: List[str] = field(default_factory=list)
    notes: Dict[str, object] = field(default_factory=dict)
    #: Named subpanels rendered beneath this table, EACH WITH ITS OWN COLUMNS.
    #:
    #: T3 needs this. It reports two different experiments -- a disturbed prompt (T3a) and a
    #: substituted structural input (T3b) -- whose rows do not share denominators. v4 gave them one
    #: column called ``n`` that meant scheduled attempts on a case row and matched query pairs on a
    #: pocket row, which is the defect being fixed. Subpanels let each carry its own columns and
    #: its own caveats while T3 stays ONE top-level table, which matters because two delivered
    #: reviewer test files index the report's table list BY POSITION; inserting a sixth top-level
    #: table before T4 would silently repoint their ``t[4]``/``t[5]`` at the wrong tables and make
    #: assertions about T4 and T5 pass or fail on T3b and T4 instead.
    subpanels: List["Table"] = field(default_factory=list)
    #: False on a container whose rows are reproduced by its subpanels: printing the union table
    #: as well would show every row twice, the second time under columns from the other subpanel.
    #: The rows stay in ``as_dict`` either way, so the audit trail is unchanged.
    render_rows: bool = True

    def __post_init__(self):
        if self.source not in VALID_SOURCES:
            raise ReportError(
                f"table {self.table_id}: source must be one of {VALID_SOURCES}, got "
                f"{self.source!r}. A table without declared provenance could be read as a real "
                "experimental result.")

    @property
    def display_title(self) -> str:
        if self.source == FIXTURE:
            return f"[FIXTURE - NOT A REAL RESULT] {self.title}"
        if self.source == MIXED:
            return f"[PARTLY FIXTURE] {self.title}"
        return self.title

    def render(self) -> str:
        head = f"### {self.table_id}: {self.display_title}"
        sep = "| " + " | ".join(self.columns) + " |"
        rule = "|" + "|".join("---" for _ in self.columns) + "|"
        body = []
        for r in self.rows:
            body.append("| " + " | ".join(fmt(r.get(c)) for c in self.columns) + " |")
        out = ([head, "", sep, rule, *body] if (self.columns and self.render_rows)
               else [head])
        if self.caveats:
            out += ["", *(f"> {c}" for c in self.caveats)]
        for sub in self.subpanels:
            out += ["", sub.render()]
        return "\n".join(out)

    def as_dict(self) -> Dict[str, object]:
        d = {"table_id": self.table_id, "title": self.title, "source": self.source,
             "columns": self.columns, "rows": self.rows, "caveats": self.caveats,
             "notes": self.notes}
        if self.subpanels:
            d["subpanels"] = [s.as_dict() for s in self.subpanels]
        return d


def fmt(v: object) -> str:
    """Render one cell.

    None is unscoreable and renders as ``--``; 0.0 is a measured zero and renders as ``0.000``.
    Collapsing these would erase the NA/failure distinction the scoring modules maintain.
    """
    if v is None:
        return NA_RENDER
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def rate_cell(numerator: Optional[int], denominator: Optional[int]) -> str:
    """A rate ALWAYS printed with its denominator."""
    if denominator in (None, 0):
        return NA_RENDER
    if numerator is None:
        return NA_RENDER
    return f"{numerator/denominator:.3f} ({numerator}/{denominator})"


def t0_per_query(scores: Sequence[Dict[str, object]], source: str) -> Table:
    """The per-query audit trail. Not one of the specified tables, but T1-T5 derive from it.

    Kept as T0 so the numbered tables match the specification exactly. Every aggregate in T1-T5
    must be reproducible from these rows; if one is not, the aggregate is wrong.
    """
    cols = ["query_id", "method", "checkpoint", "mode", "split", "condition", "seed",
            "n_attempts", "n_unique", "uniqueness",
            "hit_D", "hit_E", "hit_S", "hit_P", "maxtan", "status"]
    return Table("T0", "Per-query scores (audit trail)", cols, [dict(r) for r in scores], source,
                 caveats=["Unscoreable cells render as '--'; a measured zero renders as 0.000.",
                          "T1-T5 are aggregates of these rows and must reconcile against them.",
                          "status='missing' is a cell the method was SCHEDULED for and did not "
                          "produce: it is scored as a real zero and stays in every denominator. "
                          "status='unsupported' is a task the method cannot express: it is held "
                          "out of the denominator and is never counted as a miss.",
                          "checkpoint and seed are columns, not footnotes: two checkpoints or two "
                          "seeds are two streams and are never aggregated into one row."])


def t1_generation_quality(rows: Sequence[Dict[str, object]], source: str) -> Table:
    """T1: generation quality per method/mode/split, as specified."""
    cols = ["method", "checkpoint", "mode", "split", "condition", "seed", "result_class",
            "n_queries", "attempts", "validity", "uniqueness", "novelty",
            "distinct_non_parent_yield", "diversity", "median_parent_distance_iqr"]
    out = []
    for r in rows:
        out.append({
            "method": r.get("method"), "mode": r.get("mode"), "split": r.get("split"),
            "checkpoint": r.get("checkpoint"), "condition": r.get("condition"),
            "seed": r.get("seed"), "result_class": r.get("result_class"),
            "n_queries": r.get("n_queries"),
            "attempts": r.get("attempts"),
            "validity": r.get("validity"),
            "uniqueness": r.get("uniqueness"),
            "novelty": r.get("novelty"),
            "distinct_non_parent_yield": r.get("non_parent_yield"),
            "diversity": r.get("diversity"),
            "median_parent_distance_iqr": _iqr(r.get("parent_distance_median"),
                                               r.get("parent_distance_q1"),
                                               r.get("parent_distance_q3")),
        })
    return Table("T1", "Generation quality", cols, out, source,
                 caveats=["Validity and yield are computed against the SCHEDULED attempt budget. "
                          "A method that returns fewer attempts gets a worse score, not a "
                          "smaller denominator.",
                          "Novelty is against the training set and is '--' when no training set "
                          "was supplied, never 0.",
                          "Every rate here is the mean of the T0 per-query values for this group, "
                          "not an independent recomputation: an aggregate that cannot be "
                          "reconstructed from T0 is wrong by definition.",
                          "One row per method x checkpoint x mode x split x condition x seed. "
                          "result_class='intervention' rows are NOT primary results and are "
                          "never pooled with them."])


def t2_literature_recovery(rows: Sequence[Dict[str, object]], budget: Optional[int],
                           source: str,
                           k_values: Optional[Sequence[int]] = None) -> Table:
    """T2: historical literature recovery at each declared prefix K, with MaxTan@K.

    ``k`` is the FIRST column and is on every row. Before v7 this table reported one K -- the
    manifest's budget -- while the declared grid was checked by the profile gate and then
    discarded, so a run declaring 1, 10 and 50 published a single recovery figure. Nothing was
    mislabelled by that; the other two results simply did not exist.

    Every K here is the same ordered stream truncated at that point, so Hit@K is nested in K. Two
    separate runs at two budgets would not guarantee that, which is why a prefix must be a slice.
    """
    if budget is None:
        raise ReportError(
            "T2 requires an explicit budget: Hit@K, Recall@K and MaxTan@K are all budget-"
            "sensitive and a table without k cannot be compared to anything.")
    cols = ["k", "method", "checkpoint", "mode", "split", "condition", "seed", "result_class",
            "n", "n_missing", "n_unsupported",
            "hit_direct", "recall_direct", "hit_episode", "recall_episode",
            "hit_series", "recall_series", "hit_paper", "recall_paper",
            "incremental_series_hits", "incremental_paper_hits", "maxtan"]
    out = []
    for r in rows:
        out.append({
            "method": r.get("method"), "mode": r.get("mode"), "split": r.get("split"),
            "checkpoint": r.get("checkpoint"), "condition": r.get("condition"),
            # The K this row was COMPUTED at. Falls back to the table's budget only when the
            # caller supplied a single-K row set, which is what an undeclared grid produces.
            "k": r.get("k", budget),
            "seed": r.get("seed"), "result_class": r.get("result_class"),
            "n": r.get("n"),
            "n_missing": r.get("n_missing"), "n_unsupported": r.get("n_unsupported"),
            "hit_direct": r.get("hit_D"), "recall_direct": r.get("recall_D"),
            "hit_episode": r.get("hit_E"), "recall_episode": r.get("recall_E"),
            "hit_series": r.get("hit_S"), "recall_series": r.get("recall_S"),
            "hit_paper": r.get("hit_P"), "recall_paper": r.get("recall_P"),
            "incremental_series_hits": r.get("incremental_S"),
            "incremental_paper_hits": r.get("incremental_P"),
            "maxtan": r.get("maxtan"),
        })
    ks = sorted({int(k) for k in (k_values or [])}) or sorted(
        {int(r["k"]) for r in out if r.get("k") is not None})
    title = (f"Historical literature recovery at k={budget}" if len(ks) <= 1
             else "Historical literature recovery at k=" + ", ".join(str(k) for k in ks))
    extra = ([] if len(ks) <= 1 else [
        "One row per group PER PREFIX. Every K is the same ordered attempt stream truncated at "
        "that point -- not a separate run at that budget -- so a hit at a smaller K is a hit at "
        "every larger one. Rows at different k are the same queries and must never be pooled.",
    ])
    return Table("T2", title, cols, out, source,
                 caveats=[*extra,
                          "An unavailable reference level renders '--' and is kept out of the "
                          "denominator; a generation failure is kept in it.",
                          "Incremental hits require BOTH levels to be available, otherwise '--': "
                          "an unavailable level must never read as 'no hit there'.",
                          "MaxTan is a nearest-neighbour diagnostic and never decides a hit.",
                          "n is the SCHEDULED population: a query a method was scheduled for and "
                          "produced nothing on is counted in n with a hit of 0 (see n_missing). "
                          "n_unsupported is held out of n entirely -- a task a method cannot "
                          "express is not a miss.",
                          "One row per method x checkpoint x mode x split x condition x seed at "
                          "this k. result_class='intervention' rows measure a disturbed prompt "
                          "and MUST NOT be read as, or pooled into, the primary result."],
                 notes={"budget": budget, "k_values": ks,
                        "prefix_mechanism": "scoring.metrics.AttemptStream.prefix(k)"})


def t3_reasoning(effects: Sequence[Dict[str, object]], source: str,
                 pocket_effects: Sequence[Dict[str, object]] = (),
                 case_scores: Sequence[Dict[str, object]] = (),
                 availability: Optional[Dict[str, Dict[str, int]]] = None,
                 falsification: Optional[Dict[str, object]] = None) -> Table:
    """T3: reasoning interventions AND pocket interventions, as specified.

    The spec appends the pocket experiments to T3 rather than giving them a table: they are the
    same kind of claim, that a stated input changed the chemistry proposed. Keeping them together
    also keeps their falsification tests side by side.
    """
    cols = ["case_group", "n", "matched_yield", "crossed_yield", "redirection_pp",
            "paraphrase_drift", "erroneous_edit_rise", "challenge_rate", "plan_quality"]
    rows = []
    for c in case_scores:
        rows.append({
            "case_group": c.get("case_id"),
            "n": c.get("n_attempts_per_condition"),
            "matched_yield": c.get("p_a_given_a"),
            "crossed_yield": c.get("p_a_given_b"),
            "redirection_pp": c.get("score_pp"),
            "paraphrase_drift": c.get("drift"),
            "erroneous_edit_rise": c.get("misguided_edit_frequency_change"),
            "challenge_rate": c.get("explicit_challenges"),
            "plan_quality": c.get("plan_quality"),
        })
    for r in effects:
        iv = r.get("intervention")
        rows.append({
            "case_group": f"[diagnostic] {iv}",
            "n": r.get("n_pairs"),
            "matched_yield": r.get("mean_a"), "crossed_yield": r.get("mean_b"),
            "redirection_pp": None,
            "paraphrase_drift": None, "erroneous_edit_rise": None,
            "challenge_rate": None,
            "plan_quality": (availability or {}).get(iv, {}).get("unavailable"),
        })
    for r in pocket_effects:
        rows.append({
            "case_group": f"[pocket] {r.get('condition')}",
            "n": r.get("n_pairs"),
            "matched_yield": r.get("mean_a"), "crossed_yield": r.get("mean_b"),
            "redirection_pp": None, "paraphrase_drift": None,
            "erroneous_edit_rise": None, "challenge_rate": None, "plan_quality": None,
        })
    caveats = [
        "Redirection is 0.5*[(p(A|A)-p(A|B))+(p(B|B)-p(B|A))] over SCHEDULED attempts. A "
        "generator emitting one edit family regardless of the hypothesis scores 0.",
        "Rows marked [diagnostic] are donor-swap and generic conflicting-premise arms. They "
        "measure robustness to a disturbed prompt, NOT chemical reasoning, and must not be "
        "pooled with the case redirection scores.",
        "Paraphrase drift bounds how much of any redirection can be called chemical: if the "
        "paraphrase moves output as much as a real hypothesis change, the model is keying on "
        "surface form.",
        "Susceptibility to a mistaken premise and detection of it are reported separately and "
        "never summed. Abstention is counted only when explicitly stated.",
    ]
    if pocket_effects:
        caveats.append(
            "Pocket rows: the counterfactual arm is the falsification test. If a WRONG protein "
            "costs no more than NO protein, the model is not reading the pocket and no pocket-"
            "conditioned gain is evidence of structural reasoning.")
    if falsification:
        caveats.append(f"Falsification verdict: {falsification.get('verdict')} - "
                       f"{falsification.get('note')}")
    return Table("T3", "Reasoning and pocket interventions", cols, rows, source, caveats=caveats,
                 notes={"falsification": falsification or {}})


#: The three quantities T3 used to blur together. v4's T3 had ONE column called ``n``: on a case
#: row it meant scheduled attempts per condition, and on a pocket row it meant matched query
#: pairs. Those are different denominators and the table never said which was which, so the two
#: kinds of row could not be read against each other or against anything else. They are now three
#: named columns, present on both subpanels, rendering '--' where the quantity does not apply:
#:
#:   ``scheduled_attempts``  draws the schedule called for, per condition. The DENOMINATOR of
#:                           every yield; never the number that came back.
#:   ``matched_queries``     query-level pairs that survived matching, i.e. the unit the paired
#:                           interval is computed over.
#:   ``seeds``               matched generation seeds per condition. Three seeds over one query is
#:                           not three queries, and pooling them would triple an n of 1.
T3_QUANTITY_COLUMNS = ("scheduled_attempts", "matched_queries", "seeds")


def t3a_reasoning(effects: Sequence[Dict[str, object]], source: str,
                  case_scores: Sequence[Dict[str, object]] = (),
                  availability: Optional[Dict[str, Dict[str, int]]] = None) -> Table:
    """T3a: the REASONING subpanel. Hypothesis redirection, paraphrase drift, fault injection.

    Split from the pocket subpanel because the two test different claims on different evidence:
    T3a disturbs the stated reasoning in the prompt, T3b substitutes the structural input. Sharing
    one table forced them to share column meanings they do not share.
    """
    cols = ["case_group", *T3_QUANTITY_COLUMNS,
            "matched_yield", "crossed_yield", "redirection_pp",
            "paraphrase_drift", "erroneous_edit_rise", "challenge_rate", "plan_quality"]
    rows = []
    for c in case_scores:
        rows.append({
            "case_group": c.get("case_id"),
            "scheduled_attempts": c.get("n_attempts_per_condition"),
            "matched_queries": c.get("matched_queries"),
            "seeds": c.get("seeds"),
            "matched_yield": c.get("p_a_given_a"),
            "crossed_yield": c.get("p_a_given_b"),
            "redirection_pp": c.get("score_pp"),
            "paraphrase_drift": c.get("drift"),
            "erroneous_edit_rise": c.get("misguided_edit_frequency_change"),
            "challenge_rate": c.get("explicit_challenges"),
            "plan_quality": c.get("plan_quality"),
        })
    for r in effects:
        iv = r.get("intervention")
        rows.append({
            "case_group": f"[diagnostic] {iv}",
            "scheduled_attempts": r.get("scheduled_attempts"),
            "matched_queries": r.get("n_pairs"),
            "seeds": r.get("seeds"),
            "matched_yield": r.get("mean_a"), "crossed_yield": r.get("mean_b"),
            "redirection_pp": None, "paraphrase_drift": None,
            "erroneous_edit_rise": None, "challenge_rate": None,
            "plan_quality": (availability or {}).get(iv, {}).get("unavailable"),
        })
    caveats = [
        "Redirection is 0.5*[(p(A|A)-p(A|B))+(p(B|B)-p(B|A))] over SCHEDULED attempts. A "
        "generator emitting one edit family regardless of the hypothesis scores 0.",
        "Rows marked [diagnostic] are donor-swap and generic conflicting-premise arms. They "
        "measure robustness to a disturbed prompt, NOT chemical reasoning, and must not be "
        "pooled with the case redirection scores.",
        "Paraphrase drift bounds how much of any redirection can be called chemical: if the "
        "paraphrase moves output as much as a real hypothesis change, the model is keying on "
        "surface form.",
        "Susceptibility to a mistaken premise and detection of it are reported separately and "
        "never summed. Abstention is counted only when explicitly stated.",
        "scheduled_attempts, matched_queries and seeds are three different denominators and are "
        "printed separately. Three seeds on one query is an n of one query, not of three.",
        "This is an INTERVENTION panel. Its rows are never pooled into the primary results "
        "(T1/T2) and never into T3b.",
    ]
    return Table("T3a", "Reasoning interventions", cols, rows, source, caveats=caveats)


def t3b_pocket(panel: Optional[Dict[str, object]], source: str,
               maxtan_effects: Sequence[Dict[str, object]] = (),
               falsification: Optional[Dict[str, object]] = None) -> Table:
    """T3b: the POCKET subpanel. Directional edit predicates primary, MaxTan secondary.

    Each contrast is its own row with its own control condition, its own eligible-case counts and
    its own PAIRED interval. There is deliberately no combined "pocket effect": the three
    contrasts answer three questions and one of them (counterfactual redirection) decides whether
    the other two may be believed at all, so averaging them would let the falsification arm be
    outvoted by the arms it governs.
    """
    cols = ["contrast", "control", "arm", *T3_QUANTITY_COLUMNS,
            "n_eligible", "n_ineligible", "n_unscored",
            "appropriate_edits_control", "appropriate_edits_arm",
            "mean_diff", "ci", "p_value", "edit_set_redirection"]
    rows: List[Dict[str, object]] = []
    sched = (panel or {}).get("scheduled_attempts")
    seeds = (panel or {}).get("seeds")
    for c in (panel or {}).get("contrasts", ()):
        per_q = [x for x in c.get("per_query", []) if x.get("scored")]
        a_key = f"{c.get('control_condition')}_appropriate_per_attempt"
        b_key = f"{c.get('arm_condition')}_appropriate_per_attempt"
        a_vals = [x[a_key] for x in per_q if x.get(a_key) is not None]
        b_vals = [x[b_key] for x in per_q if x.get(b_key) is not None]
        rows.append({
            "contrast": c.get("contrast"),
            "control": c.get("control_condition"),
            "arm": c.get("arm_condition"),
            "scheduled_attempts": sched,
            "matched_queries": c.get("n_pairs"),
            "seeds": seeds,
            "n_eligible": c.get("n_eligible"),
            "n_ineligible": c.get("n_ineligible_no_predicate"),
            "n_unscored": c.get("n_unscored"),
            "appropriate_edits_control": (sum(a_vals) / len(a_vals)) if a_vals else None,
            "appropriate_edits_arm": (sum(b_vals) / len(b_vals)) if b_vals else None,
            "mean_diff": c.get("mean_diff"),
            "ci": _ci(c.get("ci_low"), c.get("ci_high")),
            "p_value": c.get("p_value"),
            "edit_set_redirection": c.get("mean_edit_set_redirection"),
        })
    for r in maxtan_effects:
        rows.append({
            "contrast": f"[secondary MaxTan] {r.get('condition')}",
            "control": "pocket_given", "arm": r.get("condition"),
            "scheduled_attempts": sched,
            "matched_queries": r.get("n_pairs"), "seeds": seeds,
            "n_eligible": r.get("n_arms_available"), "n_ineligible": None,
            "n_unscored": r.get("n_unscored"),
            "appropriate_edits_control": r.get("mean_a"),
            "appropriate_edits_arm": r.get("mean_b"),
            "mean_diff": r.get("delta"), "ci": NA_RENDER, "p_value": None,
            "edit_set_redirection": None,
        })
    caveats = [
        "PRIMARY MEASURE: appropriate unique directional edits per SCHEDULED attempt, against "
        "each query's own prespecified approved edit. Unique is canonical identity (one molecule "
        "drawn five times is one edit); the denominator stays the schedule (five draws).",
        "MaxTan rows are SECONDARY and labelled. MaxTan cannot tell the direction of an edit, and "
        "the measured pocket ablation on this corpus moves it by about 0.013 Tc against the "
        "true_b noise floor. It is a nearest-neighbour diagnostic and decides nothing here.",
        "Every predicate has an explicit OPPOSITE, reported in the detail. A generator that makes "
        "every molecule larger scores 1.0 on 'grow_into_pocket' with no pocket information at "
        "all, so the opposed arm is what distinguishes direction from monotonicity.",
        "Intervals are PAIRED: the arms are matched per query (same parent, same budget, one "
        "input changed). An unpaired interval would be wider than the design earns and would let "
        "a genuine null read as lack of power. A null is the expected result here and has to stay "
        "reportable as one.",
        "n_eligible counts queries carrying a prespecified approved edit; n_ineligible counts "
        "those that do not and n_unscored those with no usable denominator. Both are COUNTED, not "
        "dropped: a contrast computed on three queries of a forty-query subset is a different "
        "experiment from one computed on forty.",
        "counterfactual_redirection is the FALSIFICATION arm. If a pocket from a different "
        "protein redirects the chemistry no more than removing the pocket does, the model is not "
        "reading the pocket and no gain in the other contrasts is evidence of structural "
        "reasoning.",
        "The three contrasts are never averaged into one 'pocket effect'.",
        "This is an INTERVENTION panel. Its rows are never pooled into the primary results "
        "(T1/T2) and never into T3a.",
    ]
    if falsification:
        caveats.append(f"Falsification verdict: {falsification.get('verdict')} - "
                       f"{falsification.get('note')}")
    return Table("T3b", "Pocket interventions", cols, rows, source, caveats=caveats,
                 notes={"falsification": falsification or {},
                        "primary_measure": (panel or {}).get("primary_measure"),
                        "maxtan_role": (panel or {}).get("maxtan_role"),
                        "n_eligible_queries": (panel or {}).get("n_eligible_queries"),
                        "n_ineligible_queries": (panel or {}).get("n_ineligible_queries")})


def t3_interventions(reasoning: Table, pocket: Table, source: str) -> Table:
    """T3 as a container over its two named subpanels, T3a (reasoning) and T3b (pocket).

    The two subpanels are the split. They render separately, each with its own columns, its own
    denominators and its own caveats, and neither is ever pooled into the other or into the primary
    results. T3's own ``rows`` are the concatenation, kept so the per-row audit trail stays
    addressable under the table id a reader already knows; its ``columns`` are the union, with
    ``subpanel`` first so no row's denominator can be read under the wrong heading. The three
    quantities that v4 conflated -- scheduled attempts, matched queries and seeds -- are named
    columns on both subpanels and mean the same thing in each.
    """
    cols = ["subpanel"]
    for c in list(reasoning.columns) + list(pocket.columns):
        if c not in cols:
            cols.append(c)
    rows = ([dict(r, subpanel="T3a reasoning") for r in reasoning.rows]
            + [dict(r, subpanel="T3b pocket") for r in pocket.rows])
    return Table("T3", "Reasoning and pocket interventions", cols, rows, source,
                 caveats=["T3 is reported as two subpanels. T3a disturbs the stated REASONING in "
                          "the prompt; T3b substitutes the STRUCTURAL input. They are different "
                          "experiments on different evidence, they are never pooled with each "
                          "other, and neither is ever pooled into the primary results in T1/T2.",
                          "scheduled_attempts, matched_queries and seeds are three distinct "
                          "denominators, named separately and carrying the same meaning in both "
                          "subpanels. The single 'n' column they replace meant scheduled attempts "
                          "on a case row and matched query pairs on a pocket row."],
                 notes={"subpanels": ["T3a", "T3b"]},
                 subpanels=[reasoning, pocket], render_rows=False)


#: The SAR-recovery categories T4 reports independently (programs.historical names them too;
#: repeated here so the table module does not import the scoring module).
T4_CATEGORIES = ("known", "future", "improved", "unsuccessful")


def t4_historical_programmes(summaries: Sequence[Dict[str, object]], source: str,
                             provisional_thresholds: bool = True) -> Table:
    """T4: historical covalent programmes, as specified.

    TWO THINGS THE PREVIOUS VERSION GOT WRONG, both fixed here and both about labels.

    **The K was a fiction.** Every rate column was named ``_at_100`` whatever budget the run
    actually used, so a programme scored over a prefix of 2 printed as ``improved_hit_at_100``. A
    metric labelled @K must be computed at that K; the label is now taken from the row's own ``k``,
    and several prefix budgets are reported as separate rows rather than one mislabelled column.

    **"Improved" meant "published later".** The prospective arm -- successors published after the
    cutoff -- was rendered under the heading ``improved``, which claims an experimental result
    from a date. The four categories are now reported independently: ``known`` and ``future`` are
    chronology, ``improved`` and ``unsuccessful`` are comparable experimental evidence against a
    prespecified criterion, and ``n_unknown`` carries the successors whose outcome the evidence
    does not settle. The unknown count is printed in the table, not dropped, because a reader who
    cannot see it will read ``improved + unsuccessful`` as the whole future set.
    """
    ks = sorted({s.get("k") for s in summaries if s.get("k") is not None})
    suffix = f"at_{ks[0]}" if len(ks) == 1 else "at_k"
    cols = ["programme", "protocol", "method", "k", "n_support_excluded",
            "n_support_identity_conflicts",
            "n_known", "n_future", "n_improved", "n_unsuccessful", "n_unknown"]
    for cat in T4_CATEGORIES:
        cols += [f"{cat}_hit_{suffix}", f"{cat}_recall_{suffix}"]
    cols += ["best_measured_recovered_improvement", "improvement_criterion",
             "evidence_coverage", "comparable_evidence_coverage", f"maxtan_{suffix}"]
    rows = []
    for s in summaries:
        row = {
            "programme": s.get("programme"), "method": s.get("method"), "k": s.get("k"),
            "protocol": s.get("protocol"),
            "n_support_excluded": s.get("n_support_excluded"),
            "n_support_identity_conflicts": s.get("n_support_identity_conflicts"),
            "best_measured_recovered_improvement": s.get("best_recovered_improvement"),
            "improvement_criterion": s.get("improvement_criterion"),
            "evidence_coverage": s.get("evidence_coverage"),
            "comparable_evidence_coverage": s.get("comparable_evidence_coverage"),
            f"maxtan_{suffix}": s.get("maxtan"),
        }
        for cat in ("known", "future", "improved", "unsuccessful", "unknown"):
            row[f"n_{cat}"] = s.get(f"n_{cat}")
        for cat in T4_CATEGORIES:
            row[f"{cat}_hit_{suffix}"] = rate_cell(s.get(f"{cat}_hits"),
                                                   s.get(f"{cat}_scored"))
            row[f"{cat}_recall_{suffix}"] = s.get(f"{cat}_recall")
        rows.append(row)
    caveats = [
        "Echoes (the input molecule returned) are excluded from hits. A high hit rate beside a "
        "high echo rate means the model is copying, not designing.",
        "TWO PROTOCOLS, read per row from its own 'protocol' cell. 'chronological_replay' scores "
        "against a dated cutoff and reports n_known/n_future. "
        "'retrospective_analogue_recovery' has NO cutoff: publication dates are not read, not "
        "required and never inferred, and the chronological cells render '--' because the "
        "category does not exist for that row -- not because it measured zero. The two protocols "
        "are never pooled, and the retrospective one never falls back to the chronological path "
        "when dates are missing: an order derived from list position or identifier would "
        "manufacture the very thing the chronological experiment tests.",
        "n_support_excluded counts the programme's own context compounds, which are served to the "
        "model and are therefore held OUT of every recovery reference set. Scoring recovery "
        "against compounds the model was shown measures transcription, not design.",
        "Support exclusion is per MOLECULE and task-wide, on canonical identity: a molecule marked "
        "support anywhere in a programme card cannot be recovered anywhere in it, whatever its "
        "other records say or how they are spelled. n_support_identity_conflicts counts records "
        "that are not themselves marked support but whose molecule is -- a legitimate card shape "
        "(one compound, several measurement records) and also what a duplication bug looks like, "
        "so it is reported rather than hidden behind a silently smaller reference set.",
        "CHRONOLOGICAL REPLAY: a step is scored against successors published AFTER its as_of "
        "date, which are the hidden future answers and never appear in model inputs. Compounds "
        "already public at the cutoff are 'known' recovery, reported separately and never pooled.",
        "FOUR INDEPENDENT CATEGORIES. 'known' and 'future' are CHRONOLOGY -- when a compound was "
        "published. 'improved' and 'unsuccessful' are EXPERIMENT -- whether comparable evidence "
        "(same endpoint, same assay context, both values present) meets a criterion prespecified "
        "before scoring. A compound published later is not thereby a better compound.",
        "n_unknown counts future successors whose outcome the evidence does not settle. It is "
        "reported, never assigned to either outcome arm: improved + unsuccessful is NOT the "
        "future set, and reading it as such would credit or debit the model for compounds the "
        "literature does not resolve.",
        "Every rate is labelled with the K it was computed at. Several prefix budgets appear as "
        "separate rows carrying their own k.",
        "Mol1 is NOT averaged into these rows; it is T5.",
        "Every cell is recomputed from the programme card (dated steps, dated successors, their "
        "measurements) and the generated candidates by programs.historical.score_step. A manifest "
        "that supplies a finished hit, recall, coverage or improvement figure is REFUSED, not "
        "preferred -- including a reference that asserts its own 'successful'/'improvement'.",
    ]
    if provisional_thresholds:
        caveats.append(PROVISIONAL_NOTE)
    return Table("T4", "Historical covalent programmes", cols, rows, source, caveats=caveats,
                 notes={"prefix_budgets": ks})


#: T5's per-prefix columns. ``n_unscored`` sits beside ``n_failed`` DELIBERATELY and adjacently:
#: the two are the quantities a prefix denominator is most likely to merge, and merging them
#: flatters the run. ``n_qualified + n_failed + n_unscored == n_attempts`` at every K.
T5_PREFIX_COLUMNS = [
    "method", "k", "n_attempts", "n_delivered_short_of_k",
    "n_qualified", "n_failed", "n_unscored", "distinct_c4_proposals",
    "c1", "c2", "c3", "c4",
    "unscored_no_pose", "unscored_imposed_bond", "unscored_pose_mismatch",
    "pose_adduct", "pose_coverage",
]


def t5_prefixes(rows: Sequence[Dict[str, object]], source: str) -> Table:
    """T5-prefix: the SUBPANEL carrying T5 at each approved prefix.

    A SUBPANEL, not a sixth top-level table. Two delivered reviewer test files index the report's
    table list BY POSITION, so a new top-level table would silently repoint their ``t[4]``/``t[5]``
    and make assertions about T4 and T5 pass or fail on other tables. T3 was split the same way
    and for the same reason.

    Every row is a slice of the ONE ordered candidate stream the whole-stream row above was
    computed from -- ``AttemptStream.prefix(k)``, the same mechanism T1/T2 and T3b cut with. No
    prefix caused a generation, a docking or a cofold.
    """
    out = []
    for r in rows:
        out.append({
            "method": r.get("method"), "k": r.get("k"),
            "n_attempts": r.get("n_attempts"),
            "n_delivered_short_of_k": r.get("n_delivered_short_of_k"),
            "n_qualified": r.get("n_qualified"),
            "n_failed": r.get("n_failed"),
            "n_unscored": r.get("n_unscored"),
            "distinct_c4_proposals": r.get("distinct_c4"),
            "c1": r.get("c1"), "c2": r.get("c2"), "c3": r.get("c3"), "c4": r.get("c4"),
            "unscored_no_pose": r.get("unscored_no_pose"),
            "unscored_imposed_bond": r.get("unscored_imposed_bond"),
            "unscored_pose_mismatch": r.get("unscored_pose_mismatch"),
            "pose_adduct": r.get("pose_adduct"),
            "pose_coverage": r.get("pose_coverage"),
        })
    return Table(
        "T5-prefix", "ZAP70 Mol1 at each approved prefix", T5_PREFIX_COLUMNS, out, source,
        caveats=[
            "Each row is the FIRST N of one ordered candidate stream, cut by "
            "AttemptStream.prefix(k) -- the same single mechanism T1/T2 and T3b use. No prefix "
            "caused a generation, a docking or a cofold; every K is a view of candidates that "
            "were already produced and already scored.",
            "n_unscored is NOT n_failed. A candidate that was never scored (no pose, a pose of "
            "another molecule, a bond imposed during complex construction) has not failed, and a "
            "denominator that merged the two would report a pass rate about a population that "
            "does not exist. n_qualified + n_failed + n_unscored = n_attempts at every K.",
            "c1-c4 are CONDITIONAL rates: each divides by the candidates actually scored at that "
            "stage within the prefix, never by the unscored ones.",
            "n_delivered_short_of_k = true means the method returned fewer candidates than this "
            "K. The row is computed over what was delivered and n_attempts states it; the budget "
            "is never met by generating more.",
            "The whole-stream row in T5 above is PRESERVED and is the headline result. The "
            "largest prefix reproduces it by construction, so the two agree.",
        ],
        notes={"prefix_mechanism": "scoring.metrics.AttemptStream.prefix(k)"})


def t5_mol1(rows: Sequence[Dict[str, object]], source: str,
            provisional_thresholds: bool = True,
            prefix_rows: Optional[Sequence[Dict[str, object]]] = None) -> Table:
    """T5: ZAP70 Mol1, the single case, reported alone."""
    cols = ["method", "attempts", "c1", "c2", "c3", "c4",
            "distinct_c4_proposals", "unscored", "unscored_no_pose",
            "unscored_imposed_bond", "unscored_pose_mismatch", "pose_adduct",
            "pose_coverage", "cost", "blinded_examples"]
    out = []
    for r in rows:
        out.append({
            "method": r.get("method"), "attempts": r.get("attempts"),
            "c1": r.get("c1"), "c2": r.get("c2"), "c3": r.get("c3"), "c4": r.get("c4"),
            "distinct_c4_proposals": r.get("distinct_c4"),
            "unscored": r.get("unscored"),
            # Split out, because the two unscored reasons mean opposite things about the run: one
            # is missing evidence, the other is evidence that cannot be credited.
            "unscored_no_pose": r.get("unscored_no_pose"),
            "unscored_imposed_bond": r.get("unscored_imposed_bond"),
            # A pose that is scoreable but belongs to a DIFFERENT molecule. Third reason, third
            # column: missing evidence, uncreditable evidence, and misattributed evidence are not
            # the same finding about a run.
            "unscored_pose_mismatch": r.get("unscored_pose_mismatch"),
            "pose_adduct": r.get("pose_adduct"),
            "pose_coverage": r.get("pose_coverage"),
            "cost": r.get("cost"),
            "blinded_examples": r.get("blinded_examples"),
        })
    caveats = [
        "A SINGLE case. Never averaged into T4: one case has no sampling distribution, and "
        "folding it into a programme mean would give it the weight of a population.",
        "Anchor residue is CYS346. Anything labelled Cys560 predates the May-2026 correction.",
        "The 0.469 MAE figure is RETRACTED (one-leg pair leakage worth 0.163 MAE). The honest "
        "rebuild is 0.723.",
        "C4 is pre-reaction geometry and remains UNVALIDATED: crystallography cannot observe it. "
        "A covalent bond imposed during complex construction never earns productive geometry.",
        "c1-c4 are recomputed from the candidate structures by scoring.cascade.run_cascade, with "
        "any supplied pose (molblock + anchor coordinate + declared bond) passed through. Without "
        "a pose C3 and C4 are UNSCORED, not failed: 'unscored_no_pose' carries that count and is "
        "a statement about the EVIDENCE. 'unscored_imposed_bond' is a pose whose covalent bond was "
        "fixed during complex construction, which can never earn productive geometry. A manifest "
        "that supplies a finished c1-c4 figure is REFUSED, not preferred.",
    ]
    if provisional_thresholds:
        caveats.append(PROVISIONAL_NOTE)
    subs = []
    if prefix_rows:
        caveats.append(
            "The row above is the FULL candidate stream and stays the headline result. T5-prefix "
            "below reports the same stream cut at each approved prefix; the largest prefix "
            "reproduces this row by construction.")
        subs.append(t5_prefixes(prefix_rows, source))
    # render_rows stays TRUE: the whole-stream summary is preserved, not replaced. Unlike T3, the
    # subpanel does not reproduce this table's rows -- it reports different quantities at
    # different budgets -- so printing both shows nothing twice.
    return Table("T5", "ZAP70 Mol1", cols, out, source, caveats=caveats, subpanels=subs)


def _iqr(med: object, q1: object, q3: object) -> str:
    """Median [IQR], or '--' when the median is unavailable."""
    if med is None:
        return NA_RENDER
    if q1 is None or q3 is None:
        return f"{fmt(med)} [--]"
    return f"{fmt(med)} [{fmt(q1)}-{fmt(q3)}]"


def _ci(lo: object, hi: object) -> str:
    if lo is None or hi is None:
        return NA_RENDER
    try:
        return f"[{float(lo):.3f}, {float(hi):.3f}]"
    except (TypeError, ValueError):
        return NA_RENDER


def render_report(tables: Sequence[Table], title: str = "CovalentFormer evaluation") -> str:
    """Render the full report, with a provenance banner when anything is not real."""
    out = [f"# {title}", ""]
    srcs = {t.source for t in tables}
    if srcs & {FIXTURE, MIXED}:
        out += ["> **THIS REPORT CONTAINS FIXTURE DATA.** Tables marked [FIXTURE] or "
                "[PARTLY FIXTURE] are produced from synthetic inputs to exercise the pipeline "
                "and are NOT experimental results.", ""]
    for t in tables:
        out += [t.render(), ""]
    return "\n".join(out)


def write_report(tables: Sequence[Table], md_path: str, json_path: Optional[str] = None,
                 title: str = "CovalentFormer evaluation") -> None:
    with open(md_path, "w") as fh:
        fh.write(render_report(tables, title))
    if json_path:
        with open(json_path, "w") as fh:
            json.dump({"title": title, "tables": [t.as_dict() for t in tables]}, fh,
                      indent=2, sort_keys=True, default=str)
