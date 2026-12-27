#!/usr/bin/env python3
"""The reasoning evaluation table. RECOMPUTES NOTHING -- it renders committed JSON.

A table that recomputes a metric becomes a second implementation of it and can drift from the
finding it displays. Every cell here is read from an artifact produced by the script that owns
that metric, and the artifact's path is printed with the table.

SIX MARKERS, BECAUSE ONE CANNOT CARRY IT. Four are the convention already in use in this
campaign's cumulative table; two are added here because this table reports a kind of absence that
one did not have to.

    UNOBTAIN     the field does not exist, so the quantity cannot be defined. Never 0, never blank.
    not_exam     the measurement is defined but this population cannot support it.
    INELIG       NEW. The ARM structurally cannot exhibit the property -- M1 emits product only,
                 so it has no reasoning to be coherent; a goal-blind arm cannot align to an
                 objective it never receives. This is NOT `not_exam`: the population is fine and
                 the arm is the thing that cannot be measured. Conflating them would print a
                 silent arm as perfectly specific and a goal-blind arm as merely unaligned.
    pending_gen  NEW. The arm's generations do not exist YET -- mid-campaign, not missing. This is
                 NOT `input_absent`, which is a corpus that exists elsewhere; nothing can be
                 computed for these arms on any machine today.
    JUDGE_REQ    the metric is well defined, the DATA are present, and no instrument exists that
                 can produce it without a chemist or an external model. Distinct from `not_exam`:
                 there the data are missing, here the judge is.
    ord          an ordinary metric on that population's ids, not a filtered one.

WHY `JUDGE_REQ` IS NOT A PLACEHOLDER FOR WORK NOT DONE. Four of the six requested metrics --
plausibility, objective alignment, literature grounding, and the class 2-vs-3 split -- require
reading a sentence against a transformation. The prior work kept classes 2 and 3 in ONE bucket for
exactly this reason, and deriving them from a lexical rule would be inventing a measurement. A
length or vocabulary proxy is already refuted on this corpus: a content-free length oracle beat the
best arm on the hard null, and 85.4% of an apparent specificity gap was paper identification.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

MARKERS = {
    "UNOBTAIN": "the field does not exist; the quantity cannot be defined",
    "not_exam": "defined, but this population cannot support it",
    "INELIG": "the ARM structurally cannot exhibit this property",
    "pending_gen": "the arm's generations do not exist yet (mid-campaign)",
    "JUDGE_REQ": "defined, data present, no judge-free instrument exists",
    "ord": "an ordinary metric on this population's ids, not a filtered one",
}

#: NOT a marker. A marker REPLACES a number that cannot exist; this ANNOTATES one that does exist
#: but whose denominator is still growing. An arm at 8 of 12 shards has a real measurement on a
#: real subset -- calling it `pending_gen` would say nothing was measured, and printing it bare
#: invites it being quoted as final. Four partial figures failed to survive completion on this
#: campaign in one day, the last landing BELOW its own final tick, so the instability is the point.
PARTIAL_SUFFIX = "*"
PARTIAL_NOTE = ("* PARTIAL -- this arm's panel is incomplete; the number is real on the subset "
                "shown and its denominator is still growing. NOT quotable as a panel rate.")

#: A SECOND annotation, because PARTIAL and SELECTED are different defects and one symbol carrying
#: both explains the wrong one. PARTIAL says the denominator will grow. SELECTED says the
#: denominator is a subset chosen by the ARM'S OWN SUCCESS -- a frozen arm that closes a tag on a
#: few percent of attempts is scored only on the few it closed, so it can look BEST on "empty
#: rationale" precisely because it emitted least. Marking that arm only PARTIAL would tell a reader
#: the number is unstable when the real problem is that it is not comparable at all.
SELECTED_SUFFIX = "\u2020"
SELECTED_NOTE = ("\u2020 SELECTED DENOMINATOR -- this arm's scored attempts are a subset chosen by "
                 "its own output-format success, so its RATES are not comparable with an arm that "
                 "parses nearly everything. The counts stand; the percentages do not transfer.")

#: Which arms can exhibit which property, DERIVED from the task spec and the stream, never a list.
METRICS = (
    ("mechanistic_coherence", "five-class scheme", "consistency"),
    # RENAMED, and it is a claim correction rather than wording: this counts proposals ACCOMPANIED
    # by a molecular change. It does NOT establish that the PROPOSED edit was the one performed --
    # the structural check settles correspondence on 2.0% of attempts and only by refutation, so
    # "implemented" overstates exactly the quantity measured as out of reach.
    ("edit_accompaniment", "% of edit-proposals accompanied by ANY molecular change", "consistency"),
    ("specificity", "cross-paper verbatim + near-duplicate reuse, same-paper null", "specificity"),
    ("reasoning_diversity", "within-query reasoning variation vs the same-paper null", "specificity"),
    ("structural_implementation", "claim vs transformation, refutation-only", "structural"),
    ("plausibility", "is the proposed edit chemically sensible", "judge"),
    ("objective_alignment", "does the rationale address the stated objective", "judge"),
    ("literature_grounding", "does it agree with the chemist's own hypothesis", "judge"),
    ("proposed_edit_performed", "class 2 vs 3: was THE PROPOSED edit the one made", "judge"),
)


def load(path):
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def render(consistency, specificity, interventions, arms_pending, out_lines,
           structural=None, partial=None, title=None, selected=None):
    cls = (consistency or {}).get("classes", {})
    row_acc = (consistency or {}).get("row_accounting", {})
    spec_arms = (specificity or {}).get("arms", {})
    struct_arms = (structural or {}).get("arms", {})
    partial = partial or {}
    selected = selected or {}
    arms = sorted(set(cls) | set(spec_arms) | set(struct_arms) | set(arms_pending))

    out_lines.append(title or "REASONING EVALUATION TABLE -- E2Dev frozen reasoning panel")
    # An ABSENT restriction is "no frozen subset was applied", NOT missing data. Rendering it as
    # `panel None n=None query_ids_sha256 None` reads as an artifact that failed to record its own
    # scope -- the absent-as-measurement shape in a table header.
    r = (consistency or {}).get("restriction") or {}
    if r.get("panel_id"):
        out_lines.append(f"  panel {r.get('panel_id')}  n={r.get('n_query_ids')}  "
                         f"query_ids_sha256 {str(r.get('query_ids_sha256'))[:16]}")
    else:
        out_lines.append("  scope ALL QUERIES of the supplied panel -- no frozen subset applied "
                         "(not a missing restriction)")
    out_lines.append("  parse policy: the arm's own generation-time policy; class assignment uses "
                     "LEXICAL rules + canonical-SMILES EQUALITY and reads no fingerprint.")
    out_lines.append("  fingerprint (representative-case selection ONLY): RDKFingerprint topological")
    out_lines.append("  UNITS DIFFER BY ARM and that is the task, not an error: a CHAIN arm's "
                     "reasoning unit is a plan")
    out_lines.append("  (5 per query) and a DIRECT arm's is an attempt (K per query), so the "
                     "specificity and diversity")
    out_lines.append("  denominators are not comparable across those two shapes. The COUNTS within "
                     "an arm are.")
    out_lines.append("")

    hdr = (f"  {'arm':14s} {'attempts':>9s} {'coherence(2or3)':>16s} {'accompanied':>12s} "
           f"{'struct settled':>15s} {'diversity':>13s} {'specificity':>26s}")
    out_lines.append(hdr)
    out_lines.append("  " + "-" * (len(hdr) - 2))
    for a in arms:
        if a in arms_pending:
            out_lines.append(f"  {a:14s} {'pending_gen':>9s} {'pending_gen':>16s} "
                             f"{'pending_gen':>12s} {'pending_gen':>15s} {'pending_gen':>13s} "
                             f"{'pending_gen':>26s}")
            continue
        mark = (PARTIAL_SUFFIX if a in partial else "") + \
               (SELECTED_SUFFIX if a in selected else "")
        c = cls.get(a, {})
        n_att = row_acc.get(a, {}).get("parseable_attempts")
        silent = (c.get("no_reasoning_emitted", {}) or {}).get("n", 0)
        if n_att and silent == n_att:
            coh = impl = "INELIG"
        else:
            b = (c.get("2or3_changed_edit_described", {}) or {}).get("n")
            pct = (c.get("2or3_changed_edit_described", {}) or {}).get("pct_of_parseable")
            coh = (f"{b}/{n_att} {pct:.1f}%{mark}" if b is not None and pct is not None
                   else "not_exam")
            ip = c.get("pct_of_proposals_implemented")
            impl = f"{ip:.1f}%{mark}" if ip is not None else "not_exam"
        s = spec_arms.get(a, {}).get("paper_controlled_reuse")
        if s is None:
            sp = "not_exam"
        elif not s.get("eligible"):
            sp = "INELIG"
        else:
            cp = s["cross_paper_reuse"]
            sp = f"cross-paper reuse {cp['n_hypotheses']}/{s['n_distinct_hypotheses']}{mark}"
        # STRUCTURAL: refutation-only, so the cell shows what was SETTLED, never a rate.
        st = struct_arms.get(a)
        if st is None:
            sc = "not_exam"
        else:
            sc = (f"{st['unambiguously_settled']}/"
                  f"{st['n_attempts_with_reasoning_and_product']}{mark}")
        # DIVERSITY: the COUNT is the claim; no direction is read off the medians.
        wq = (spec_arms.get(a, {}) or {}).get("within_query_diversity")
        if not wq:
            dv = "not_exam"
        elif not wq.get("examinable"):
            dv = "not_exam"
        else:
            dv = (f"{wq['verbatim_distinct_per_query_median']}/"
                  f"{wq['plans_per_query_median']} distinct{mark}")
        out_lines.append(f"  {a:14s} {str(n_att or 'pending_gen'):>9s} {coh:>16s} {impl:>12s} "
                         f"{sc:>15s} {dv:>13s} {sp:>26s}")

    out_lines.append("")
    out_lines.append("  EDIT ACCOMPANIMENT is not implementation. The column counts proposals "
                     "accompanied by ANY molecular")
    out_lines.append("  change; whether the change was the PROPOSED one needs semantic "
                     "correspondence, which the structural")
    out_lines.append("  check settles on ~2% of attempts and only by refutation.")
    if struct_arms:
        out_lines.append("  STRUCTURAL IMPLEMENTATION is REFUTATION-ONLY and reports no rate. A "
                         "global atom count can refute")
        out_lines.append("  a claim and never confirm one, so the cell is settled/attempts. "
                         "CONSISTENT_NOT_ESTABLISHED is not")
        out_lines.append("  a success and NOT_SETTLED is not a failure; pooling either into a rate "
                         "would manufacture one.")
    if any((spec_arms.get(a, {}) or {}).get("within_query_diversity", {}).get("examinable")
           for a in arms):
        out_lines.append("  REASONING DIVERSITY reports the verbatim-distinct COUNT, not a "
                         "similarity ranking: the Jaccard")
        out_lines.append("  medians are MARGINAL and a marginal median ranked five arms backwards "
                         "on MaxTan here.")
    if partial:
        out_lines.append("  " + PARTIAL_NOTE)
        for a, why in sorted(partial.items()):
            out_lines.append(f"    {a}: {why}")
    if selected:
        out_lines.append("  " + SELECTED_NOTE)
        for a, why in sorted(selected.items()):
            out_lines.append(f"    {a}: {why}")
    out_lines.append("")
    out_lines.append("  METRICS REQUIRING A JUDGE (data present, no judge-free instrument):")
    for name, desc, kind in METRICS:
        if kind == "judge":
            out_lines.append(f"    {name:26s} JUDGE_REQ   {desc}")
    out_lines.append("")
    out_lines.append("  INTERVENTIONS (prepared, NOT generated):")
    if interventions:
        av = interventions["arms_available_per_intervention"]
        for k in sorted(av):
            out_lines.append(f"    {k:24s} {av[k]:4d} arms available")
        un = interventions.get("arms_unavailable_per_intervention", {})
        for k, reasons in sorted(un.items()):
            for why, n in sorted(reasons.items()):
                out_lines.append(f"      {k}: {n} unavailable -- {why}")
        out_lines.append(f"    queries with a COMPLETE paired set (all four): "
                         f"{interventions['queries_with_a_complete_paired_set']} of "
                         f"{interventions['n_queries']}")
        out_lines.append("    NOTE: paraphrase is the CONTROL that makes the other three "
                         "interpretable, so its count is the experiment's ceiling.")
    else:
        out_lines.append("    not_exam -- no manifest supplied")
    out_lines.append("")
    out_lines.append("  MARKERS:")
    for k, v in MARKERS.items():
        out_lines.append(f"    {k:12s} {v}")
    return out_lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--consistency", required=True)
    ap.add_argument("--specificity", required=True)
    ap.add_argument("--interventions", default=None)
    ap.add_argument("--structural", default=None)
    ap.add_argument("--title", default=None)
    ap.add_argument("--selected", action="append", default=[], metavar="ARM=WHY",
                    help="mark an arm whose scored attempts are a subset chosen by its OWN "
                         "format success, so its rates do not transfer. Distinct from --partial.")
    ap.add_argument("--partial", action="append", default=[], metavar="ARM=WHY",
                    help="mark an arm's numbers PARTIAL with the reason. A partial number is "
                         "annotated, never replaced by a marker: it IS measured, on a subset.")
    ap.add_argument("--pending-arm", action="append", default=[],
                    help="an arm whose generations do not exist yet; rendered as pending_gen, "
                         "never omitted, so a missing arm cannot read as an absent result")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    consistency = load(a.consistency)
    specificity = load(a.specificity)
    if consistency is None or specificity is None:
        missing = [p for p in (a.consistency, a.specificity) if not os.path.exists(p)]
        print(f"REFUSED: required artifact absent: {missing}. A table over an absent input would "
              f"print markers for results that were never computed.", file=sys.stderr)
        return 3
    interventions = load(a.interventions) if a.interventions else None
    structural_pre = load(a.structural) if a.structural else None

    # CROSS-INPUT PANEL IDENTITY. An E1Dev specificity artifact in an E2Dev table renders perfectly
    # and is a cross-panel mix; this project has already been bitten by a FILENAME asserting the
    # wrong panel (a 46-query E1Dev run named PANEL_M2_complete.json). Checked by the artifacts' own
    # declared identity, never by their names.
    #
    # An ABSENT identity is a THIRD STATE -- uncheckable -- and must never read as agreement. That
    # inversion (unknown collapsing into uniform) has already shipped once in this lane.
    declared, unchecked = {}, []
    for label, obj, path in (("consistency", consistency, a.consistency),
                             ("specificity", specificity, a.specificity),
                             ("interventions", interventions, a.interventions),
                             ("structural", structural_pre, a.structural)):
        if obj is None:
            continue
        r = obj.get("restriction") if isinstance(obj.get("restriction"), dict) else {}
        ident = r.get("query_ids_sha256") or r.get("panel_id")
        if ident:
            declared[label] = (ident, r.get("n_query_ids"), path)
        else:
            unchecked.append(label)
    if len(set(v[0] for v in declared.values())) > 1:
        print("REFUSED: these inputs declare DIFFERENT panels, so the table would mix panels:",
              file=sys.stderr)
        for lab, (ident, n, path) in sorted(declared.items()):
            print(f"    {lab:14s} n={n} id={str(ident)[:24]} {path}", file=sys.stderr)
        print("  A filename is not a panel identity -- these were read from each artifact's own "
              "declared restriction.", file=sys.stderr)
        return 5
    panel_identity_checked = sorted(declared)


    partial = {}
    for spec in a.partial:
        if "=" not in spec:
            print("REFUSED: --partial needs ARM=WHY. A partial number without its reason is a "
                  "figure nobody can bound, and this campaign has had four of those fail to "
                  "survive completion in one day.", file=sys.stderr)
            return 2
        k, v = spec.split("=", 1)
        partial[k] = v
    sel = {}
    for spec in a.selected:
        if "=" not in spec:
            print("REFUSED: --selected needs ARM=WHY. A selection effect without its reason is "
                  "worse than none: it marks a number as suspect without saying what to "
                  "distrust.", file=sys.stderr)
            return 2
        k, v = spec.split("=", 1)
        sel[k] = v
    structural = load(a.structural) if a.structural else None
    if a.structural and structural is None:
        print(f"REFUSED: --structural {a.structural} does not exist. An absent artifact passed "
              f"explicitly is a different state from one not passed at all.", file=sys.stderr)
        return 3
    lines = render(consistency, specificity, interventions, set(a.pending_arm), [],
                   structural=structural, partial=partial, title=a.title, selected=sel)
    text = "\n".join(lines) + "\n"
    text += ("\nSOURCES (this table recomputes nothing):\n"
             f"  consistency   {a.consistency}\n"
             f"  specificity   {a.specificity}\n"
             f"  interventions {a.interventions}\n"
             f"  structural    {a.structural}\n")
    with open(a.out, "w") as fh:
        fh.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
