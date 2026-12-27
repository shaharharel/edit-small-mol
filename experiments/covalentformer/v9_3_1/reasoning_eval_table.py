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

#: Which arms can exhibit which property, DERIVED from the task spec and the stream, never a list.
METRICS = (
    ("mechanistic_coherence", "five-class scheme", "consistency"),
    ("strategy_implementation", "% of edit-proposals that changed the molecule", "consistency"),
    ("specificity", "cross-paper verbatim + near-duplicate reuse, same-paper null", "specificity"),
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


def render(consistency, specificity, interventions, arms_pending, out_lines):
    cls = (consistency or {}).get("classes", {})
    row_acc = (consistency or {}).get("row_accounting", {})
    spec_arms = (specificity or {}).get("arms", {})
    arms = sorted(set(cls) | set(spec_arms) | set(arms_pending))

    out_lines.append("REASONING EVALUATION TABLE -- E2Dev frozen reasoning panel")
    r = (consistency or {}).get("restriction") or {}
    out_lines.append(f"  panel {r.get('panel_id')}  n={r.get('n_query_ids')}  "
                     f"query_ids_sha256 {str(r.get('query_ids_sha256'))[:16]}")
    out_lines.append("  parse policy: the arm's own generation-time policy; class assignment uses "
                     "LEXICAL rules + canonical-SMILES EQUALITY and reads no fingerprint.")
    out_lines.append("  fingerprint (representative-case selection ONLY): RDKFingerprint topological")
    out_lines.append("")

    hdr = f"  {'arm':14s} {'attempts':>9s} {'coherence(2or3)':>16s} {'implemented':>12s} {'specificity':>26s}"
    out_lines.append(hdr)
    out_lines.append("  " + "-" * (len(hdr) - 2))
    for a in arms:
        if a in arms_pending:
            out_lines.append(f"  {a:14s} {'pending_gen':>9s} {'pending_gen':>16s} "
                             f"{'pending_gen':>12s} {'pending_gen':>26s}")
            continue
        c = cls.get(a, {})
        n_att = row_acc.get(a, {}).get("parseable_attempts")
        silent = (c.get("no_reasoning_emitted", {}) or {}).get("n", 0)
        if n_att and silent == n_att:
            coh = impl = "INELIG"
        else:
            b = (c.get("2or3_changed_edit_described", {}) or {}).get("n")
            pct = (c.get("2or3_changed_edit_described", {}) or {}).get("pct_of_parseable")
            coh = f"{b}/{n_att} {pct:.1f}%" if b is not None and pct is not None else "not_exam"
            ip = c.get("pct_of_proposals_implemented")
            impl = f"{ip:.1f}%" if ip is not None else "not_exam"
        s = spec_arms.get(a, {}).get("paper_controlled_reuse")
        if s is None:
            sp = "not_exam"
        elif not s.get("eligible"):
            sp = "INELIG"
        else:
            cp = s["cross_paper_reuse"]
            sp = f"cross-paper reuse {cp['n_hypotheses']}/{s['n_distinct_hypotheses']}"
        out_lines.append(f"  {a:14s} {str(n_att or 'pending_gen'):>9s} {coh:>16s} {impl:>12s} {sp:>26s}")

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

    lines = render(consistency, specificity, interventions, set(a.pending_arm), [])
    text = "\n".join(lines) + "\n"
    text += ("\nSOURCES (this table recomputes nothing):\n"
             f"  consistency   {a.consistency}\n"
             f"  specificity   {a.specificity}\n"
             f"  interventions {a.interventions}\n")
    with open(a.out, "w") as fh:
        fh.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
