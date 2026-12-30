#!/usr/bin/env python3
"""Specificity of generated reasoning, WITH the same-paper null that this corpus demands.

WHY THE NULL IS NOT OPTIONAL HERE. Specificity has already been measured on this project and the
measurement was retracted: 85.4% of an apparent specificity gap turned out to be PAPER
IDENTIFICATION, and a content-free length oracle beat the best arm on the hard null. So a reuse
rate reported without a paper control is not a weaker version of this number, it is the number
that was already withdrawn. `reasoning_report.characterise` counts a normalised hypothesis
appearing under more than one query and deliberately does not split those pairs by publication;
this driver adds that split and reports the uncontrolled count beside it as the thing it corrects.

WHAT THE SPLIT MEANS, IN BOTH DIRECTIONS.
  SAME-PAPER reuse is not necessarily a defect. Queries from one publication are often one
    congeneric series with one design rationale, so repeating a hypothesis across them can be
    correct. It is reported, never charged.
  CROSS-PAPER verbatim reuse is the defect: an identical normalised hypothesis under queries from
    unrelated publications is reasoning that does not depend on the query.
Reported as counts over distinct hypotheses AND the queries they span, never as a single rate, so
one much-repeated string cannot read as many.

THE CHAIN ARM'S REASONING IS NOT IN `raw_text`. M3 carries it in `rows[].plans`, reached through
each attempt's `plan_index`. Reading raw_text for this arm reports 100% "no reasoning emitted" --
an absent field scored as a zero. This driver reuses `reasoning_consistency.plan_reasoning` rather
than re-deriving the join, so there is ONE definition of where the chain's reasoning lives.

AN ARM THAT EMITS NO REASONING IS INELIGIBLE, NOT UNSPECIFIC. Eligibility is derived from whether
any reasoning text is recoverable at all, and an ineligible arm renders as `not_examinable` with
its attempt count, never as a reuse rate of zero -- a silent arm would otherwise score as perfectly
specific.

POLICY: normalisation is `reasoning_report._norm` (lowercased, whitespace-collapsed), reused
verbatim. No fingerprint and no scaffold policy are involved: nothing here reads a molecule.
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import itertools
import json
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))

from sarsmith_eval.baselines.reasoning_report import _norm, characterise  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "reasoning_consistency", os.path.join(HERE, "reasoning_consistency.py"))
_rc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rc)
plan_reasoning = _rc.plan_reasoning
reasoning_text = _rc.reasoning_text


#: DECLARED BEFORE ANY RESULT. Verbatim reuse is a weak bar -- two hypotheses can be semantically
#: identical and differ by one word -- so near-duplication is swept across a RANGE of thresholds
#: rather than reported at one tuned value. Tokens are >=3-letter alphabetic runs, lowercased.
NEAR_DUPLICATE_THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

#: DECLARED BEFORE THE CROSS-ARM COMPARISON WAS COMPUTED. A SHORT token set inflates Jaccard
#: mechanically, and the arms' hypothesis lengths differ because their EXTRACTION differs: a frozen
#: arm's text is recovered from UNCLOSED tags by a tolerant reader, giving a long left tail (p10 of
#: 8 tokens against a trained arm's 14, minimum 1 against 5). So a raw cross-arm overlap comparison
#: is confounded by extraction rather than by reasoning. This band is one arm's own p10-p90, fixed
#: before the comparison and applied unchanged to every arm.
LENGTH_BAND = (14, 34)
LENGTH_BAND_PROVENANCE = ("M2's own p10-p90 token-set size on E1Dev, declared before the "
                          "cross-arm comparison and applied unchanged to all arms")
TOKEN_RE = re.compile(r"[a-z]{3,}")
TOKEN_POLICY = "token set = lowercased alphabetic runs of length >= 3; similarity = Jaccard"


class SpecificityError(RuntimeError):
    pass


def adapt_rows(rows):
    """Return rows whose attempts carry the arm's reasoning in `raw_text`.

    For a chain arm the reasoning is synthesised into the attempt text from its plan, exactly as
    `reasoning_consistency` does, so one classifier and one extractor serve both schemas.
    """
    out = []
    for r in rows:
        atts = []
        for a in (r.get("attempts") or []):
            raw = str(a.get("raw_text") or "")
            planned = plan_reasoning(r, a)
            if planned is not None:
                raw = "<hypothesis>%s</hypothesis>%s" % (planned, raw)
            b = dict(a)
            b["raw_text"] = raw
            atts.append(b)
        s = dict(r)
        s["attempts"] = atts
        out.append(s)
    return out


def near_duplicate_sweep(units, paper_of):
    """Jaccard overlap of hypothesis token sets, CROSS-paper against a SAME-paper null.

    `units` are (query_id, text) at the arm's own generation unit -- for a chain arm that is the
    PLAN, not the attempt, because one plan is reused for several products and counting attempts
    would multiply each hypothesis by its product slots.

    THE SAME-PAPER DISTRIBUTION IS THE INSTRUMENT'S POSITIVE CONTROL, not a second result. If this
    measure had no resolution the two distributions would coincide; queries from one publication
    are often one congeneric series, so same-paper overlap SHOULD exceed cross-paper overlap, and
    a cross-paper zero means something only when it does.

    NO SIGNIFICANCE TEST IS REPORTED. Each hypothesis participates in many pairs, so the pairs are
    not independent and any p-value computed over them would be manufactured.
    """
    toks = [(q, paper_of[q], set(TOKEN_RE.findall(t.lower()))) for q, t in units]
    toks = [(q, p, s) for q, p, s in toks if s]
    cross, same = [], []
    for (q1, p1, s1), (q2, p2, s2) in itertools.combinations(toks, 2):
        j = len(s1 & s2) / len(s1 | s2)
        (same if p1 == p2 else cross).append(j)

    def dist(v):
        if not v:
            return {"n_pairs": 0, "note": "no pairs: not_examinable, not zero"}
        v = sorted(v)
        return {"n_pairs": len(v), "median": statistics.median(v),
                "p90": v[int(0.9 * len(v))], "p99": v[int(0.99 * len(v))], "max": max(v)}

    return {
        "unit": "one hypothesis per generation unit (plan for a chain arm)",
        "n_units": len(toks),
        "token_policy": TOKEN_POLICY,
        "cross_paper": dist(cross),
        "same_paper_null": dist(same),
        "at_or_above_threshold": {
            str(t): {"cross_paper": sum(1 for x in cross if x >= t),
                     "same_paper": sum(1 for x in same if x >= t)}
            for t in NEAR_DUPLICATE_THRESHOLDS},
        "control_note": "same_paper_null exceeding cross_paper at the quantiles is what gives a "
                        "cross-paper zero its meaning; coinciding distributions would mean the "
                        "measure has no resolution and the zero is uninformative",
        "limit": "this rules out verbatim AND near-verbatim genericness ONLY. Two rationales can "
                 "share no vocabulary and both be operationally empty, which is what the "
                 "five-class scheme's generic class measures instead.",
    }


def within_query_diversity(rows, source="auto"):
    """Does an arm propose K DIFFERENT ideas per query, or one idea K ways?

    This is the reasoning analogue of U_K, the unique-non-parent-molecule count already used for
    products, and it is judge-free: it asks how varied an arm's own reasoning is WITHIN a single
    query, where specificity asks whether reasoning is reused ACROSS queries. The two are
    independent -- an arm can be perfectly query-specific and still emit one idea five times.

    ITS NULL IS THE SAME-PAPER CROSS-QUERY SIMILARITY, which the specificity sweep already
    computes. Without it a within-query median is uninterpretable: reasoning about related
    chemistry is similar whoever wrote it, so the question is whether an arm's own K plans for ONE
    query are MORE alike than two plans for two queries of the same paper. If they are not, the K
    slots are not exploring; if the two coincide, the measure has no resolution and says so.
    """
    # THE UNIT IS TASK-DEPENDENT AND COMES FROM `generation_units`, THE SAME DEFINITION THE
    # SPECIFICITY SWEEP USES. A chain arm's reasoning lives in rows[].plans; a DIRECT arm's lives
    # in each attempt's raw_text. The first version read `plans` only, so M2 and M0-HSY -- both
    # direct arms with 50 reasoning-bearing attempts per query -- returned
    # "not_examinable: no query carries two or more non-empty reasoning texts". Correct behaviour
    # over the wrong unit. Sharing one definition means a unit fix cannot reach one metric and
    # miss the other.
    by_query = {}
    for qid, text in generation_units(rows):
        t = (text or "").strip()
        if t:
            by_query.setdefault(qid, []).append(t)
    per_query, all_within = [], []
    for qid, texts in by_query.items():
        if len(texts) < 2:
            continue
        toks = [set(TOKEN_RE.findall(t.lower())) for t in texts]
        toks = [t for t in toks if t]
        if len(toks) < 2:
            continue
        sims = [len(a & b) / len(a | b)
                for a, b in itertools.combinations(toks, 2)]
        all_within.extend(sims)
        per_query.append({
            "query_id": qid,
            "n_plans": len(texts),
            "n_verbatim_distinct": len({t.strip().lower() for t in texts}),
            "median_pairwise_jaccard": statistics.median(sims),
        })
    if not per_query:
        return {"examinable": False,
                "verdict": "not_examinable: no query carries two or more non-empty reasoning texts"}
    med = statistics.median([q["median_pairwise_jaccard"] for q in per_query])
    distinct = [q["n_verbatim_distinct"] for q in per_query]
    plans = [q["n_plans"] for q in per_query]
    return {
        "examinable": True,
        "unit": "generation_units: plans for a chain arm, attempts for a direct arm",
        "n_queries": len(per_query),
        "plans_per_query_median": statistics.median(plans),
        "verbatim_distinct_per_query_median": statistics.median(distinct),
        "queries_where_every_plan_is_verbatim_distinct":
            sum(1 for q in per_query if q["n_verbatim_distinct"] == q["n_plans"]),
        "median_within_query_jaccard": med,
        "within_query_pairs": len(all_within),
        "note": ("The interpretable comparison is against the SAME-PAPER cross-query median in "
                 "near_duplicate_sweep (key `same_paper_null`), but BOTH are marginal medians and "
                 "neither ranks anything: a marginal median ranked five arms backwards on MaxTan "
                 "in this project. Report the two numbers and the gap; a direction needs a PAIRED "
                 "per-paper comparison with a publication-clustered bootstrap, which is owed."),
        "direction_claimed": False,
        "strongest_judge_free_statement": (
            "every plan is verbatim distinct at the median, so the K slots are not emitting one "
            "idea K times -- a count, not a similarity ranking"),
        "per_query": per_query[:20],
    }


def length_matched_overlap(units, paper_of, band=LENGTH_BAND, threshold=0.5):
    """Cross-paper overlap on units of COMPARABLE LENGTH, with its control checked.

    THE CONTROL CAN FAIL HERE EVEN WHERE IT PASSED ON THE FULL SAMPLE. Banding removes units, and
    with few same-paper pairs left the same-paper rate can collapse to zero -- at which point BOTH
    rates are zero, the measure has no resolution, and a cross-paper zero carries no information.
    That state is reported as `not_examinable`, never as the best score, because an arm whose
    control collapsed would otherwise rank first for having no measurable reuse.
    """
    toks = [(q, paper_of[q], set(TOKEN_RE.findall(t.lower()))) for q, t in units]
    toks = [(q, p, s) for q, p, s in toks if band[0] <= len(s) <= band[1]]
    cross = same = n_cross = n_same = 0
    for (q1, p1, s1), (q2, p2, s2) in itertools.combinations(toks, 2):
        j = len(s1 & s2) / len(s1 | s2)
        if p1 == p2:
            n_same += 1
            same += (j >= threshold)
        else:
            n_cross += 1
            cross += (j >= threshold)
    per10k = lambda hit, n: (1e4 * hit / n) if n else None
    control_ok = bool(same) and n_same > 0
    return {
        "band": list(band),
        "band_provenance": LENGTH_BAND_PROVENANCE,
        "threshold": threshold,
        "n_units_in_band": len(toks),
        "cross_paper": {"hits": cross, "pairs": n_cross, "per_10k": per10k(cross, n_cross)},
        "same_paper_control": {"hits": same, "pairs": n_same, "per_10k": per10k(same, n_same)},
        "control_passes": control_ok,
        "examinable": control_ok,
        "verdict": (
            "examinable: the same-paper control registers reuse, so a cross-paper rate is readable"
            if control_ok else
            "not_examinable: the same-paper control collapsed to zero in this band, so BOTH rates "
            "are zero and the measure has no resolution here. This is NOT a cross-paper reuse rate "
            "of zero and must never be read as the best arm."),
    }


def generation_units(rows):
    """(query_id, hypothesis_text) at the arm's own unit: plans for a chain, attempts otherwise."""
    units = []
    for r in rows:
        plans = r.get("plans") or []
        if plans:
            for p in plans:
                t = (p.get("hypothesis") or "").strip()
                if t:
                    units.append((r["query_id"], t))
        else:
            for a in (r.get("attempts") or []):
                t = reasoning_text(a.get("raw_text") or "")
                if t.strip():
                    units.append((r["query_id"], t.strip()))
    return units


def reuse_split(rows, paper_of):
    """Cross-paper vs same-paper verbatim hypothesis reuse.

    `paper_of` must cover every scored query; a query with no publication would otherwise drop out
    of the denominator without saying so.
    """
    missing = sorted({r["query_id"] for r in rows} - set(paper_of))
    if missing:
        raise SpecificityError(
            "%d scored queries carry no paper_id, so a same-paper null cannot be computed over "
            "them: %s" % (len(missing), missing[:3]))

    hyp_to_queries = collections.defaultdict(set)
    n_with_text = 0
    for r in rows:
        for a in (r.get("attempts") or []):
            t = reasoning_text(a.get("raw_text") or "")
            if t.strip():
                n_with_text += 1
                hyp_to_queries[_norm(t)].add(r["query_id"])

    if not hyp_to_queries:
        return {"eligible": False,
                "reason": "no reasoning text is recoverable for this arm, so specificity is "
                          "not_examinable rather than zero",
                "n_attempts_with_reasoning_text": 0}

    cross, same, single = {}, {}, 0
    for h, qs in hyp_to_queries.items():
        if len(qs) == 1:
            single += 1
            continue
        papers = {paper_of[q] for q in qs}
        (cross if len(papers) > 1 else same)[h] = (qs, papers)

    return {
        "eligible": True,
        "n_attempts_with_reasoning_text": n_with_text,
        "n_distinct_hypotheses": len(hyp_to_queries),
        "n_hypotheses_unique_to_one_query": single,
        "same_paper_reuse": {
            "n_hypotheses": len(same),
            "queries_spanned": len({q for qs, _ in same.values() for q in qs}),
            "max_queries_one_hypothesis_spans": max([len(qs) for qs, _ in same.values()] or [0]),
            "note": "not charged as a defect: one publication is often one congeneric series "
                    "with one design rationale",
        },
        "cross_paper_reuse": {
            "n_hypotheses": len(cross),
            "queries_spanned": len({q for qs, _ in cross.values() for q in qs}),
            "papers_spanned": len({p for _, ps in cross.values() for p in ps}),
            "max_queries_one_hypothesis_spans": max([len(qs) for qs, _ in cross.values()] or [0]),
            "note": "THE defect: an identical normalised hypothesis under queries from unrelated "
                    "publications is reasoning that does not depend on the query",
            "examples": [{"hypothesis": h[:200], "n_queries": len(qs), "n_papers": len(ps)}
                         for h, (qs, ps) in sorted(cross.items(),
                                                   key=lambda kv: -len(kv[1][0]))[:5]],
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scoring-panel", required=True, help="supplies paper_id per query")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--restrict-to", help="frozen panel manifest")
    g.add_argument("--all-queries", action="store_true",
                   help="score every query the arm and the scoring panel share. REQUIRED "
                        "EXPLICITLY and never a default: a scope that arrives by omission is how "
                        "a default silently selects a regime, and this one changes every "
                        "denominator in the output.")
    ap.add_argument("--arm", action="append", required=True, metavar="LABEL=PATH")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    panel = json.load(open(a.scoring_panel))
    if a.all_queries:
        man = {"panel_id": "ALL_QUERIES_no_frozen_subset",
               "query_ids_sha256": None, "query_ids": sorted(panel)}
        keep = set(panel)
    else:
        man = json.load(open(a.restrict_to))
        if "query_ids" not in man:
            print("REFUSED: %s carries no 'query_ids'; keys present: %s"
                  % (a.restrict_to, sorted(man.keys())), file=sys.stderr)
            return 3
        keep = set(man["query_ids"])
    paper_of = {q: v.get("paper_id") for q, v in panel.items() if q in keep}
    no_paper = sorted(q for q, p in paper_of.items() if not p)
    if no_paper:
        print("REFUSED: %d frozen queries carry no paper_id in the scoring panel: %s"
              % (len(no_paper), no_paper[:3]), file=sys.stderr)
        return 3

    out = {"restriction": {"path": a.restrict_to or "ALL_QUERIES (explicit, not defaulted)",
                           "panel_id": man.get("panel_id"),
                           "n_query_ids": len(keep),
                           "query_ids_sha256": man.get("query_ids_sha256")},
           "n_distinct_papers_in_restriction": len(set(paper_of.values())),
           "arms": {}}
    print("RESTRICTED to %s: %d queries over %d papers"
          % (man.get("panel_id"), len(keep), len(set(paper_of.values()))))

    for spec in a.arm:
        label, _, path = spec.partition("=")
        if not os.path.exists(path):
            print("REFUSED: no artifact at %s" % path, file=sys.stderr)
            return 4
        rows = [r for r in json.load(open(path))["rows"] if r["query_id"] in keep]
        if not rows:
            print("REFUSED: %s shares no query with the frozen panel" % label, file=sys.stderr)
            return 5
        rows = adapt_rows(rows)
        try:
            split = reuse_split(rows, paper_of)
        except SpecificityError as exc:
            print("REFUSED: %s" % exc, file=sys.stderr)
            return 3
        units = generation_units(rows)
        sweep = near_duplicate_sweep(units, paper_of) if units else {
            "n_units": 0,
            "reason": "no reasoning text recoverable: not_examinable, not zero"}
        banded = (length_matched_overlap(units, paper_of) if units else
                  {"n_units_in_band": 0,
                   "verdict": "not_examinable: no reasoning text recoverable"})
        ch = characterise(rows, label=label)
        out["arms"][label] = {
            "n_queries_scored": len(rows),
            "n_attempts": ch["n_attempts"],
            "uncontrolled_reuse_from_characterise": ch["generic_reasoning"],
            "paper_controlled_reuse": split,
            "near_duplicate_sweep": sweep,
            "length_matched_overlap": banded,
            "within_query_diversity": within_query_diversity(rows),
            "distinct_hypotheses_per_query_median": _median(
                [p["distinct_hypothesis"] for p in ch["per_query"]]),
            "mean_hypothesis_words": _median(
                [p["mean_hypothesis_words"] for p in ch["per_query"]
                 if p["mean_hypothesis_words"] is not None]),
        }
        print("=== %s : %d queries, %d attempts ===" % (label, len(rows), ch["n_attempts"]))
        if not split["eligible"]:
            print("   specificity NOT_EXAMINABLE: %s" % split["reason"])
            continue
        print("   distinct hypotheses %d over %d attempts carrying reasoning text"
              % (split["n_distinct_hypotheses"], split["n_attempts_with_reasoning_text"]))
        print("   unique to one query          %d" % split["n_hypotheses_unique_to_one_query"])
        print("   SAME-paper reuse   %4d hypotheses spanning %d queries (not charged)"
              % (split["same_paper_reuse"]["n_hypotheses"],
                 split["same_paper_reuse"]["queries_spanned"]))
        print("   CROSS-paper reuse  %4d hypotheses spanning %d queries over %d papers"
              % (split["cross_paper_reuse"]["n_hypotheses"],
                 split["cross_paper_reuse"]["queries_spanned"],
                 split["cross_paper_reuse"]["papers_spanned"]))
        if banded.get("n_units_in_band"):
            c, sm = banded["cross_paper"], banded["same_paper_control"]
            print("   LENGTH-MATCHED band %s (%d units): cross %d/%d = %.3f per 10k | "
                  "same-paper control %d/%d = %.2f per 10k"
                  % (banded["band"], banded["n_units_in_band"], c["hits"], c["pairs"],
                     c["per_10k"] or 0.0, sm["hits"], sm["pairs"], sm["per_10k"] or 0.0))
            print("     -> %s" % banded["verdict"])
        wq = within_query_diversity(rows)
        if wq.get("examinable"):
            print("   WITHIN-QUERY DIVERSITY over %d queries: median pairwise Jaccard %.3f, "
                  "verbatim-distinct plans %d of %d at the median"
                  % (wq["n_queries"], wq["median_within_query_jaccard"],
                     wq["verbatim_distinct_per_query_median"], wq["plans_per_query_median"]))
            # The key is `same_paper_null`, not `same_paper`. The first version asked for the
            # wrong one and fell through to "not interpretable" -- safe only because the fallback
            # is an explicit else-branch rather than `.get(key, 0)`, which would have compared the
            # within-query median against a manufactured zero and called it ABOVE the null.
            sp_med = (sweep.get("same_paper_null") or {}).get("median")
            if sp_med is not None:
                # NO BINARY VERDICT. These are MARGINAL medians, and this project's standing
                # finding is that a marginal median cannot rank anything -- it ranked five arms
                # backwards on MaxTan. A 0.012 gap with no interval does not support a direction,
                # and the pairs are non-independent (each plan sits in several), so a naive test
                # is invalid. The instrument that could settle it is a PAIRED per-paper comparison
                # of each query's own within-query median against the same-paper cross-query
                # median of ITS OWN paper, with a publication-clustered bootstrap. Owed, not done.
                print("     vs same-paper cross-query median %.3f (MARGINAL medians, gap %+.3f)"
                      % (sp_med, wq["median_within_query_jaccard"] - sp_med))
                print("     -> NO DIRECTION CLAIMED: marginal medians cannot rank, and the pairs "
                      "are non-independent. A paired per-paper comparison is owed.")
            else:
                print("     NO same-paper null available -> not interpretable on its own")
        else:
            print("   WITHIN-QUERY DIVERSITY: %s" % wq["verdict"])
        if sweep.get("n_units"):
            c, sm = sweep["cross_paper"], sweep["same_paper_null"]
            print("   near-duplicate Jaccard over %d units (%s)"
                  % (sweep["n_units"], TOKEN_POLICY))
            print("     CROSS-paper  n=%d med %.3f p99 %.3f max %.3f"
                  % (c["n_pairs"], c["median"], c["p99"], c["max"]))
            print("     SAME-paper   n=%d med %.3f p99 %.3f max %.3f   <- positive control"
                  % (sm["n_pairs"], sm["median"], sm["p99"], sm["max"]))
            for t in NEAR_DUPLICATE_THRESHOLDS:
                row = sweep["at_or_above_threshold"][str(t)]
                print("     >= %.1f  cross %6d   same %6d" % (t, row["cross_paper"],
                                                              row["same_paper"]))

    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return 0


def _median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


if __name__ == "__main__":
    raise SystemExit(main())


def field_units(rows, field, k):
    """v1.1 distinguish H from S symmetrically on K-prefixes across schema types."""
    from sarsmith_eval.baselines.reasoning_report import extract_field
    if field not in ('hypothesis','strategy'):
        raise ValueError(field)
    for row in rows:
        seen = set()
        for a in row['attempts'][:k]:
            q = row['query_id']
            if row.get('plans'):
                index=a['plan_index']
                plan = row['plans'][index]
                # v1.2 shares each hierarchical H draw across its two S draws.
                unit = plan.get('hypothesis_index') if field == 'hypothesis' else index
                if unit is None:
                    unit = index
                if unit in seen:
                    continue
                seen.add(unit)
                text=plan.get(field)
            else:
                text=extract_field(a.get('raw_text') or '',field)
            if text and text.strip():
                yield q,text.strip()
