#!/usr/bin/env python3
"""Arm H: `author_stated` across BOTH cohorts (directive item 8).

Three questions are kept strictly apart:

  H1  ATTRIBUTION RATE      how often is objective_met_basis=author_stated used?
  H2  NUMERICAL CONSISTENCY does observed_direction / objective_met follow from the
                            recorded values? Run on author_stated rows WITHOUT
                            EXEMPTION -- the exemption is the known audit hole.
  H3  EVIDENTIAL SUPPORT    does the paper contain a verdict-bearing sentence that
                            names THIS pair? A SCREEN, not a verdict.

Read-only. No submission or corpus table is modified. Proposed corrections, if any,
go to a sidecar with provenance; nothing is applied.

Usage:
    conda run -n quris python experiments/covalentformer/v9_3_1/run_author_stated_audit.py \
        --out data/v93_audit
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import date

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from covalentformer_eval.audit.silent_errors import (  # noqa: E402
    Verdict,
    audit_direction,
    audit_objective_met,
)

CLAUDE_ROOT = os.path.join(REPO, "data", "v93_claude_cohort", "workspaces")
GPT_TASKS = os.path.join(REPO, "data", "v9_3_prod3000", "tasks_final")
SHARED300 = os.path.join(REPO, "data", "v93_claude_cohort", "shared300_table_dependence.csv")

# ---------------------------------------------------------------------------
# H3 vocabulary.
#
# AUTHOR_STATED_RATE_WATCH.json records that a six-word probe returned a damning
# and WRONG answer on doc_127250; a proper vocabulary reversed it. These are stems,
# matched case-folded, and deliberately broad: a screen that under-matches
# manufactures false "unsupported" findings, which is the error that arm already made
# once. Over-matching costs precision, which is why H3 is reported as a screen and a
# hand-read sample is taken from it.
VERDICT_STEMS = (
    "improv", "enhanc", "gain", "fold", "selectiv", "decreas", "reduc", "maintain",
    "similar", "loss", "lost", "stronger", "weaker", "best", "superior", "inferior",
    "more potent", "less potent", "most potent", "increas", "retain", "better",
    "worse", "abolish", "diminish", "comparable", "equipotent", "dropp", "boost",
    "greater", "lower", "higher", "optimal", "tolerat", "detriment", "beneficial",
    "unchanged", "no effect", "did not affect", "slight", "marked", "significant",
    "potency", "activity",
)
# The last two are weak on their own; kept because a verdict sentence in older papers
# often reads "...afforded a 10-fold increase in activity". They are flagged in output.
WEAK_STEMS = {"potency", "activity", "significant", "slight", "marked"}


def _nfkc(s: str) -> str:
    return unicodedata.normalize("NFKC", s)


_SENT_SPLIT = re.compile(r"(?<=[.;])\s+(?=[A-Z0-9(])")


def sentences(text: str) -> list[str]:
    text = _nfkc(text).replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return [s for s in _SENT_SPLIT.split(text) if len(s) > 15]


def label_pattern(label: str):
    """A compound label is a bare token like `12`, `12a`, `C11`, `(R)-7`.

    A bare short numeral matches page numbers, years and table cells, so the screen
    reports those as UNSCREENABLE rather than guessing. Requiring `compound 4` would
    be the narrow-vocabulary error in another costume: most papers write the bare
    numeral. The compromise: bare numerals are screened but the bucket is reported
    separately so the weak evidence is visible.
    """
    if not label or not isinstance(label, str):
        return None, "no_label"
    lab = _nfkc(label).strip()
    if not lab or len(lab) > 12:
        return None, "label_absent_or_too_long"
    esc = re.escape(lab)
    kind = "alphanumeric" if re.search(r"[A-Za-z]", lab) else "bare_numeral"
    # Not preceded/followed by another word char, digit, or '.' (so '4' does not
    # match '14', '4.2' or 'Table 4.').
    # CASE-INSENSITIVE, and this cost a hand-read round to learn: labels are recorded
    # in a different case than the paper prints them. doc_129372 records `xiv`/`xvi`
    # while the PDF prints `XIV`/`XVI` (27 and 4 occurrences, 0 case-sensitive);
    # doc_15795 records `e21` while the paper prints `E21`. A case-sensitive matcher
    # scored all of those as "no sentence names this label", which is a defect of the
    # matcher, not of the record.
    # The lookahead must reject `4` inside `4.2` and `4a` WITHOUT rejecting a
    # sentence-final label: "...weaker than that of N-H analog 37." is the single
    # commonest shape of a verdict sentence in SAR prose, and `(?![\w.])` scored every
    # one of them as "label not named". Reject a following word char, or a period that
    # is itself followed by a digit; allow a period that ends the sentence.
    pat = re.compile(rf"(?<![\w.]){esc}(?!\w)(?!\.\d)", re.IGNORECASE)
    return pat, kind


def screen_pair(after_label, before_label, sents):
    """Bucket one author_stated pair against the paper's sentences."""
    pat_a, kind_a = label_pattern(after_label)
    pat_b, _ = label_pattern(before_label)
    if pat_a is None:
        return {"bucket": "unscreenable_no_after_label", "label_kind": kind_a,
                "n_verdict_sentences": None, "example": None}

    verdict_sents = []
    for s in sents:
        low = s.casefold()
        hits = [st for st in VERDICT_STEMS if st in low]
        if hits:
            verdict_sents.append((s, hits))
    if not verdict_sents:
        return {"bucket": "no_verdict_sentence_in_paper", "label_kind": kind_a,
                "n_verdict_sentences": 0, "example": None}

    naming_after, naming_both, strong = [], [], []
    for s, hits in verdict_sents:
        if not pat_a.search(s):
            continue
        naming_after.append(s)
        if any(h not in WEAK_STEMS for h in hits):
            strong.append(s)
        if pat_b is not None and pat_b.search(s):
            naming_both.append(s)

    if naming_both and strong:
        b = "verdict_sentence_names_BOTH_labels"
        ex = naming_both[0]
    elif strong:
        b = "verdict_sentence_names_after_label"
        ex = strong[0]
    elif naming_after:
        b = "sentence_names_label_only_weak_verdict_word"
        ex = naming_after[0]
    else:
        b = "verdict_sentences_exist_but_none_name_this_label"
        ex = verdict_sents[0][0]
    return {"bucket": b, "label_kind": kind_a,
            "n_verdict_sentences": len(verdict_sents), "example": ex[:400] if ex else None}


# ---------------------------------------------------------------------------
# Cohort loaders. Each yields dicts with a common shape.

def _objective_text(obj):
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get("text")
    return str(obj)


def load_gpt3k():
    import pandas as pd
    t = os.path.join(REPO, "data", "v93_production_reference", "tables")
    outcomes = pd.read_parquet(os.path.join(t, "outcomes.parquet"))
    pairs = pd.read_parquet(os.path.join(t, "pairs.parquet")).set_index("pair_uid", drop=False)
    episodes = pd.read_parquet(os.path.join(t, "episodes.parquet"))
    obj_by_ep = dict(zip(episodes["episode_uid"], episodes.get("objective", [None] * len(episodes))))
    nend = outcomes.groupby("episode_uid")["endpoint"].nunique().to_dict()
    rows = []
    for r in outcomes.itertuples():
        pk = getattr(r, "pair_uid", None)
        bl = al = None
        if pk in pairs.index:
            pr = pairs.loc[pk]
            bl, al = pr["before_label"], pr["after_label"]
        rec_obj = r.objective_met
        if isinstance(rec_obj, str):
            rec_obj = {"true": True, "false": False}.get(rec_obj.strip().lower())
        rows.append({
            "cohort": "v9.3-GPT-3K", "paper_id": r.paper_id, "pair_key": pk,
            "outcome_index": r.outcome_index, "endpoint": r.endpoint, "units": r.units,
            "value_before": r.value_before, "value_after": r.value_after,
            "observed_direction": r.observed_direction,
            "desired_direction": r.desired_direction,
            "objective_met": rec_obj, "objective_met_basis": r.objective_met_basis,
            "before_label": bl, "after_label": al,
            "episode_uid": getattr(r, "episode_uid", None),
            "objective_text": obj_by_ep.get(getattr(r, "episode_uid", None)),
            "n_objective_endpoints": max(int(nend.get(getattr(r, "episode_uid", None), 1) or 1), 1),
            "workspace": None,
        })
    return rows


def load_claude2k():
    rows = []
    subs = [p for p in glob.glob(f"{CLAUDE_ROOT}/claude_*/answers/*.json")
            if not p.endswith(".meta.json")]
    for path in sorted(subs):
        ws = path.split(os.sep)[-3]
        doc = os.path.basename(path)[:-5]
        try:
            j = json.load(open(path))
        except Exception:
            continue
        for ep in j.get("episodes") or []:
            obj = ep.get("objective")
            pcs = ep.get("pair_changes") or []
            n_end = len({o.get("endpoint") for p in pcs
                         for o in (p.get("outcomes") or []) if o.get("endpoint")})
            for pi, p in enumerate(pcs):
                for oi, o in enumerate(p.get("outcomes") or []):
                    rows.append({
                        "cohort": "v9.3-Claude-2K", "paper_id": doc,
                        "pair_key": f"{ep.get('episode_id')}|{p.get('before')}>{p.get('after')}|{pi}",
                        "outcome_index": oi, "endpoint": o.get("endpoint"),
                        "units": o.get("units"),
                        "value_before": o.get("value_before"), "value_after": o.get("value_after"),
                        "observed_direction": o.get("observed_direction"),
                        "desired_direction": o.get("desired_direction"),
                        "objective_met": o.get("objective_met"),
                        "objective_met_basis": o.get("objective_met_basis"),
                        "before_label": p.get("before"), "after_label": p.get("after"),
                        "episode_uid": ep.get("episode_id"),
                        "objective_text": obj,
                        "n_objective_endpoints": max(n_end, 1),
                        "workspace": ws,
                    })
    return rows


# ---------------------------------------------------------------------------

def paper_text_gpt(doc):
    p = os.path.join(GPT_TASKS, f"{doc}.json")
    if not os.path.exists(p):
        return None
    try:
        return json.load(open(p)).get("paper_text")
    except Exception:
        return None


_CLAUDE_TASK_INDEX = None


def paper_text_claude(doc):
    global _CLAUDE_TASK_INDEX
    if _CLAUDE_TASK_INDEX is None:
        _CLAUDE_TASK_INDEX = {}
        for p in glob.glob(f"{CLAUDE_ROOT}/claude_*/tasks/*.json"):
            _CLAUDE_TASK_INDEX.setdefault(os.path.basename(p)[:-5], p)
    p = _CLAUDE_TASK_INDEX.get(doc)
    if not p:
        return None
    try:
        return json.load(open(p)).get("paper_text")
    except Exception:
        return None


def consistency(row, swap=False):
    vb, va = row["value_before"], row["value_after"]
    if swap:
        vb, va = va, vb
    d = audit_direction(vb, va, row["observed_direction"], units=row["units"])
    o = audit_objective_met(
        row["objective_met"], objective_text=_objective_text(row["objective_text"]),
        endpoint=row["endpoint"], desired_direction=row["desired_direction"],
        direction=d, n_objective_endpoints=row["n_objective_endpoints"],
    )
    return d, o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "data", "v93_audit"))
    ap.add_argument("--sample", type=int, default=40, help="hand-read sample size per cohort")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    shared = set()
    if os.path.exists(SHARED300):
        with open(SHARED300) as fh:
            next(fh)
            for line in fh:
                if line.strip():
                    shared.add(line.split(",")[0].strip())

    all_rows = load_gpt3k() + load_claude2k()
    print(f"loaded {len(all_rows)} outcome rows", flush=True)

    # ---- H1 attribution rate ------------------------------------------------
    h1 = {}
    for cohort in ("v9.3-GPT-3K", "v9.3-Claude-2K"):
        rs = [r for r in all_rows if r["cohort"] == cohort]
        basis = Counter((r["objective_met_basis"] or "None") for r in rs)
        auth = [r for r in rs if (r["objective_met_basis"] or "") == "author_stated"]
        rs_sh = [r for r in rs if r["paper_id"] in shared]
        auth_sh = [r for r in rs_sh if (r["objective_met_basis"] or "") == "author_stated"]
        h1[cohort] = {
            "outcomes_total": len(rs),
            "basis_distribution": dict(basis.most_common()),
            "author_stated": len(auth),
            "author_stated_rate": len(auth) / len(rs) if rs else None,
            "author_stated_pairs": len({(r["paper_id"], r["pair_key"]) for r in auth}),
            "author_stated_papers": len({r["paper_id"] for r in auth}),
            "papers_total": len({r["paper_id"] for r in rs}),
            "shared300_outcomes": len(rs_sh),
            "shared300_papers_present": len({r["paper_id"] for r in rs_sh}),
            "shared300_author_stated": len(auth_sh),
            "shared300_author_stated_rate": len(auth_sh) / len(rs_sh) if rs_sh else None,
        }
    # per-workspace spread for the Claude cohort (the 10.5% outlier question)
    ws_rate = {}
    for ws, grp in defaultdict(list, {
        w: [r for r in all_rows if r["workspace"] == w]
        for w in {r["workspace"] for r in all_rows if r["workspace"]}
    }).items():
        n = len(grp)
        a = sum(1 for r in grp if (r["objective_met_basis"] or "") == "author_stated")
        if n:
            ws_rate[ws] = {"outcomes": n, "author_stated": a, "rate": a / n}
    nonzero = {k: v for k, v in ws_rate.items() if v["author_stated"]}
    h1["claude_workspace_spread"] = {
        "workspaces_with_outcomes": len(ws_rate),
        "workspaces_using_author_stated": len(nonzero),
        "top_by_rate": dict(sorted(nonzero.items(), key=lambda kv: -kv[1]["rate"])[:15]),
    }

    # ---- H2 numerical consistency, NO EXEMPTION -----------------------------
    h2, records = {}, []
    for cohort in ("v9.3-GPT-3K", "v9.3-Claude-2K"):
        auth = [r for r in all_rows if r["cohort"] == cohort
                and (r["objective_met_basis"] or "") == "author_stated"]
        dc, oc = Counter(), Counter()
        dirs_bad, objs_bad = set(), set()
        swap_fired = swap_total = swap_symmetric = 0
        for r in auth:
            d, o = consistency(r)
            dc[d.verdict.value] += 1
            oc[o.verdict.value] += 1
            if d.verdict == Verdict.CONTRADICTS:
                dirs_bad.add((r["paper_id"], r["pair_key"]))
            if o.verdict == Verdict.CONTRADICTS:
                objs_bad.add((r["paper_id"], r["pair_key"]))
            # negative control: swapping the two values must flip an agreeing row
            if d.verdict == Verdict.AGREES:
                swap_total += 1
                if (r["observed_direction"] or "").strip().lower() == "unchanged":
                    swap_symmetric += 1
                else:
                    ds, _ = consistency(r, swap=True)
                    if ds.verdict == Verdict.CONTRADICTS:
                        swap_fired += 1
            records.append({
                "cohort": cohort, "paper_id": r["paper_id"], "pair_key": r["pair_key"],
                "outcome_index": r["outcome_index"], "endpoint": r["endpoint"],
                "units": r["units"], "workspace": r["workspace"],
                "before_label": r["before_label"], "after_label": r["after_label"],
                "original": {k: r[k] for k in ("value_before", "value_after",
                                               "observed_direction", "desired_direction",
                                               "objective_met", "objective_met_basis")},
                "derived": {
                    "value_before_numeric": d.before.value if d.before else None,
                    "value_after_numeric": d.after.value if d.after else None,
                    "observed_direction": d.derived,
                    "endpoint_polarity": o.polarity,
                    "objective_met": o.derived,
                },
                "flags": {
                    "direction_verdict": d.verdict.value, "direction_reason": d.reason,
                    "objective_verdict": o.verdict.value, "objective_reason": o.reason,
                    "exempted": False,
                },
                "correction_provenance": {
                    "arm": "H2_author_stated_numerical_consistency",
                    "method": "recomputed from recorded values; author_stated NOT exempted",
                    "applied": False, "date": str(date.today()),
                },
            })
        d_ass = dc[Verdict.AGREES.value] + dc[Verdict.CONTRADICTS.value]
        o_ass = oc[Verdict.AGREES.value] + oc[Verdict.CONTRADICTS.value]
        h2[cohort] = {
            "author_stated_outcomes": len(auth),
            "exempted": 0,
            "direction": {
                "assessable": d_ass, "agrees": dc[Verdict.AGREES.value],
                "contradicts": dc[Verdict.CONTRADICTS.value],
                "indeterminate": dc[Verdict.INDETERMINATE.value],
                "error_rate_of_assessable": dc[Verdict.CONTRADICTS.value] / d_ass if d_ass else None,
                "affected_pairs": len(dirs_bad),
            },
            "objective_met": {
                "assessable": o_ass, "agrees": oc[Verdict.AGREES.value],
                "contradicts": oc[Verdict.CONTRADICTS.value],
                "indeterminate": oc[Verdict.INDETERMINATE.value],
                "error_rate_of_assessable": oc[Verdict.CONTRADICTS.value] / o_ass if o_ass else None,
                "affected_pairs": len(objs_bad),
            },
            "negative_control_value_swap": {
                "agreeing_rows_tested": swap_total,
                "symmetric_unchanged_rows_not_testable": swap_symmetric,
                "flipped_to_contradicts": swap_fired,
                "fire_rate_of_testable": (
                    swap_fired / (swap_total - swap_symmetric)
                    if swap_total - swap_symmetric else None
                ),
            },
            "what_the_exemption_would_have_hidden": {
                "direction_contradictions": dc[Verdict.CONTRADICTS.value],
                "objective_contradictions": oc[Verdict.CONTRADICTS.value],
                "pairs": len(dirs_bad | objs_bad),
            },
        }

    # ---- H3 evidential-support screen --------------------------------------
    rng = random.Random(20261224)
    h3, h3_rows = {}, []
    sent_cache: dict[str, list[str]] = {}
    for cohort, getter in (("v9.3-GPT-3K", paper_text_gpt), ("v9.3-Claude-2K", paper_text_claude)):
        auth = [r for r in all_rows if r["cohort"] == cohort
                and (r["objective_met_basis"] or "") == "author_stated"]
        buckets, no_text = Counter(), 0
        # negative control: same screen, text from a DIFFERENT paper
        ctrl = Counter()
        docs = sorted({r["paper_id"] for r in auth})
        for r in auth:
            key = f"{cohort}:{r['paper_id']}"
            if key not in sent_cache:
                t = getter(r["paper_id"])
                sent_cache[key] = sentences(t) if isinstance(t, str) else []
            sents = sent_cache[key]
            if not sents:
                no_text += 1
                buckets["paper_text_unavailable"] += 1
                continue
            res = screen_pair(r["after_label"], r["before_label"], sents)
            buckets[res["bucket"]] += 1
            h3_rows.append({
                "cohort": cohort, "paper_id": r["paper_id"], "pair_key": r["pair_key"],
                "outcome_index": r["outcome_index"], "workspace": r["workspace"],
                "before_label": r["before_label"], "after_label": r["after_label"],
                "endpoint": r["endpoint"], "screen": res,
            })
            # negative control on a decoy paper
            if len(docs) > 1:
                dec = r["paper_id"]
                while dec == r["paper_id"]:
                    dec = rng.choice(docs)
                ck = f"{cohort}:{dec}"
                if ck not in sent_cache:
                    t = getter(dec)
                    sent_cache[ck] = sentences(t) if isinstance(t, str) else []
                if sent_cache[ck]:
                    ctrl[screen_pair(r["after_label"], r["before_label"], sent_cache[ck])["bucket"]] += 1
        tot = sum(buckets.values())
        supported = buckets["verdict_sentence_names_BOTH_labels"] + buckets["verdict_sentence_names_after_label"]
        ctot = sum(ctrl.values())
        csup = ctrl["verdict_sentence_names_BOTH_labels"] + ctrl["verdict_sentence_names_after_label"]
        h3[cohort] = {
            "author_stated_outcomes_screened": tot,
            "paper_text_unavailable": no_text,
            "buckets": dict(buckets.most_common()),
            "screen_positive": supported,
            "screen_positive_rate": supported / tot if tot else None,
            "negative_control_decoy_paper": {
                "screened": ctot, "screen_positive": csup,
                "screen_positive_rate": csup / ctot if ctot else None,
            },
        }
        # hand-read sample drawn from the screen-negative buckets
        neg = [x for x in h3_rows if x["cohort"] == cohort and x["screen"]["bucket"] in
               ("verdict_sentences_exist_but_none_name_this_label",
                "no_verdict_sentence_in_paper",
                "sentence_names_label_only_weak_verdict_word")]
        h3[cohort]["hand_read_sample"] = rng.sample(neg, min(args.sample, len(neg))) if neg else []

    out = {
        "date": str(date.today()),
        "arm": "H  author_stated, both cohorts (directive item 8)",
        "originals_modified": False,
        "denominators_note": (
            "The Claude cohort is still growing; every count here is re-runnable and its "
            "denominator is stated inline. GPT-3K is frozen at the authoritative tables."
        ),
        "H1_attribution_rate": h1,
        "H2_numerical_consistency_no_exemption": h2,
        "H3_evidential_support_screen": h3,
    }
    with open(os.path.join(args.out, "author_stated_audit.json"), "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    with open(os.path.join(args.out, "author_stated_records.jsonl"), "w") as fh:
        for r in records:
            fh.write(json.dumps(r, default=str) + "\n")
    with open(os.path.join(args.out, "author_stated_screen.jsonl"), "w") as fh:
        for r in h3_rows:
            fh.write(json.dumps(r, default=str) + "\n")
    print(json.dumps({"H1": h1, "H2": h2,
                      "H3": {k: {kk: vv for kk, vv in v.items() if kk != "hand_read_sample"}
                             for k, v in h3.items()}}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
