#!/usr/bin/env python3
"""Negative controls for arms P-S1 and P-S3, and the EXEMPTION CENSUS.

Controls. An arm that cannot fire proves nothing.
  C1  S1 against a DECOY LABEL: compare the values recorded for TWO DIFFERENT labels
      in the same paper and endpoint. Different compounds in one SAR table usually
      differ by more than 3x, so the arm must fire far more often here than it does on
      the same label. If it does not, the 3x threshold is measuring assay spread, not
      association error.
  C3  S3 against a DECOY PAPER: compare one reading of paper A with a reading of a
      DIFFERENT paper B. Parent agreement must collapse to ~0.

Exemption census. The deliverable must report records EXEMPTED separately, and bucket
(iv) must not be empty by construction. This counts, by measurement, every record the
audit did not and could not assess, and why.

Read-only.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
from collections import Counter, defaultdict
from datetime import date

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.dirname(__file__))

from run_parent_association_audit import TOLERANCE, collect  # noqa: E402

CLAUDE_ROOT = os.path.join(REPO, "data", "v93_claude_cohort", "workspaces")


def c1_decoy_label(rows, rng):
    """Same paper, same endpoint, DIFFERENT labels -> should exceed 3x far more often."""
    idx = collect(rows)
    tested = fired = 0
    for doc, eks in idx.items():
        for ek, labs in eks.items():
            keys = list(labs)
            if len(keys) < 2:
                continue
            for _ in range(min(5, len(keys))):
                a, b = rng.sample(keys, 2)
                va, vb = labs[a][0][0], labs[b][0][0]
                tested += 1
                if max(va, vb) / min(va, vb) > TOLERANCE:
                    fired += 1
    return {"pairs_of_distinct_labels_tested": tested, "exceeded_3x": fired,
            "fire_rate": fired / tested if tested else None}


def c3_decoy_paper(rng):
    dpath = os.path.join(REPO, "data", "v93_claude_cohort", "DUPLICATE_READINGS.json")
    dups = json.load(open(dpath)).get("pairs") or {}

    def parents(ws, doc):
        p = os.path.join(CLAUDE_ROOT, ws, "answers", f"{doc}.json")
        if not os.path.exists(p):
            return None
        try:
            j = json.load(open(p))
        except Exception:
            return None
        m = {}
        for ep in j.get("episodes") or []:
            for pc in ep.get("pair_changes") or []:
                a = str(pc.get("after") or "").strip().casefold()
                if a:
                    m.setdefault(a, set()).add(str(pc.get("before") or "").strip().casefold())
        return m

    docs = sorted(dups)
    agree = disagree = 0
    for doc in docs:
        other = doc
        while other == doc:
            other = rng.choice(docs)
        a = parents(dups[doc][0], doc)
        b = parents(dups[other][0], other)
        if not a or not b:
            continue
        for prod in set(a) & set(b):
            if a[prod] & b[prod]:
                agree += 1
            else:
                disagree += 1
    n = agree + disagree
    return {"products_sharing_a_label_across_DIFFERENT_papers": n,
            "same_parent": agree, "different_parent": disagree,
            "spurious_agreement_rate": agree / n if n else None}


def exemption_census():
    import pandas as pd
    t = os.path.join(REPO, "data", "v93_production_reference", "tables")
    pairs = pd.read_parquet(os.path.join(t, "pairs.parquet"))
    outcomes = pd.read_parquet(os.path.join(t, "outcomes.parquet"))
    readings = pd.read_parquet(os.path.join(t, "readings.parquet"))
    papers = pd.read_parquet(os.path.join(t, "papers.parquet"))

    def truthy(col):
        if col not in pairs.columns:
            return 0
        s = pairs[col].astype(str).str.strip().str.lower()
        return int(s.isin({"1", "true", "t", "yes", "y"}).sum())

    gpt = {
        "pairs_total": len(pairs),
        "pairs_excluded_by_the_corpus_itself": int(
            pairs["exclusion_reasons"].notna().sum()) if "exclusion_reasons" in pairs else None,
        "pairs_with_no_outcome_record": truthy("has_no_outcome_record"),
        "pairs_flagged_null_edit": truthy("null_edit"),
        "pairs_flagged_ambiguous": truthy("ambiguous"),
        "outcomes_total": len(outcomes),
        "outcomes_flagged_placeholder": int(
            outcomes["outcome_is_placeholder"].astype(str).str.strip().str.lower()
            .isin({"1", "true", "t", "yes", "y"}).sum())
        if "outcome_is_placeholder" in outcomes else None,
        "outcomes_kind_no_value_recorded": int(
            (outcomes["outcome_kind"] == "no_value_recorded").sum()),
        "readings_total": len(readings),
        "papers_total": len(papers),
        "readings_not_selected_as_primary": int(len(readings) - len(papers)),
        "papers_with_no_outcome_row_in_this_audit": int(
            len(set(papers["paper_id"]) - set(outcomes["paper_id"]))),
    }

    subs = [p for p in glob.glob(f"{CLAUDE_ROOT}/claude_*/answers/*.json")
            if not p.endswith(".meta.json")]
    unparseable, no_episodes, no_pairs, no_outcomes = [], 0, 0, 0
    n_pairs = n_out = 0
    docs = set()
    for p in subs:
        try:
            j = json.load(open(p))
        except Exception:
            unparseable.append(os.path.relpath(p, REPO))
            continue
        docs.add(os.path.basename(p)[:-5])
        eps = j.get("episodes") or []
        if not eps:
            no_episodes += 1
            continue
        pc = [x for e in eps for x in (e.get("pair_changes") or [])]
        if not pc:
            no_pairs += 1
        n_pairs += len(pc)
        oc = [o for x in pc for o in (x.get("outcomes") or [])]
        if not oc:
            no_outcomes += 1
        n_out += len(oc)
    task_docs = {os.path.basename(p)[:-5] for p in glob.glob(f"{CLAUDE_ROOT}/claude_*/tasks/*.json")}
    cla = {
        "submission_files": len(subs),
        "distinct_papers": len(docs),
        "unparseable_submissions": len(unparseable),
        "unparseable_list": unparseable[:20],
        "submissions_with_zero_episodes": no_episodes,
        "submissions_with_episodes_but_zero_pairs": no_pairs,
        "submissions_whose_pairs_carry_zero_outcomes": no_outcomes,
        "pair_changes_total": n_pairs,
        "outcome_rows_total": n_out,
        "papers_with_a_submission_but_no_task_packet": len(docs - task_docs),
    }
    return {"v9.3-GPT-3K": gpt, "v9.3-Claude-2K": cla}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "data", "v93_audit"))
    args = ap.parse_args()
    rng = random.Random(20261224)
    from run_author_stated_audit import load_claude2k, load_gpt3k

    controls = {}
    for cohort, rows in (("v9.3-GPT-3K", load_gpt3k()), ("v9.3-Claude-2K", load_claude2k())):
        controls[cohort] = {"C1_S1_decoy_label": c1_decoy_label(rows, rng)}
        print(cohort, controls[cohort], flush=True)
    controls["v9.3-Claude-2K"]["C3_S3_decoy_paper"] = c3_decoy_paper(rng)

    out = {
        "date": str(date.today()), "originals_modified": False,
        "negative_controls": controls,
        "exemption_census": exemption_census(),
        "note": (
            "The exemption census counts records the audit did NOT assess. It is "
            "reported so bucket (iv) is a measurement rather than an empty category. "
            "No author_stated row is exempted anywhere in this audit."
        ),
    }
    with open(os.path.join(args.out, "audit_controls_and_exemptions.json"), "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
