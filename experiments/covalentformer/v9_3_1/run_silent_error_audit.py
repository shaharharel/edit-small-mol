#!/usr/bin/env python3
"""Corpus-wide silent-error audit over v9.3-GPT-3K and v9.3-Claude-2K.

Read-only. Originals are never modified; derived values, flags and provenance
are written to separate artifacts.

Usage:
    PYTHONPATH=src python3 experiments/covalentformer/v9_3_1/run_silent_error_audit.py \
        --cohort both --out data/v93_audit
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import date

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))

from covalentformer_eval.audit.polarity import endpoint_polarity  # noqa: E402
from covalentformer_eval.audit.silent_errors import (  # noqa: E402
    Verdict,
    audit_direction,
    audit_objective_met,
)

CLAUDE_ROOT = "data/v93_claude_cohort/workspaces"


def _objective_text(obj):
    """The objective is a string in the 3K tables and a {text, quote} object in
    Claude submissions. Use the stated objective text only; the supporting quote
    is evidence, not the objective."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get("text")
    return str(obj)


def _row(cohort, paper_id, pair_key, endpoint_idx, endpoint, units,
         vb, va, rec_dir, rec_obj, desired, objective_text, n_obj_endpoints):
    d = audit_direction(vb, va, rec_dir, units=units)
    o = audit_objective_met(
        rec_obj,
        objective_text=_objective_text(objective_text),
        endpoint=endpoint,
        desired_direction=desired,
        direction=d,
        n_objective_endpoints=n_obj_endpoints,
    )
    return {
        "cohort": cohort,
        "paper_id": paper_id,
        "pair_key": pair_key,
        "outcome_index": endpoint_idx,
        "endpoint": endpoint,
        "units": units,
        # ---- originals, preserved verbatim
        "original": {
            "value_before": vb,
            "value_after": va,
            "observed_direction": rec_dir,
            "desired_direction": desired,
            "objective_met": rec_obj,
        },
        # ---- derived, kept separate from originals
        "derived": {
            "value_before_numeric": d.before.value if d.before else None,
            "value_after_numeric": d.after.value if d.after else None,
            "before_censor": d.before.censor if d.before else None,
            "after_censor": d.after.censor if d.after else None,
            "observed_direction": d.derived,
            "relative_change": d.relative_change,
            "endpoint_polarity": o.polarity,
            "objective_met": o.derived,
        },
        # ---- flags
        "flags": {
            "direction_verdict": d.verdict.value,
            "direction_reason": d.reason,
            "objective_verdict": o.verdict.value,
            "objective_reason": o.reason,
        },
    }


def audit_gpt3k(cohort_name="v9.3-GPT-3K"):
    from covalentformer_eval.adapters.v93_reference import V93Reference

    ref = V93Reference()
    outcomes = ref.outcomes
    pairs = ref.pairs.set_index("pair_uid", drop=False)

    # Objective text lives on the episode; fetch it if the adapter exposes it.
    episodes = getattr(ref, "episodes", None)
    obj_by_ep, nend_by_ep = {}, {}
    if episodes is not None and "episode_uid" in getattr(episodes, "columns", []):
        for r in episodes.itertuples():
            obj_by_ep[r.episode_uid] = getattr(r, "objective", None)
    # How many distinct endpoints the episode's own outcomes cover.
    for ep, grp in outcomes.groupby("episode_uid"):
        nend_by_ep[ep] = grp["endpoint"].nunique()

    rows = []
    for r in outcomes.itertuples():
        pk = getattr(r, "pair_uid", None)
        bl = al = None
        if pk in pairs.index:
            pr = pairs.loc[pk]
            bl, al = pr["before_label"], pr["after_label"]
        rec_obj = getattr(r, "objective_met", None)
        if isinstance(rec_obj, str):
            rec_obj = {"true": True, "false": False}.get(rec_obj.strip().lower())
        rows.append(
            _row(
                cohort_name, r.paper_id, pk, r.outcome_index, r.endpoint, r.units,
                r.value_before, r.value_after, r.observed_direction, rec_obj,
                r.desired_direction, obj_by_ep.get(getattr(r, "episode_uid", None)),
                nend_by_ep.get(getattr(r, "episode_uid", None), 1),
            )
        )
        rows[-1]["before_label"] = bl
        rows[-1]["after_label"] = al
        rows[-1]["episode_uid"] = getattr(r, "episode_uid", None)
    return rows


def audit_claude2k(cohort_name="v9.3-Claude-2K"):
    rows = []
    subs = [
        p for p in glob.glob(f"{CLAUDE_ROOT}/claude_*/answers/*.json")
        if not p.endswith(".meta.json")
    ]
    for path in sorted(subs):
        ws = path.split("/")[-3]
        doc = os.path.basename(path)[:-5]
        try:
            j = json.load(open(path))
        except Exception:
            continue
        for ep in j.get("episodes") or []:
            obj = ep.get("objective")
            pcs = ep.get("pair_changes") or []
            n_end = len({
                o.get("endpoint")
                for p in pcs for o in (p.get("outcomes") or []) if o.get("endpoint")
            })
            for pi, p in enumerate(pcs):
                for oi, o in enumerate(p.get("outcomes") or []):
                    rec_obj = o.get("objective_met")
                    row = _row(
                        cohort_name, doc,
                        f"{ep.get('episode_id')}|{p.get('before')}>{p.get('after')}|{pi}",
                        oi, o.get("endpoint"), o.get("units"),
                        o.get("value_before"), o.get("value_after"),
                        o.get("observed_direction"), rec_obj,
                        o.get("desired_direction"), obj, max(n_end, 1),
                    )
                    row["before_label"] = p.get("before")
                    row["after_label"] = p.get("after")
                    row["episode_uid"] = ep.get("episode_id")
                    row["workspace"] = ws
                    rows.append(row)
    return rows


def summarise(rows):
    by = defaultdict(lambda: {"direction": Counter(), "objective": Counter(),
                              "dir_reasons": Counter(), "obj_reasons": Counter(),
                              "contradicted_pairs": set(), "pairs": set(),
                              "contradicted_papers": set(), "papers": set(),
                              "obj_contradicted_pairs": set()})
    for r in rows:
        s = by[r["cohort"]]
        dv, ov = r["flags"]["direction_verdict"], r["flags"]["objective_verdict"]
        s["direction"][dv] += 1
        s["objective"][ov] += 1
        s["pairs"].add((r["paper_id"], r["pair_key"]))
        s["papers"].add(r["paper_id"])
        if dv == Verdict.INDETERMINATE.value:
            s["dir_reasons"][r["flags"]["direction_reason"].split(":")[0]] += 1
        if ov == Verdict.INDETERMINATE.value:
            s["obj_reasons"][r["flags"]["objective_reason"]] += 1
        if dv == Verdict.CONTRADICTS.value:
            s["contradicted_pairs"].add((r["paper_id"], r["pair_key"]))
            s["contradicted_papers"].add(r["paper_id"])
        if ov == Verdict.CONTRADICTS.value:
            s["obj_contradicted_pairs"].add((r["paper_id"], r["pair_key"]))

    out = {}
    for c, s in by.items():
        n = sum(s["direction"].values())
        assessed_d = s["direction"][Verdict.AGREES.value] + s["direction"][Verdict.CONTRADICTS.value]
        assessed_o = s["objective"][Verdict.AGREES.value] + s["objective"][Verdict.CONTRADICTS.value]
        out[c] = {
            "outcome_records": n,
            "pairs": len(s["pairs"]),
            "papers": len(s["papers"]),
            "direction": {
                "assessable": assessed_d,
                "agrees": s["direction"][Verdict.AGREES.value],
                "contradicts": s["direction"][Verdict.CONTRADICTS.value],
                "indeterminate": s["direction"][Verdict.INDETERMINATE.value],
                "error_rate_of_assessable": (
                    s["direction"][Verdict.CONTRADICTS.value] / assessed_d if assessed_d else None
                ),
                "affected_pairs": len(s["contradicted_pairs"]),
                "affected_papers": len(s["contradicted_papers"]),
                "indeterminate_reasons": dict(s["dir_reasons"].most_common(12)),
            },
            "objective_met": {
                "assessable": assessed_o,
                "agrees": s["objective"][Verdict.AGREES.value],
                "contradicts": s["objective"][Verdict.CONTRADICTS.value],
                "indeterminate": s["objective"][Verdict.INDETERMINATE.value],
                "error_rate_of_assessable": (
                    s["objective"][Verdict.CONTRADICTS.value] / assessed_o if assessed_o else None
                ),
                "affected_pairs": len(s["obj_contradicted_pairs"]),
                "indeterminate_reasons": dict(s["obj_reasons"].most_common(12)),
            },
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", choices=["gpt3k", "claude2k", "both"], default="both")
    ap.add_argument("--out", default="data/v93_audit")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = []
    if args.cohort in ("gpt3k", "both"):
        rows += audit_gpt3k()
        print(f"  GPT-3K rows: {len(rows)}", flush=True)
    if args.cohort in ("claude2k", "both"):
        before = len(rows)
        rows += audit_claude2k()
        print(f"  Claude-2K rows: {len(rows) - before}", flush=True)

    with open(os.path.join(args.out, "silent_error_records.jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=str) + "\n")

    summary = {
        "date": str(date.today()),
        "method": (
            "Read-only recomputation. Numerical direction is recomputed from the "
            "recorded values; biological desirability is a separate axis derived "
            "from endpoint polarity. objective_met is recomputed only where the "
            "objective and endpoint establish an unambiguous decision; thresholds, "
            "maintenance objectives, multiple objectives, uncertainty and unknown "
            "polarity are marked indeterminate rather than decided. Parent "
            "association is NOT adjudicated here: arithmetic cannot establish it."
        ),
        "originals_modified": False,
        "cohorts": summarise(rows),
    }
    with open(os.path.join(args.out, "silent_error_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary["cohorts"], indent=2))


if __name__ == "__main__":
    main()
