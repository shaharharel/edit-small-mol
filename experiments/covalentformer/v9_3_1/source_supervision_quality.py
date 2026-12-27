#!/usr/bin/env python3
"""Templated language, non-actionable targets, and monitor-vs-training template overlap.

Three measurements on the SOURCE SUPERVISION, for the premature-convergence diagnosis. The
classifier and the near-duplicate sweep are IMPORTED, never reimplemented, so these sit on the same
instruments as the generated-side figures and a difference is a difference in the data.

EVERY EMPTINESS RATE HERE IS AN UPPER BOUND. The edit-verb lexicon omits vary, fill, constrain, use,
select and rigidify, and `substituents` does not match where `substitutions` does. That inflates the
level for the human reference and the model alike -- which is why it cannot explain a model-versus-
human DIFFERENCE, and equally why it does not disqualify the absolute level as a corpus property.

PAIRWISE JACCARD IS RUN OVER DISTINCT TEXTS, NOT ROWS. 9,271 rows give 43M pairs, and a row-level
sweep would additionally weight each text by how many pairs carry it -- the same amplification that
made a per-attempt reasoning distribution a function of products per plan.
"""
import argparse
import collections
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_rs = _load("reasoning_specificity", "reasoning_specificity.py")
_ssc = _load("structural_strategy_check", "structural_strategy_check.py")


def rows_of(path):
    out = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def distinct_units(rows, field):
    """-> (units, paper_of). One entry per DISTINCT normalised text, keyed by first occurrence."""
    seen, units, paper_of = {}, [], {}
    for r in rows:
        t = (r.get(field) or "").strip()
        if not t:
            continue
        norm = " ".join(t.lower().split())
        if norm in seen:
            continue
        key = f"u{len(units):05d}"
        seen[norm] = key
        units.append((key, t))
        paper_of[key] = r.get("paper_id")
    return units, paper_of, seen


def actionability(rows, field):
    """Non-actionable markers on the TARGETS themselves, using the same marker set."""
    tally = collections.Counter()
    n = 0
    for r in rows:
        t = (r.get(field) or "").strip()
        if not t:
            continue
        n += 1
        found, blockers = _ssc.claims_in(t)
        if found:
            tally["carries_a_structurally_decidable_claim"] += 1
        for b in blockers:
            tally[f"marker:{b}"] += 1
        if not found and not blockers:
            tally["neither_a_claim_nor_a_known_marker"] += 1
    return {"n_texts": n, "counts": dict(tally.most_common()),
            "pct": {k: round(100.0 * v / n, 1) for k, v in tally.items()} if n else {}}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--monitor", required=True)
    ap.add_argument("--field", default="hypothesis", choices=("hypothesis", "strategy"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tr, mo = rows_of(a.train), rows_of(a.monitor)
    if not tr or not mo:
        print("REFUSED: an empty input would make every overlap figure a clean zero.",
              file=sys.stderr)
        return 3

    units, paper_of, tr_seen = distinct_units(tr, a.field)
    sweep = _rs.near_duplicate_sweep(units, paper_of)
    banded = _rs.length_matched_overlap(units, paper_of)
    act = actionability(tr, a.field)

    # ---- the monitor question: are the monitor's targets variants of training targets?
    mo_units, mo_paper, mo_seen = distinct_units(mo, a.field)
    exact = sum(1 for norm in mo_seen if norm in tr_seen)
    tr_tok = {k: set(_rs.TOKEN_RE.findall(t.lower())) for k, t in units}
    near = 0
    best = []
    for k, t in mo_units:
        s = set(_rs.TOKEN_RE.findall(t.lower()))
        if not s:
            continue
        b = max((len(s & v) / len(s | v) for v in tr_tok.values() if v), default=0.0)
        best.append(b)
        if b >= 0.5:
            near += 1
    rows_per_paper = collections.Counter(r.get("paper_id") for r in mo)
    mo_text_rows = collections.Counter(
        " ".join((r.get(a.field) or "").lower().split()) for r in mo if r.get(a.field))

    out = {
        "field": a.field,
        "lexicon_bound": ("UPPER BOUND on emptiness: EDIT_VERB omits vary/fill/constrain/use/"
                          "select/rigidify, and 'substituents' does not match where 'substitutions' "
                          "does. Inflates the level for human and model alike."),
        "unit": "one entry per DISTINCT normalised text, not per row",
        "token_policy": _rs.TOKEN_POLICY,
        "training": {
            "n_rows": len(tr), "n_distinct_texts": len(units),
            "n_papers": len({p for p in paper_of.values() if p}),
            "near_duplicate_sweep": sweep,
            "positive_control_passes": all(
                sweep["same_paper_null"][q] > sweep["cross_paper"][q]
                for q in ("median", "p90", "p99")),
            "length_matched": banded,
            "length_band_provenance": _rs.LENGTH_BAND_PROVENANCE,
            "actionability": act,
        },
        "monitor": {
            "n_rows": len(mo), "n_distinct_texts": len(mo_units),
            "n_papers": len({r.get("paper_id") for r in mo}),
            "max_rows_from_one_paper": rows_per_paper.most_common(1)[0] if rows_per_paper else None,
            "max_rows_sharing_one_text": mo_text_rows.most_common(1)[0][1] if mo_text_rows else None,
            "actionability": actionability(mo, a.field),
        },
        "monitor_vs_training": {
            "monitor_texts_EXACTLY_in_training": exact,
            "monitor_texts_with_a_training_near_duplicate_at_0.5": near,
            "median_best_jaccard_to_any_training_text": (
                sorted(best)[len(best) // 2] if best else None),
            "why_this_matters": (
                "a model fitting targets it has seen VARIANTS of is a different finding from one "
                "memorising a corpus. Exact overlap would make the monitor partly a training "
                "measurement; high near-duplicate overlap with zero exact matches is the "
                "templated-language case."),
        },
    }
    print(f"SOURCE SUPERVISION QUALITY -- field={a.field}")
    t = out["training"]
    print(f"  training  {t['n_rows']} rows -> {t['n_distinct_texts']} distinct texts over "
          f"{t['n_papers']} papers")
    # The null key is `same_paper_null`, NOT `same_paper`. Reading the latter returned None for
    # every quantile and printed a positive control with no pairs -- the eleventh instance of this
    # trap here, and the second today on THIS key, which was already recorded. The artifact itself
    # was always correct; only the summary line was wrong, which is the more dangerous half, since
    # the summary is what gets read.
    cp = sweep["cross_paper"]
    sp = sweep["same_paper_null"]
    print(f"    cross-paper Jaccard median {cp['median']:.4f}  p90 {cp['p90']:.4f}  "
          f"p99 {cp['p99']:.4f}  n_pairs {cp['n_pairs']}")
    ctrl = all(sp[q] > cp[q] for q in ("median", "p90", "p99"))
    print(f"    same-paper  Jaccard median {sp['median']:.4f}  p90 {sp['p90']:.4f}  "
          f"p99 {sp['p99']:.4f}  n_pairs {sp['n_pairs']}")
    tail = ("" if ctrl else
            " -- the measure has NO resolution and the cross-paper figure is uninterpretable")
    print(f"    POSITIVE CONTROL {'PASSES' if ctrl else 'FAILS'}: same-paper "
          f"{'exceeds' if ctrl else 'does NOT exceed'} cross-paper at every quantile{tail}")
    thr = sweep["at_or_above_threshold"]
    print(f"    at Jaccard >= 0.5: cross-paper {thr['0.5']['cross_paper']} of {cp['n_pairs']} | "
          f"same-paper {thr['0.5']['same_paper']} of {sp['n_pairs']}")
    print(f"    non-actionable markers: " + ", ".join(
        f"{k.split(':')[1]} {v}%" for k, v in t["actionability"]["pct"].items()
        if k.startswith("marker:")))
    print(f"    carries a decidable claim: "
          f"{t['actionability']['pct'].get('carries_a_structurally_decidable_claim')}%")
    m = out["monitor"]
    print(f"  monitor   {m['n_rows']} rows -> {m['n_distinct_texts']} distinct texts over "
          f"{m['n_papers']} papers; worst paper {m['max_rows_from_one_paper']}; "
          f"one text on up to {m['max_rows_sharing_one_text']} rows")
    mv = out["monitor_vs_training"]
    print(f"  MONITOR vs TRAINING: exact {mv['monitor_texts_EXACTLY_in_training']} | "
          f"near-dup>=0.5 {mv['monitor_texts_with_a_training_near_duplicate_at_0.5']} | "
          f"median best Jaccard {mv['median_best_jaccard_to_any_training_text']}")
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    print(f"  wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
