"""Training-dynamics decomposition for the E1 arms (investigation item A).

WHAT THIS ANSWERS, AND WHAT IT CANNOT
-------------------------------------
Answers, from `train_log.jsonl` alone: the resolved field weights, the aggregation formula,
the per-field TRAINING loss series, and how much of the loss reduction to each arm's selected
checkpoint is formatting rather than content.

Does NOT answer: the same decomposition for VALIDATION. `early_stopping.json` history entries
carry `value` and a `detail` block, and that detail holds NO per-field losses -- the monitor
recorded only the aggregate. The validation decomposition therefore cannot be reconstructed
from existing artifacts at all; it requires re-running evaluation at each snapshot. Reporting
a training decomposition as though it were the validation one would be exactly the
substitution this project keeps catching, so this script refuses to do it and says so.

THE FINDING
-----------
`loss` is the UNWEIGHTED MEAN of `field_losses`, verified on every logged row of all four
arms: 0 of 405 rows deviate, worst absolute deviation 9.93e-08 (float accumulation).

    trainer.py:56   structure_weight: float = 1.0      <- the default, never overridden
    trainer.py:64   w = {k: 1.0 for k in outs}
    trainer.py:65   w[STRUCTURE_FIELD] = structure_weight

So the structural-formatting pseudo-field is one term in that mean, and its SHARE OF THE
WEIGHT is set by how many content fields the task has, not by how much signal it carries:

    M1    ('product',)                            -> structure is 1/2 = 50% of the loss
    M3-M  ('product',)                            -> 50%
    M3-R  ('hypothesis','strategy')               -> 33%
    M2    ('hypothesis','strategy','product')     -> 25%

At M1 step 10 the structure field is 2.21% of the SUM of field losses and 50% of the WEIGHT:
product 0.4115, _structure 0.0093, mean 0.2104 -- the logged value exactly.

Consequence, measured step 0 -> selected checkpoint:

    M1    _structure 1.6941 -> 0.0110   91.7% of the total drop
    M3-M  _structure 0.5004 -> 0.0081   81.0%
    M2    hypothesis+strategy           86.7%  (_structure only 9.7%)
    M3-R  hypothesis+strategy           96.6%  (_structure only 3.3%)

For the two product-only arms the selected checkpoint is chosen overwhelmingly on a field
that falls to ~0.01 and then cannot improve. This is NOT a uniform defect: the two
reasoning-bearing arms are genuinely learning content. And in every arm the product field
barely moves (0.41->0.26, 0.39->0.28, 0.39->0.28), which is the finding that does not depend
on the weighting at all.

NOT A RETROSPECTIVE CHANGE. This reads committed artifacts and writes a report. It does not
touch a run, a checkpoint or a config.
"""
from __future__ import annotations
import argparse, json, os
from typing import Dict, List

SELECTED = {"m1": 27, "m2": 54, "m3r": 54, "m3m": 54}


def _rows(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def check_aggregation(rows: List[dict]) -> dict:
    """Is `loss` the unweighted mean of `field_losses`? Returns counts, never a bare verdict."""
    bad, worst = 0, 0.0
    for r in rows:
        fl = r.get("field_losses") or {}
        if not fl:
            continue
        mean = sum(fl.values()) / len(fl)
        d = abs(mean - r["loss"])
        worst = max(worst, d)
        if d > 1e-6 * max(1.0, abs(r["loss"])):
            bad += 1
    return {"rows": len(rows), "deviating": bad, "worst_abs_deviation": worst}


def decompose(rows: List[dict], selected_step: int) -> dict:
    """Per-field contribution to the loss drop from the first logged step to `selected_step`.

    Each field's contribution is its own drop divided by the number of fields, because that is
    the weight the aggregation actually gives it. Shares are of the TOTAL drop and are signed:
    a field that got WORSE contributes negatively and must not be reported as a small positive.
    """
    by = {r["step"]: r for r in rows if r.get("field_losses")}
    if not by:
        return {"unavailable_because": "no row carries field_losses"}
    s0 = min(by)
    cand = [k for k in by if k <= selected_step]
    sb = max(cand) if cand else s0
    f0, fb = by[s0]["field_losses"], by[sb]["field_losses"]
    n = len(f0)
    drops = {k: (f0[k] - fb.get(k, f0[k])) / n for k in f0}
    total = sum(drops.values())
    out = {"first_step": s0, "compared_at_step": sb, "requested_step": selected_step,
           "n_fields": n, "structure_weight_share_pct": 100.0 / n, "total_drop": total,
           "fields": {}}
    if sb != selected_step:
        out["note"] = (f"step {selected_step} is not in the log; used {sb}. The gap matters: "
                       "an eval point may not have been reached.")
    for k, v in drops.items():
        out["fields"][k] = {
            "from": f0[k], "to": fb.get(k), "weighted_contribution": v,
            "share_of_drop_pct": (100.0 * v / total) if total else None,
        }
    return out


def validation_decomposition(es_path: str) -> dict:
    """Deliberately returns what is ABSENT. See the module docstring."""
    d = json.load(open(es_path, encoding="utf-8"))
    hist = d.get("history") or []
    has = any((e.get("detail") or {}).get("field_losses") for e in hist)
    return {
        "history_entries": len(hist),
        "per_field_validation_available": has,
        "monitor_values": [e.get("value") for e in hist],
        "absent_because": None if has else (
            "early_stopping.json history carries an aggregate `value` and a `detail` block "
            "with NO field_losses. The validation loss was never recorded per field, so this "
            "decomposition cannot be reconstructed from artifacts and needs re-evaluation at "
            "each snapshot on a GPU. This is an ABSENCE, not a zero."),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs-dir", required=True,
                    help="directory holding <arm>.train_log.jsonl and <arm>.early_stopping.json")
    ap.add_argument("--arms", default="m1,m2,m3r,m3m")
    ap.add_argument("--out", default=None, help="write the report as JSON here")
    a = ap.parse_args()

    report: Dict[str, dict] = {}
    for arm in [x.strip() for x in a.arms.split(",") if x.strip()]:
        tl = os.path.join(a.logs_dir, f"{arm}.train_log.jsonl")
        es = os.path.join(a.logs_dir, f"{arm}.early_stopping.json")
        if not os.path.exists(tl):
            report[arm] = {"absent_because": f"{tl} not present"}
            print(f"  {arm}: SKIPPED -- {tl} not present")
            continue
        rows = _rows(tl)
        agg = check_aggregation(rows)
        dec = decompose(rows, SELECTED.get(arm, 54))
        val = validation_decomposition(es) if os.path.exists(es) else {
            "absent_because": f"{es} not present"}
        report[arm] = {"aggregation": agg, "training_decomposition": dec,
                       "validation_decomposition": val}

        print(f"  === {arm} ===")
        print(f"    aggregation: {agg['deviating']} of {agg['rows']} rows deviate from the "
              f"unweighted mean (worst {agg['worst_abs_deviation']:.2e})")
        if "fields" in dec:
            print(f"    structure carries {dec['structure_weight_share_pct']:.0f}% of the weight "
                  f"({dec['n_fields']} fields); total drop {dec['total_drop']:+.4f}")
            for k, v in sorted(dec["fields"].items(),
                               key=lambda t: -abs(t[1]["weighted_contribution"])):
                sh = v["share_of_drop_pct"]
                print(f"      {k:12s} {v['from']:7.4f} -> {str(round(v['to'],4)):>7s}  "
                      f"{v['weighted_contribution']:+.4f}  "
                      f"{'n/a' if sh is None else format(sh,'5.1f')+'%'}")
        if not val.get("per_field_validation_available"):
            print(f"    validation per-field: NOT AVAILABLE -- {val.get('absent_because','')[:88]}...")

    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, sort_keys=True)
        print(f"  wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
