#!/usr/bin/env python
"""Flatten the E2Dev `cli infer` query panels into the baselines-runner shape.

WHY THIS EXISTS. Two panel SHAPES are in circulation for the same queries and they are not
interchangeable:

    cli infer        a bare LIST of {"join_keys": {"query_id": ...},
                                     "inputs": {"parent_smiles": ..., "objective": ...}}
    baselines runner a DICT {"queries": [{"query_id":..., "parent_smiles":..., "objective":...}]}

`run_end_to_end_drugassist.py: op_generate` does `payload["queries"]` unconditionally, so the
nested list raises TypeError there; and reading `q.get("objective")` at the ROW level of the
nested shape returns None for every row while all 32 of 32 carry one inside `inputs`. That second
failure is the one that matters, because it is SILENT: it reports a panel with no objectives,
which under --mode B reads as a legitimate refusal and under --mode A would quietly produce a
goal-blind stream under a goal-conditioned arm's name. The keys were printed beside the zero,
which is the only reason it was caught.

WHAT IT GUARANTEES, and each is asserted rather than assumed:
  - every source record contributes exactly one output row (no drop, no duplicate);
  - query_id, parent_smiles and objective round-trip BYTE-IDENTICAL, compared per id;
  - every output row carries a non-empty objective and parent_smiles, or the whole run REFUSES.

It REFUSES rather than writing a short or empty panel: a partial panel is the failure mode that
looks like a successful smaller experiment.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys


def _sha(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def flatten(paths: list[str]) -> tuple[list[dict], list[dict]]:
    """Return (rows, per_source_report). Raises on any structural surprise."""
    rows: list[dict] = []
    report: list[dict] = []
    for p in paths:
        with open(p) as fh:
            d = json.load(fh)
        recs = d["queries"] if isinstance(d, dict) and "queries" in d else d
        if not isinstance(recs, list):
            raise SystemExit(f"REFUSING: {p} is neither a list nor a dict carrying 'queries'")
        n_before = len(rows)
        for r in recs:
            if not isinstance(r, dict) or "join_keys" not in r or "inputs" not in r:
                raise SystemExit(
                    f"REFUSING: {p} holds a record without join_keys/inputs; keys={sorted(r) if isinstance(r, dict) else type(r).__name__}")
            jk, inp = r["join_keys"], r["inputs"]
            rows.append({"query_id": jk["query_id"],
                         "parent_smiles": inp["parent_smiles"],
                         "objective": inp["objective"]})
        report.append({"path": p, "sha256": _sha(p), "records": len(rows) - n_before})
    return rows, report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True,
                    help="the cli-infer shard panels, in shard order")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0,
                    help="keep only the first N rows (for a smoke panel); 0 keeps all")
    ap.add_argument("--expect", type=int, default=0,
                    help="required row count BEFORE --limit; 0 skips the check. Supply it: a "
                         "short panel is the failure that looks like a smaller experiment.")
    a = ap.parse_args()

    missing = [p for p in a.inputs if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"REFUSING: {len(missing)} input panel(s) absent, first: {missing[0]}")

    rows, report = flatten(a.inputs)
    for r in report:
        print(f"  {os.path.basename(r['path']):34s} records={r['records']:4d}  sha256={r['sha256'][:16]}")

    ids = [r["query_id"] for r in rows]
    dups = sorted({i for i in ids if ids.count(i) > 1})
    if dups:
        raise SystemExit(f"REFUSING: {len(dups)} duplicated query_id(s), first: {dups[0]}")
    print(f"  total rows: {len(rows)}  distinct query_id: {len(set(ids))}  duplicated: 0")

    if a.expect and len(rows) != a.expect:
        raise SystemExit(f"REFUSING: expected {a.expect} rows before --limit, found {len(rows)}")

    # Round-trip the three fields per id against the sources, so "flattened" is MEASURED and not
    # claimed. A conversion that silently dropped a field would otherwise look like a clean run.
    src: dict[str, tuple[str, str]] = {}
    for p in a.inputs:
        with open(p) as fh:
            d = json.load(fh)
        for r in (d["queries"] if isinstance(d, dict) and "queries" in d else d):
            src[r["join_keys"]["query_id"]] = (r["inputs"]["parent_smiles"], r["inputs"]["objective"])
    bad = [r["query_id"] for r in rows
           if src.get(r["query_id"]) != (r["parent_smiles"], r["objective"])]
    if bad:
        raise SystemExit(f"REFUSING: {len(bad)} row(s) do not round-trip, first: {bad[0]}")
    print(f"  round-trip (query_id, parent_smiles, objective): {len(rows)} of {len(rows)} identical")

    no_obj = [r["query_id"] for r in rows if not str(r.get("objective") or "").strip()]
    no_par = [r["query_id"] for r in rows if not str(r.get("parent_smiles") or "").strip()]
    print(f"  rows with a non-empty objective: {len(rows) - len(no_obj)} of {len(rows)}")
    print(f"  rows with a non-empty parent   : {len(rows) - len(no_par)} of {len(rows)}")
    if no_obj or no_par:
        raise SystemExit(
            f"REFUSING: {len(no_obj)} row(s) carry no objective and {len(no_par)} no parent. A "
            "goal-conditioned arm cannot run Mode B on these, and Mode A would make it goal-blind.")

    kept = rows[:a.limit] if a.limit else rows
    payload = {
        "queries": kept,
        "source_manifest": "E2Dev cli-infer panels flattened by "
                           "scripts/ops/flatten_e2dev_panel_for_lm_runner.py",
        "source_manifest_sha256": hashlib.sha256(
            "".join(r["sha256"] for r in report).encode()).hexdigest(),
        "source_panels": report,
        "limit_applied": a.limit or None,
        "rows_before_limit": len(rows),
    }
    with open(a.out, "w") as fh:
        json.dump(payload, fh, indent=1)
    print(f"  wrote {a.out}  queries={len(kept)}"
          f"{' (LIMITED from %d)' % len(rows) if a.limit else ''}")
    print(f"  out sha256: {_sha(a.out)[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
