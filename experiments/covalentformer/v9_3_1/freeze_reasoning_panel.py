#!/usr/bin/env python3
"""Freeze 100 stratified E2Dev queries for REASONING assessment, before any arm is scored.

WHY FREEZE NOW, WITH ARMS MISSING. Of the three reasoning-bearing arms named for this assessment
(M2, M3, M0-HSY), only M3 has an E2Dev stream on disk today; M2 and M0-HSY are mid-campaign. That
is the strongest available reason to fix the panel NOW: the selection is then provably independent
of two arms' results because those results did not exist when it was made. The pinned input hashes
below are what makes that claim checkable rather than asserted.

WHAT THE RULE IS STRATIFIED ON, AND WHAT IT IS DELIBERATELY NOT.

  STRATIFIED ON  exposure stratum x objective-category count -- 3 x 3 = 9 cells.
    Exposure, because reference-level corpus exposure is this campaign's central correction: an
    exposed reference is MMP-like BY CONSTRUCTION (literature scaffold retention 0.756 exposed
    against 0.301 unexposed), so a reasoning panel accidentally loaded with exposed queries is
    unreadable against mol2mol. Objective-category count rather than category identity, because
    the categories are MULTI-LABEL (370 labels + 84 uncategorised over 353 queries) and any
    single-category key needs an arbitrary tie-break that silently biases coverage. Count is
    well defined without one. Per-category coverage is REPORTED as a check, not enforced as a
    constraint.

  NOT STRATIFIED ON  anything derived from any arm's output -- hit, recall, validity, parse
    status, closure. Stratifying on hit is selecting on the outcome. This is enforced
    STRUCTURALLY, not by discipline: `build()` takes the panel and the exposure artifact and has
    no parameter through which a generation stream could be passed, and `assert_no_arm_inputs`
    refuses any path that resolves inside a known generation directory.

  NOT STRATIFIED ON  reasoning availability. All 381 E2Dev queries carry BOTH a ground-truth
    hypothesis and a strategy (recomputed, 381/381, not read off a flag) because the panel build
    gates on it. A stratum with one level is not a stratum.

THE 28 PEPTIDE-SCOPE QUERIES ARE EXCLUDED, and this is a scope decision rather than a cleanup.
`actual strategy implementation` is one of the six requested metrics and it reads the PRODUCT; at
a 192-token budget a peptide-scale product cannot be emitted at all, so those queries would fail
that metric for a budget reason wearing a reasoning reason's clothes. The exclusion is safe in the
one direction that matters: across the full panel it removed every denominator and NO numerator --
not one arm recovered a reference on any of the 28. Pool = 353.

POLICIES, travelling with every number this panel ever produces:
  fingerprint  Morgan radius 2 / 2048 bits / chirality ON   (similarity only, never scaffolds)
  scaffold     Bemis-Murcko via MolToSmiles, stereochemistry PRESERVED
  parse policy NOT fixed here -- it is a property of each SCORING run and must be named there.
  objective categories  the regexes of objective_conditioning.py, REUSED VERBATIM and hash-pinned,
                        never redefined: a second definition of a category boundary is a second
                        free parameter.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import sys

#: Declared BEFORE any selection. Changing it changes the panel and must be a new version.
REASONING_PANEL_SEED = 20261227
N_PANEL = 100

#: Pinned inputs. A hash mismatch REFUSES rather than silently freezing a different panel.
PINNED = {
    "panel": ("data/e2dev_panel/E2Dev_scoring_smallmol_only.json",
              "2082479f86a8a179a04a38d371023ba4880794ac3e3346bdeecc82b14c86e1b9"),
    "exposure": ("data/baselines/E2DEV_EXPOSURE_REFERENCE_LEVEL.json",
                 "19fa1e77554d15f5f13ba01d8b4aa97e21981b2655320cc1ae437f4280591e60"),
    "categories_source": ("experiments/covalentformer/v9_3_1/objective_conditioning.py",
                          "a331d957e191254dc3d8b5df2140d9e4b72d334f6ebc7c4b0ec0f0aac661a119"),
}

#: Verbatim from objective_conditioning.py (hash-pinned above). Not re-authored.
CATEGORIES = {
    "potency":     r"potenc|affinit|inhibitor|ic50|ki\b|binding|more active|inhibitory",
    "selectivity": r"selectiv|off-target|subtype|isoform|specificity",
    "adme_pk":     r"half-life|clearance|microsom|metabolic|stability|bioavail|exposure|"
                   r"pharmacokinet|\bpk\b|hepatic|cyp",
    "safety_tox":  r"herg|toxic|liabilit|reactive|mutagen|genotox|cardiotox|safety",
    "physchem":    r"solubil|lipophil|logp|logd|permeab|polar surface",
    "synthesis":   r"synthes|synthetic|simplif|scalab|route",
}

FP_POLICY = "Morgan radius 2 / 2048 bits / chirality ON"
SCAFFOLD_POLICY = "Bemis-Murcko via MolToSmiles, stereochemistry PRESERVED"

#: Directories holding generated output. A path under any of these must never be a build input.
ARM_OUTPUT_MARKERS = ("baselines/e1dev_", "baselines/e2dev_", "baselines/_incoming",
                      "covf_v93_runs", "/shards/", "predictions", "PANEL_M", "infer_M")


class FreezeError(RuntimeError):
    pass


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_no_arm_inputs(paths) -> None:
    """Refuse any input that looks like an arm's generated output.

    Structural guard for 'not stratified on the outcome'. A reasoning panel selected with a
    generation stream in scope cannot be shown to be outcome-independent afterwards.
    """
    bad = [p for p in paths if any(m in p for m in ARM_OUTPUT_MARKERS)]
    if bad:
        raise FreezeError(
            "an arm output path was passed as a panel input, which would make the selection "
            "outcome-dependent: " + ", ".join(sorted(bad)))


def verify_pins(root: str) -> dict:
    got = {}
    for name, (rel, want) in PINNED.items():
        path = os.path.join(root, rel)
        if not os.path.exists(path):
            raise FreezeError(f"pinned input ABSENT, cannot freeze: {rel}")
        have = sha256_file(path)
        if have != want:
            raise FreezeError(
                f"pinned input CHANGED: {rel}\n  expected {want}\n  found    {have}\n"
                "Freezing against a different file would silently produce a different panel.")
        got[name] = have
    return got


def categories_of(objective: str):
    return sorted(k for k, rx in CATEGORIES.items() if re.search(rx, objective or "", re.I))


def exposure_stratum(entry) -> str:
    refs = entry["references"]
    n_exp = sum(1 for r in refs if r["exposed"])
    n_unexp = len(refs) - n_exp
    if n_exp and not n_unexp:
        return "exposed_only"
    if n_exp and n_unexp:
        return "mixed"
    return "unexposed_only"


def cell_of(query_id, panel, exposure) -> tuple:
    ncat = len(categories_of(panel[query_id].get("objective") or ""))
    bucket = "0" if ncat == 0 else ("1" if ncat == 1 else "2+")
    return (exposure_stratum(exposure[query_id]), bucket)


def _rank(query_id: str) -> str:
    """Deterministic, seed-dependent, content-independent ordering key."""
    return hashlib.sha256(f"{REASONING_PANEL_SEED}|{query_id}".encode()).hexdigest()


def largest_remainder(cells: dict, total: int) -> dict:
    """Proportional allocation with a floor of 1 per non-empty cell."""
    pool = sum(len(v) for v in cells.values())
    if total > pool:
        raise FreezeError(f"cannot select {total} from a pool of {pool}")
    exact = {k: len(v) * total / pool for k, v in cells.items()}
    alloc = {k: max(1, int(exact[k])) for k in cells}
    # Trim or grow to hit `total` exactly, by largest fractional remainder.
    order = sorted(cells, key=lambda k: (-(exact[k] - int(exact[k])), k))
    while sum(alloc.values()) < total:
        for k in order:
            if sum(alloc.values()) >= total:
                break
            if alloc[k] < len(cells[k]):
                alloc[k] += 1
    while sum(alloc.values()) > total:
        for k in sorted(cells, key=lambda k: (exact[k] - int(exact[k]), k)):
            if sum(alloc.values()) <= total:
                break
            if alloc[k] > 1:
                alloc[k] -= 1
    for k in alloc:
        if alloc[k] > len(cells[k]):
            raise FreezeError(f"allocation {alloc[k]} exceeds cell {k} size {len(cells[k])}")
    return alloc


def build(root: str) -> dict:
    panel_rel, _ = PINNED["panel"]
    exp_rel, _ = PINNED["exposure"]
    assert_no_arm_inputs([panel_rel, exp_rel, PINNED["categories_source"][0]])
    hashes = verify_pins(root)

    panel = json.load(open(os.path.join(root, panel_rel)))
    exposure = json.load(open(os.path.join(root, exp_rel)))["per_query"]

    missing = [q for q in panel if q not in exposure]
    if missing:
        raise FreezeError(f"{len(missing)} panel queries carry no exposure entry, e.g. {missing[:3]}")

    # Ground truth reasoning must be present, RECOMPUTED from the text rather than read off a flag.
    no_reasoning = []
    for q, v in panel.items():
        r = v.get("reasoning") or {}
        if not (r.get("hypothesis") or "").strip() or not (r.get("strategy") or "").strip():
            no_reasoning.append(q)
    if no_reasoning:
        raise FreezeError(
            f"{len(no_reasoning)} of {len(panel)} pool queries lack a ground-truth hypothesis or "
            f"strategy; a reasoning panel cannot be frozen over them: {no_reasoning[:3]}")

    cells = collections.defaultdict(list)
    for q in panel:
        cells[cell_of(q, panel, exposure)].append(q)
    cells = {k: sorted(v) for k, v in cells.items()}

    alloc = largest_remainder(cells, N_PANEL)
    chosen = []
    for k in sorted(cells):
        chosen.extend(sorted(cells[k], key=_rank)[:alloc[k]])
    chosen = sorted(chosen)
    if len(chosen) != N_PANEL or len(set(chosen)) != N_PANEL:
        raise FreezeError(f"selected {len(chosen)} ({len(set(chosen))} distinct), expected {N_PANEL}")

    cat_cov = collections.Counter()
    papers = collections.Counter()
    for q in chosen:
        cs = categories_of(panel[q].get("objective") or "")
        if not cs:
            cat_cov["uncategorised"] += 1
        for c in cs:
            cat_cov[c] += 1
        papers[panel[q].get("paper_id")] += 1

    pool_cat = collections.Counter()
    for q in panel:
        cs = categories_of(panel[q].get("objective") or "")
        if not cs:
            pool_cat["uncategorised"] += 1
        for c in cs:
            pool_cat[c] += 1

    return {
        "panel_id": "E2Dev_REASONING_100_v1",
        "n_selected": len(chosen),
        "pool_size": len(panel),
        "pool_description": (
            "the 353 small-molecule E2Dev queries; the 28 peptide-scope queries are excluded "
            "because the strategy-implementation metric reads the product and a peptide-scale "
            "product is not emittable at a 192-token budget (removing them removed every "
            "denominator and no numerator panel-wide)"),
        "seed": REASONING_PANEL_SEED,
        "selection_rule": (
            "stratify on exposure_stratum x objective_category_count (3x3); allocate "
            "proportionally by largest remainder with a floor of 1 per non-empty cell; within a "
            "cell take the first n by sha256(seed|query_id). NOT stratified on any arm-derived "
            "quantity."),
        "input_hashes": hashes,
        "policies": {"fingerprint": FP_POLICY, "scaffold": SCAFFOLD_POLICY,
                     "parse_policy": "NOT fixed by this panel; named per scoring run"},
        "cells": {f"{a}|{b}": {"pool": len(v), "selected": alloc[(a, b)]}
                  for (a, b), v in sorted(cells.items())},
        "objective_category_coverage_selected": dict(sorted(cat_cov.items())),
        "objective_category_coverage_pool": dict(sorted(pool_cat.items())),
        "n_distinct_papers_selected": len(papers),
        "max_queries_from_one_paper": max(papers.values()) if papers else 0,
        "query_ids": chosen,
        "query_ids_sha256": hashlib.sha256("\n".join(chosen).encode()).hexdigest(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    ap.add_argument("--out", required=True, help="where to write the frozen panel")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    try:
        man = build(root)
    except FreezeError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 3
    if os.path.exists(a.out):
        print(f"REFUSED: {a.out} exists; a frozen panel is never overwritten in place",
              file=sys.stderr)
        return 4
    with open(a.out, "w") as fh:
        json.dump(man, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(f"FROZEN {man['panel_id']}: {man['n_selected']} of {man['pool_size']}")
    print(f"  query_ids_sha256 {man['query_ids_sha256']}")
    print(f"  distinct papers {man['n_distinct_papers_selected']}, "
          f"max from one paper {man['max_queries_from_one_paper']}")
    for k, v in man["cells"].items():
        print(f"  cell {k:28s} pool {v['pool']:3d} -> selected {v['selected']:3d}")
    print(f"  objective coverage (selected) {man['objective_category_coverage_selected']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
