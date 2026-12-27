#!/usr/bin/env python3
"""Assemble the consolidated advisor package from COMMITTED artifacts.

It RENDERS; it does not recompute. A table that recomputes a metric becomes a second
implementation that can disagree with the finding it displays, so every number here is read
from the artifact that produced it and a number with no artifact is reported as a GAP rather
than written in by hand.

What it REFUSES to do, each enforced in code rather than asked of an author:
  * publish a figure whose source artifact is absent            -> gap: source_missing
  * publish provenance it cannot read                           -> `not_recorded`, listed as a gap
  * publish an arm's E2Dev figure while that arm is INCOMPLETE  -> gap: partial_arm, LABELLED
  * pool two populations                                        -> refuses outright
  * render series recovery as 0                                 -> UNOBTAINABLE, always
  * source anything from the sealed final test set              -> refuses on a test-split marker

Exit 0 = package written. Exit 3 = written WITH blocking gaps. Exit 4 = refused.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import package_registry as R  # noqa: E402

PROV_KEYS = {
    # Plural and alternate spellings are included because the first version of this reader
    # looked only for `n_queries` at the TOP level and reported four artifacts as missing a
    # denominator that every one of them records -- as `n_common`, as `denominators`, or
    # nested inside runs[0]. Right artifact, wrong level: the project's oldest reading defect,
    # reproduced in the instrument built to audit provenance.
    "denominator": ("n_queries", "n_queries_panel", "n_common_queries", "n_common", "n_scored",
                    "n_pair", "denominators", "denominator", "n_queries_in_scope",
                    "n_queries_panel"),
    "parse_policy": ("parse_policy", "policy", "policies", "parse_policies"),
    "fingerprint": ("fingerprint", "fingerprint_policy", "fp", "scaffold_policy"),
    "budget": ("k", "budget", "generated_budget", "k_values", "budgets",
               "budget_max_new_tokens"),
}
MAX_DEPTH = 3  # raised from 2 after the DEP artifact was found to carry its
# denominator at pairs/<pair>/<population>/n_queries. The `where` string is printed
# beside every value precisely because a deeper search can pick up a key from the
# wrong place, and a wrong value read confidently is worse than a reported absence.


def _find(doc, candidates, depth=0):
    """Look for a provenance key at the top level, one level down, and in the first row of a
    row-list. Returns (value, where) or (None, None). It does NOT recurse arbitrarily: a deep
    search would start matching unrelated keys and quietly report a value from the wrong place."""
    if not isinstance(doc, dict) or depth > MAX_DEPTH:
        return None, None
    for c in candidates:
        if c in doc and doc[c] not in (None, "", [], {}):
            return doc[c], ("top level" if depth == 0 else f"nested depth {depth}")
    if depth < MAX_DEPTH:
        for k, v in doc.items():
            if isinstance(v, dict):
                got, where = _find(v, candidates, depth + 1)
                if got is not None:
                    return got, f"{where} under {k!r}"
            elif isinstance(v, list) and v and isinstance(v[0], dict):
                got, where = _find(v[0], candidates, depth + 1)
                if got is not None:
                    return got, f"{where} in {k!r}[0]"
    return None, None
SEALED_MARKERS = ("test_split", "final_test", "partition\": \"test\"", "'partition': 'test'")


def read_provenance(path, applies):
    """Return (provenance dict, notes).

    THREE STATES. A field that does not apply to this kind of measurement reads
    `not_applicable`; a field that applies and is absent reads `not_recorded` and becomes a gap.
    Collapsing them would report a timing probe as missing a fingerprint it can never have.
    """
    out = {k: ("not_recorded" if k in applies else "not_applicable") for k in PROV_KEYS}
    notes = []
    if path is None:
        return out, ["no source artifact declared"]
    if not os.path.exists(path):
        return out, [f"SOURCE MISSING: {path}"]
    raw = open(path).read()
    for m in SEALED_MARKERS:
        if m in raw:
            notes.append(f"SEALED-TEST MARKER PRESENT ({m!r}) -- refusing to source from it")
    try:
        doc = json.loads(raw)
    except Exception as e:
        return out, [f"UNREADABLE: {e}"]
    if isinstance(doc, dict):
        for field, candidates in PROV_KEYS.items():
            if field not in applies:
                continue
            got, where = _find(doc, candidates)
            if got is not None:
                out[field] = got
                if where and where != "top level":
                    notes.append(f"provenance {field!r} read from {where}, not the top level")
    else:
        notes.append(f"top level is {type(doc).__name__}, not a dict: provenance not pinned")
    return out, notes


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    a = ap.parse_args(argv)

    pkg = {"populations": R.POPULATIONS, "arm_coverage_e2dev": R.ARM_COVERAGE_E2DEV,
           "prominent": R.PROMINENT, "unobtainable": R.UNOBTAINABLE,
           "pending_from_owners": getattr(R, "PENDING_FROM_OWNERS", []),
           "training_population_SEPARATE_NAMESPACE": getattr(R, "TRAINING_POPULATION", None),
           "tiers": {"established": [], "exploratory": [], "awaiting_experiments": []}}
    gaps, refusals = [], []

    for f in R.FINDINGS:
        pop = f["population"]
        if pop == getattr(R, "TRAINING_POPULATION", {}).get("key"):
            refusals.append(f"{f['id']}: names the TRAINING population {pop!r} as an evaluation "
                            f"population. These are different namespaces by design -- a training "
                            f"row count and an evaluation query count must never be added or "
                            f"substituted for one another.")
            continue
        if pop not in R.POPULATIONS:
            refusals.append(f"{f['id']}: undeclared population {pop!r}")
            continue
        prov, notes = read_provenance(f.get("source"), f.get("applies", ()))
        # EXTRACT figures from the artifact so the package cannot restate a number from prose.
        figures, fig_gaps = {}, []
        if f.get("figures"):
            try:
                doc_f = json.load(open(f["source"])) if f.get("source") and os.path.exists(f["source"]) else None
            except Exception:
                doc_f = None
            for label, path in f["figures"]:
                cur, ok = doc_f, doc_f is not None
                for step in path:
                    if isinstance(cur, dict) and step in cur:
                        cur = cur[step]
                    else:
                        ok = False
                        break
                if ok:
                    figures[label] = cur
                else:
                    figures[label] = "NOT FOUND IN ARTIFACT"
                    fig_gaps.append(f"{f['id']}: figure {label!r} not at path {'/'.join(map(str, path))}")
        if f.get("count_intervals"):
            # COUNTS the intervals the artifact already contains; it does not recompute any
            # interval. A lo/hi pair that is strictly one side of zero "excludes zero".
            try:
                doc_i = json.load(open(f["source"]))
            except Exception:
                doc_i = None
            tot = excl = 0

            def _walk(node):
                nonlocal tot, excl
                if isinstance(node, dict):
                    if "lo" in node and "hi" in node:
                        tot += 1
                        if (node["lo"] > 0 and node["hi"] > 0) or (node["lo"] < 0 and node["hi"] < 0):
                            excl += 1
                        return
                    for v in node.values():
                        _walk(v)
                elif isinstance(node, list):
                    for v in node:
                        _walk(v)

            if doc_i is None:
                gaps.append(f"{f['id']}: cannot read source to count intervals")
            else:
                _walk(doc_i)
                figures["paired intervals in the artifact"] = tot
                figures["intervals EXCLUDING zero"] = excl
                figures["counting note"] = ("counted from the artifact's own lo/hi entries; no "
                                            "interval was recomputed here")
        gaps.extend(fig_gaps)
        entry = {"id": f["id"], "section": f["section"], "claim": f["claim"], "figures": figures,
                 "leads_section": bool(f.get("leads_section")),
                 "population": {"key": pop, **R.POPULATIONS[pop]},
                 "source": f.get("source"), "provenance": prov,
                 "caveats": list(f.get("caveats", [])), "source_notes": notes}

        # an arm that has not finished makes this a PARTIAL figure, and partial figures from this
        # campaign have repeatedly failed to survive completion
        partial = []
        for arm in f.get("arms", []):
            cov = R.ARM_COVERAGE_E2DEV.get(arm)
            if cov is None:
                gaps.append(f"{f['id']}: arm {arm!r} has no recorded coverage")
            elif not cov.get("complete"):
                partial.append(f"{arm} {cov.get('queries')}/381 as of {cov.get('read_at')}")
        if partial:
            entry["PARTIAL"] = partial
            entry["caveats"].insert(0, "PARTIAL PANEL: " + "; ".join(partial) +
                                    " -- not quotable as a panel rate; E2Dev shards are STRIDED, "
                                    "so coverage of the index space says nothing about the "
                                    "distribution of difficulty along it.")
            gaps.append(f"{f['id']}: rests on an INCOMPLETE arm -- {'; '.join(partial)}")
        for s in notes:
            if s.startswith(("SOURCE MISSING", "UNREADABLE")):
                gaps.append(f"{f['id']}: {s}")
            if s.startswith("SEALED-TEST"):
                refusals.append(f"{f['id']}: {s}")
        for k, src in (f.get("upstream_provenance") or {}).items():
            up_ok = os.path.exists(src)
            prov[k] = (f"recorded upstream in {os.path.basename(src)}" if up_ok
                       else f"UPSTREAM SOURCE MISSING: {src}")
            if not up_ok:
                gaps.append(f"{f['id']}: upstream provenance source absent: {src}")
        # CROSS-CHECK: a denominator read from a nested entry can come from the WRONG entry.
        # The widened search immediately read 381 (the full population) for a finding that
        # declares the 360 reference-filtered population. A mismatch is reported rather than
        # published, because a confident wrong denominator is worse than a reported absence.
        spans = f.get("spans_populations")
        if spans:
            unknown = [x for x in spans if x not in R.POPULATIONS]
            if unknown:
                refusals.append(f"{f['id']}: undeclared population(s) in spans: {unknown}")
            entry["spans_populations"] = {x: R.POPULATIONS[x]["n"] for x in spans if x in R.POPULATIONS}
            entry["spans_note"] = ("reported SEPARATELY for each population; spanning is not "
                                   "pooling and these counts are never added")
        dn = prov.get("denominator")
        pop_n = R.POPULATIONS[pop]["n"]
        if spans and isinstance(dn, int) and dn in [R.POPULATIONS[x]["n"] for x in spans
                                                    if x in R.POPULATIONS]:
            pop_n = dn  # a spanning finding may legitimately read any of its populations' n
        if isinstance(dn, int) and dn != pop_n:
            gaps.append(f"{f['id']}: denominator read as {dn} but the declared population "
                        f"{pop!r} is n={pop_n} -- the value was read from the wrong entry, or the "
                        f"declared population is wrong. NOT published as a denominator.")
            prov["denominator"] = (f"MISMATCH: artifact gave {dn}, declared population {pop} is "
                                   f"n={pop_n}")
        for k, v in prov.items():
            if v == "not_recorded" and f.get("source"):  # applicable AND absent
                gaps.append(f"{f['id']}: provenance field {k!r} not recorded in "
                            f"{os.path.basename(f['source'])}")
        if f.get("source") is None and f["tier"] != "awaiting_experiments":
            gaps.append(f"{f['id']}: tier {f['tier']} with NO source artifact")
        pkg["tiers"][f["tier"]].append(entry)

    pkg["gaps"] = gaps
    pkg["refusals"] = refusals
    pkg["gap_count"] = len(gaps)

    with open(a.out_json, "w") as fh:
        json.dump(pkg, fh, indent=1, sort_keys=True)

    L = []
    L.append("# Consolidated advisor package\n")
    L.append("Assembled by rendering committed artifacts. No number here is recomputed; a number "
             "with no artifact is a GAP, not a figure.\n")
    L.append("## Read these first\n")
    for p in R.PROMINENT:
        L.append(f"- **{p}**")
    L.append("\n## Populations -- NEVER pooled\n")
    for k, v in R.POPULATIONS.items():
        L.append(f"- `{k}` n={v['n']} — {v['desc']}")
    tp = getattr(R, "TRAINING_POPULATION", None)
    if tp:
        L.append("\n## TRAINING-side population (section E) — a SEPARATE namespace, never added "
                 "to the evaluation five\n")
        L.append(f"- status: **{tp['status']}**")
        pf = tp["proxy_filtered_and_complete"]
        L.append(f"- proxy-filtered AND complete: train {pf['train']} | validation "
                 f"{pf['validation']} | test {pf['test']} | total {pf['total']}")
        bp = tp["built_panel"]
        L.append(f"- built panel: {bp['rows']} rows / {bp['publications']} publications "
                 f"({bp['derivation']})")
        L.append(f"- **DISPUTE:** {tp['dispute']}")
        L.append(f"- **TEST SIDE:** {tp['test_side']}")
        L.append(f"- owner: `{tp['owner']}`")
    L.append("\n## Unobtainable (never a zero)\n")
    for k, v in R.UNOBTAINABLE.items():
        L.append(f"- **{k}**: {v}")
    for tier, label in (("established", "ESTABLISHED"), ("exploratory", "EXPLORATORY"),
                        ("awaiting_experiments", "HYPOTHESES AWAITING EXPERIMENTS")):
        L.append(f"\n## {label}\n")
        ordered = sorted(pkg["tiers"][tier], key=lambda e: (not e.get("leads_section"), e["id"]))
        for e in ordered:
            L.append(f"### {e['id']}  ({e['section']})\n")
            L.append(e["claim"] + "\n")
            L.append(f"- population: `{e['population']['key']}` n={e['population']['n']}")
            L.append(f"- source: `{e['source'] or 'NONE -- no experiment has produced this'}`")
            pr = e["provenance"]
            L.append(f"- denominator {pr['denominator']} | parse policy {pr['parse_policy']} | "
                     f"fingerprint {pr['fingerprint']} | budget {pr['budget']}")
            for lab, val in (e.get("figures") or {}).items():
                L.append(f"- **{lab}: {val}**  _(extracted from the artifact, not transcribed)_")
            if e.get("spans_populations"):
                L.append(f"- spans populations (reported separately, NEVER pooled): "
                         + ", ".join(f"{k}={v}" for k, v in e["spans_populations"].items()))
            if e.get("PARTIAL"):
                L.append(f"- **PARTIAL: {'; '.join(e['PARTIAL'])}**")
            for c in e["caveats"]:
                L.append(f"- {c}")
            L.append("")
    L.append("\n## Columns PENDING from their owners -- named, not missing, and not computed here\n")
    for pc in getattr(R, "PENDING_FROM_OWNERS", []):
        L.append(f"- **{pc['column']}** ({pc['section']}) — owner `{pc['owner']}`: {pc['status']}")
    L.append("\n## GAPS -- visible now rather than at handover\n")
    for g in gaps:
        L.append(f"- {g}")
    if refusals:
        L.append("\n## REFUSALS\n")
        for r in refusals:
            L.append(f"- {r}")
    with open(a.out_md, "w") as fh:
        fh.write("\n".join(L) + "\n")

    print(f"wrote {a.out_json} and {a.out_md}")
    print(f"findings: " + ", ".join(f"{t}={len(v)}" for t, v in pkg['tiers'].items()))
    print(f"gaps: {len(gaps)} | refusals: {len(refusals)}")
    for g in gaps:
        print("  GAP:", g)
    for r in refusals:
        print("  REFUSED:", r)
    if refusals:
        return 4
    return 3 if gaps else 0


if __name__ == "__main__":
    raise SystemExit(main())
