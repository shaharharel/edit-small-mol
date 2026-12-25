#!/usr/bin/env python3
"""W4 finding 4: is inter-engine structure agreement two readings, or one shared step?

On every paired (S2d) case the two readings come from different engines. If the two engines
mapped structures independently, their SMILES strings would agree in CHEMISTRY but differ in
SPELLING -- canonicalisation choices, atom order, explicit H, salt ordering. Byte-identity on
hundreds of characters is not what two independent mappings produce.

The decisive evidence is byte-identical WRONG structures: two independent readers can converge on
the truth, but they cannot converge on the same wrong stereocentre and the same spurious
counterion.

CONTROL: the same comparison is run on NON-paired cases drawn from the SAME papers, where the two
engines' records for a given paper are not the same pair. If byte-identity were an artefact of
how this script reads records rather than a property of the corpus, it would show up there too.
"""
from __future__ import annotations
import json, os, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
V931 = os.path.dirname(HERE)
for p in (HERE, V931, os.path.join(V931, "shared300")):
    sys.path.insert(0, p)
REPO = "/Users/shaharharel/Documents/github/edit-small-mol"
OUT = os.path.join(REPO, "data", "v93_d5k")
import caserecords as R  # noqa: E402


def smi(rec, which):
    """SMILES live at the record top level, NOT under rec['pair'].

    An earlier version of this script read rec['pair'][f'{which}_smiles'], which does not exist,
    so every value came back None and BOTH 'identical' and 'differs' counted zero. That pair of
    zeros is the signature of a broken accessor: a real comparison must have
    identical + differs == compared. The assertion at the end of main() now enforces exactly that,
    so this class of bug cannot produce a quotable number again.
    """
    v = (rec or {}).get(f"{which}_smiles")
    return v if isinstance(v, str) else None


def main():
    core = json.load(open(os.path.join(OUT, "w4_sample.json")))["cases"]
    sup = json.load(open(os.path.join(OUT, "w4_sample_supplement.json")))["cases"]
    cases = core + sup
    paired = [c for c in cases if c.get("case_type") == "paired_readings"
              or (c.get("gpt_pair_key") and c.get("claude_pair_key"))]
    papers = {c["paper_id"] for c in cases}
    print(f"loading records for {len(papers)} papers ...", flush=True)
    g = R.gpt_records(papers)
    cl = R.claude_records(papers)

    rows, stat = [], Counter()
    for c in paired:
        gk, ck = c.get("gpt_pair_key"), c.get("claude_pair_key")
        gr, cr = g.get(gk), cl.get(ck)
        if gr is None or cr is None:
            stat["record_not_resolvable"] += 1
            continue
        gp, cp = smi(gr, "parent"), smi(cr, "parent")
        gx, cx = smi(gr, "product"), smi(cr, "product")
        pe = (gp is not None and gp == cp)
        xe = (gx is not None and gx == cx)
        stat["paired_compared"] += 1
        stat["parent_byte_identical"] += pe
        stat["product_byte_identical"] += xe
        stat["both_byte_identical"] += (pe and xe)
        if gp is not None and cp is not None and gp != cp:
            stat["parent_differs"] += 1
        if gx is not None and cx is not None and gx != cx:
            stat["product_differs"] += 1
        rows.append({"case_id": c["case_id"], "paper_id": c["paper_id"],
                     "parent_identical": pe, "product_identical": xe,
                     "parent_len": len(gp or ""), "product_len": len(gx or ""),
                     "parent_gpt": gp, "parent_claude": cp,
                     "product_gpt": gx, "product_claude": cx})

    print("\n--- paired (S2d) cases: engine X vs engine Y, raw stored SMILES ---")
    n = stat["paired_compared"]
    for k in ("paired_compared", "parent_byte_identical", "product_byte_identical",
              "both_byte_identical", "parent_differs", "product_differs",
              "record_not_resolvable"):
        v = stat[k]
        pct = f"  ({v/n:.1%})" if n and k not in ("paired_compared", "record_not_resolvable") else ""
        print(f"   {k:26} {v:4}{pct}")
    ident = [r for r in rows if r["parent_identical"] and r["product_identical"]]
    if ident:
        tot = sum(r["parent_len"] + r["product_len"] for r in ident)
        print(f"\n   characters agreeing byte-for-byte across the {len(ident)} fully identical "
              f"cases: {tot:,} (mean {tot/len(ident):.0f}/case)")
    print("\n   cases where the two engines' SMILES DIFFER at all:")
    diff = [r for r in rows if not (r["parent_identical"] and r["product_identical"])]
    for r in diff:
        print(f"      {r['case_id']} ({r['paper_id']})  parent_same={r['parent_identical']} "
              f"product_same={r['product_identical']}")
    if not diff:
        print("      (none)")

    # ---- CONTROL ----
    print("\n--- CONTROL: same two engines, same papers, records that are NOT the same pair ---")
    cstat = Counter()
    for c in paired:
        gk, ck = c.get("gpt_pair_key"), c.get("claude_pair_key")
        gr = g.get(gk)
        for ok, orec in cl.items():
            if ok == ck or (orec.get("paper_id") != c["paper_id"]):
                continue
            cstat["control_comparisons"] += 1
            if smi(gr, "parent") is not None and smi(gr, "parent") == smi(orec, "parent"):
                cstat["control_parent_identical"] += 1
            break
    cc = cstat["control_comparisons"]
    print(f"   control_comparisons        {cc}")
    print(f"   control_parent_identical   {cstat['control_parent_identical']}"
          + (f"  ({cstat['control_parent_identical']/cc:.1%})" if cc else ""))
    print("   If byte-identity were an artefact of how records are read, it would appear here too.")

    # ---- the accessor assertion: identical + differs must exhaust the comparisons ----
    for side in ("parent", "product"):
        same, diff = stat[f"{side}_byte_identical"], stat[f"{side}_differs"]
        assert same + diff == n, (
            f"ACCESSOR BROKEN for {side}: {same} identical + {diff} differ != {n} compared. "
            "Both zero means the field name is wrong and every value read as None.")
    print("\nCONTROL ok: identical + differs exhausts the compared cases on both sides.")

    json.dump({"summary": dict(stat), "control": dict(cstat), "cases": rows},
              open(os.path.join(OUT, "w4_shared_structure_step.json"), "w"), indent=1)
    print(f"\nwrote {OUT}/w4_shared_structure_step.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
