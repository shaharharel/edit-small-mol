"""Compose the reviewer-facing tables from measurements ALREADY COMPUTED. Recomputes nothing.

WHY A COMPOSER RATHER THAN ANOTHER SCORER. Every number here was produced by
`paper_level_recovery.py`, `scaffold_strata.py` or `score_e2dev.py` and written to JSON. Reading
those files means the table and the finding cannot drift, and it means this script cannot quietly
become a second, slightly different implementation of a metric that already exists -- which is how
two numbers for one quantity get into circulation.

WHAT IT REFUSES TO DO:
  * merge the panels. 46 and 381 are different denominators; there is no code path that pools them.
  * print a K above an arm's generated budget. An arm run at K=10 has UNAVAILABLE at K=25 and K=50,
    never the K=10 value repeated, because slicing [:50] of ten attempts returns the same ten.
  * render UNOBTAINABLE or UNAVAILABLE as 0. Series recovery has no field in any table; a budget
    that was not generated is not a score of zero.
  * print parent-relative similarity without the parent null in the same row.
  * compare P against D or E as if they were the same target.
"""
from __future__ import annotations
import argparse, json, os

FP_POLICY = "Morgan r=2, 2048 bits, chirality ON"
SCAFFOLD_POLICY = "Bemis-Murcko via MolToSmiles, stereo PRESERVED (deliberate stereo mismatch)"
P_CAVEAT = ("P is built from the FULL eligible publication corpus, not the panel's own references: "
            "median 28 (E1Dev) / 30 (E2Dev) eligible paper references per query against 3 / 1 "
            "direct. It is a strictly WIDER target, so Hit@K rises mechanically. NOT comparable "
            "to D or E, and never 'verified series membership'.")
SERIES = "UNOBTAINABLE: no series field exists in any table; never rendered as 0"


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def cell(k, field):
    """A K entry is either a measurement or a declared absence."""
    if k is None:
        return "--"
    if k.get("cell_status") == "UNAVAILABLE":
        return "UNAVAIL"
    if field == "S":
        return "UNOBTAIN."
    v = k.get(field)
    if isinstance(v, list):
        return "%d/%d" % (v[0], v[1])
    n = k.get("n")
    return "%d/%d" % (v, n) if (v is not None and n) else "--"


def kget(arm, K):
    return (arm.get("k") or {}).get(str(K)) or (arm.get("k") or {}).get(K)


def section_levels(doc, name):
    if not doc:
        print("   %s: SOURCE ABSENT (not zero)" % name); return
    print("=" * 96)
    print("REFERENCE LEVELS -- %s, n=%d queries" % (doc["panel"], doc["n_queries"]))
    print("   %s" % P_CAVEAT)
    print("   S: %s" % SERIES)
    print("=" * 96)
    print("   %-16s %-5s %-10s %-10s %-11s %-10s %s"
          % ("arm", "K", "D direct", "E episode", "S series", "P paper", "P-only beyond D,E"))
    for label, arm in doc["arms"].items():
        if arm.get("cell_status") == "INCOMPLETE":
            print("   %-16s INCOMPLETE: %s" % (label, arm.get("reason", "not generated")))
            continue
        bud = arm.get("generated_budget")
        for K in (1, 5, 10, 25, 50):
            k = kget(arm, K)
            po = "--" if (k is None or k.get("cell_status") == "UNAVAILABLE") \
                else k.get("P_only_beyond_D_E", "--")
            print("   %-16s %-5s %-10s %-10s %-11s %-10s %s"
                  % (label, "K=%d" % K, cell(k, "D"), cell(k, "E"), cell(k, "S"),
                     cell(k, "P"), po))
        if bud is not None:
            print("   %-16s generated budget K=%d%s"
                  % ("", bud, "  (higher K is UNAVAILABLE, not repeated)" if bud < 50 else ""))
    print()


def section_scaffold(doc, name):
    if not doc:
        print("   %s: SOURCE ABSENT (not zero)" % name); return
    print("=" * 96)
    print("SCAFFOLD RECOVERY BY STRATUM -- %s, n=%d" % (doc["panel"], doc["n_queries"]))
    print("   fingerprint: %s" % doc.get("fingerprint_policy", FP_POLICY))
    print("   scaffold   : %s" % doc.get("scaffold_policy", SCAFFOLD_POLICY))
    print("   strata     : %s" % doc.get("strata_sizes"))
    print("   TRIVIAL-PASS is the scaffold analogue of the parent null: a hit there can be earned")
    print("   by returning the input. NOVEL is the only stratum where it cannot. Read them, not ALL.")
    print("=" * 96)
    print("   %-16s %-5s %-11s %-13s %-11s %s"
          % ("arm", "K", "ALL", "trivial-pass", "changing", "NOVEL (earned)"))
    for label, arm in doc["arms"].items():
        if arm.get("cell_status") == "INCOMPLETE":
            print("   %-16s INCOMPLETE: %s" % (label, arm.get("reason"))); continue
        for K in (1, 5, 10, 25, 50):
            k = kget(arm, K)
            print("   %-16s %-5s %-11s %-13s %-11s %s"
                  % (label, "K=%d" % K, cell(k, "all"), cell(k, "trivial_pass"),
                     cell(k, "changing"), cell(k, "novel")))
    print()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/baselines/REPORT_TABLES.txt")
    a = ap.parse_args()
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print("SARsmith evaluation tables -- composed from computed measurements, nothing recomputed")
        print()
        for panel, lv, sc in (("E1Dev", "data/baselines/E1DEV_PAPER_RECOVERY.json",
                               "data/baselines/E1DEV_SCAFFOLD_STRATA.json"),
                              ("E2Dev", "data/baselines/E2DEV_PAPER_RECOVERY.json",
                               "data/baselines/E2DEV_SCAFFOLD_STRATA.json")):
            section_levels(jload(lv), panel + " levels")
            section_scaffold(jload(sc), panel + " scaffold")
        print("=" * 96)
        print("THE PANELS ARE NOT INTERCHANGEABLE: 46 and 381 are different denominators.")
        print("UNOBTAINABLE (series) and UNAVAIL (budget not generated) are NEVER zero.")
        print("=" * 96)
    txt = buf.getvalue()
    print(txt)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w").write(txt)
    print("   wrote %s" % a.out)


if __name__ == "__main__":
    main()
