#!/usr/bin/env python3
"""W4: summarise the 20 cold-read inventories.

The headline quantity is the share of constructible table comparisons that carry NO stated
reasoning in the publication. It bounds how much an extraction can be blamed for omitting:
reasoning that the paper never states cannot be missed.

Readers wrote slightly different key names, so numbers are pulled tolerantly and the raw string
is preserved beside every parsed value. Nothing is silently coerced.
"""
from __future__ import annotations
import json, glob, os, re, sys, statistics

OUT = "/Users/shaharharel/Documents/github/edit-small-mol/data/v93_d5k"


def _flat(v):
    """Every string / number inside a value that may be an int, a string or a dict."""
    out = []
    if isinstance(v, (int, float)):
        out.append(str(v))
    elif isinstance(v, str):
        out.append(v)
    elif isinstance(v, dict):
        for x in v.values():
            out += _flat(x)
    elif isinstance(v, list):
        for x in v:
            out += _flat(x)
    return out


def num(v):
    for t in _flat(v):
        m = re.search(r"\d[\d,]*", t.replace("~", ""))
        if m:
            return float(m.group(0).replace(",", ""))
    return None


_OF = re.compile(r"(\d[\d,]*)\s*(?:-\s*\d[\d,]*\s*)?(?:of|/|out of)\s*"
                 r"(?:the\s*|about\s*|roughly\s*|approximately\s*)*(\d[\d,]*)", re.I)


def matched_pair(texts, anchor):
    """The denominator the READER stated beside THIS numerator, so both share one basis.

    Two earlier versions of this function were wrong and both were caught by a sanity check
    rather than shipped:
      * the first took any "N of M" in any nearby sentence and produced shares of 5.06 and
        12.83 -- impossible, because the M belonged to a different counting basis;
      * the second took the largest-denominator match, which silently picked up "only 9 of the
        38 ... are REASONED" and reported the complement of the quantity wanted.
    So the match is anchored: the numerator in the text must equal the structured numerator
    (exactly, or within the rounding the reader's own "about N" implies). Where no such phrase
    exists the denominator is reported as not stated, not guessed.
    """
    if anchor is None:
        return None, None
    tol = max(1.0, 0.05 * anchor)
    best = None
    for t in texts:
        for m in _OF.finditer(t.replace("~", "")):
            a = float(m.group(1).replace(",", ""))
            b = float(m.group(2).replace(",", ""))
            if b <= 0 or a > b or abs(a - anchor) > tol:
                continue
            if best is None or b > best[1]:
                best = (anchor, b)
    return best if best else (None, None)


def main():
    rows = []
    for p in sorted(glob.glob(os.path.join(OUT, "w4_recall_out", "phase1", "*_inventory.json"))):
        d = json.load(open(p))
        items = d.get("items") or []
        ec = d.get("extractable_ceiling") or {}
        conf = {}
        scope = {}
        pro = {}
        for i in items:
            conf[str(i.get("confidence"))] = conf.get(str(i.get("confidence")), 0) + 1
            scope[str(i.get("scope"))] = scope.get(str(i.get("scope")), 0) + 1
            k = str(i.get("prospective_or_retrospective"))
            pro[k] = pro.get(k, 0) + 1
        unre_key = next((k for k in ec if "no_stated_reasoning" in k and not k.endswith(
            ("_basis", "_method", "_note", "_comment", "_detail", "_breakdown"))), None)
        raw = ec.get(unre_key) if unre_key else None
        texts = _flat(raw)
        for k in ec:                       # the accompanying note, same field family
            if unre_key and k.startswith(unre_key) and k != unre_key:
                texts += _flat(ec[k])
        a = num(raw)                       # numerator: from the structured field, always
        _, b = matched_pair(texts, a)      # denominator: only if the reader stated it beside it
        share = round(a / b, 4) if (a and b and a <= b) else None
        rows.append({
            "paper": d.get("paper") or os.path.basename(p)[:3],
            "n_items": len(items),
            "confidence": conf, "scope": scope, "prospective_or_retrospective": pro,
            "n_compounds_with_data": num(d.get("n_compounds_with_data")),
            "ceiling_design_episodes": num(ec.get("design_episodes")),
            "ceiling_evidenced_comparisons": num(ec.get("evidenced_comparisons")),
            "unreasoned_comparisons": a, "constructible_comparisons": b,
            "unreasoned_share": share,
            "denominator_stated_in_matched_basis": b is not None,
            "unreasoned_raw": (raw if isinstance(raw, str) else json.dumps(raw)[:300]),
            "n_difficulties": len(d.get("paper_difficulties") or []),
        })

    shares = [r["unreasoned_share"] for r in rows if r["unreasoned_share"] is not None]
    assert all(0.0 <= x <= 1.0 for x in shares), "a share outside [0,1] means the parse is wrong"
    tot_items = sum(r["n_items"] for r in rows)
    conf_tot, scope_tot, pro_tot = {}, {}, {}
    for r in rows:
        for k, v in r["confidence"].items():
            conf_tot[k] = conf_tot.get(k, 0) + v
        for k, v in r["scope"].items():
            scope_tot[k] = scope_tot.get(k, 0) + v
        for k, v in r["prospective_or_retrospective"].items():
            pro_tot[k] = pro_tot.get(k, 0) + v
    summ = {
        "n_papers": len(rows),
        "total_inventory_items": tot_items,
        "items_per_paper_median": statistics.median([r["n_items"] for r in rows]),
        "items_per_paper_range": [min(r["n_items"] for r in rows), max(r["n_items"] for r in rows)],
        "confidence_totals": conf_tot,
        "scope_totals": scope_tot,
        "prospective_vs_retrospective_totals": pro_tot,
        "unreasoned_share": {
            "n_papers_with_a_reader_stated_denominator": len(shares),
            "DO_NOT_QUOTE_AS_A_CORPUS_RATE": (
                "The 20 readers counted on different bases -- single-substituent pairs, all "
                "pairwise comparisons, or compound level (R10's 7/33 is compound level, not "
                "pair level). The median below mixes those bases and is indicative only. The "
                "robust finding is the DIRECTION, which holds in every paper: the large "
                "majority of constructible comparisons carry no stated reasoning. Per-paper "
                "numerators are exact as the reader recorded them."),
            "counting_basis_caveat": ("Each reader counted on that paper's own basis (single-"
                                      "substituent pairs, all pairwise, or compound level). The "
                                      "range is reported; a pooled mean across bases would not "
                                      "be meaningful."),
            "median": round(statistics.median(shares), 4) if shares else None,
            "min": round(min(shares), 4) if shares else None,
            "max": round(max(shares), 4) if shares else None,
        },
        "per_paper": rows,
    }
    json.dump(summ, open(os.path.join(OUT, "w4_recall_phase1_summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "per_paper"}, indent=1))
    print()
    print(f"{'paper':6} {'items':>5} {'unreasoned':>11} {'of':>7} {'share':>7}")
    for r in rows:
        print(f"{r['paper']:6} {r['n_items']:5} {str(r['unreasoned_comparisons']):>11} "
              f"{str(r['constructible_comparisons']):>7} {str(r['unreasoned_share']):>7}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
