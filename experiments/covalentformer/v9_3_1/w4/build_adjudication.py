#!/usr/bin/env python3
"""W4: build adjudication packets for cases where the two readers disagree on >=1 axis.

The adjudicator stays blind to engine identity and stratum.
"""
from __future__ import annotations
import glob, json, os, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO = "/Users/shaharharel/Documents/github/edit-small-mol"
OUT = os.path.join(REPO, "data", "v93_d5k")
from aggregate import AXES, SUBAXES, axval  # noqa: E402

PER_PACKET = 12


def main():
    views = {}
    for p in glob.glob(os.path.join(OUT, "w4_packets", "*", "cases.json")):
        for c in json.load(open(p))["cases"]:
            views[c["case_id"]] = c
    by_case = defaultdict(dict)
    for d in sorted(glob.glob(os.path.join(OUT, "w4_readings", "*"))):
        f = os.path.join(d, "verdicts.json")
        if not os.path.exists(f):
            continue
        data = json.load(open(f))
        if isinstance(data, dict):
            data = data.get("verdicts") or data.get("cases") or data.get("results") or []
        for r in data:
            if r.get("case_id") in views:
                by_case[r["case_id"]][os.path.basename(d)[0]] = r

    packets, cur = [], []
    n_dis = 0
    for cid in sorted(by_case):
        v = by_case[cid]
        if len(v) < 2:
            continue
        dis = []
        for ax in AXES + SUBAXES:
            a, b = axval(v["A"], ax), axval(v["B"], ax)
            if a is not None and b is not None and a != b:
                dis.append({"axis": ax, "reader_A": a, "reader_B": b,
                            "reader_A_note": (v["A"].get("note") or "")[:600],
                            "reader_B_note": (v["B"].get("note") or "")[:600]})
        if not dis:
            continue
        n_dis += 1
        cur.append({"case_id": cid, "paper": views[cid]["paper"],
                    "record": views[cid]["record"],
                    "quoted_spans_to_judge": views[cid]["quoted_spans_to_judge"],
                    "disagreed_axes": dis})
        if len(cur) == PER_PACKET:
            packets.append(cur); cur = []
    if cur:
        packets.append(cur)

    root = os.path.join(OUT, "w4_adjudication")
    for i, pk in enumerate(packets, 1):
        d = os.path.join(root, f"ADJ{i:02d}")
        os.makedirs(d, exist_ok=True)
        json.dump({"packet": f"ADJ{i:02d}", "n_cases": len(pk),
                   "evidence_root": os.path.join(OUT, "w4_evidence"), "cases": pk},
                  open(os.path.join(d, "cases.json"), "w"), indent=1, ensure_ascii=False)
    print(f"cases with two readers: {sum(1 for v in by_case.values() if len(v)==2)}")
    print(f"cases with >=1 disagreed axis: {n_dis}; packets: {len(packets)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
