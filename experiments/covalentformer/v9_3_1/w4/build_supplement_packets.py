#!/usr/bin/env python3
"""W4: blinded packets for the supplement (S2d x60 six-way, plus restored S2b/S2c)."""
from __future__ import annotations
import json, os, random, shutil, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
V931 = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, V931); sys.path.insert(0, os.path.join(V931, "shared300"))
REPO = "/Users/shaharharel/Documents/github/edit-small-mol"
OUT = os.path.join(REPO, "data", "v93_d5k")
EV = "/private/tmp/claude-501/s/221066648176/scratchpad/w4/evidence"
NEUTRAL_EV = os.path.join(OUT, "w4_evidence")
BUILD = "w4-supplement-2026-12-25-sixway"
SEED = 20261225
MAX_OUTCOMES, MAX_SPANS = 6, 3

import common as C          # noqa: E402
import caserecords as R     # noqa: E402
from build_packets import paper_sources, QUOTE_SLOTS  # noqa: E402


def main():
    sup = json.load(open(os.path.join(OUT, "w4_sample_supplement.json")))["cases"]
    blind = json.load(open(os.path.join(OUT, "w4_blinding_report.json")))
    pid_map = dict(blind["paper_id_map_DO_NOT_SHIP"])
    nxt = max([int(v[1:]) for v in pid_map.values()] or [0]) + 1
    roster = C.shared300_roster(); subs = C.claude_submission_paths()

    papers = sorted({c["paper_id"] for c in sup})
    for d in papers:
        if d not in pid_map:
            pid_map[d] = f"P{nxt:03d}"; nxt += 1
    # evidence for any paper not already materialised
    for d in papers:
        dd = os.path.join(EV, pid_map[d])
        if os.path.isdir(dd) and os.path.exists(os.path.join(dd, "paper.pdf")):
            continue
        tj, pdf, rdir = paper_sources(d, set(roster), subs)
        os.makedirs(dd, exist_ok=True)
        if tj:
            t = json.load(open(tj))
            open(os.path.join(dd, "paper_text.txt"), "w").write(t.get("paper_text") or "")
            json.dump(t.get("tables"), open(os.path.join(dd, "tables_parsed.json"), "w"),
                      indent=1, ensure_ascii=False)
            json.dump({"compound_labels": t.get("compound_labels"),
                       "page_evidence_summary": (t.get("page_evidence") or {}).get("summary")},
                      open(os.path.join(dd, "labels_and_packet_notes.json"), "w"),
                      indent=1, ensure_ascii=False)
        if pdf and os.path.exists(pdf):
            shutil.copyfile(pdf, os.path.join(dd, "paper.pdf"))
        if rdir and os.path.isdir(rdir):
            pp = os.path.join(dd, "rendered_pages"); os.makedirs(pp, exist_ok=True)
            for f in sorted(os.listdir(rdir)):
                if f.lower().endswith((".png", ".jpg")):
                    shutil.copyfile(os.path.join(rdir, f), os.path.join(pp, f))

    gp = {c["paper_id"] for c in sup if c["engine"] in ("gpt", "both")}
    cp = {c["paper_id"] for c in sup if c["engine"] in ("claude", "both")}
    print("loading records ...", flush=True)
    recs = {}
    recs.update(R.gpt_records(gp)); recs.update(R.claude_records(cp))

    rng = random.Random(SEED + 7)
    views, span_index, xy = {}, {}, {}

    def spans_of(r, cid, tag):
        sp = []
        for where, f in QUOTE_SLOTS:
            q = ((r["pair"] or {}).get(f) if where == "pair"
                 else (((r["episode"] or {}).get(f) or {}).get("quote")
                       if isinstance((r["episode"] or {}).get(f), dict) else None))
            if isinstance(q, str) and q.strip():
                sp.append({"src": f"{where}.{f}", "text": q})
        sp = sp[:MAX_SPANS]
        shown = [{"span_id": f"{cid}-{tag}{i+1}", "text": x["text"]} for i, x in enumerate(sp)]
        return shown, [{"span_id": s["span_id"], "src": x["src"]} for s, x in zip(shown, sp)]

    def body(r, cid, tag):
        shown, idx = spans_of(r, cid, tag)
        return ({"compound_before": r["before_label"], "compound_after": r["after_label"],
                 "parent_smiles": r["parent_smiles"], "product_smiles": r["product_smiles"],
                 "episode": r["episode"], "pair": r["pair"],
                 "outcomes": r["outcomes"][:MAX_OUTCOMES],
                 "n_outcomes_total": len(r["outcomes"]),
                 "quoted_spans_to_judge": shown}, idx)

    for c in sup:
        cid = c["case_id"]
        if c["engine"] == "both":
            rg, rc = recs.get(c["gpt_pair_key"]), recs.get(c["claude_pair_key"])
            if rg is None or rc is None:
                continue
            first = rng.choice(["gpt", "claude"])
            xy[cid] = {"X": first, "Y": "claude" if first == "gpt" else "gpt"}
            ra, rb = (rg, rc) if first == "gpt" else (rc, rg)
            va, ia = body(ra, cid, "X"); vb, ib = body(rb, cid, "Y")
            span_index[cid] = ia + ib
            views[cid] = {"case_id": cid, "paper": pid_map[c["paper_id"]],
                          "case_type": "paired_readings",
                          "instruction": ("Two independent readings of the SAME compound pair in "
                                          "the same publication. Score each reading on all twelve "
                                          "axes separately, then answer the three paired "
                                          "comparison questions."),
                          "reading_X": va, "reading_Y": vb}
        else:
            r = recs.get(c["pair_key"])
            if r is None:
                continue
            v, idx = body(r, cid, "S")
            span_index[cid] = idx
            v["case_id"] = cid; v["paper"] = pid_map[c["paper_id"]]
            v["case_type"] = "single_reading"
            v2 = {"case_id": cid, "paper": pid_map[c["paper_id"]],
                  "case_type": "single_reading",
                  "record": {k: v[k] for k in ("compound_before", "compound_after",
                                               "parent_smiles", "product_smiles", "episode",
                                               "pair", "outcomes", "n_outcomes_total")},
                  "quoted_spans_to_judge": v["quoted_spans_to_judge"]}
            views[cid] = v2

    paired = [k for k in views if views[k]["case_type"] == "paired_readings"]
    single = [k for k in views if views[k]["case_type"] == "single_reading"]
    parts = {}
    for name, seed, sz_p, sz_s in (("A", SEED + 11, 10, 10), ("B", SEED + 23, 10, 10)):
        rp = list(paired); random.Random(seed).shuffle(rp)
        rs = list(single); random.Random(seed + 1).shuffle(rs)
        packs = {}
        i = 17
        for j in range(0, len(rp), sz_p):
            packs[f"{name}{i:02d}"] = rp[j:j + sz_p]; i += 1
        for j in range(0, len(rs), sz_s):
            packs[f"{name}{i:02d}"] = rs[j:j + sz_s]; i += 1
        parts[name] = packs

    mates = {}
    for name in parts:
        for pk, cids in parts[name].items():
            for cid in cids:
                mates.setdefault(cid, {})[name] = set(cids) - {cid}
    sh = [len(m["A"] & m["B"]) for m in mates.values() if "A" in m and "B" in m]
    print("mean shared packet-mates:", round(sum(sh) / len(sh), 3), "max", max(sh))

    for name, packs in parts.items():
        for pk, cids in sorted(packs.items()):
            d = os.path.join(OUT, "w4_packets", pk)
            os.makedirs(d, exist_ok=True)
            json.dump({"packet": pk, "n_cases": len(cids), "packet_build_id": BUILD,
                       "evidence_root": NEUTRAL_EV,
                       "brief": "READER_BRIEF.md plus READER_BRIEF_SUPPLEMENT.md",
                       "cases": [views[c] for c in cids]},
                      open(os.path.join(d, "cases.json"), "w"), indent=1, ensure_ascii=False)

    blind["paper_id_map_DO_NOT_SHIP"] = pid_map
    blind["span_index_DO_NOT_SHIP"].update(span_index)
    blind.setdefault("supplement", {})
    blind["supplement"] = {"paired_case_xy_assignment_DO_NOT_SHIP": xy,
                           "packets": {k: sorted(v) for k, v in parts.items()},
                           "build": BUILD,
                           "packet_mate_overlap": {"mean": sum(sh) / len(sh), "max": max(sh)}}
    json.dump(blind, open(os.path.join(OUT, "w4_blinding_report.json"), "w"),
              indent=1, ensure_ascii=False)
    print("paired", len(paired), "single", len(single), "packets per partition",
          {k: len(v) for k, v in parts.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
