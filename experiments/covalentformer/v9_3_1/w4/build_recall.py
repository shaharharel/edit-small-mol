#!/usr/bin/env python3
"""W4 recall assessment: 20 shared publications, publication-first.

Stratified over the shared 300 by pair-count quintile x whether the packet announces table
damage. Phase 1 gets ONLY the publication -- the extractions are not in its directory at all,
so the blinding is structural rather than an instruction. Phase 2 is a separate invocation.
"""
from __future__ import annotations
import json, os, random, shutil, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
V931 = os.path.dirname(HERE); S300 = os.path.join(V931, "shared300")
sys.path.insert(0, HERE); sys.path.insert(0, V931); sys.path.insert(0, S300)
REPO = os.path.abspath(os.path.join(V931, "..", "..", ".."))
OUT = os.path.join(REPO, "data", "v93_d5k")
SCRATCH = "/private/tmp/claude-501/s/221066648176/scratchpad/w4/recall"
SEED = 20261224

import common as C          # noqa: E402
import caserecords as R     # noqa: E402
from build_packets import paper_sources  # noqa: E402


def main():
    rng = random.Random(SEED + 101)
    roster = C.shared300_roster()
    gpp = json.load(open(os.path.join(OUT, "shared300_per_paper_gpt.json")))
    cpp = json.load(open(os.path.join(OUT, "shared300_per_paper_claude.json")))
    docs = sorted(set(gpp) & set(cpp))
    size = {d: (gpp[d]["pairs"] + cpp[d]["pairs"]) / 2.0 for d in docs}

    dmg = {}
    for d in docs:
        tj, _, _ = paper_sources(d, set(roster), C.claude_submission_paths())
        s = (json.load(open(tj)).get("page_evidence") or {}).get("summary") or {} if tj else {}
        dmg[d] = bool((s.get("n_lost") or 0) or (s.get("n_raster") or 0) or (s.get("n_inconclusive") or 0))

    order = sorted(docs, key=lambda d: (size[d], d))
    q = {d: min(4, i * 5 // len(order)) for i, d in enumerate(order)}
    cells = defaultdict(list)
    for d in docs:
        cells[(q[d], dmg[d])].append(d)
    picks = []
    for qi in range(5):
        for dm in (True, False):
            pool = sorted(cells[(qi, dm)])
            if pool:
                picks += rng.sample(pool, min(2, len(pool)))
    while len(picks) < 20:
        extra = rng.choice([d for d in docs if d not in picks])
        picks.append(extra)
    picks = picks[:20]

    rid = {d: f"R{i:02d}" for i, d in enumerate(sorted(picks), 1)}
    subs = C.claude_submission_paths()
    os.makedirs(SCRATCH, exist_ok=True)
    meta = {}
    for d in picks:
        tj, pdf, rdir = paper_sources(d, set(roster), subs)
        dd = os.path.join(SCRATCH, rid[d]); os.makedirs(dd, exist_ok=True)
        t = json.load(open(tj))
        open(os.path.join(dd, "paper_text.txt"), "w").write(t.get("paper_text") or "")
        json.dump(t.get("tables"), open(os.path.join(dd, "tables_parsed.json"), "w"), indent=1, ensure_ascii=False)
        json.dump({"compound_labels": t.get("compound_labels"),
                   "page_evidence_summary": (t.get("page_evidence") or {}).get("summary")},
                  open(os.path.join(dd, "labels_and_packet_notes.json"), "w"), indent=1, ensure_ascii=False)
        if pdf:
            shutil.copyfile(pdf, os.path.join(dd, "paper.pdf"))
        n_png = 0
        if rdir and os.path.isdir(rdir):
            pp = os.path.join(dd, "rendered_pages"); os.makedirs(pp, exist_ok=True)
            for f in sorted(os.listdir(rdir)):
                if f.lower().endswith((".png", ".jpg")):
                    shutil.copyfile(os.path.join(rdir, f), os.path.join(pp, f)); n_png += 1
        meta[rid[d]] = {"paper_id": d, "quintile": q[d], "packet_damage": dmg[d],
                        "mean_pairs": size[d], "stratum": roster[d]["stratum"],
                        "has_pdf": bool(pdf), "n_rendered_pages": n_png}

    # phase 2 payload: both readings, unlabelled, X/Y order randomised per paper
    recs_g = R.gpt_records(set(picks))
    recs_c = R.claude_records(set(picks))
    byp = defaultdict(lambda: {"gpt": [], "claude": []})
    for r in recs_g.values():
        byp[r["paper_id"]]["gpt"].append(r)
    for r in recs_c.values():
        byp[r["paper_id"]]["claude"].append(r)
    rng2 = random.Random(SEED + 202)
    xy = {}
    p2root = os.path.join(SCRATCH, "_phase2"); os.makedirs(p2root, exist_ok=True)
    for d in picks:
        first = rng2.choice(["gpt", "claude"])
        second = "claude" if first == "gpt" else "gpt"
        xy[rid[d]] = {"X": first, "Y": second}

        def strip(r):
            return {"compound_before": r["before_label"], "compound_after": r["after_label"],
                    "parent_smiles": r["parent_smiles"], "product_smiles": r["product_smiles"],
                    "episode": r["episode"], "pair": r["pair"], "outcomes": r["outcomes"]}
        json.dump({"paper": rid[d],
                   "reading_X": [strip(r) for r in byp[d][first]],
                   "reading_Y": [strip(r) for r in byp[d][second]]},
                  open(os.path.join(p2root, f"{rid[d]}_readings.json"), "w"),
                  indent=1, ensure_ascii=False)

    json.dump({"seed": SEED, "n": len(picks), "recall_id_map_DO_NOT_SHIP": rid,
               "xy_assignment_DO_NOT_SHIP": xy, "meta": meta,
               "phase1_root": SCRATCH, "phase2_root": p2root},
              open(os.path.join(OUT, "w4_recall_design.json"), "w"), indent=1)
    print(json.dumps({"n": len(picks),
                      "by_quintile": {str(k): sum(1 for d in picks if q[d] == k) for k in range(5)},
                      "damaged": sum(1 for d in picks if dmg[d]),
                      "with_pdf": sum(1 for v in meta.values() if v["has_pdf"])}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
