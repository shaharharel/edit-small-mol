#!/usr/bin/env python3
"""Step 1: were the two engines' PACKET and RENDERING inputs genuinely identical?

The mandate makes this the gate on every yield comparison that follows: "If the two engines
received different packets for a shared paper -- different table reconstructions, different
page_evidence, different compound_labels -- then a yield difference is partly an input
difference."

What is compared, per shared paper, GPT ``tasks_final/{doc}.json`` vs the Claude workspace's
``tasks/{doc}.json``:

  * paper_text                     -- sha256 of the NFKC-normalised text, and raw sha256
  * tables / tables_original       -- sha256 of a canonical JSON dump
  * page_evidence                  -- sha256, plus its summary counters field by field
  * compound_labels (+ _mined)     -- sorted set comparison
  * table_selection / repair       -- sha256
  * n_tables / n_tables_original / n_compound_labels / doi / source_pdf

Read-only. Nothing is written outside data/v93_d5k/.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import unicodedata
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from common import (CLAUDE_ROOT, GPT_TASKS, OUT, REPO, claude_submission_paths,  # noqa: E402
                    shared300_roster)

import glob  # noqa: E402

FIELDS_HASHED = ("paper_text", "tables", "tables_original", "tables_rebuilt_only",
                 "page_evidence", "table_selection", "repair", "compound_labels",
                 "compound_labels_mined", "compound_labels_mined_detail",
                 "ambiguous_labels")
FIELDS_SCALAR = ("doc_id", "doi", "n_tables", "n_tables_original", "n_compound_labels",
                 "source_pdf")


def sha(obj) -> str:
    if obj is None:
        return "ABSENT"
    if isinstance(obj, str):
        b = obj.encode("utf-8", "surrogatepass")
    else:
        b = json.dumps(obj, sort_keys=True, ensure_ascii=False,
                       separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(b).hexdigest()[:16]


def sha_nfkc(s) -> str:
    if not isinstance(s, str):
        return "ABSENT"
    t = unicodedata.normalize("NFKC", s)
    t = " ".join(t.split())
    return hashlib.sha256(t.encode("utf-8")).hexdigest()[:16]


def claude_task_index() -> dict:
    """doc -> [task packet paths]. A paper read twice has a packet in each workspace."""
    idx = defaultdict(list)
    for p in sorted(glob.glob(f"{CLAUDE_ROOT}/claude_*/tasks/*.json")):
        idx[os.path.basename(p)[:-5]].append(p)
    return dict(idx)


def main():
    roster = shared300_roster()
    ctasks = claude_task_index()
    csubs = claude_submission_paths()

    per_paper = {}
    field_diff = Counter()
    status = Counter()

    for doc, meta in sorted(roster.items()):
        gpath = os.path.join(GPT_TASKS, f"{doc}.json")
        cpaths = ctasks.get(doc, [])
        rec = {"stratum": meta["stratum"],
               "gpt_packet_present": os.path.exists(gpath),
               "claude_packets_staged": len(cpaths),
               "claude_submissions_delivered": len(csubs.get(doc, []))}
        if not os.path.exists(gpath) or not cpaths:
            rec["verdict"] = "packet_missing_one_side"
            status["packet_missing_one_side"] += 1
            per_paper[doc] = rec
            continue
        g = json.load(open(gpath))
        diffs = []
        # Claude may hold more than one staged packet for a double-read paper: compare EVERY
        # one against GPT, so an asymmetry in only the second reading is still caught.
        claude_internal_identical = True
        c_hashes_all = []
        for cp in cpaths:
            c = json.load(open(cp))
            ch = {f: sha(c.get(f)) for f in FIELDS_HASHED}
            ch["paper_text_nfkc"] = sha_nfkc(c.get("paper_text"))
            for f in FIELDS_SCALAR:
                ch[f] = c.get(f)
            c_hashes_all.append(ch)
        if len({json.dumps(h, sort_keys=True) for h in c_hashes_all}) > 1:
            claude_internal_identical = False
        gh = {f: sha(g.get(f)) for f in FIELDS_HASHED}
        gh["paper_text_nfkc"] = sha_nfkc(g.get("paper_text"))
        for f in FIELDS_SCALAR:
            gh[f] = g.get(f)
        ch = c_hashes_all[0]
        for f in list(FIELDS_HASHED) + ["paper_text_nfkc"] + list(FIELDS_SCALAR):
            if gh[f] != ch[f]:
                diffs.append(f)
                field_diff[f] += 1
        rec["claude_internal_packets_identical"] = claude_internal_identical
        rec["differing_fields"] = diffs
        rec["verdict"] = "identical" if not diffs else "differs:" + ",".join(diffs)
        status["identical" if not diffs else "differs"] += 1
        # keep the page_evidence summary side by side regardless: it drives render dependence
        gpe = (g.get("page_evidence") or {}).get("summary") or {}
        cpe = (json.load(open(cpaths[0])).get("page_evidence") or {}).get("summary") or {}
        rec["page_evidence_summary_gpt"] = gpe
        rec["page_evidence_summary_identical"] = (gpe == cpe)
        rec["n_lost_tables_announced"] = gpe.get("n_lost")
        rec["n_inconclusive"] = gpe.get("n_inconclusive")
        rec["n_raster"] = gpe.get("n_raster")
        per_paper[doc] = rec

    out = {
        "date": "2026-12-24",
        "workstream": "W3 shared-300 controlled comparison, step 1",
        "question": "Were the packet and rendering inputs genuinely identical between engines?",
        "method": {
            "gpt_packets": GPT_TASKS,
            "claude_packets": f"{CLAUDE_ROOT}/claude_*/tasks/",
            "fields_hashed": list(FIELDS_HASHED) + ["paper_text_nfkc"],
            "fields_compared_verbatim": list(FIELDS_SCALAR),
            "command": ("conda run -n quris python experiments/covalentformer/v9_3_1/"
                        "shared300/run_packet_identity.py"),
        },
        "roster": {
            "shared_papers_in_draw": len(roster),
            "gpt_double_read_stratum": sum(1 for m in roster.values()
                                           if m["stratum"] == "gpt_double_read"),
            "remaining_production_stratum": sum(1 for m in roster.values()
                                                if m["stratum"] == "remaining_production"),
        },
        "verdict_counts": dict(status),
        "differing_field_counts": dict(field_diff.most_common()),
        "per_paper": per_paper,
    }
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "shared300_packet_identity.json")
    with open(p, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: out[k] for k in
                      ("roster", "verdict_counts", "differing_field_counts")}, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
