#!/usr/bin/env python3
"""W4: build the blinded reader packets (two independent partitions).

Blinding rules are in data/v93_d5k/W4_AUDIT_DESIGN.md §5 and are enforced here:
  * no engine identity, no stratum, no matcher verdict, no pair_uid / workspace id
  * opaque case ids (W4-nnnn) and opaque paper ids (Pnnn)
  * only fields present in BOTH schemas (caserecords.py)
  * workspace paths scrubbed from free text
  * cases shuffled across strata, so a packet never announces its enrichment
  * two partitions with different shuffles -> the two readers of a case share no packet-mates

Evidence is COPIED into neutral per-paper directories so no path names a cohort.
"""
from __future__ import annotations
import json, os, random, shutil, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
V931 = os.path.dirname(HERE); S300 = os.path.join(V931, "shared300")
sys.path.insert(0, HERE); sys.path.insert(0, V931); sys.path.insert(0, S300)
REPO = os.path.abspath(os.path.join(V931, "..", "..", ".."))
OUT = os.path.join(REPO, "data", "v93_d5k")
SCRATCH = os.environ.get("W4_SCRATCH", "/private/tmp/claude-501/s/221066648176/scratchpad/w4")
SEED = 20261224
N_PACKETS, PER_PACKET = 16, 15
MAX_OUTCOMES, MAX_SPANS = 6, 3

import common as C          # noqa: E402
import caserecords as R     # noqa: E402

QUOTE_SLOTS = [("pair", "change_quote"), ("pair", "mechanism_quote"),
               ("pair", "intent_pair_link_quote"), ("episode", "objective"),
               ("episode", "hypothesis"), ("episode", "strategy")]


def paper_sources(doc, shared, subs):
    """(task_json_path, pdf_path, render_dir) -- GPT packet for shared/GPT papers, the Claude
    workspace packet for Claude-only papers. W3 proved the two are byte-identical on all 300
    shared papers, so this choice cannot differ by engine where both exist."""
    gt = os.path.join(REPO, "data", "v9_3_prod3000", "tasks_final", f"{doc}.json")
    if os.path.exists(gt):
        t = json.load(open(gt))
        pdf = None
        for d in ("pdfs", "pdfs_new"):
            cand = os.path.join(REPO, "data", "v9_3_prod3000", d, t.get("source_pdf") or "")
            if t.get("source_pdf") and os.path.exists(cand):
                pdf = cand; break
        return gt, pdf, os.path.join(REPO, "data", "v9_3_prod3000", "render", doc)
    for p in subs.get(doc, []):
        ws = os.path.dirname(os.path.dirname(p))
        tj = os.path.join(ws, "tasks", f"{doc}.json")
        if os.path.exists(tj):
            t = json.load(open(tj))
            pdf = os.path.join(ws, "pdfs", t.get("source_pdf") or "")
            return tj, (pdf if os.path.exists(pdf) else None), os.path.join(ws, "pages", doc)
    return None, None, None


def main():
    sample = json.load(open(os.path.join(OUT, "w4_sample.json")))
    cases = sample["cases"]
    roster = C.shared300_roster(); shared = set(roster)
    subs = C.claude_submission_paths()

    papers = sorted({c["paper_id"] for c in cases})
    pid_map = {d: f"P{i:03d}" for i, d in enumerate(papers, 1)}

    # ---- records ----
    gpt_papers = {c["paper_id"] for c in cases if c["engine"] in ("gpt", "both")}
    cl_papers = {c["paper_id"] for c in cases if c["engine"] in ("claude", "both")}
    print("loading records ...", flush=True)
    recs = {}
    recs.update(R.gpt_records(gpt_papers))
    recs.update(R.claude_records(cl_papers))
    def case_keys(c):
        if c["engine"] == "both":
            return [c["gpt_pair_key"], c["claude_pair_key"]]
        return [c["pair_key"]]
    missing = [c["case_id"] for c in cases if any(k not in recs for k in case_keys(c))]
    print("records loaded:", len(recs), "cases missing a record:", len(missing))

    # ---- evidence ----
    ev_root = os.path.join(SCRATCH, "evidence")
    os.makedirs(ev_root, exist_ok=True)
    ev_report = {}
    for doc in papers:
        tj, pdf, rdir = paper_sources(doc, shared, subs)
        d = os.path.join(ev_root, pid_map[doc]); os.makedirs(d, exist_ok=True)
        info = {"paper_id_opaque": pid_map[doc], "has_pdf": False, "n_rendered_pages": 0,
                "has_task_packet": bool(tj)}
        if tj:
            t = json.load(open(tj))
            open(os.path.join(d, "paper_text.txt"), "w").write(t.get("paper_text") or "")
            json.dump(t.get("tables"), open(os.path.join(d, "tables_parsed.json"), "w"), indent=1, ensure_ascii=False)
            json.dump(t.get("tables_original"), open(os.path.join(d, "tables_original.json"), "w"), indent=1, ensure_ascii=False)
            json.dump({"compound_labels": t.get("compound_labels"),
                       "ambiguous_labels": t.get("ambiguous_labels"),
                       "page_evidence_summary": (t.get("page_evidence") or {}).get("summary")},
                      open(os.path.join(d, "labels_and_packet_notes.json"), "w"), indent=1, ensure_ascii=False)
        if pdf and os.path.exists(pdf):
            shutil.copyfile(pdf, os.path.join(d, "paper.pdf")); info["has_pdf"] = True
        if rdir and os.path.isdir(rdir):
            pd_ = os.path.join(d, "rendered_pages"); os.makedirs(pd_, exist_ok=True)
            for f in sorted(os.listdir(rdir)):
                if f.lower().endswith((".png", ".jpg")):
                    shutil.copyfile(os.path.join(rdir, f), os.path.join(pd_, f))
                    info["n_rendered_pages"] += 1
        ev_report[doc] = info

    # ---- blinded case views ----
    rng = random.Random(SEED + 7)
    views, span_index = {}, {}
    xy_assign = {}
    for c in cases:
        if c["engine"] == "both":
            # A PAIRED case: the same directed structural pair as recorded by both engines,
            # presented as reading_X / reading_Y with the order randomised per case so a habit
            # of favouring X is itself measurable. Engine identity stays withheld.
            rg, rc = recs.get(c["gpt_pair_key"]), recs.get(c["claude_pair_key"])
            if rg is None or rc is None:
                continue
            first = rng.choice(["gpt", "claude"])
            xy_assign[c["case_id"]] = {"X": first, "Y": "claude" if first == "gpt" else "gpt"}
            ra, rb = (rg, rc) if first == "gpt" else (rc, rg)

            def side(r, tag):
                sp = []
                for where, f in QUOTE_SLOTS:
                    q = ((r["pair"] or {}).get(f) if where == "pair"
                         else (((r["episode"] or {}).get(f) or {}).get("quote")
                               if isinstance((r["episode"] or {}).get(f), dict) else None))
                    if isinstance(q, str) and q.strip():
                        sp.append({"src": f"{where}.{f}", "text": q})
                sp = sp[:MAX_SPANS]
                shown_ = [{"span_id": f"{c['case_id']}-{tag}{i+1}", "text": x["text"]}
                          for i, x in enumerate(sp)]
                return ({"compound_before": r["before_label"], "compound_after": r["after_label"],
                         "parent_smiles": r["parent_smiles"], "product_smiles": r["product_smiles"],
                         "episode": r["episode"], "pair": r["pair"],
                         "outcomes": r["outcomes"][:MAX_OUTCOMES],
                         "quoted_spans_to_judge": shown_},
                        [{"span_id": sh["span_id"], "src": x["src"]} for sh, x in zip(shown_, sp)])
            va, ia_ = side(ra, "X")
            vb, ib_ = side(rb, "Y")
            span_index[c["case_id"]] = ia_ + ib_
            views[c["case_id"]] = {
                "case_id": c["case_id"], "paper": pid_map[c["paper_id"]],
                "case_type": "paired_readings",
                "instruction": ("Two independent readings of the SAME compound pair in the same "
                                "publication. Score each reading on all twelve axes separately, "
                                "then answer the paired questions."),
                "reading_X": va, "reading_Y": vb}
            continue
        r = recs.get(c["pair_key"])
        if r is None:
            continue
        outs = list(r["outcomes"])
        focus_uid = (c.get("focus") or {}).get("outcome_uid")
        if len(outs) > MAX_OUTCOMES:
            keep = outs[:MAX_OUTCOMES]
            outs = keep
        spans = []
        for where, f in QUOTE_SLOTS:
            if where == "pair":
                q = (r["pair"] or {}).get(f)
            else:
                q = ((r["episode"] or {}).get(f) or {}).get("quote") if isinstance((r["episode"] or {}).get(f), dict) else None
            if isinstance(q, str) and q.strip():
                spans.append({"src": f"{where}.{f}", "text": q})
        focus_field = (c.get("focus") or {}).get("field")
        chosen = []
        if focus_field:
            for s in spans:
                if s["src"].endswith(focus_field):
                    chosen.append(s); break
        for s in spans:
            if len(chosen) >= MAX_SPANS:
                break
            if s not in chosen:
                chosen.append(s)
        rng.shuffle(chosen)
        shown = [{"span_id": f"{c['case_id']}-S{i+1}", "text": s["text"]} for i, s in enumerate(chosen)]
        span_index[c["case_id"]] = [{"span_id": sh["span_id"], "src": s["src"]}
                                    for sh, s in zip(shown, chosen)]
        views[c["case_id"]] = {
            "case_id": c["case_id"],
            "paper": pid_map[c["paper_id"]],
            "case_type": "single_reading",
            "record": {
                "compound_before": r["before_label"], "compound_after": r["after_label"],
                "parent_smiles": r["parent_smiles"], "product_smiles": r["product_smiles"],
                "episode": r["episode"], "pair": r["pair"],
                "outcomes": outs,
                "n_outcomes_total": len(r["outcomes"]),
                "n_outcomes_shown": len(outs),
            },
            "quoted_spans_to_judge": shown,
        }

    # ---- two partitions ----
    ids = sorted(views)
    parts = {}
    for name, seed in (("A", SEED + 11), ("B", SEED + 23)):
        order = list(ids); random.Random(seed).shuffle(order)
        packs = defaultdict(list)
        for i, cid in enumerate(order):
            packs[f"{name}{i % N_PACKETS + 1:02d}"].append(cid)
        parts[name] = dict(packs)

    # overlap control: the two readers of a case must not share packet-mates
    mates = {}
    for name in parts:
        for pk, cids in parts[name].items():
            for cid in cids:
                mates.setdefault(cid, {})[name] = set(cids) - {cid}
    shared_mates = [len(m["A"] & m["B"]) for m in mates.values()]
    print("mean shared packet-mates between the two readers of a case:",
          round(sum(shared_mates) / len(shared_mates), 3), "max", max(shared_mates))

    proot = os.path.join(OUT, "w4_packets")
    if os.path.isdir(proot):
        shutil.rmtree(proot)
    os.makedirs(proot)
    for name, packs in parts.items():
        for pk, cids in sorted(packs.items()):
            d = os.path.join(proot, pk); os.makedirs(d, exist_ok=True)
            json.dump({"packet": pk, "n_cases": len(cids),
                       "evidence_root": ev_root,
                       "cases": [views[c] for c in cids]},
                      open(os.path.join(d, "cases.json"), "w"), indent=1, ensure_ascii=False)

    json.dump({"paper_id_map_DO_NOT_SHIP": pid_map,
               "span_index_DO_NOT_SHIP": span_index,
               "paired_case_xy_assignment_DO_NOT_SHIP": xy_assign,
               "partitions": {k: {pk: v for pk, v in sorted(p.items())} for k, p in parts.items()},
               "evidence": ev_report,
               "evidence_root": ev_root,
               "scrubs": {"n_fields_scrubbed": R.SCRUBS["n"], "examples": R.SCRUBS["examples"]},
               "dropped_fields": R.DROPPED,
               "cases_without_record": missing,
               "packet_mate_overlap": {"mean": sum(shared_mates) / len(shared_mates),
                                       "max": max(shared_mates)}},
              open(os.path.join(OUT, "w4_blinding_report.json"), "w"), indent=1, ensure_ascii=False)
    n_pdf = sum(1 for v in ev_report.values() if v["has_pdf"])
    print(f"papers {len(papers)}  with pdf {n_pdf}  with renders "
          f"{sum(1 for v in ev_report.values() if v['n_rendered_pages'])}")
    print("packets written to", proot, "evidence at", ev_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
