#!/usr/bin/env python3
"""Dump a v9.3.1 task packet's paper text + tables to plain text for reading.

Read-only helper for auditing: `python dump_packet_text.py doc_74365 [outfile]`
"""
import json, sys, os

PK = "data/v9_3_1_confirm/tasks_v931/%s.json"


def dump(doc_id, out=None):
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))))
    d = json.load(open(os.path.join(root, PK % doc_id)))
    buf = [f"=== {doc_id}  doi={d.get('doi')} ===",
           f"compound_labels: {d.get('compound_labels')}",
           f"ambiguous_labels: {d.get('ambiguous_labels')}", ""]
    for t in (d.get("tables") or []):
        buf.append(f"--- TABLE (shipped) {t.get('table_id') or t.get('id')} ---")
        buf.append(json.dumps(t, indent=1, ensure_ascii=False))
    for t in (d.get("tables_original") or []):
        tid = t.get("table_id") or t.get("id")
        buf.append(f"--- TABLE (original) {tid} ---")
        buf.append(json.dumps(t, indent=1, ensure_ascii=False)[:20000])
    buf.append("\n--- table_selection ---")
    buf.append(json.dumps(d.get("table_selection"), indent=1, ensure_ascii=False))
    buf.append("\n--- page_evidence.summary / lost_tables ---")
    pe = d.get("page_evidence") or {}
    buf.append(json.dumps({k: pe.get(k) for k in ("summary", "lost_tables", "note")},
                          indent=1, ensure_ascii=False)[:6000])
    buf.append("\n=== PAPER TEXT ===\n")
    buf.append(d.get("paper_text") or "")
    s = "\n".join(buf)
    if out:
        open(out, "w").write(s)
        print(f"wrote {out} ({len(s)} chars)")
    else:
        sys.stdout.write(s)


if __name__ == "__main__":
    dump(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
