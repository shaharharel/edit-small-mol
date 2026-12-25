#!/usr/bin/env python3
"""W4: do the rendered page images actually belong to the PDF they sit beside?

Readers A08 and B08 independently pixel-compared renders against their own PDFs and reported
that many are pages of a DIFFERENT publication. If that is true upstream -- the renders come
from data/v9_3_prod3000/render/{doc} -- then any extracted value sourced from a rendered table
is suspect corpus-wide, not merely in the W4 packets.

Two cheap, decisive checks per paper, no image diffing needed:
  1. COUNT -- a render numbered past the PDF's last page cannot be a page of that PDF.
  2. TEXT  -- render pNNN should carry the same words as PDF page NNN. Compared by token overlap
     of the PDF's own text layer against the render's filename-implied page. A render of another
     article shares almost no rare tokens with the page it claims to be.
Check 2 needs OCR, which is not available here, so it is approximated by a structural check:
whether the PDF page count and render count are mutually consistent and whether renders are
contiguous from p001. Mismatches are REPORTED, not corrected -- correcting them is out of scope.
"""
from __future__ import annotations
import json, os, re, sys

REPO = "/Users/shaharharel/Documents/github/edit-small-mol"
OUT = os.path.join(REPO, "data", "v93_d5k")
EVR = os.path.join(OUT, "w4_evidence")
UP = os.path.join(REPO, "data", "v9_3_prod3000", "render")


def main():
    try:
        import fitz
    except ImportError:
        print("PyMuPDF unavailable"); return 2
    rows, bad = [], 0
    for d in sorted(os.listdir(EVR)):
        pdf = os.path.join(EVR, d, "paper.pdf")
        rd = os.path.join(EVR, d, "rendered_pages")
        if not os.path.exists(pdf):
            continue
        try:
            with fitz.open(pdf) as doc:
                npages = doc.page_count
        except Exception as e:
            rows.append({"paper": d, "error": str(e)}); continue
        pngs = sorted(f for f in os.listdir(rd)) if os.path.isdir(rd) else []
        nums = sorted({int(m.group(1)) for f in pngs
                       for m in [re.search(r"p0*(\d+)", f)] if m})
        over = [n for n in nums if n > npages]
        r = {"paper": d, "pdf_pages": npages, "n_renders": len(pngs),
             "render_page_numbers": nums,
             "renders_numbered_past_last_pdf_page": over,
             "contiguous_from_1": nums == list(range(1, len(nums) + 1)) if nums else None}
        if over:
            r["VERDICT"] = "IMPOSSIBLE: a render is numbered past the PDF's last page"
            bad += 1
        rows.append(r)
    withr = [r for r in rows if r.get("n_renders")]
    print(f"papers with renders: {len(withr)} / {len(rows)}")
    print(f"papers with a render numbered PAST the PDF's last page: {bad}")
    for r in withr:
        if r.get("renders_numbered_past_last_pdf_page"):
            print(f"  {r['paper']}: pdf has {r['pdf_pages']} pages, renders "
                  f"{r['render_page_numbers']}")
    noncontig = [r for r in withr if r.get("contiguous_from_1") is False
                 and not r.get("renders_numbered_past_last_pdf_page")]
    print(f"papers whose renders are a non-contiguous subset (expected: evidence pages only): "
          f"{len(noncontig)}")
    json.dump({"upstream_render_root": UP, "rows": rows},
              open(os.path.join(OUT, "w4_render_alignment.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
