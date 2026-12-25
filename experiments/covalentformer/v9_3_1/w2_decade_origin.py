"""Apportion the x1000 measurement discrepancies across their four possible origins.

The four origins, which must be scored SEPARATELY because they imply different actions:

1. ``extraction``    the extractor misread a unit or value that the source renders correctly.
2. ``normalization`` our pipeline converted a correctly-read value wrongly.
3. ``chembl``        ChEMBL's own record carries the factor.
4. ``text_layer``    the source PDF's extractable text disagrees with what the PDF RENDERS --
                     typically a symbol font whose glyph draws as the micro sign but whose
                     ToUnicode maps to 'm'. An extractor who records what the text layer says is
                     FAITHFUL and the value is still wrong by 1000x. Attributing such a case to
                     the extractor would be a false finding.

Origin 4 is detected mechanically rather than by eye. In a confirmed case
(10.1016/j.ejmech.2017.11.065) every one of the 24 'mM' occurrences has its micro prefix in a
DIFFERENT FONT from the molar 'M' -- prefix AdvP3F4C13, molar AdvOT863180fb -- and no span
anywhere in the document contains a contiguous 'mM'. That font split is the detector.

NEGATIVE CONTROL. The detector is run on affected AND unaffected papers. A detector that fires
everywhere proves nothing, so the control group's firing rate is reported next to the affected
group's and the difference is the evidence.
"""
from __future__ import annotations

import glob
import os
import re
import sys
from collections import Counter

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

PDF_DIRS = [
    os.path.join(REPO, "data", "v9_3_prod3000", "pdfs"),
    os.path.join(REPO, "data", "v9_repr100", "pdfs"),
]
MU = ("µ", "μ")


def find_pdf(doi: str):
    stem = str(doi).replace("/", "_")
    for d in PDF_DIRS:
        hits = glob.glob(os.path.join(d, f"{stem}__*.pdf")) or glob.glob(
            os.path.join(d, f"{stem}*.pdf"))
        if hits:
            return hits[0]
    return None


def probe(path: str) -> dict:
    """Measure the unit spellings in the text layer and the font-split signature."""
    import fitz
    doc = fitz.open(path)
    text = "".join(p.get_text() for p in doc)
    out = {
        "pages": len(doc),
        "chars": len(text),
        "txt_mM": text.count("mM"),
        "txt_uM": sum(text.count(m + "M") for m in MU),
        "txt_nM": text.count("nM"),
        "txt_pM": text.count("pM"),
        "split_mM_same_font": 0,
        "split_mM_diff_font": 0,
        "contiguous_mM_spans": 0,
        "prefix_fonts": Counter(),
    }
    for pno in range(len(doc)):
        for blk in doc[pno].get_text("dict")["blocks"]:
            for ln in blk.get("lines", []):
                sps = ln.get("spans", [])
                for i, sp in enumerate(sps):
                    if "mM" in sp["text"]:
                        out["contiguous_mM_spans"] += sp["text"].count("mM")
                    if sp["text"].rstrip().endswith("m") and i + 1 < len(sps) \
                            and sps[i + 1]["text"].lstrip().startswith("M"):
                        if sp["font"] != sps[i + 1]["font"]:
                            out["split_mM_diff_font"] += 1
                            out["prefix_fonts"][sp["font"]] += 1
                        else:
                            out["split_mM_same_font"] += 1
    doc.close()
    out["prefix_fonts"] = dict(out["prefix_fonts"])
    # The signature: the text layer offers 'mM' but never a contiguous one, and the prefix comes
    # from a font other than the one carrying the 'M'.
    out["text_layer_signature"] = bool(
        out["split_mM_diff_font"] > 0 and out["contiguous_mM_spans"] == 0)
    return out


def run(n_control: int = 40) -> "object":
    import numpy as np
    import pandas as pd

    mv = pd.read_parquet(os.path.join(REPO, "data/v93_d5k/measurement_validation.parquet"))
    papers = pd.read_parquet(os.path.join(REPO, "data/v93_production_reference/tables/papers.parquet"))
    doi = papers.set_index("paper_id").doi.to_dict()

    comp = mv[mv.match_state == "comparable"]
    per = comp.paper_id.value_counts()
    affected = sorted(comp[comp.decade_label == "1000x"].paper_id.unique())

    # Control: papers with a comparable record and NO decade error, matched on record count so the
    # groups are comparable in how much evidence each paper contributes.
    clean = [p for p in per.index if p not in set(affected)]
    tgt = per[affected].median()
    ctrl = sorted(clean, key=lambda p: abs(per[p] - tgt))[:n_control]

    rows = []
    for grp, ids in (("affected", affected), ("control", ctrl)):
        for pid in ids:
            d = doi.get(pid)
            p = find_pdf(d) if d else None
            rec = {"paper_id": pid, "doi": d, "group": grp,
                   "n_comparable": int(per.get(pid, 0)),
                   "n_1000x": int((comp[(comp.paper_id == pid)].decade_label == "1000x").sum()),
                   "pdf": os.path.basename(p) if p else None}
            if p:
                try:
                    rec.update(probe(p))
                except Exception as e:                       # noqa: BLE001
                    rec["probe_error"] = str(e)[:120]
            rows.append(rec)
    df = pd.DataFrame(rows)
    out = os.path.join(REPO, "data/v93_d5k/decade_origin_probe.parquet")
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype("string")
    df.to_parquet(out, index=False)
    print(f"wrote {out}: {len(df)} papers", flush=True)
    return df


if __name__ == "__main__":
    import pandas as pd
    df = run()
    for g in ("affected", "control"):
        s = df[df.group == g]
        got = s[s.pdf.notna()]
        print(f"\n=== {g}: {len(s)} papers, {len(got)} with a PDF on disk ===")
        if not len(got):
            continue
        sig = got.text_layer_signature.astype(str).eq("True").sum()
        print(f"  text-layer signature fires: {sig}/{len(got)} ({100*sig/len(got):.1f}%)")
        print(f"  median txt_mM {got.txt_mM.astype(float).median():.0f}  "
              f"txt_uM {got.txt_uM.astype(float).median():.0f}  "
              f"txt_nM {got.txt_nM.astype(float).median():.0f}")
        print(f"  papers whose text layer has mM>0 and uM==0: "
              f"{((got.txt_mM.astype(float)>0)&(got.txt_uM.astype(float)==0)).sum()}")
