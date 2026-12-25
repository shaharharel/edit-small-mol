"""Does every quoted span actually appear in the paper it is quoted from?

Read-only. Touches no submission.

A worker's builder replaced a line break with a space inside a `change_quote`, and the
checker accepted it: quote verification is SHAPE-DEPENDENT, so some pair shapes are never
checked at all. That is the silent-error signature -- a quote that reads correctly, passes
validation, and does not exist in the source.

This asks the question directly, over every quoted field in the Claude cohort: is the
recorded string present in `paper_text` verbatim?

Three verdicts, kept apart, because conflating them is how a quote audit misleads:

  EXACT        the string is in paper_text as recorded.
  NORMALISED   it is absent as recorded but present after collapsing whitespace, or after
               NFKC folding. The evidence is real and the span is right; the transcription
               is lossy. This is the class the checker misses.
  ABSENT       not present under either reading. Either the quote does not come from this
               paper, or the paper's text layer does not contain what the reader saw --
               which is routine here, since tables arrive rastered and are read off renders.

ABSENT IS NOT AUTOMATICALLY AN ERROR, and must never be reported as one without checking
the packet's own damage first. A reader instructed to render a lost table is quoting a page
image; the sentence is in the PDF and not in `paper_text`. Counting those as fabricated
quotes would invert the finding and blame the reader for following the instruction.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import unicodedata
from collections import Counter

WS = re.compile(r"\s+")

# Fields that claim to be verbatim from the paper.
QUOTE_FIELDS_EPISODE = ("objective", "hypothesis", "strategy")  # each an object with .quote
# `pair_evidence` is NOT a quote -- it holds an enum such as `prose_names_pair`. Including it
# here produced 1,637 phantom "absent quotes", 61% of the first run's total, from one wrong
# assumption about a field name. Left documented rather than deleted: it is the third time in
# one day that I assumed a field's shape from its name instead of reading the contract.
QUOTE_FIELDS_PAIR = ("change_quote",)
QUOTE_FIELDS_OUTCOME = ()  # outcomes carry values, not quotes


# A word broken across a line break -- "1,4-benzoqui-\nnone" -- is rejoined by some readers
# and left split by others, and paper_text is inconsistent with both. Collapsing whitespace
# does not fix it: "benzoqui- none" and "benzoquinone" are still different strings.
DEHYPH = re.compile(r"-\s*\n\s*")


def _dehyphenate(s: str) -> str:
    return DEHYPH.sub("", s)


def _norm_ws(s: str) -> str:
    return WS.sub(" ", s).strip()


def _norm_hyph(s: str) -> str:
    """Whitespace-collapsed AND line-break hyphenation rejoined, on both sides."""
    return WS.sub(" ", _dehyphenate(s)).strip()


def _norm_full(s: str) -> str:
    return _norm_ws(unicodedata.normalize("NFKC", s))


# Page furniture that `paper_text` injects INTO THE MIDDLE OF SENTENCES at page breaks:
# a page number, the article DOI, the journal's running head, a figure caption. A reader
# quoting the sentence as a human reads it produces a string that is faithful to the paper
# and is NOT a substring of paper_text. That is the packet's defect, not the reader's.
FURNITURE = re.compile(
    r"(?:\s*\d{3,5}\s+)?https?://(?:dx\.)?doi\.org/\S+"
    r"|J\.\s*Med\.\s*Chem\.\s*\d{4},?\s*\d+,?\s*\d+[-‒-―]?\d*"
    r"|Journal of Medicinal Chemistry\s*(?:Article|Perspective)?"
    r"|ACS Publications"
    r"|Downloaded via[^\n]{0,120}"
    r"|pubs\.acs\.org/\S*",
    re.I,
)


def _strip_furniture(s: str) -> str:
    return _norm_ws(FURNITURE.sub(" ", s))


# Readers elide: "potent inhibitory activity against hDHODH and an ... improved LipE value".
# A substring match can NEVER match an elided quote, so scoring one as absent measures the
# matcher, not the record. Each segment must be present, in order, and non-trivial.
ELLIPSIS = re.compile(r"\s*(?:\.\.\.|…)\s*")


def _elided_segments_present(quote: str, hay: str, min_tokens: int = 3) -> bool:
    segs = [s for s in ELLIPSIS.split(quote) if s.strip()]
    if len(segs) < 2:
        return False
    h = _norm_ws(unicodedata.normalize("NFKC", _dehyphenate(hay)))
    pos = 0
    for seg in segs:
        s = _norm_ws(unicodedata.normalize("NFKC", _dehyphenate(seg)))
        # A one- or two-word fragment matches anywhere and proves nothing.
        if len(s.split(" ")) < min_tokens:
            continue
        i = h.find(s, pos)
        if i < 0:
            return False
        pos = i + len(s)
    return True


def _tokens(s: str) -> list[str]:
    return _norm_ws(unicodedata.normalize("NFKC", s)).split(" ")


def _gap_tolerant(quote: str, hay: str, max_inserted: int = 80) -> bool:
    """Do the quote's words appear IN ORDER in the haystack, allowing insertions?

    A regex cannot strip the furniture, because what gets spliced into a sentence at a page
    break includes whole figure captions of arbitrary length. So instead of trying to remove
    the interruption, allow it: the quote's token sequence must appear in order, with at most
    `max_inserted` foreign tokens total inside the span.

    Only used after the stricter readings fail. It answers 'is this sentence in the paper',
    not 'is this string in the field' -- different questions, reported separately.
    """
    qt = _tokens(quote)
    if len(qt) < 4:
        return False
    ht = _tokens(hay)
    # Anchor on the first token, then walk allowing bounded insertions.
    first = qt[0]
    starts = [i for i, w in enumerate(ht) if w == first]
    budget_cap = len(qt) + max_inserted
    for st in starts[:200]:
        qi, hi, inserted = 0, st, 0
        while qi < len(qt) and hi < len(ht) and hi - st < budget_cap:
            if ht[hi] == qt[qi]:
                qi += 1
            else:
                inserted += 1
                if inserted > max_inserted:
                    break
            hi += 1
        if qi == len(qt):
            return True
    return False


def classify(quote: str, haystacks: dict[str, str]) -> tuple[str, str | None]:
    """Return (verdict, which_haystack)."""
    if not quote or not quote.strip():
        return "EMPTY", None
    for name, hay in haystacks.items():
        if quote in hay:
            return "EXACT", name
    q_ws = _norm_ws(quote)
    for name, hay in haystacks.items():
        if q_ws in _norm_ws(hay):
            return "NORMALISED_WHITESPACE", name
    q_h = _norm_hyph(quote)
    for name, hay in haystacks.items():
        if q_h in _norm_hyph(hay):
            return "NORMALISED_LINEBREAK_HYPHENATION", name
    q_full = _norm_full(quote)
    for name, hay in haystacks.items():
        if q_full in _norm_full(hay):
            return "NORMALISED_UNICODE", name
    q_both = _norm_ws(unicodedata.normalize("NFKC", _dehyphenate(quote)))
    for name, hay in haystacks.items():
        if q_both in _norm_ws(unicodedata.normalize("NFKC", _dehyphenate(hay))):
            return "NORMALISED_UNICODE_AND_HYPHENATION", name
    if ELLIPSIS.search(quote):
        for name, hay in haystacks.items():
            if _elided_segments_present(quote, hay):
                return "ELIDED_QUOTE_ALL_SEGMENTS_PRESENT", name
        return "ELIDED_QUOTE_A_SEGMENT_IS_MISSING", None
    for name, hay in haystacks.items():
        if _gap_tolerant(quote, hay):
            return "PRESENT_ONCE_PAGE_FURNITURE_REMOVED", name
    return "ABSENT", None


def iter_quotes(sub: dict):
    for ep in sub.get("episodes") or []:
        if not isinstance(ep, dict):
            continue
        epid = ep.get("episode_id")
        for f in QUOTE_FIELDS_EPISODE:
            v = ep.get(f)
            if isinstance(v, dict) and v.get("quote"):
                yield f"episode.{f}", epid, v["quote"]
        for pr in ep.get("pair_changes") or []:
            if not isinstance(pr, dict):
                continue
            tag = f"{pr.get('before')}->{pr.get('after')}"
            for f in QUOTE_FIELDS_PAIR:
                v = pr.get(f)
                if isinstance(v, str) and v.strip():
                    yield f"pair.{f}", f"{epid}:{tag}", v
                elif isinstance(v, dict) and v.get("quote"):
                    yield f"pair.{f}", f"{epid}:{tag}", v["quote"]


def packet_damage(task: dict) -> dict:
    """What the packet itself says about its own losses, so ABSENT can be read in context."""
    pe = task.get("page_evidence") or {}
    return {
        "n_lost": pe.get("n_lost"),
        "n_raster": pe.get("n_raster"),
        "has_render_directives": bool(pe.get("render_directives")),
        "lost_tables": len(pe.get("lost_tables") or []),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/v93_claude_cohort/workspaces")
    ap.add_argument("--out", default="data/v93_audit/quote_verbatim.json")
    ap.add_argument("--limit", type=int, default=0, help="stop after N submissions (0 = all)")
    a = ap.parse_args()

    verdicts = Counter()
    by_field = Counter()
    absent_rows: list[dict] = []
    normalised_rows: list[dict] = []
    n_sub = 0
    no_task = 0

    subs = sorted(
        s for s in glob.glob(os.path.join(a.root, "claude_*/answers/*.json"))
        if not s.endswith(".meta.json")
    )
    for s in subs:
        if a.limit and n_sub >= a.limit:
            break
        doc = os.path.basename(s)[:-5]
        ws = s.split(os.sep)[-3]
        tpath = os.path.join(a.root, ws, "tasks", f"{doc}.json")
        if not os.path.exists(tpath):
            no_task += 1
            continue
        try:
            sub = json.load(open(s))
            task = json.load(open(tpath))
        except Exception:
            continue
        n_sub += 1

        hay = {}
        if isinstance(task.get("paper_text"), str):
            hay["paper_text"] = task["paper_text"]
        # Tables are quoted from too, in both shipped forms.
        for tk in ("tables", "tables_original"):
            tv = task.get(tk)
            if tv is not None:
                hay[tk] = json.dumps(tv, ensure_ascii=False)
        if not hay:
            continue

        dmg = None
        for field, where, q in iter_quotes(sub):
            v, src = classify(q, hay)
            verdicts[v] += 1
            by_field[f"{field}:{v}"] += 1
            if v.startswith("NORMALISED") and len(normalised_rows) < 400:
                normalised_rows.append(
                    {"workspace": ws, "paper": doc, "field": field, "at": where,
                     "verdict": v, "found_in": src, "quote_head": q[:120]}
                )
            elif v == "ABSENT" and len(absent_rows) < 400:
                if dmg is None:
                    dmg = packet_damage(task)
                absent_rows.append(
                    {"workspace": ws, "paper": doc, "field": field, "at": where,
                     "quote_head": q[:120], "packet_damage": dmg}
                )

    total = sum(verdicts.values())
    out = {
        "generated": "2026-12-24",
        "scope": f"{n_sub} Claude-2K submissions, {total} quoted spans",
        "submissions_without_a_task_packet": no_task,
        "verdicts": dict(verdicts),
        "rates": {k: (f"{100*v/total:.3f}%" if total else "n/a") for k, v in verdicts.items()},
        "by_field": dict(by_field),
        "how_to_read_this": {
            "EXACT": "present in the packet as recorded. Nothing to do.",
            "NORMALISED_*": (
                "the span is right and the evidence is real, but the transcription is lossy -- "
                "whitespace collapsed, or a codepoint folded. THIS is the class the checker misses, "
                "because quote verification is shape-dependent and some pair shapes are never checked. "
                "Harmless for reading, wrong for anything that re-locates the span by offset."
            ),
            "PRESENT_ONCE_PAGE_FURNITURE_REMOVED": (
                "The sentence IS in the paper. It is not a substring of paper_text because paper_text "
                "injects a page number, the article DOI, a running head or a figure caption INTO THE "
                "MIDDLE OF THE SENTENCE at a page break. The reader quoted what a human reads; the "
                "packet stored what a parser produced. This is a packet defect, not a quote defect -- "
                "but it breaks any downstream step that re-locates a quote by substring match."
            ),
            "ABSENT": (
                "NOT automatically an error. Readers were instructed to recover rastered tables from "
                "page renders, so a sentence can be in the PDF and absent from paper_text by design. "
                "Each row carries the packet's own damage report; read them together. "
                "Only an ABSENT quote in an UNDAMAGED packet needs explaining."
            ),
        },
        "examples_normalised": normalised_rows,
        "examples_absent": absent_rows,
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2)
    print(json.dumps({"scope": out["scope"], "verdicts": out["verdicts"], "rates": out["rates"]}, indent=2))
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
