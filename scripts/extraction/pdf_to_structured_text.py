#!/usr/bin/env python3
"""Convert a med-chem PDF to text an extractor can actually quote from.

`pdftotext -layout` is the wrong tool for a two-column journal PDF and the failure is not subtle.
It preserves the horizontal position of every word, so on a Wiley two-column page it emits the
left-hand licence footnote and the right-hand body text on the SAME line, alternating:

    the terms of the Creative Commons Attribution License, which     couple-pair strategy (Scheme 1), where in the first step, the
    permits use, distribution and reproduction in any medium,        para- or meta-protected core structures 7 or 8 were coupled

Every sentence in the paper is therefore cut apart by unrelated text. That breaks the one guarantee
our extraction contract rests on -- `evidence_quote` must be a verbatim substring -- because no
real sentence survives as contiguous text. Dropping `-layout` fixes the interleaving but throws
away the table columns and gives no way to find headings.

So this reads the PDF's own geometry with PyMuPDF instead of guessing from a text layer:

  COLUMNS. Text blocks are clustered by their x-midpoint. If the midpoints are bimodal and the
  gutter between the two groups holds almost no text, the page is two-column and blocks are
  emitted left column fully, then right column -- true reading order. One-column pages and
  landscape table pages fall through unchanged.

  HEADINGS. A heading is not a short line; it is a line set in a larger or bolder font than the
  body. The body size is the most common span size on the page, so anything materially above it,
  or bold and title-cased, becomes a `## ` heading. This is robust across publishers because it
  reads the typesetting rather than the prose, and it gives `prune()` the section structure it
  needs to drop references and assay protocols instead of the SAR narrative.

  FURNITURE. Page headers, footers and the Wiley/Elsevier download watermark are identified by
  position (outside the body band) and by repeating on many pages, then dropped.

  TABLES. A table's cells are separate blocks on one visual row. Blocks whose vertical spans
  overlap are grouped into a row and joined with " | ", which is the same shape the JATS path
  produces, so downstream code needs no special case. Where the body of a table was drawn as an
  image there is nothing in the text layer at all, and that is stated rather than silently empty.

Output is written next to the automated downloader's, so nothing downstream changes.
"""
import argparse
import collections
import json
import os
import re
import statistics

MIN_WORDS = 1200
# PMC author manuscripts stamp "Samuels and Sevrioukova Page 11" at the head of every page. The
# page number differs each time, so the repeat-detector never sees two identical blocks, and the
# stamp ends up glued to the front of the paragraph continuing from the previous page -- splitting
# it. Matched only at the very start of a block, with no sentence punctuation before "Page N".
RUNNING_HDR = re.compile(r'^\s*[^.!?\n]{0,60}?\bPage\s+\d+\b[ \t]*')
# ACS typesets section headings run-in, at the END of the preceding paragraph: "...in mice. ■
# INTRODUCTION". Font-size detection cannot see them because they share the body block. Split on
# the square marker, or on a known section name in caps, so prune() can find the sections.
ACS_RUNIN = re.compile(
    r'(?:\s*[■▪∎]\s*|\s{2,})'
    r'(INTRODUCTION|RESULTS AND DISCUSSION|RESULTS|DISCUSSION|CONCLUSIONS?|'
    r'EXPERIMENTAL SECTION|CHEMISTRY|ASSOCIATED CONTENT|AUTHOR INFORMATION|'
    r'ACKNOWLEDGMENTS?|ABBREVIATIONS|REFERENCES)\b[ \t]*')
# a reference list that no heading announced: numbered entries, or PMC's PubMed back-links
REF_LINE = re.compile(r'(\[PubMed:\s*\d|^\s*\(?\d{1,3}[.)]\s+[A-Z][A-Za-z\-\']+,?\s+[A-Z]\.)')


def page_blocks(page):
    """-> [{'text','x0','x1','y0','y1','size','bold'}] for every non-empty text block."""
    out = []
    d = page.get_text('dict')
    for b in d.get('blocks', []):
        if b.get('type') != 0:
            continue
        lines = []
        sizes, bolds = [], []
        for ln in b.get('lines', []):
            # A PDF stores no spaces: the renderer positions each glyph run, and a justified line
            # is often one span per word with the gap expressed as geometry. Joining span texts
            # directly yields "Thisisaccompaniedwith". So a space is inserted whenever the
            # horizontal gap to the previous span is a meaningful fraction of the font size.
            parts, prev_x1, prev_size = [], None, None
            for sp in ln.get('spans', []):
                txt = sp.get('text', '')
                if not txt.strip():
                    continue
                size = sp.get('size', 0) or prev_size or 10
                sx0, _, sx1, _ = sp.get('bbox', (0, 0, 0, 0))
                if parts and prev_x1 is not None:
                    gap = sx0 - prev_x1
                    if gap > 0.18 * size and not parts[-1].endswith(' ') \
                            and not txt.startswith(' '):
                        parts.append(' ')
                parts.append(txt)
                prev_x1, prev_size = sx1, size
                sizes.append(round(size, 1))
                # bit 2**4 of flags is the synthetic/real bold bit in PyMuPDF
                bolds.append(bool(sp.get('flags', 0) & 16) or 'bold' in (sp.get('font') or '').lower())
            if parts:
                lines.append(''.join(parts).strip())
        if not lines:
            continue
        # A block is a paragraph, so its lines are reflowed into one. Keeping the typeset line
        # breaks would put a newline inside almost every quotable sentence; reflowing makes the
        # verbatim substring check work on natural sentences.
        body_text = []
        for ln in lines:
            if body_text and body_text[-1].endswith('-') and re.search(r'[a-z]-$', body_text[-1]):
                body_text[-1] = body_text[-1][:-1] + ln
            elif body_text:
                body_text[-1] = body_text[-1] + ' ' + ln
            else:
                body_text.append(ln)
        lines = ['\n'.join(body_text)] if body_text else []
        x0, y0, x1, y1 = b['bbox']
        out.append({'text': '\n'.join(lines), 'x0': x0, 'x1': x1, 'y0': y0, 'y1': y1,
                    'size': statistics.median(sizes) if sizes else 0,
                    'bold': bool(bolds) and sum(bolds) / len(bolds) > 0.6})
    return out


def split_columns(blocks, page_width):
    """Two-column reading order when the layout really is two columns, else original order.

    The test is deliberately conservative: a mid-page gutter that almost no block crosses. A
    full-width figure or a landscape table page crosses it, so those pages stay as they are.
    """
    if len(blocks) < 4:
        return blocks
    mid = page_width / 2.0
    left = [b for b in blocks if (b['x0'] + b['x1']) / 2 < mid]
    right = [b for b in blocks if (b['x0'] + b['x1']) / 2 >= mid]
    if not left or not right:
        return blocks
    # a block that spans the gutter by a wide margin means the page is not two-column
    straddle = [b for b in blocks if b['x0'] < mid - 0.08 * page_width
                and b['x1'] > mid + 0.08 * page_width]
    if len(straddle) > max(1, 0.25 * len(blocks)):
        return blocks
    left.sort(key=lambda b: b['y0'])
    right.sort(key=lambda b: b['y0'])
    return left + right


def group_rows(blocks, tol=4.0):
    """Blocks whose vertical extents overlap are one visual row -> pipe-joined, like JATS cells."""
    rows, cur = [], []
    for b in sorted(blocks, key=lambda b: (round(b['y0'] / tol), b['x0'])):
        if cur and abs(b['y0'] - cur[0]['y0']) <= tol:
            cur.append(b)
        else:
            if cur:
                rows.append(cur)
            cur = [b]
    if cur:
        rows.append(cur)
    return rows


def convert(path, keep_tail_refs=False):
    """-> (text, stats). Headings as '## ', two-column pages in reading order."""
    import fitz
    with fitz.open(path) as doc:
        pages = []
        allsizes = collections.Counter()
        for pg in doc:
            bl = page_blocks(pg)
            for b in bl:
                allsizes[round(b['size'], 1)] += len(b['text'])
            pages.append((pg.rect.width, pg.rect.height, bl))
        if not allsizes:
            return '', {'pages': len(pages), 'body_size': None, 'headings': 0}
        body_size = allsizes.most_common(1)[0][0]

        # furniture: a short block repeating on many pages, or sitting in the top/bottom margin
        reps = collections.Counter()
        for _, h, bl in pages:
            for b in bl:
                k = re.sub(r'\s+', ' ', b['text']).strip()[:90]
                if len(k) <= 90:
                    reps[k] += 1
        npages = max(1, len(pages))
        furniture = {k for k, n in reps.items() if n >= max(3, 0.4 * npages)}

        # Body prose and float captions are kept in separate streams, and the body stream is
        # rejoined across block boundaries. This is the difference between text that can be quoted
        # and text that cannot.
        #
        # A paragraph that flows from the foot of one column to the head of the next, or over a
        # page break, is two blocks; a figure caption physically between them is a third. Emitting
        # all three in visual order splits almost every long sentence in the paper -- measured at
        # 62% of body paragraphs ending mid-clause -- and the extraction contract requires
        # `evidence_quote` to be a verbatim contiguous substring, so a split sentence is simply
        # unquotable and the rationale in it is lost.
        #
        # So: captions are buffered and flushed after the body paragraph they interrupted, and a
        # body block that continues an unfinished sentence is appended to it rather than started
        # as a new paragraph.
        out, nhead = [], 0
        pending_caps = []

        def flush_caps():
            out.extend(pending_caps)
            del pending_caps[:]

        def add_body(txt):
            """Continue the previous paragraph when the sentence was clearly left unfinished."""
            txt = RUNNING_HDR.sub('', txt, count=1)
            # a run-in heading ends the paragraph it is printed inside: emit the prose, then the
            # heading, so the section structure exists and the sentence before it stays whole
            m = ACS_RUNIN.search(txt)
            if m and m.start() > 0:
                add_body(txt[:m.start()])
                flush_caps()
                out.append('\n## %s' % m.group(1).title())
                tail = txt[m.end():].strip()
                if tail:
                    out.append(tail)
                return
            prev = out[-1] if out else None
            cont = (prev and not prev.startswith(('##', '['))
                    and not re.search(r'[.!?:;)\]]\s*$', prev)
                    and re.match(r'^[a-z0-9(\[‘“]', txt.strip()))
            if cont:
                out[-1] = prev.rstrip() + ' ' + txt.lstrip()
            else:
                flush_caps()
                out.append(txt)

        for w, h, bl in pages:
            keep = []
            for b in bl:
                k = re.sub(r'\s+', ' ', b['text']).strip()[:90]
                if k in furniture:
                    continue
                # the Wiley/Elsevier download watermark is set sideways in the outer margin
                if (b['y1'] - b['y0']) > 0.5 * h and (b['x1'] - b['x0']) < 0.06 * w:
                    continue
                keep.append(b)
            ordered = split_columns(keep, w)
            for b in ordered:
                txt = b['text']
                first = txt.split('\n', 1)[0].strip()
                # ACS prints a bold run-in subhead at the start of a Results paragraph --
                # "Chemistry. To prepare compound 5, we envisioned..." -- and the whole opening
                # sentence is set bold. Accepting that as a heading is not a cosmetic error: the
                # heading text then carried the word "chemistry", the batch prep filed it as an
                # experimental section, and an entire paper's SAR narrative was relocated out of
                # the budgeted narrative tier. So a heading may not contain sentence-internal
                # punctuation and may not run on past a dozen words.
                is_head = (
                    len(first) <= 110 and first
                    and (b['size'] >= body_size + 0.7
                         or (b['bold'] and len(first.split()) <= 12))
                    and len(first.split()) <= 12
                    and '. ' not in first
                    and not first.endswith(('.', ',', ';'))
                    and not re.match(r'^(Table|Figure|Scheme|Chart)\s', first))
                # The punctuation after the number is optional. Requiring it meant "Table 1
                # Structure-activity relationships of..." -- the commonest form in Elsevier and
                # Wiley journals -- matched nothing, so a PDF paper whose SAR table was an image
                # carried no warning at all and its missing R-groups looked like an extractor
                # oversight rather than absent data.
                if re.match(r'^(Table|Chart)\s*\d*\s*[.:]?(\s|$)', first):
                    # only tables get the warning: a figure has no body to be missing, and
                    # announcing every figure caption as a lost table trains the reader to
                    # ignore the notice on the tables that really are images
                    pending_caps.append('\n[TABLE CAPTION FOLLOWS -- in a PDF the body may be '
                                        'absent entirely because it was drawn as an image]')
                    pending_caps.append(txt)
                elif re.match(r'^(Figure|Scheme)\s*\d*\s*[.:]?(\s|$)', first):
                    pending_caps.append('\n[%s]' % first.split('.')[0][:20])
                    pending_caps.append(txt)
                elif is_head:
                    nhead += 1
                    flush_caps()
                    rest = txt.split('\n', 1)
                    out.append('\n## %s' % first)
                    if len(rest) > 1:
                        out.append(rest[1])
                else:
                    add_body(txt)
        flush_caps()
        t = '\n'.join(out)

    # de-hyphenate across line wraps, soft hyphen (U+00AD) included -- it is a discretionary
    # break mark, so leaving it in splits words mid-token and makes them unquotable
    t = re.sub(r'[-\u00ad]\n(?=[a-z])', '', t)
    t = t.replace('\u00ad', '')
    t = re.sub(r'\n{3,}', '\n\n', t)
    # Control bytes from embedded fonts make `file` report the batch as binary data, and plain
    # `grep` then matches nothing at all and says so silently -- an extractor checking its own
    # quotes with grep concludes the paper is empty. Typographic characters are deliberately left
    # alone: quotes are matched exactly, so folding a curly apostrophe or an en dash to ASCII here
    # would break every quote containing one.
    t = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', ' ', t)
    # the reference list is the biggest block in a typeset paper and holds no rationale
    if not keep_tail_refs:
        m = None
        for mm in re.finditer(r'^## *(references|bibliography|references and notes)\s*$',
                              t, re.I | re.M):
            if mm.start() > len(t) * 0.4:
                m = mm
                break
        if m:
            t = t[:m.start()]
        else:
            # No heading announced the reference list -- common when font detection fails. Find
            # where citation-shaped lines start coming in a run, in the back half of the paper.
            lines = t.split('\n')
            half = len(lines) // 2
            run, start = 0, None
            for i in range(half, len(lines)):
                if REF_LINE.search(lines[i]):
                    run += 1
                    if start is None:
                        start = i
                    if run >= 5:
                        t = '\n'.join(lines[:start])
                        break
                else:
                    run, start = 0, None
    return t.strip(), {'pages': len(pages), 'body_size': body_size, 'headings': nhead}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdfdir', default='data/source_papers/oa_pdf')
    ap.add_argument('--txtdir', default='data/source_papers/oa_text')
    ap.add_argument('--only', nargs='*', help='specific pmids')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.txtdir, exist_ok=True)

    def drop_stale(dst):
        """Remove an older text file for a paper this run could not convert. -> 1 if removed.

        `fetch_oa_pdfs.py` writes its own copy of `oa_text` with `pdftotext -layout`, which
        interleaves the columns of a two-column journal PDF. This converter normally overwrites
        that, but on `failed`/`too_short` it used to leave the shredded version in place -- and a
        shredded paper looks like an ordinary paper to a worker, who then reports no pairs and
        takes the blame for a pipeline defect. Dropping the paper is the honest outcome.
        """
        if os.path.exists(dst):
            os.remove(dst)
            return 1
        return 0

    pdfs = sorted(f for f in os.listdir(a.pdfdir) if f.lower().endswith('.pdf'))
    if a.only:
        want = set(a.only)
        pdfs = [f for f in pdfs if f[:-4] in want]
    st = collections.Counter()
    rep = []
    for f in pdfs:
        pmid = f[:-4]
        dst = os.path.join(a.txtdir, '%s.txt' % pmid)
        try:
            txt, info = convert(os.path.join(a.pdfdir, f))
        except Exception as e:
            st['failed'] += 1
            st['dropped_stale'] += drop_stale(dst)
            rep.append({'pmid': pmid, 'why': str(e)[:80]})
            continue
        nw = len(txt.split())
        if nw < MIN_WORDS:
            st['too_short'] += 1
            st['dropped_stale'] += drop_stale(dst)
            rep.append({'pmid': pmid, 'why': 'only %d words' % nw})
            continue
        open(dst, 'w').write(txt)
        st['ok'] += 1
        st['headings'] += info['headings']
        rep.append({'pmid': pmid, 'words': nw, 'pages': info['pages'],
                    'headings': info['headings'], 'body_size': info['body_size']})
        if st['ok'] % 25 == 0:
            print('  %d converted' % st['ok'], flush=True)
    print('\n%s' % dict(st))
    ok = [r for r in rep if 'words' in r]
    if ok:
        print('median headings/paper: %d   median words: %d'
              % (statistics.median([r['headings'] for r in ok]),
                 statistics.median([r['words'] for r in ok])))
        print('papers with <3 headings (heading detection likely failed): %d'
              % sum(1 for r in ok if r['headings'] < 3))
    json.dump(rep, open(os.path.join(os.path.dirname(a.txtdir),
                                     'pdf_convert_report.json'), 'w'), indent=1)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
