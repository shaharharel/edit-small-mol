#!/usr/bin/env python3
"""Turn downloaded JATS full texts into agent-ready extraction batches.

Each batch is one text file holding a few papers, plus a manifest naming, per paper, the analogue
pairs we independently know it contains (from the PDB). The agent never sees that key -- it is the
scoring side -- so the batch file carries only the paper text.

TWO THINGS THE FLATTENING MUST PRESERVE, both learned the hard way:

  SECTION HEADINGS. The SAR narrative lives in a few named sections ("Evaluation of N-Substitution
  in the 5-Carboxamide Series"), while 60% of a med-chem paper's characters are synthesis and
  characterisation prose with no rationale in them at all. Headings let the agent skip that, and let
  us cap batch size without cutting the useful part.

  TABLES. Compound numbering and activities live there, and a naive tag strip runs the cells
  together into unreadable text. Cells are joined with " | " and rows with newlines.

Residue vocabulary note for whoever writes the matcher: chemists write `C909`, never `CYS909`. A
first pass matching only the three-letter form found zero residues in a paper that names six.
"""
import argparse
import collections
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PAPERS = os.path.join(ROOT, 'data', 'source_papers')
# sections that never carry design rationale, and together dominate the character count
DROP = re.compile(r'^(4\.?\d*\.?\d*\s*)?(general information|general synthetic|'
                  r'materials and methods|supporting information|'
                  r'acknowledg|author contributions|funding|conflicts? of interest|references|'
                  r'abbreviations|institutional review|informed consent|'
                  r'thermal shift|enzymatic activity assay|cell(ular)? (culture|viability)|'
                  # publication apparatus: never rationale, and it crowds the queue
                  r'supplementary (information|materials?|data)|associated data|source data|'
                  r'competing interests|reporting summary|peer review|footnotes?|glossary|'
                  r'contributor information|author present address|ethics|'
                  r'crystalli[sz]ation|data collection|statistical analys)', re.I)
# Experimental / characterisation sections are NOT dropped and NOT truncated: the IUPAC names in
# them are the only machine-readable source of structure for most med-chem papers, since R-group
# table bodies are images. A first run truncated one mid-compound-30 and simply lost compound 31.
# Sections are matched after leading numbering is stripped ("5. Accession codes", "4.2.1 General
# procedure"), and with search() rather than match(), because a heading's keyword is routinely not
# its first word -- "Protein data bank accession codes".
NUMBERING = re.compile(r'^\s*(?:\d+\.?)+\s*')
strip_numbering = lambda s: NUMBERING.sub('', s or '')
# never budgeted: tiny, and the highest-value field in the corpus
# "Associated Content" is where ACS nests Supporting Information AND Accession Codes, so dropping
# it for length discards the accession block of a paper that deposited fifteen structures.
ACCESSION = re.compile(r'(accession|data availability|deposit|associated content|'
                       r'pdb (?:id|code|accession)|protein data bank)', re.I)
# Kept, but capped, so it cannot starve the SAR narrative. "chemistry" is anchored and must be
# essentially the whole heading: as a bare keyword it also matched the ACS run-in subhead
# "Chemistry. To prepare compound 5, we envisioned...", which filed a paper's entire Results
# narrative as an experimental section.
EXPERIMENTAL = re.compile(r'^(?:synthesis and characteri|experimental|characteri[sz]ation of|'
                          r'general procedure|chemistry(?:\s+and\s+\w+)?\s*$|synthesis\s*$)', re.I)
EXPERIMENTAL_HEADROOM = 0.6      # fraction of the budget the experimental tier may add on top
# A line that mentions a PDB accession near an accession keyword. Used to rescue figure-caption
# mappings from the part of a section the budget cut off. Deliberately keyword-anchored: a bare
# 4-character pattern also matches "1021" in every ACS DOI and plenty of compound numbers.
ACCESSION_LINE = re.compile(r'(?:PDB|PBD|accession|deposit)[^\n]{0,80}\b[0-9][0-9A-Za-z]{3}\b'
                            r'|\b[0-9][0-9A-Z]{3}\b[^\n]{0,40}(?:PDB|PBD)', re.I)
# Which sections get first claim on the budget.
#
# The first version listed the sections that DO carry rationale -- result, discussion, design, SAR
# -- and that was backwards. ACS and J. Med. Chem. give their Results SUBSECTIONS descriptive
# titles: "Fine Tuning of Cooperativity with Synergistic Structural Modifications", "Compound 181
# was as Potent as the Natural Product". None of those match a keyword list, so the richest prose
# in the paper ranked last and was truncated, while a paper's endgame to its lead compound became
# unrecoverable. Two extractors reported exactly that.
#
# So the test is inverted: everything is rationale unless it is recognisably NOT -- an assay
# protocol, a computational method, a PK table. A descriptive heading we have never seen before
# now gets the budget by default, which is the safe direction to fail in.
LOW_VALUE = re.compile(r'(assay|protocol|expression and purification|protein production|'
                       r'cloning|computational (details|methods)|molecular dynamics|'
                       r'docking (protocol|procedure)|md simulation|free energy calculation|'
                       r'pharmacokinetic|adme|metabolic stability|solubility measurement|'
                       r'in vivo (tolerability|safety)|toxicity|statistic|'
                       r'data collection|refinement|cryo-?em (data|processing)|'
                       r'x-?ray (data|diffraction)|nmr spectroscopy|spectra)', re.I)
RATIONALE = re.compile(r'^(?!.*$)', re.I)      # replaced below; kept so older callers still import


def is_rationale(head):
    """Everything is rationale prose unless it is recognisably methods or profiling."""
    return not LOW_VALUE.search(head or '')


def mark_tables(t):
    """Label each table, and say outright when its body is an IMAGE rather than cells.

    Med-chem papers put the varying R group in a graphic column, so a table can be present,
    captioned, and carry no machine-readable structure at all. An extractor told only "table" hunts
    for rows that never existed and reports them as lost; told "TABLE IS AN IMAGE" it stops looking.
    Measured on one PARP paper: tables 1-3 had <tr>=0 and <graphic>=1, table 4 had 26 real rows.
    """
    out, pos, n = [], 0, 0
    for m in re.finditer(r'<table-wrap\b.*?</table-wrap>', t, re.S):
        n += 1
        body = m.group(0)
        rows = len(re.findall(r'<tr\b', body))
        gfx = len(re.findall(r'<graphic', body))
        kind = ('TABLE %d: BODY IS AN IMAGE, no machine-readable cells' % n) if rows == 0 and gfx \
            else ('TABLE %d: %d rows of text cells' % (n, rows)) if rows \
            else ('TABLE %d: no cells' % n)
        out.append(t[pos:m.start()])
        out.append('\n[%s]\n%s\n[END TABLE %d]\n' % (kind, body, n))
        pos = m.end()
    out.append(t[pos:])
    return ''.join(out)


def flatten(xml):
    """JATS -> plain text, keeping headings as '## ' and tables as pipe-joined rows."""
    t = xml
    # BIBLIOGRAPHIC CITATIONS BECOME PHANTOM COMPOUNDS. JATS marks a citation as
    # <sup><xref ref-type="bibr" rid="ref35">35</xref></sup>, and a generic tag strip leaves the
    # bare number welded to the prose: "the 5'-fluoro variant 35 of 24" reads as compound 35 when
    # 35 is a reference, and "matched pairs or series 36 - 38" reads as a compound range. An
    # extractor then mints compounds and pairs that do not exist -- the worst kind of error here,
    # because the surrounding sentence is genuine and quotable. Citations carry no rationale, so
    # they are removed outright, along with the empty <sup> shells and separators left behind.
    t = re.sub(r'<xref[^>]*ref-type="bibr"[^>]*>.*?</xref>', '', t, flags=re.S)
    t = re.sub(r'<sup>[\s,;.–−-]*</sup>', '', t)
    t = re.sub(r'<(?:tex-math|inline-formula|disp-formula)[^>]*>.*?</(?:tex-math|inline-formula|'
               r'disp-formula)>', ' ', t, flags=re.S)
    t = mark_tables(t)
    t = re.sub(r'</(td|th)>', ' | ', t)
    t = re.sub(r'</tr>', '\n', t)
    t = re.sub(r'<title[^>]*>(.*?)</title>', r'\n\n## \1\n', t, flags=re.S)
    t = re.sub(r'<(p|caption|label|sec|abstract)\b[^>]*>', '\n', t)
    t = re.sub(r'<[^>]+>', ' ', t)
    for a, b in (('&lt;', '<'), ('&gt;', '>'), ('&amp;', '&'), ('&#x000a0;', ' '),
                 ('&#x02192;', '->'), ('&#x000b0;', 'deg'), ('&#x003b1;', 'alpha'),
                 ('&#x003b2;', 'beta'), ('&#x003bc;', 'u'), ('&#x02013;', '-'),
                 ('&#x02014;', '-'), ('&#x02009;', ' '), ('&#x000b1;', '+/-')):
        t = t.replace(a, b)
    t = re.sub(r'&#x[0-9a-fA-F]+;', ' ', t)
    t = re.sub(r'[ \t]+', ' ', t)
    t = re.sub(r'\n\s*\n+', '\n\n', t)
    return t.strip()


def load_paper_text(papers_dir, pmid, budget):
    """The JATS copy if we have one, else the text converted from a PDF. -> (text, source)."""
    xp = os.path.join(papers_dir, 'fulltext', '%s.xml' % pmid)
    if os.path.exists(xp):
        return prune(flatten(open(xp, errors='ignore').read()), budget), 'jats'
    tp = os.path.join(papers_dir, 'oa_text', '%s.txt' % pmid)
    if os.path.exists(tp):
        # already structured by pdf_to_structured_text.py: '## ' headings taken from the PDF's
        # own font geometry, columns in reading order, running furniture and references gone
        return prune(open(tp, errors='ignore').read(), budget), 'pdf_text'
    return None, None


def prune(text, budget):
    """Fit a paper into `budget` chars without losing the two things that make it worth reading.

    An earlier version lost both, and three extractors reported it independently:

      ACCESSION SECTIONS WERE BEING DELETED. `KEEP_WHOLE` was applied with `.match()`, which
      anchors at the start of the heading, so "5. Accession codes" and "Protein data bank accession
      codes" both failed to match and fell through to the budgeted pile, where they were dropped as
      "[section omitted for length]". One paper that states it solved 13 new co-crystals yielded
      zero accessions for exactly this reason. These sections are a few hundred characters and are
      the highest-value field in the corpus, so they are now matched with `.search()` after leading
      numbering is stripped, and they are never budgeted at all.

      THE NARRATIVE WAS BEING STARVED. The experimental section was also taken whole and charged
      against the budget BEFORE anything else, so on a paper with a long characterisation section
      there was nothing left: Introduction, Results and Discussion and Conclusions were all omitted
      at once. The paper then looks present in the batch and contains no rationale to quote -- the
      worst failure mode available, because it is invisible. The SAR narrative is where the design
      intent lives, so it now gets first claim on the budget and the experimental section takes
      what remains.
    """
    parts = re.split(r'\n## ', text)
    head, secs = parts[0], parts[1:]
    keep = [s for s in secs if not DROP.match(strip_numbering(s.split('\n', 1)[0].strip()))]

    tier = {'accession': [], 'narrative': [], 'experimental': []}
    for s in keep:
        name = strip_numbering(s.split('\n', 1)[0].strip())
        if ACCESSION.search(name):
            tier['accession'].append(s)
        elif EXPERIMENTAL.search(name):
            tier['experimental'].append(s)
        else:
            tier['narrative'].append(s)

    out = [head[:4000]]
    total = len(out[0]) + sum(len(s) for s in tier['accession'])
    # The budget is spent in document order, which means a long Results section can leave nothing
    # for the Discussion and Conclusions that follow it -- measured at 49 Discussions and 38
    # Conclusions emptied across the corpus, and those are where authors state what they were
    # trying to achieve. So the rationale-bearing sections claim the budget first. Document order
    # is preserved within each group, and every section keeps its heading, so the agent still reads
    # a coherent paper.
    rank = lambda s: 0 if is_rationale(strip_numbering(s.split('\n', 1)[0].strip())) else 1
    for s in sorted(tier['narrative'], key=rank):
        room = max(0, budget - total)
        if room < 400:
            # Even a section we drop whole may hold the accessions. Crystallographers put them in
            # "Protein purification, crystallization, and data collection" and in refinement
            # sections, which rank low here and so are the first to go -- one paper with six
            # cocrystals cited no accession anywhere else, and lost all six this way. Carry over
            # just the lines that name one.
            head = s.split('\n', 1)[0].strip()
            rescued = [ln.strip() for ln in s.split('\n')
                       if ACCESSION_LINE.search(ln) and len(ln) < 600][:20]
            marker = head + '\n[section omitted for length]'
            if rescued:
                marker += ('\n[lines naming PDB accessions, kept from the omitted section:]\n'
                           + '\n'.join(rescued))
            out.append(marker)
            continue
        if len(s) <= room:
            out.append(s)
            total += len(s)
            continue
        # Truncating a long Results section throws away its figure captions, and that is where
        # per-compound accession mappings live: one paper deposited 14 structures and only 6 could
        # be tied to a compound, because the Figure 5 caption that mapped the rest fell past the
        # budget. Captions are a line or two each, so any line in the discarded tail that carries
        # an accession-shaped token is carried over rather than lost.
        head_part = s[:room]
        tail_lines = [ln.strip() for ln in s[room:].split('\n')
                      if ACCESSION_LINE.search(ln) and len(ln) < 600]
        chunk = head_part + '\n[section truncated for length]'
        if tail_lines:
            keep = tail_lines[:40]
            chunk += ('\n[lines carrying PDB accessions, carried over from the truncated part '
                      'of this section:]\n' + '\n'.join(keep))
        out.append(chunk)
        total += len(chunk)
    # Experimental sections are the only machine-readable source of structure when R-group tables
    # are images, so they are kept -- but truncated at a blank line rather than mid-IUPAC-name,
    # because an extractor cannot tell a cut-off name from a real one.
    for s in tier['experimental']:
        room = max(0, int(budget * EXPERIMENTAL_HEADROOM) - max(0, total - budget))
        if room < 400:
            out.append(s.split('\n', 1)[0].strip() + '\n[section omitted for length]')
            continue
        if len(s) <= room:
            out.append(s)
            total += len(s)
            continue
        cut = s.rfind('\n\n', 0, room)
        cut = cut if cut > room // 2 else room
        out.append(s[:cut] + '\n[section truncated for length at a compound boundary]')
        total += cut
    out.extend(tier['accession'])
    return '\n## '.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--papers', default=PAPERS)
    ap.add_argument('--n-papers', type=int, default=100)
    ap.add_argument('--per-batch', type=int, default=5)
    ap.add_argument('--budget', type=int, default=60000, help='chars of text kept per paper')
    ap.add_argument('--min-pairs', type=int, default=1)
    ap.add_argument('--skip-first', type=int, default=0,
                    help='skip the N richest papers, which an earlier run already covered. '
                         'Selection is deterministic (expected pairs, descending), so this resumes '
                         'exactly where the previous batching stopped.')
    ap.add_argument('--start-index', type=int, default=1, help='number the first batch from here')
    ap.add_argument('--outdir', default=None)
    a = ap.parse_args()
    outdir = a.outdir or os.path.join(a.papers, 'batches')
    os.makedirs(outdir, exist_ok=True)

    exp = json.load(open(os.path.join(a.papers, 'expected_pairs.json')))
    ft = os.path.join(a.papers, 'fulltext')
    have = {f[:-4] for f in os.listdir(ft) if f.endswith('.xml')}
    ot = os.path.join(a.papers, 'oa_text')
    have_pdf = ({f[:-4] for f in os.listdir(ot) if f.endswith('.txt')} - have
                if os.path.isdir(ot) else set())
    have = have | have_pdf
    cand = [(p, v) for p, v in exp.items()
            if p in have and len(v['pairs']) >= a.min_pairs]
    # richest first: most expected pairs is most to recall, so the POC is most informative there
    cand.sort(key=lambda kv: -len(kv[1]['pairs']))
    sel = cand[a.skip_first:a.skip_first + a.n_papers]
    print('full texts on disk: %d   candidates with >=%d expected pairs: %d   selected: %d'
          % (len(have), a.min_pairs, len(cand), len(sel)))

    manifest, nb = {}, a.start_index - 1
    for i in range(0, len(sel), a.per_batch):
        chunk = sel[i:i + a.per_batch]
        nb += 1
        name = 'batch_%02d' % nb
        blocks, mani = [], []
        for pmid, v in chunk:
            txt, src = load_paper_text(a.papers, pmid, a.budget)
            if not txt:
                continue
            blocks.append('=' * 78 + '\nPAPER %s | %s %s | doi %s\nSOURCE: %s\nTITLE: %s\n%s\n\n%s'
                          % (pmid, v.get('journal'), v.get('year'), v.get('doi'), src,
                             v.get('title'), '=' * 78, txt))
            mani.append({'pmid': pmid, 'journal': v.get('journal'), 'year': v.get('year'),
                         'doi': v.get('doi'), 'n_expected_pairs': len(v['pairs']),
                         'source': src})
        path = os.path.join(outdir, '%s.txt' % name)
        # control bytes survive JATS entity decoding too, and `file` then calls the batch
        # binary data while plain `grep` silently matches nothing in it -- an extractor
        # verifying its own quotes with grep concludes the paper is empty
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', ' ', '\n\n'.join(blocks))
        open(path, 'w').write(text)
        manifest[name] = {'path': path, 'papers': mani,
                          'chars': os.path.getsize(path)}
        print('  %s  %d papers  %7d chars  %2d expected pairs'
              % (name, len(chunk), os.path.getsize(path),
                 sum(m['n_expected_pairs'] for m in mani)))
    # THE UNQUOTABLE-PAPER ASSERTION. A paper can be present in a batch, correctly headed, and
    # contain no rationale prose at all -- one had "Results And Discussion" followed immediately by
    # "Conclusions" with no body and no omission marker, which reads as a complete paper to any
    # check that only greps for "[section omitted]". Since the contract requires a verbatim quote,
    # such a paper cannot yield a single pair, and it fails silently.
    #
    # The check is per PAPER, not per section: a section whose body is a subsection heading is
    # perfectly normal, so what matters is whether the paper carries enough narrative prose
    # anywhere outside its experimental and accession sections.
    MIN_NARRATIVE_WORDS = 300
    thin = []
    for name, info in manifest.items():
        t = open(info['path'], errors='replace').read()
        marks = [(m.start(), m.group(1)) for m in re.finditer(r'PAPER (\d+) \|', t)]
        for i, (pos, pm) in enumerate(marks):
            seg = t[pos:marks[i + 1][0] if i + 1 < len(marks) else len(t)]
            words = 0
            for part in re.split(r'\n## ', seg)[1:]:
                head = strip_numbering(part.split('\n', 1)[0].strip())
                if EXPERIMENTAL.search(head) or ACCESSION.search(head):
                    continue
                body = part.split('\n', 1)[1] if '\n' in part else ''
                body = re.sub(r'\[[^\]]{0,120}\]', ' ', body)      # drop our own markers
                words += len(body.split())
            if words < MIN_NARRATIVE_WORDS:
                thin.append((name, pm, words))
    if thin:
        print('\nPAPERS WITH TOO LITTLE NARRATIVE PROSE TO QUOTE (<%d words) -- %d of %d:'
              % (MIN_NARRATIVE_WORDS, len(thin), len(sel)))
        for name, pm, w in thin[:30]:
            print('   %s  pmid %-9s %4d words' % (name, pm, w))
    else:
        print('\nevery paper carries quotable narrative prose')

    mpath = os.path.join(outdir, 'manifest.json')
    if os.path.exists(mpath):
        old = json.load(open(mpath))
        old.update(manifest)
        manifest = old
    json.dump(manifest, open(mpath, 'w'), indent=1)
    print('\n%d batches, %d papers, %d expected pairs total'
          % (nb, len(sel), sum(len(v['pairs']) for _, v in sel)))
    print('wrote %s' % os.path.join(outdir, 'manifest.json'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
