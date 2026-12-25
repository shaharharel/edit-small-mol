"""Build the next 2,000-paper v8 labelling package, straight from ChEMBL + our PDF store.

WHY THIS EXISTS. The first 2,929 papers were packaged from `data/v6_triplets/v6_all.jsonl`, so the
question "which papers can we label next" got answered by "which papers v6 happened to extract".
That was never the right gate: the universe is ChEMBL documents that have potency pairs and whose
PDF we hold. Mapping the PDF store to ChEMBL gives 12,880 resolvable documents, of which 10,006
are unshipped and 9,488 carry >=10 pchembl activities.

HOW THE FIRST 2,929 LOOK, so this batch matches them rather than drifting: 69% J Med Chem, then
Bioorg Med Chem Lett / Eur J Med Chem / Bioorg Med Chem; years 1976-2022, median 2012; median 66
pchembl activities per document, p10 19.

PAIRS ARE SAR PAIRS, NOT MMP. The project does not do matched molecular pairs here -- the pairs are
ChEMBL design pairs, and the gate is structural similarity plus a potency delta measured in the
SAME assay. Both members must come from one assay_id, which is what makes the delta meaningful and
is exactly what the shipped batch could not guarantee (one paper's deltas mixed BasE and MbtA
readouts under a single "Unchecked" target).

TWO DELIBERATE CHANGES FROM THE SHIPPED BATCH, both measured there:

  1. ORDER BY HOW MUCH THE PAPER DISCUSSES THE COMPOUNDS, not by |delta|. The shipped builder sorts
     on `(not reason, -abs(delta))`, but every v6 row carries a reason, so the first key is
     constant and the sort collapses to pure descending |delta| -- 411 of 411 sampled papers came
     out in strict |delta| order. A big potency cliff is usually reported as a result; a stated
     design reason attaches to edits the authors bothered to discuss. `label_mentions` counts that
     directly from the text, so it is the better key and it is free.

  2. CAP 24, NOT 12. The old cap was an unexplained default. Median pairs available per paper is
     19, so 12 discarded most of the material on a paper whose text the labeller reads anyway. The
     marginal cost of pair 13 is one judgement, not one packet.

TARGET COMES FROM THE PAIR'S OWN ASSAY. v6 did this correctly -- 0 of 28,814 rows disagreed with
their own assay -- and a document-level "improvement" I tried on the shipped batch was wrong (it
named Sigma-1 on a paper whose delta provably comes from the D2 assay). "ADMET" or "Unchecked" on a
phenotypic readout is ChEMBL's own classification and is the honest answer; only 28.8% of ChEMBL
assays have a SINGLE PROTEIN target at all.

TEXT IS EXTRACTED WITH PyMuPDF GEOMETRY and the micro sign is checked, because `lit_paper_prepare`
has no micro handling and PyMuPDF returns a font's own cmap -- 19% of shipped papers printed uM as
"mM" or "lM", 7,241 values.
"""
import argparse
import collections
import glob
import json
import os
import re
import sqlite3
import sys

from rdkit import Chem

MU = re.compile(r'[µμ]')
# Counting a compound label in the text is the ordering key, so it has to be right. A naive
# word-boundary match on a SHORT NUMERIC label is useless: the smoke test counted label "6" 308
# times, because a bare digit also matches "6.5", "Table 6", "ref 6" and page numbers. So a match
# is rejected when it sits inside a number or is governed by a non-compound noun, and a purely
# numeric label of 1-2 characters must additionally be introduced as a compound somewhere.
NOT_COMPOUND = re.compile(r'(?:table|figure|fig|scheme|chart|entry|ref|reference|eq|equation|'
                          r'section|chapter|page|pp|step|example|note|footnote|ca|approx|'
                          r'position|row|column|lane|panel|day|days|week|weeks|month|h|min|'
                          r'mm|cm|nm|kda|mhz|ppm)\.?\s*$', re.I)
INTRODUCED = r'(?:compound|analogue|analog|derivative|inhibitor|ligand|agonist|antagonist)s?\s+%s'


def chemically_impossible(mol):
    """Reject a structure whose ring carries CUMULATED double bonds (C1=CC=C=C=C1).

    A labeller found one by reading: a pair's `smiles_after` had a valence-impossible cumulated ring
    where a chlorophenyl should be, chlorine gone -- so it read as identical in substitution to its
    own anchor while the label and the delta both said meta-chloro.

    THE POINT IS THAT IT PARSES. RDKit accepts C1=CC=C=C=C1, so a validity check finds nothing;
    45,166 of 45,166 corpus SMILES parse cleanly. What catches it is asking whether the ring is
    chemically possible, which is a falsifiable property of the molecule rather than a proxy for
    one -- the same reason the alkene-geometry check survived when eleven text heuristics did not.
    Corpus-wide it fires exactly once, on the known case: precision 1/1, and one hit establishes no
    rate. A lost substituent that leaves a VALID ring stays invisible to this and to everything
    except reading.
    """
    for ring in mol.GetRingInfo().AtomRings():
        rs = set(ring)
        for idx in ring:
            a = mol.GetAtomWithIdx(idx)
            dbl = sum(1 for b in a.GetBonds()
                      if b.GetBondType() == Chem.BondType.DOUBLE
                      and b.GetOtherAtomIdx(idx) in rs)
            if dbl >= 2:                      # cumulated: two ring double bonds at one atom
                return True
    return False


def _core_smiles(smi):
    """Canonical SMILES of the largest covalent fragment -- the molecule without its salt."""
    m = Chem.MolFromSmiles(smi or '')
    if m is None:
        return None
    try:
        frags = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=True)
    except Exception:
        return smi
    if not frags:
        return smi
    big = max(frags, key=lambda x: x.GetNumHeavyAtoms())
    try:
        Chem.SanitizeMol(big)
    except Exception:
        return smi
    return Chem.MolToSmiles(big)


def label_num(label):
    """Sort key for a compound label: (number, letter suffix).

    A leading integer alone is not enough. When a paper letters its series -- 5a, 5b, 5c -- the
    integer is identical across all of them, so ordering fell back to potency and inverted the
    direction. An agent measured it: lowest-label anchoring picked the lead correctly on 11 of 19
    pairs and reversed the other 8. Returning the suffix as a tiebreak makes 5a < 5b < 5c, which
    is the order the paper introduces them in.
    """
    lab = (label or '').strip()
    # Strip a stereodescriptor or other parenthesised prefix before looking for the number.
    # "(Rp,Rp)-8" and "(S)-12a" matched nothing at all, so they returned None, fell through to
    # potency ordering, and the anchor rule picked the ANALOGUE instead of the parent. A labeller
    # diagnosed it exactly: "a parenthesised label like (Rp,Rp)-8 sorts below 1".
    lab = re.sub(r'^\s*\((?:[^()]*)\)\s*-?\s*', '', lab)
    lab = re.sub(r'^(?:rac|cis|trans|E|Z|R|S)\s*-\s*', '', lab, flags=re.I)
    m = re.match(r'^(\d+)\s*([a-z]*)', lab, re.I)
    if not m:
        return None
    suf = (m.group(2) or '').lower()
    # Length BEFORE alphabet. Papers letter a series 8a..8z and then continue 8aa, 8bb -- so 8f
    # precedes 8bb, while a plain string compare puts 'bb' first and made 8bb the anchor. An agent
    # caught it: "the anchor rule picked 8bb over 8f because '8bb' < '8f' in string order, not
    # compound order."
    return (int(m.group(1)), len(suf), suf)


def present(text, label):
    """Does the label appear at all, in any form? Loose on purpose -- see label_absent."""
    lab = (label or '').strip()
    if not lab:
        return False
    return re.search(r'(?<![\w-])%s(?![\w-])' % re.escape(lab), text) is not None


def count_label(text, label):
    """Occurrences of a compound label that plausibly refer to the compound."""
    lab = (label or '').strip()
    if not lab:
        return 0
    # ALL-numeric labels, any length. My first cut limited this to 1-2 digits, so a 3-digit label
    # like "100" fell through to the loose path and matched "100 C", "100-fold" and "TA100" -- an
    # agent measured 26 reported mentions against 6 real ones. A label that is purely digits can
    # never be told from a number by context rules, so it is only counted where a compound noun
    # governs it.
    if lab.isdigit():
        # A bare "3" cannot be told from a decimal, a table number or a page number by context
        # rules alone -- the smoke test still counted label "3" 139 times after filtering. So for
        # a 1-2 digit label, count ONLY occurrences a compound noun governs ("compound 3",
        # "analogue 3"). That undercounts the paper's real references to it, but it undercounts
        # EVERY such label the same way, which is what matters for an ordering key.
        return len(re.findall(INTRODUCED % re.escape(lab), text, re.I))
    n = 0
    for m in re.finditer(r'(?<![\w-])%s(?![\w-])' % re.escape(lab), text):
        before = text[max(0, m.start() - 24):m.start()]
        after = text[m.end():m.end() + 2]
        if before[-1:].isdigit() or (after[:1] == '.' and after[1:2].isdigit()):
            continue        # inside a number: "16" in "0.16", or the "6" of "6.5"
        if after[:1] in '%°':
            continue
        if NOT_COMPOUND.search(before):
            continue        # "Table 6", "ref 6", "position 6", "6 h"
        n += 1
    return n
CORRUPT = re.compile(r'(?<![\w.])(\d+(?:\.\d+)?(?:e\d+(?:\.\d+)?)?)(\s*)([ml])M(?![\w])')
POTENCY = re.compile(r'(IC50|EC50|Ki|Kd|GI50|CC50|LD50|ED50|potenc|activit|inhibit|affinit)', re.I)
BUFFER = re.compile(r'(Tris|HEPES|KCl|NaCl|MgCl|CaCl|EDTA|EGTA|DTT|BSA|buffer|phosphate|glucose|'
                    r'sucrose|ATP|NADPH|DMSO|saline|Krebs|Ringer|depolaris|depolariz|pH\s)', re.I)
# journal mix of the shipped batch, used to keep this batch comparable
TARGET_MIX = {'J Med Chem': 0.69, 'Bioorg Med Chem Lett': 0.10, 'Eur J Med Chem': 0.09,
              'Bioorg Med Chem': 0.09, 'ACS Med Chem Lett': 0.03}


def repair_micro(text):
    """Restore uM where the extraction lost the micro sign, in potency contexts only."""
    if MU.search(text):
        return text, 0
    n = [0]

    def sub(m):
        w = text[max(0, m.start() - 110):m.end() + 110]
        if POTENCY.search(w) and not BUFFER.search(w):
            n[0] += 1
            return '%s%sµM' % (m.group(1), m.group(2))
        return m.group(0)

    return CORRUPT.sub(sub, text), n[0]


def pdf_text(path):
    """PyMuPDF geometry, not pdftotext -layout: the latter splices two-column papers."""
    import fitz
    try:
        doc = fitz.open(path)
    except Exception as e:
        return None, 'cannot open: %s' % str(e)[:60]
    out = []
    try:
        for page in doc:
            blocks = [b for b in page.get_text('blocks') if (b[4] or '').strip()]
            blocks.sort(key=lambda b: (round(b[1] / 10), b[0]))   # top-to-bottom, left-to-right
            out.append('\n'.join((b[4] or '').strip() for b in blocks))
    except Exception as e:
        return None, 'extraction failed: %s' % str(e)[:60]
    finally:
        doc.close()
    return '\n\n'.join(out), None


def build_pairs(cur, doc_id, text, min_tc, max_pairs):
    """SAR pairs within ONE assay: similar structures, potency delta, labels from compound_key."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    # compound_key lives on compound_records, not activities, and it is the paper's OWN label for
    # the compound ("12b", "5a") -- the single most useful field here, because it is what the
    # authors wrote and so what `label_mentions` can count in the text.
    cur.execute(
        """SELECT ac.assay_id, ac.molregno, ac.pchembl_value, cr.compound_key,
                  cs.canonical_smiles, td.pref_name, td.chembl_id, a.assay_type
           FROM activities ac
           JOIN assays a ON a.assay_id = ac.assay_id
           JOIN target_dictionary td ON td.tid = a.tid
           JOIN compound_structures cs ON cs.molregno = ac.molregno
           LEFT JOIN compound_records cr ON cr.record_id = ac.record_id
           WHERE a.doc_id = ? AND ac.pchembl_value IS NOT NULL
             AND cs.canonical_smiles IS NOT NULL""", (doc_id,))
    by_assay = collections.defaultdict(list)
    for aid, mrn, pch, key, smi, tname, tid, atype in cur.fetchall():
        by_assay[aid].append({'molregno': mrn, 'pchembl': float(pch), 'key': (key or '').strip(),
                              'smiles': smi, 'target': tname, 'target_id': tid, 'atype': atype})

    cand = []
    seen = set()                # molecule pairs already emitted, across ALL assays in the paper
    mention_cache = {}          # label -> count; a paper has far fewer labels than pairs, and
                                # scanning a 70k-char text per PAIR was the smoke test's bottleneck
    for aid, rows in by_assay.items():
        if len(rows) < 2 or len(rows) > 150:
            continue        # >150 compounds in ONE assay is a screening dump, not an SAR table;
                            # it also makes the pair enumeration quadratic for no benefit
        fps = {}
        for r in rows:
            m = Chem.MolFromSmiles(r['smiles'])
            if m is not None:
                fps[r['molregno']] = gen.GetFingerprint(m)
        # HUB-AND-SPOKE FROM THE LIKELY PARENT, not all-vs-all. All-vs-all inside an assay is
        # what produced the 88% opt-out rate: it pairs table rows against each other, and the
        # brief rightly calls a sibling-to-sibling comparison `not_a_design_pair`. An agent put it
        # exactly right -- "the hub compound in all four files is a spoke, not a parent" -- and
        # measurement agreed: our de facto hub was the lowest-numbered compound in only 32% of
        # papers. Papers introduce compounds roughly in order, so the lowest-numbered member of an
        # assay is the best cheap proxy for the lead, and every pair now runs anchor -> analogue,
        # which is the shape the brief recognises as a design pair.
        numbered = [r for r in rows if label_num(r['key']) is not None]
        if not numbered:
            continue
        anchor = min(numbered, key=lambda r: label_num(r['key']))
        for a, b in ((anchor, x) for x in rows if x['molregno'] != anchor['molregno']):
            if True:
                fa, fb = fps.get(a['molregno']), fps.get(b['molregno'])
                if fa is None or fb is None:
                    continue
                tc = DataStructs.TanimotoSimilarity(fa, fb)
                if tc < min_tc or tc >= 1.0:          # 1.0 = same structure, different salt
                    continue
                # A COUNTERION-ONLY PAIR IS NOT A DESIGN PAIR. A labeller found four where the
                # cation is identical and only the anion moves (I- -> PF6-/OTf-/OTs-/OMs-), yet
                # the cell deltas reach -1.12 log: a salt-form effect, not an edit. These are also
                # invisible to the scope checker, because I made transform_key strip counterions
                # so a TFA salt would stop breaking a genuine same-edit group -- which leaves a
                # counterion-only pair with an EMPTY edit key rather than a flagged non-edit.
                if _core_smiles(a['smiles']) == _core_smiles(b['smiles']):
                    continue
                k = tuple(sorted((a['molregno'], b['molregno'])))
                if k in seen:
                    continue        # one row per MOLECULE pair, not per assay that measured it:
                                    # the smoke test put the same 3-vs-4 pair in the top three
                                    # slots with three different deltas, from three assays
                seen.add(k)
                # DIRECTION IS DERIVATION, NOT POTENCY. My first version ordered weaker ->
                # stronger on the assumption that a design step improves potency. Agents flagged
                # 10% of rows `direction_wrong`, nine in one paper. Papers number compounds
                # roughly in the order they introduce them, so the LOWER label is usually the
                # parent -- tested against the agents' own verdicts, label order catches 62 of 63
                # reversed pairs (98%). Fall back to potency only when a label is not numeric.
                na, nb = label_num(a['key']), label_num(b['key'])
                if na is not None and nb is not None and na != nb:
                    lo, hi = (a, b) if na < nb else (b, a)
                else:
                    lo, hi = (a, b) if a['pchembl'] <= b['pchembl'] else (b, a)
                la, lb = lo['key'], hi['key']
                ma = mention_cache.setdefault(la, count_label(text, la)) if la else 0
                mb = mention_cache.setdefault(lb, count_label(text, lb)) if lb else 0
                cand.append({
                    'assay_id': aid, 'tc': round(tc, 3),
                    'smiles_before': lo['smiles'], 'smiles_after': hi['smiles'],
                    'label_before': la, 'label_after': lb,
                    'label_mentions': {'before': ma, 'after': mb},
                    # label_absent must NOT come from the strict count. The strict count only sees
                    # "compound 3", so it reports a bare "3" as absent -- it flagged 46% of pairs
                    # in the smoke test, against 1.7% genuinely missing in the shipped batch.
                    # Telling a labeller the compound is not discussed when it is would send them
                    # hunting for nothing, so this flag uses a LOOSE presence test and the strict
                    # count is kept for ordering only.
                    'label_absent': (not present(text, la)) or (not present(text, lb)),
                    'barely_discussed': (ma + mb) <= 2,
                    'potency_change_log10': round(hi['pchembl'] - lo['pchembl'], 3),
                    'target': lo['target'], 'target_chembl_id': lo['target_id'],
                    'assay_type': lo['atype'] or '',
                })
    # A pair whose label cannot be found in the text is unanswerable: the labeller has no way to
    # locate the compounds the task asks about. ChEMBL's compound_key does not always match the
    # paper's printed label (it may read "12" where the paper prints "12a", or carry a registry
    # id), and that affected 26% of smoke-test pairs against 1.7% genuinely missing in the shipped
    # batch. Drop them here rather than ship a task nobody can complete.
    cand = [p for p in cand if not p['label_absent']]

    # ORDER BY DISCUSSION, not |delta| -- the whole point of this rebuild
    cand.sort(key=lambda p: (-(p['label_mentions']['before'] + p['label_mentions']['after']),
                             -abs(p['potency_change_log10'])))
    sel = cand[:max_pairs]
    for i, p in enumerate(sel):
        p['pair_id'] = '%d-%02d' % (doc_id, i)
    return sel, len(cand)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', default='data/chembl_db/chembl/36/chembl_36.db')
    ap.add_argument('--pdf-root', default=os.path.expanduser('~/Documents/github/paper_extract'))
    ap.add_argument('--shipped',
                    default=os.path.expanduser('~/Downloads/covalentformer_labelling_task/'
                                               'lit_v8_3k_SEND/tasks'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-papers', type=int, default=2000)
    ap.add_argument('--max-pairs', type=int, default=24)
    ap.add_argument('--min-tc', type=float, default=0.5)
    ap.add_argument('--min-acts', type=int, default=19)      # p10 of the shipped batch
    ap.add_argument('--report', default='results/v8/next2k_build.json')
    ap.add_argument('--shard', default='0/1',
                    help='i/n -- take every nth selected paper starting at i. PDF extraction is '
                         'the bottleneck (~35 papers in 15 min single-process), so the selection '
                         'is made once, deterministically, then split across parallel workers.')
    a = ap.parse_args()

    cx = sqlite3.connect('file:%s?mode=ro' % a.db, uri=True)
    cur = cx.cursor()

    # THE SELECTION IS CACHED. Building it costs ~13,000 DOI lookups plus ~8,400 activity counts,
    # and when I sharded the build across 8 workers every worker redid the whole scan before
    # writing a single file -- 8x the same ~21,000 queries, which is why the first run looked like
    # it had hung. Compute it once, cache it, let the workers read it.
    cache = '/tmp/next2k_selection.json'
    if os.path.exists(cache):
        picked = json.load(open(cache))
        si, sn = (int(x) for x in a.shard.split('/'))
        if sn > 1:
            picked = [c for k, c in enumerate(picked) if k % sn == si]
        print('selection loaded from cache: %d papers (shard %s)' % (len(picked), a.shard),
              flush=True)
        return run_build(cur, picked, a)

    # PDF store -> DOI -> ChEMBL doc_id
    doi_re = re.compile(r'^(10\.\d{4,9}[_/][^_]+(?:_[^_]+)*?)__', re.I)
    pdf_by_doi = {}
    for p in glob.glob(os.path.join(a.pdf_root, '*', '*.pdf')):
        m = doi_re.match(os.path.basename(p))
        if m:
            pdf_by_doi.setdefault(m.group(1).replace('_', '/', 1).lower(), p)
    shipped = {int(os.path.basename(f)[6:-5])
               for f in glob.glob(os.path.join(a.shipped, '*.json'))}

    # candidates: unshipped, have a PDF, enough activity, journal in the shipped mix
    cand = []
    for doi, path in pdf_by_doi.items():
        cur.execute("SELECT doc_id, journal, year, title FROM docs WHERE lower(doi)=?", (doi,))
        r = cur.fetchone()
        if not r:
            continue
        doc, journal, year, title = r
        if doc in shipped:
            continue
        cur.execute("""SELECT COUNT(*) FROM activities ac JOIN assays a ON a.assay_id=ac.assay_id
                       WHERE a.doc_id=? AND ac.pchembl_value IS NOT NULL""", (doc,))
        n = cur.fetchone()[0]
        if n < a.min_acts:
            continue
        cand.append({'doc_id': doc, 'doi': doi, 'pdf': path, 'journal': journal or '',
                     'year': year, 'title': title or '', 'n_acts': n})
    print('candidates (unshipped, PDF held, >=%d activities): %d' % (a.min_acts, len(cand)))

    # match the shipped journal mix; richer papers first inside each journal
    quota = {j: int(round(f * a.n_papers)) for j, f in TARGET_MIX.items()}
    by_j = collections.defaultdict(list)
    for c in cand:
        by_j[c['journal']].append(c)
    for j in by_j:
        by_j[j].sort(key=lambda c: -c['n_acts'])
    picked = []
    for j, k in quota.items():
        picked.extend(by_j.get(j, [])[:k])
    if len(picked) < a.n_papers:                     # top up from anything left, richest first
        rest = [c for c in cand if c not in picked]
        rest.sort(key=lambda c: -c['n_acts'])
        picked.extend(rest[:a.n_papers - len(picked)])
    picked = picked[:a.n_papers]
    print('selected: %d papers' % len(picked), flush=True)
    print('  journal mix: %s' % ', '.join(
        '%s=%d' % (k[:20], v) for k, v in
        collections.Counter(c['journal'] for c in picked).most_common(6)))

    json.dump(picked, open(cache, 'w'))
    print('  selection cached to %s' % cache, flush=True)
    return run_build(cur, picked, a)


def run_build(cur, picked, a):
    os.makedirs(a.out, exist_ok=True)
    st = collections.Counter()
    micro_total = 0
    for i, c in enumerate(picked, 1):
        # SKIP WHAT IS ALREADY BUILT. Without this a restart redoes every PDF it has already
        # extracted, and PDF extraction is the whole cost (~35 papers per 15 min per process).
        # The first run was sharded 8 ways and did not finish; 867 of the 2,000 selected papers
        # had task files and I reported on those without noticing the build was incomplete.
        if os.path.exists(os.path.join(a.out, 'paper_%d.json' % c['doc_id'])):
            st['already built'] += 1
            continue
        text, err = pdf_text(c['pdf'])
        if err or not text or len(text) < 2000:
            st['pdf unusable'] += 1
            continue
        text, nfix = repair_micro(text)
        micro_total += nfix
        pairs, navail = build_pairs(cur, c['doc_id'], text, a.min_tc, a.max_pairs)
        if not pairs:
            st['no pairs passed the Tc gate'] += 1
            continue
        d = {'doc_id': c['doc_id'], 'doi': c['doi'], 'title': c['title'],
             'journal': c['journal'], 'year': c['year'],
             'paper_text': text, 'pairs': pairs,
             'pairs_available': navail, 'pair_cap': a.max_pairs}
        if nfix:
            d['micro_sign_repaired'] = nfix
        json.dump(d, open(os.path.join(a.out, 'paper_%d.json' % c['doc_id']), 'w'))
        st['written'] += 1
        st['pairs'] += len(pairs)
        if i % 100 == 0:
            print('  %d/%d  written=%d pairs=%d' % (i, len(picked), st['written'], st['pairs']),
                  flush=True)

    print()
    for k, v in st.most_common():
        print('  %-34s %d' % (k, v))
    print('  micro-sign values repaired: %d' % micro_total)
    os.makedirs(os.path.dirname(a.report), exist_ok=True)
    json.dump({'summary': dict(st), 'micro_repaired': micro_total,
               'n_papers_attempted': len(picked), 'max_pairs': a.max_pairs, 'min_tc': a.min_tc},
              open(a.report, 'w'), indent=1)


if __name__ == '__main__':
    main()
