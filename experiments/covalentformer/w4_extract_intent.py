#!/usr/bin/env python
"""POC: how much POCKET-RELATED med-chem INTENT can be recovered per paper, for a real pair?

    python experiments/covalentformer/w4_extract_intent.py \
        --docs data/w3_analysis/w4_fulltext_availability.json \
        --xml-dir data/w4_fulltext/xml --out data/w3_analysis/w4_intent_poc.json

THE DECISION THIS INFORMS. Reading papers by hand through an institutional proxy costs human time,
so before spending any we measure the YIELD PER PAPER on the 88 papers Europe PMC gives us free. If
a paper rationalises ~8 transitions we should read 150 of them; if it rationalises 2, the manual pull
is not worth it and the delta-as-reward route wins. This script produces that number and nothing
else -- it is deliberately not a training-data builder.

WHY THE PROSE->PAIR LINK IS EXACT, NOT FUZZY. ChEMBL's `compound_records.compound_key` stores the
LABEL THE PAPER ITSELF USED ("8a", "12b") for every molecule it extracted -- 100% populated across
these 88 documents. So a pair (CHEMBL378404 -> CHEMBL205321) is known to be the paper's "12a -> 13a",
and a sentence is relevant to that pair iff it cites both labels. No embedding similarity, no
heuristic matching of structures to text. A sentence found this way is evidence about THAT pair.

THE AMBIGUITY THAT MUST BE REPORTED, NOT HIDDEN. Labels like "12a" are safely unique in running text;
a bare "5" is not -- it collides with concentrations, counts, positions ("the 5-position"), and
reference numbers. Bare-numeral labels are therefore matched only when a compound cue word sits
immediately before them ("compound 5", "analogue 5"), and every count is reported SPLIT by whether
it needed that cue, so the weaker evidence can be discounted. A POC that quietly counted bare
numerals would overstate the yield by a wide margin.

WHAT COUNTS AS POCKET-RELATED INTENT. Three nested tiers, each strictly smaller than the last:
  cited      - a sentence names both members of the pair at all.
  rationale  - that sentence also carries a causal/intent cue (to improve, led to, resulted in,
               designed to, in order to, attributed to, ...). Co-citation alone is often just a
               table caption or a synthesis step, which is not intent.
  pocket     - that sentence also names a protein residue (LEU123 / Leu-123 / Lys 345) or a pocket
               feature (hydrophobic pocket, hinge, gatekeeper, selectivity pocket, ...). This is the
               tier that matters for pocket-aware hit2lead; the other two are upper bounds on it.

Downloaded XML is untrusted input: it is read from a directory passed in by argument and only ever
parsed as text.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import time
import urllib.request
from collections import Counter, defaultdict

DB = os.path.expanduser('~/.data/chembl/36/chembl_36.db')
PAIRS = 'data/overlapping_assays/extracted/shared_pairs_deduped.csv'
EPMC = 'https://www.ebi.ac.uk/europepmc/webservices/rest/%s/fullTextXML'

CUE_RATIONALE = re.compile(
    r'\b(to improve|improv\w+|to increase|increas\w+|to enhance|enhanc\w+|led to|resulted in|'
    r'resulting in|designed to|in order to|we reasoned|attributed to|accounts for|because|'
    r'due to|in an attempt|rationale|to reduce|reduc\w+ in|gain in|loss of|to exploit|exploit\w+|'
    r'to fill|fill\w+|to pick up|picks? up|confer\w*|afforded|gave a|boost\w+|detriment\w*)\b', re.I)

RES3 = ('ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|TRP|TYR|VAL')
# Leu123, LEU-123, Leu 123 -- the separator is optional because journals are inconsistent.
CUE_RESIDUE = re.compile(r'\b(%s)\s?-?\s?(\d{1,4})\b' % RES3, re.I)
CUE_POCKET = re.compile(
    r'\b(hydrophobic pocket|lipophilic pocket|selectivity pocket|back pocket|'
    r'hinge|gatekeeper|gate-?keeper|solvent[- ]exposed|solvent channel|P-?loop|'
    r'hydrogen bond|h-?bond|salt bridge|pi[- ]stack\w*|cation-?pi|halogen bond|'
    r'binding site|active site|sub-?pocket|cleft|allosteric|catalytic lysine|'
    r'DFG|ATP[- ]binding|ribose pocket)\b', re.I)

TAG = re.compile(r'<[^>]+>')
WS = re.compile(r'\s+')


def fetch_all(pmcids, out_dir, sleep=0.34):
    """Download fullTextXML for each PMCID into its own directory, skipping what is already there."""
    os.makedirs(out_dir, exist_ok=True)
    got, miss = [], []
    for i, pid in enumerate(pmcids, 1):
        dst = os.path.join(out_dir, '%s.xml' % pid)
        if os.path.exists(dst) and os.path.getsize(dst) > 2000:
            got.append(pid)
            continue
        try:
            with urllib.request.urlopen(EPMC % pid, timeout=90) as fh:
                body = fh.read()
            if len(body) < 2000:
                miss.append(pid)
            else:
                with open(dst, 'wb') as w:
                    w.write(body)
                got.append(pid)
        except Exception:
            miss.append(pid)
        time.sleep(sleep)                   # be a good citizen on a public endpoint
        if i % 10 == 0:
            print('  fetched %d/%d (%d missing)' % (i, len(pmcids), len(miss)), flush=True)
    return got, miss


def sentences_of(path):
    """XML -> list of sentences. Tags are stripped rather than parsed: we want running prose from
    body, captions and tables alike, and the schema varies between publishers."""
    with open(path, 'rb') as fh:
        raw = fh.read().decode('utf-8', 'replace')
    raw = re.sub(r'<(ref-list|back)\b.*?</\1>', ' ', raw, flags=re.S)   # drop the bibliography
    txt = WS.sub(' ', TAG.sub(' ', raw))
    return [s.strip() for s in re.split(r'(?<=[.;])\s+(?=[A-Z0-9(])', txt) if len(s.strip()) > 25]


def label_re(key):
    """Regex for one paper-assigned compound label. Bare numerals demand a cue word."""
    k = key.strip()
    if not k:
        return None, False
    esc = re.escape(k)
    if re.fullmatch(r'\d+', k):
        return re.compile(r'\b(?:compound|analog(?:ue)?s?|derivative|inhibitor|cpd)s?\.?\s*%s\b'
                          % esc, re.I), True
    return re.compile(r'(?<![A-Za-z0-9])%s(?![A-Za-z0-9])' % esc), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--docs', required=True)
    ap.add_argument('--xml-dir', default='data/w4_fulltext/xml')
    ap.add_argument('--db', default=DB)
    ap.add_argument('--pairs', default=PAIRS)
    ap.add_argument('--out', default=None)
    ap.add_argument('--min-delta', type=float, default=0.5)
    ap.add_argument('--no-fetch', action='store_true')
    a = ap.parse_args()

    import pandas as pd

    docs = {k: v for k, v in json.load(open(a.docs)).items()
            if v['tier'].startswith(('OA', 'in PMC')) and v.get('pmcid')}
    print('free-access papers: %d' % len(docs))

    pmc_of = {k: v['pmcid'] for k, v in docs.items()}
    if not a.no_fetch:
        got, miss = fetch_all(sorted(set(pmc_of.values())), a.xml_dir)
        print('XML on disk %d ; unavailable %d' % (len(got), len(miss)))

    # ---- the paper's own label for every molecule it reported ----
    con = sqlite3.connect('file:%s?mode=ro' % a.db, uri=True)
    cur = con.cursor()
    dids = [int(k) for k in docs]
    key_of = defaultdict(dict)                       # doc -> {chembl_id: label}
    for did, cid, key in cur.execute(
            'SELECT cr.doc_id, md.chembl_id, cr.compound_key FROM compound_records cr '
            'JOIN molecule_dictionary md ON md.molregno = cr.molregno '
            'WHERE cr.doc_id IN (%s)' % ','.join('?' * len(dids)), dids):
        if key:
            key_of[str(did)][cid] = key

    # ---- the pairs each paper is responsible for ----
    df = pd.read_csv(a.pairs, usecols=['target_chembl_id', 'is_within_assay', 'delta',
                                       'assay_id_a', 'mol_a_id', 'mol_b_id'])
    df = df[(df.is_within_assay == 1) & (df.delta.abs() >= a.min_delta)]
    assays = sorted({int(x) for x in df.assay_id_a.dropna().unique()})
    doc_of_assay = {}
    for i in range(0, len(assays), 800):
        c = assays[i:i + 800]
        for aid, did in cur.execute(
                'SELECT assay_id, doc_id FROM assays WHERE assay_id IN (%s)'
                % ','.join('?' * len(c)), c):
            doc_of_assay[aid] = did
    df = df.assign(doc=[doc_of_assay.get(int(x)) if x == x else None for x in df.assay_id_a])
    df = df[df.doc.astype('Int64').astype(str).isin(set(docs))]
    print('pairs attributable to those papers: %d' % len(df))

    # ---- scan ----
    tally = Counter()
    per_paper = {}
    examples = []
    for did, grp in df.groupby('doc'):
        did = str(int(did))
        pmc = pmc_of.get(did)
        path = os.path.join(a.xml_dir, '%s.xml' % pmc)
        if not pmc or not os.path.exists(path):
            tally['papers with no XML'] += 1
            continue
        sents = sentences_of(path)
        keys = key_of.get(did, {})
        cache = {}

        def hits(cid):
            if cid not in cache:
                k = keys.get(cid)
                rx, bare = label_re(k) if k else (None, False)
                cache[cid] = (rx, bare, k)
            return cache[cid]

        seen = {'cited': set(), 'rationale': set(), 'pocket': set(), 'bare': set()}
        for _, r in grp.iterrows():
            ra, bare_a, ka = hits(r.mol_a_id)
            rb, bare_b, kb = hits(r.mol_b_id)
            if ra is None or rb is None:
                continue
            pid = (r.mol_a_id, r.mol_b_id)
            for s in sents:
                if not (ra.search(s) and rb.search(s)):
                    continue
                seen['cited'].add(pid)
                if bare_a or bare_b:
                    seen['bare'].add(pid)
                if CUE_RATIONALE.search(s):
                    seen['rationale'].add(pid)
                    if CUE_RESIDUE.search(s) or CUE_POCKET.search(s):
                        if pid not in seen['pocket'] and len(examples) < 40:
                            examples.append({'doc': did, 'pmcid': pmc, 'pair': '%s->%s' % pid,
                                             'labels': '%s->%s' % (ka, kb),
                                             'delta': round(float(r.delta), 2),
                                             'target': r.target_chembl_id, 'sentence': s[:400]})
                        seen['pocket'].add(pid)
        per_paper[did] = {'pmcid': pmc, 'journal': docs[did].get('journal'),
                          'n_pairs': len(grp), 'n_labelled': len(keys),
                          'cited': len(seen['cited']), 'rationale': len(seen['rationale']),
                          'pocket': len(seen['pocket']), 'bare_only': len(seen['bare'])}
        tally['papers scanned'] += 1

    n = max(1, len(per_paper))
    tot = lambda k: sum(v[k] for v in per_paper.values())
    print('\npapers scanned                        %d' % len(per_paper))
    print('pairs in those papers                 %d' % tot('n_pairs'))
    print('\n%-34s %8s %10s %12s' % ('tier', 'pairs', 'per paper', '% of pairs'))
    for k, lab in (('cited', 'co-cited in one sentence'),
                   ('rationale', '+ a causal/intent cue'),
                   ('pocket', '+ a residue or pocket feature')):
        print('%-34s %8d %10.1f %11.1f%%'
              % (lab, tot(k), tot(k) / n, 100.0 * tot(k) / max(1, tot('n_pairs'))))
    print('\n(of the co-cited, %d relied on a bare-numeral label and are weaker evidence)'
          % tot('bare_only'))
    papers_with = sum(1 for v in per_paper.values() if v['pocket'])
    print('papers yielding >=1 pocket-grounded intent pair: %d of %d (%.0f%%)'
          % (papers_with, len(per_paper), 100.0 * papers_with / n))
    best = sorted(per_paper.items(), key=lambda kv: -kv[1]['pocket'])[:8]
    print('\nbest papers (pocket-grounded pairs)')
    for did, v in best:
        print('  doc %-7s %-24s %3d pocket / %3d rationale / %3d cited / %4d pairs'
              % (did, (v['journal'] or '')[:24], v['pocket'], v['rationale'], v['cited'],
                 v['n_pairs']))
    print('\n--- sample extracted intent ---')
    for e in examples[:6]:
        print('\n[%s] %s  (delta %.2f, %s)' % (e['pmcid'], e['labels'], e['delta'], e['target']))
        print('  %s' % e['sentence'][:300])

    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump({'per_paper': per_paper, 'examples': examples,
                   'totals': {k: tot(k) for k in ('n_pairs', 'cited', 'rationale', 'pocket',
                                                  'bare_only')}},
                  open(a.out, 'w'), indent=1)
        print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
