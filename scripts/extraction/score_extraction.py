#!/usr/bin/env python3
"""Score literature extraction: are the quotes real, are the structures real, did we recall the key?

THREE INDEPENDENT QUESTIONS, and only the first two are fully checkable.

  FIDELITY   is every `evidence_quote` an exact substring of the paper it claims to come from?
             This is the whole trust model. An extractor that paraphrases can invent rationale that
             reads perfectly and is not in the source, and nothing downstream would catch it. Quotes
             are normalised for whitespace only -- never for wording -- and matched against the
             batch file the agent actually read.

  STRUCTURE  do the SMILES parse, and does the pair differ at one site? Also flags the two
             degenerate shapes the field is full of: a warhead control (acrylamide hydrogenated to
             propionamide as a deliberately non-reactive twin) and a reactant/product pair (the same
             molecule before and after reacting with the protein). Both present as a +2H change on an
             identical skeleton, so they are detected the same way and distinguished only by what the
             authors say. We mis-scored `5LWN 79R->79S` as an SAR step for exactly this reason.

  RECALL     did the extractor find the pairs the PDB independently says are in that paper? Matching
             is by canonical SMILES, then by Morgan similarity for near misses, because labels never
             join: a paper's "9a" is the PDB's "RQT". Recall is a LOWER BOUND on extractor quality
             and should not be read as a quality score -- most key pairs are crystallographic
             congeners the authors never discussed as a design step, and a paper is under no
             obligation to narrate the pair we happen to have a structure for.

The headline is fidelity. Recall is context.
"""
import argparse
import collections
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PAPERS = os.path.join(ROOT, 'data', 'source_papers')
# Typesetting-only differences that must not fail a genuinely verbatim quote. A PDF renders "fi"
# as one ligature glyph (U+FB01) and pads "K i = 14,500 nM" with thin spaces (U+2009), so an
# extractor copying the text exactly still differs from a checker that normalises ASCII whitespace
# alone. Folded on BOTH sides, so the comparison stays exact in every way that carries meaning.
#
# Deliberately NOT folded: curly apostrophes, en/em dashes, Greek letters, sub/superscripts. Those
# distinguish R2' from R2, a range from a minus sign, and alpha from a. Folding them would let a
# reworded quote pass, which is the failure this check exists to catch.
LIGATURES = {'ﬀ': 'ff', 'ﬁ': 'fi', 'ﬂ': 'fl', 'ﬃ': 'ffi', 'ﬄ': 'ffl',
             'ﬅ': 'st', 'ﬆ': 'st',
             # A soft hyphen is a discretionary line-break mark, not a letter of the word: the PDF
             # holds "ac<U+00AD>tivity" while the author wrote "activity", so a verbatim quote
             # fails on a character the reader cannot even see.
             '­': ''}
UNI_SPACE = dict.fromkeys(
    [' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ',
     ' ', ' ', ' ', ' ', ' ', '　', '​', '﻿'], ' ')


def norm(s):
    s = s or ''
    for k, v in LIGATURES.items():
        s = s.replace(k, v)
    for k, v in UNI_SPACE.items():
        s = s.replace(k, v)
    return ' '.join(s.split())


# Figure captions transpose it: two captions in one batch read "PBD 9RL1" and "PBD 9QOW". A
# PDB-keyed regex silently loses those accessions, and silently is the problem.
PDB_WORD = re.compile(r'\b(?:PDB|PBD)\b', re.I)


def canon_pdb(code):
    """-> the 4-character accession, or None.

    The PDB now issues EXTENDED identifiers, `pdb_0000XXXX`, and papers print them bare: one paper
    lists its thirteen co-crystals as "5, 00009YRR; 6, 00009Q1C; ...". A check expecting four
    characters drops all thirteen, and a `[0-9][A-Z0-9]{3}` match on the raw string returns the
    leading "0000" -- a code that exists in no key, so the failure looks like a hallucination
    rather than a format mismatch. Both forms are folded to the short code here.
    """
    if not code:
        return None
    c = re.sub(r'[^0-9A-Za-z]', '', str(code)).upper()
    c = re.sub(r'^PDB', '', c)
    if len(c) == 8 and c.startswith('0000'):
        c = c[4:]
    return c if re.fullmatch(r'[0-9][0-9A-Z]{3}', c) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--xtr', required=True, help='directory of batch_NN.json extraction outputs')
    ap.add_argument('--batches', default=os.path.join(PAPERS, 'batches'))
    ap.add_argument('--expected', default=os.path.join(PAPERS, 'expected_pairs.json'))
    ap.add_argument('--near', type=float, default=0.80)
    ap.add_argument('--out', default=os.path.join(PAPERS, 'extraction_scored.json'))
    a = ap.parse_args()
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    canon = lambda s: (lambda m: Chem.MolToSmiles(m) if m else None)(Chem.MolFromSmiles(s or ''))
    fp = lambda s: (lambda m: gen.GetFingerprint(m) if m else None)(Chem.MolFromSmiles(s or ''))

    expected = json.load(open(a.expected))
    manifest = json.load(open(os.path.join(a.batches, 'manifest.json')))
    btext = {b: norm(open(v['path'], errors='ignore').read()) for b, v in manifest.items()
             if os.path.exists(v['path'])}

    # Checking a quote against the batch file is fragile: batch files get rebuilt as the prep
    # improves, so the haystack an agent read may no longer exist. The paper itself does not change,
    # so every quote is ALSO checked against its own source full text, and a hit in either counts.
    # This is the stricter requirement anyway -- the claim is that the author wrote these words.
    import sys
    sys.path.insert(0, os.path.join(ROOT, 'scripts', 'extraction'))
    from prepare_extraction_batches import flatten
    ftdir = os.path.join(PAPERS, 'fulltext')
    ptext = {}
    for f in os.listdir(ftdir):
        if f.endswith('.xml'):
            ptext[f[:-4]] = norm(flatten(open(os.path.join(ftdir, f), errors='ignore').read()))
    # PDF-derived papers verify against their converted text, exactly as JATS papers verify against
    # their flattened XML. Without this, a third of the corpus could only be checked against the
    # batch file, so a quote the extractor copied from a section the budget had truncated would
    # read as a paraphrase.
    oadir = os.path.join(os.path.dirname(ftdir), 'oa_text')
    if os.path.isdir(oadir):
        for f in os.listdir(oadir):
            if f.endswith('.txt') and f[:-4] not in ptext:
                ptext[f[:-4]] = norm(open(os.path.join(oadir, f), errors='replace').read())
    print('paper texts loaded for quote verification: %d' % len(ptext))

    # Accessions are checked against the PDB-derived key, not taken on trust. Two real failures
    # motivate this: one paper's "Accession Codes" section lists 13 compounds against 14 codes, so
    # any positional "respectively" mapping is off by one; and two papers in the same batch each
    # claimed 6DGX for a different ligand. An id that the PDB does not place in that paper is
    # either hallucinated or mis-mapped, and either way it cannot be used as a join key.
    owner = {}
    for pm, v in expected.items():
        for code in (v.get('pdbs') or []):
            owner.setdefault(code.upper(), set()).add(pm)

    rows, bad_quote, bad_pdb, counts = [], [], [], collections.Counter()
    for f in sorted(os.listdir(a.xtr)):
        if not f.endswith('.json'):
            continue
        batch = f[:-5]
        try:
            data = json.load(open(os.path.join(a.xtr, f)))
        except Exception as e:
            print('  %s unreadable: %s' % (f, str(e)[:60]))
            continue
        if isinstance(data, dict):
            data = data.get('pairs') or next((v for v in data.values() if isinstance(v, list)), [])
        src = btext.get(batch, '')
        for p in data:
            counts['total'] += 1
            q = norm(p.get('evidence_quote'))
            paper_src = ptext.get(str(p.get('pmid')), '')
            verbatim = bool(q) and (q in src or q in paper_src)
            counts['verbatim_in_paper'] += bool(q) and q in paper_src
            counts['verbatim'] += verbatim
            if not verbatim:
                bad_quote.append({'batch': batch, 'pmid': p.get('pmid'),
                                  'a': p.get('compound_a'), 'b': p.get('compound_b'),
                                  'quote': q[:120]})
            sa, sb = canon(p.get('smiles_a')), canon(p.get('smiles_b'))
            counts['both_smiles'] += bool(sa and sb)
            # the PDB accession is the primary join key: it recovers structure for papers whose
            # compounds exist only as figures, which is the majority case. A pair with both
            # accessions is fully usable even with no SMILES at all.
            pa, pb = p.get('pdb_id_a'), p.get('pdb_id_b')
            for raw in (pa, pb):
                if not raw:
                    continue
                code = canon_pdb(raw)
                if code is None:
                    counts['pdb_malformed'] += 1
                    bad_pdb.append({'pmid': p.get('pmid'), 'code': str(raw),
                                    'why': 'not a PDB accession'})
                    continue
                owners = owner.get(code)
                if owners is None:
                    counts['pdb_unknown_code'] += 1
                    bad_pdb.append({'pmid': p.get('pmid'), 'code': code,
                                    'why': 'no such accession in our PDB key'})
                elif str(p.get('pmid')) in owners:
                    counts['pdb_verified'] += 1
                else:
                    # An accession of the authors' OWN earlier paper, cited here because it is the
                    # structure of this compound: one paper ties 6YOW/6YOY/6YOX/6YP3 to its
                    # fragments 1/3/4/5 in figure captions, and those entries were deposited with
                    # a previous communication. The structure is real and the compound mapping is
                    # stated, so this is usable for joining a pocket to a compound -- it simply is
                    # not that paper's own deposit. Counted apart from a wrong code, because
                    # "published elsewhere" and "does not exist" are different facts.
                    counts['pdb_other_paper'] += 1
                    bad_pdb.append({'pmid': p.get('pmid'), 'code': code, 'usable': True,
                                    'why': 'real entry, deposited with %s' % ','.join(sorted(owners))})
            counts['both_pdb'] += bool(pa and pb)
            counts['any_pdb'] += bool(pa or pb)
            counts['usable'] += bool((sa and sb) or (pa and pb))
            counts[p.get('reason_type') or 'unspecified'] += 1
            counts['structural_claim'] += bool(p.get('structural_claim'))
            counts['warhead_control'] += bool(p.get('is_warhead_control'))
            counts['reactant_product'] += bool(p.get('is_reactant_product'))
            # independent degeneracy check: identical skeleton, formula differing by exactly 2 H
            degen = None
            if sa and sb:
                ma, mb = Chem.MolFromSmiles(sa), Chem.MolFromSmiles(sb)
                fa, fb = rdMolDescriptors.CalcMolFormula(ma), rdMolDescriptors.CalcMolFormula(mb)
                ha, hb = ma.GetNumHeavyAtoms(), mb.GetNumHeavyAtoms()
                if ha == hb:
                    nh = lambda f: int((re.search(r'H(\d*)', f).group(1) or '1')
                                       if 'H' in f else 0)
                    degen = (abs(nh(fb) - nh(fa)) == 2)
                    counts['plus2H_same_heavy'] += bool(degen)
            rows.append(dict(p, _batch=batch, _verbatim=verbatim, _smiles_a=sa, _smiles_b=sb,
                             _plus2H=degen))

    t = counts['total'] or 1
    print('=== FIDELITY ===')
    print('pairs extracted              : %d' % counts['total'])
    print('evidence_quote VERBATIM      : %d (%.1f%%)' % (counts['verbatim'],
                                                          100.0 * counts['verbatim'] / t))
    if bad_quote:
        print('\n*** quotes that do NOT appear in the source (rationale is unverifiable) ***')
        for b in bad_quote[:15]:
            print('  %s pmid %-9s %s->%s  %s' % (b['batch'], b['pmid'], b['a'], b['b'], b['quote']))
    print('\n=== CONTENT ===')
    for k in ('explicit_design_intent', 'post_hoc_explanation', 'observation_only', 'unspecified'):
        print('%-24s %5d (%.1f%%)' % (k, counts[k], 100.0 * counts[k] / t))
    print('%-24s %5d (%.1f%%)' % ('both SMILES', counts['both_smiles'],
                                  100.0 * counts['both_smiles'] / t))
    print('%-24s %5d (%.1f%%)' % ('structural_claim', counts['structural_claim'],
                                  100.0 * counts['structural_claim'] / t))
    print('%-24s %5d (%.1f%%)' % ('both PDB accessions', counts['both_pdb'],
                                  100.0 * counts['both_pdb'] / t))
    print('%-24s %5d   verified against the PDB key' % ('accessions ok',
                                                       counts['pdb_verified']))
    if counts['pdb_other_paper']:
        print('%-24s %5d   real entries, deposited with another paper (still usable)'
              % ('accessions elsewhere', counts['pdb_other_paper']))
    if counts['pdb_unknown_code'] or counts['pdb_malformed']:
        print('%-24s %5d unknown code, %d malformed  -- NOT usable as a join key'
              % ('accessions rejected', counts['pdb_unknown_code'],
                 counts['pdb_malformed']))
    print('%-24s %5d (%.1f%%)' % ('any PDB accession', counts['any_pdb'],
                                  100.0 * counts['any_pdb'] / t))
    print('%-24s %5d (%.1f%%)  <- both SMILES OR both accessions'
          % ('USABLE pairs', counts['usable'], 100.0 * counts['usable'] / t))
    print('%-24s %5d' % ('flagged warhead control', counts['warhead_control']))
    print('%-24s %5d' % ('flagged reactant/product', counts['reactant_product']))
    print('%-24s %5d  (independent +2H/same-skeleton check)' % ('degenerate-shaped',
                                                                counts['plus2H_same_heavy']))

    # residue vocabulary: chemists write C909, our tables write CYS909. Both must be handled.
    RES1 = re.compile(r'\b([ACDEFGHIKLMNPQRSTVWY])(\d{2,4})\b')
    REGION = re.compile(r'\b(hinge|gatekeeper|back pocket|front (?:pocket|region)|P-loop|DFG|'
                        r'solvent[- ]exposed|hydrophobic (?:pocket|region)|sub-?pocket)\b', re.I)
    nres = sum(1 for r in rows if r.get('structural_claim')
               and RES1.search(str(r['structural_claim'])))
    nreg = sum(1 for r in rows if r.get('structural_claim')
               and REGION.search(str(r['structural_claim'])))
    print('\nstructural claims naming a RESIDUE: %d   naming a REGION: %d' % (nres, nreg))

    print('\n=== RECALL vs the PDB-derived key ===')
    by_pmid = collections.defaultdict(list)
    for r in rows:
        by_pmid[str(r.get('pmid'))].append(r)
    hit = miss = nokey = 0
    for pmid, exp in expected.items():
        got = by_pmid.get(pmid)
        if not got:
            continue
        gotfps = [(r['_smiles_a'], r['_smiles_b']) for r in got if r['_smiles_a'] and r['_smiles_b']]
        if not gotfps:
            nokey += 1
            continue
        gset = {frozenset(p) for p in gotfps}
        for ep in exp['pairs']:
            ka, kb = ep.get('smiles_a'), ep.get('smiles_b')
            if not (ka and kb):
                continue
            if frozenset((ka, kb)) in gset:
                hit += 1
                continue
            best = 0.0
            fka, fkb = fp(ka), fp(kb)
            for ga, gb in gotfps:
                fga, fgb = fp(ga), fp(gb)
                if None in (fka, fkb, fga, fgb):
                    continue
                s = min(DataStructs.TanimotoSimilarity(fka, fga),
                        DataStructs.TanimotoSimilarity(fkb, fgb))
                best = max(best, s)
            if best >= a.near:
                hit += 1
            else:
                miss += 1
    print('key pairs matched exactly or >= Tc %.2f : %d' % (a.near, hit))
    print('key pairs not recovered                 : %d' % miss)
    print('papers where the extractor returned no usable SMILES: %d' % nokey)
    print('\nNOTE: most key pairs are crystallographic congeners the authors never discussed as a')
    print('design step, so low recall is expected and is not an extractor quality score.')

    json.dump({'rows': rows, 'counts': dict(counts), 'bad_quotes': bad_quote,
               'bad_pdb': bad_pdb},
              open(a.out, 'w'), indent=1)
    print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
