#!/usr/bin/env python
"""Can a residue named in a paper be placed on the sequence we actually cofold?

This is the question that decides whether literature pocket intent is usable: the intent
says "a hydrogen bond with Asp295", and our complex context is a boltz cofold of a
specific sequence with a specific numbering. If `seq[294] != 'D'` the intent cannot be
tied to anything in that context, however well it was extracted.

The test is direct and needs no alignment tool: parse (amino acid, index) out of the
paper's own string and check the sequence we use. Two outcomes are both informative --

  DIRECT   seq[n-1] is the stated amino acid. The paper's frame is ours; usable as is.
  OFFSET   it is not, but ONE constant shift k makes every residue in that paper match.
           That is a construct/precursor numbering difference and it is recoverable: store
           the offset with the paper. The Leucettinibs paper is the known case -- it carries
           DYRK1A and CLK1 frames at once, where L244 and Leu241 are the same residue.
  NEITHER  no single shift works. Either the residues are not on this protein at all
           (Thr212 on Tau and Thr286 on cyclin D1 were both recorded as target residues
           in an earlier round) or the paper is about an ortholog we do not hold.

Sequences come from data/w4_pairs/w4_target_seqs.json -- the same store used to build the
cofold yamls, so a DIRECT hit here means the index is directly usable in the contact table.

Usage:
  python scripts/extraction/lit_residue_align.py \
      --intents data/lit_extract/intents --packets data/lit_extract/round4
"""
import argparse
import json
import random
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path

THREE_TO_ONE = {
    'ala': 'A', 'arg': 'R', 'asn': 'N', 'asp': 'D', 'cys': 'C', 'gln': 'Q', 'glu': 'E',
    'gly': 'G', 'his': 'H', 'ile': 'I', 'leu': 'L', 'lys': 'K', 'met': 'M', 'phe': 'F',
    'pro': 'P', 'ser': 'S', 'thr': 'T', 'trp': 'W', 'tyr': 'Y', 'val': 'V',
}
ONE_LETTERS = set(THREE_TO_ONE.values())


FULL_NAMES = {
    'alanine': 'A', 'arginine': 'R', 'asparagine': 'N', 'aspartate': 'D',
    'aspartic acid': 'D', 'cysteine': 'C', 'glutamine': 'Q', 'glutamate': 'E',
    'glutamic acid': 'E', 'glycine': 'G', 'histidine': 'H', 'isoleucine': 'I',
    'leucine': 'L', 'lysine': 'K', 'methionine': 'M', 'phenylalanine': 'F',
    'proline': 'P', 'serine': 'S', 'threonine': 'T', 'tryptophan': 'W',
    'tyrosine': 'Y', 'valine': 'V',
}

# A substitution, not a contact. F427I is the Junin Candid-1 attenuating mutation; it was
# recorded as a pocket residue, and as a residue citation it would be scored for placement
# at index 427 of the wrong amino acid half the time by construction.
MUTATION_RE = re.compile(r'^[A-Za-z]{1,3}[-\s]?\d{1,4}[-\s]?[A-Za-z]{1,3}$')


def parse_residue(s: str):
    """'Asp295' / 'Asp-295' / 'D295' / 'ASP-295' / 'Leucine 241' -> ('D', 295).

    Returns None for anything that is not a single residue citation. Three formats were
    added after the extractors produced them and the first parser silently dropped them:
    one-letter notation (every CLK1 co-crystal residue in the Leucettinibs paper), the
    uppercase hyphenated form (ASN-101, TYR-224 of tubulin), and spelled-out names
    (Leucine 241). A mutation string (F427I) is rejected rather than parsed."""
    t = (s or '').strip().replace('‑', '-')
    low = t.lower()
    m = re.match(r'^([a-z][a-z ]+?)[-\s]+(\d{1,4})$', low)
    if m and m.group(1).strip() in FULL_NAMES:
        return FULL_NAMES[m.group(1).strip()], int(m.group(2))
    m = re.match(r'^([A-Za-z]{3})[-\s]?(\d{1,4})[a-zA-Z]?$', t)
    if m and m.group(1).lower() in THREE_TO_ONE:
        return THREE_TO_ONE[m.group(1).lower()], int(m.group(2))
    if MUTATION_RE.match(t) and not re.match(r'^[A-Za-z]{3}[-\s]?\d+$', t):
        return None
    m = re.match(r'^([A-Za-z])[-\s]?(\d{1,4})$', t)
    if m and m.group(1).upper() in ONE_LETTERS:
        return m.group(1).upper(), int(m.group(2))
    return None


def paper_target(cx, assay_ids):
    """The packet's target, preferring a SINGLE PROTEIN over an organism-level entry.

    Most-common-target alone picked CHEMBL379 (Hepatitis C virus) for the NS5B paper -- an
    ORGANISM target with no protein component and therefore no sequence to place residues
    on, while the same document also has assays against the NS5B protein itself."""
    if not assay_ids:
        return None
    q = ','.join('?' * len(assay_ids))
    rows = cx.execute(
        "SELECT td.chembl_id, td.target_type, COUNT(*) FROM assays a "
        "JOIN target_dictionary td ON td.tid = a.tid "
        f"WHERE a.assay_id IN ({q}) GROUP BY 1, 2 ORDER BY 3 DESC", list(assay_ids)).fetchall()
    if not rows:
        return None
    # Prefer a SINGLE PROTEIN, but only one carrying a real share of the document's
    # assays. Taking the top SINGLE PROTEIN unconditionally handed the P2Y12 and NS5B
    # papers their CYP/hERG counter-screens, which are SINGLE PROTEIN and irrelevant.
    top = rows[0][2]
    prot = [r for r in rows if r[1] == 'SINGLE PROTEIN' and r[2] >= 0.5 * top]
    return (prot or rows)[0][0]


def chembl_sequence(cx, target_chembl_id):
    """The target's protein sequence from ChEMBL itself.

    w4_target_seqs.json holds only the 237 targets of the W4 tranche, so 13 of the first
    14 literature papers had no sequence there -- a coverage gap, not an alignment finding.
    For a multi-component target (a complex) take the longest chain."""
    rows = cx.execute(
        "SELECT cs.sequence FROM target_dictionary td "
        "JOIN target_components tc ON tc.tid = td.tid "
        "JOIN component_sequences cs ON cs.component_id = tc.component_id "
        "WHERE td.chembl_id = ? AND cs.sequence IS NOT NULL", (target_chembl_id,)).fetchall()
    return max((r[0] for r in rows), key=len) if rows else None


def best_offset(residues, seq, span=60):
    """(offset, n_matched) for the shift that places the most residues correctly."""
    best = (0, -1)
    for k in range(-span, span + 1):
        n = 0
        for aa, idx in residues:
            j = idx - 1 + k
            if 0 <= j < len(seq) and seq[j] == aa:
                n += 1
        if n > best[1]:
            best = (k, n)
    return best


def null_placement(residues, seq, span=60, n_perm=30, seed=0):
    """How many residues a shuffle places, under the same offset search.

    MANDATORY before quoting any placement count. The search tries 121 offsets, and a
    residue has a ~1/20 chance of matching at any one of them, so leftovers find *some*
    offset almost surely. Measured on this sample: a per-paper offset places 185/234
    against a null of 46 -- real. Allowing up to 3 frames places 220 against a null of
    **107**, so the extra 35 residues cost 61 chance placements and multi-frame fitting is
    net NEGATIVE. Papers with few residues are pure chance either way (doc_13343: 4
    placed, null 3.7; doc_38494: 2 placed, null 2.0), so an offset is only believable
    with enough residues behind it.

    The amino-acid identities and the index distribution are both kept; only their pairing
    is broken, which is the width-matched version of the question.
    """
    rnd = random.Random(seed)
    aas = [a for a, _ in residues]
    idx = [i for _, i in residues]
    tot1 = tot3 = 0
    for _ in range(n_perm):
        rnd.shuffle(aas)
        sh = list(zip(aas, idx))
        tot1 += best_offset(sh, seq, span)[1]
        tot3 += frame_cover(sh, seq, span)[1]
    return tot1 / n_perm, tot3 / n_perm


def frame_cover(residues, seq, span=60, max_frames=3):
    """Greedily cover the residues with as few constant offsets as possible.

    DIAGNOSTIC ONLY -- see null_placement: this gains 35 residues and 61 chance
    placements, so it must not be used to report coverage. It is kept because the NUMBER
    of frames is informative: k > 1 means the paper mixes numbering frames and its
    residues need a protein plus source structure, not a number.

    One offset per paper is the wrong model. The Leucettinibs paper carries TWO numbering
    frames at once -- DYRK1A, from a homology model on 4AZE, and CLK1, from co-crystal
    8P04, where `L244` and `Leu241` are the same residue -- so no single shift can place
    its residues and a single-offset test scores it NEITHER. Covering with k offsets both
    recovers those residues and MEASURES k, which is the thing worth knowing: k > 1 means
    every residue in that paper has to be stored with its protein and source structure,
    not just a number.

    Returns (frames, n_placed) where frames is [(offset, n_placed_by_this_offset), ...].
    """
    left = list(residues)
    frames = []
    for _ in range(max_frames):
        if not left:
            break
        k, n = best_offset(left, seq, span)
        if n <= 0:
            break
        frames.append((k, n))
        left = [(aa, i) for aa, i in left
                if not (0 <= i - 1 + k < len(seq) and seq[i - 1 + k] == aa)]
    return frames, len(residues) - len(left)


# ---------------------------------------------------------------------------------------
PROTEIN_HINT = {}


def protein_of_record(rec):
    """The protein an extractor tagged this record's residues to, if it did.

    A constant per-paper offset is the WRONG model when a paper mixes frames, and the
    Leucettinibs paper proves it: between DYRK1A (a model built on PDB 4AZE) and CLK1 (the
    experimental co-crystal 8P04), the shift is +3 for the hinge lysine but +18 for the DFG
    aspartate. No single k exists, which is why that paper scored NEITHER with 10 residues
    placed against a null of 5.4 -- the search was looking for something that is not there.

    The extractor now tags `protein`, `residue_frame` and `structure_source` per record, so
    residues can be grouped by the protein they actually belong to and each group aligned
    against that protein's own sequence. Where the tag is absent we fall back to the
    per-paper offset search, which is still right for a single-frame paper.
    """
    for k in ('protein', 'residue_protein'):
        v = rec.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    frame = rec.get('residue_frame')
    if isinstance(frame, str) and frame.strip():
        # 'DYRK1A (human), numbering as in ...' -> 'DYRK1A'
        return re.split(r'[\s(,;]', frame.strip())[0] or None
    return None


def group_residues_by_protein(records):
    """-> {protein_or_None: [(aa, idx), ...]} using the extractors' own tags."""
    out = {}
    for rec in records:
        prot = protein_of_record(rec)
        for rv in rec.get('residues_verbatim') or []:
            p = parse_residue(rv)
            if p:
                out.setdefault(prot, []).append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--intents', required=True)
    ap.add_argument('--packets', required=True)
    ap.add_argument('--seqs', default='data/w4_pairs/w4_target_seqs.json')
    ap.add_argument('--chembl-db', default='data/chembl_db/chembl/36/chembl_36.db')
    ap.add_argument('--all-mentioned', action='store_true',
                    help='test every residue the packet found in the body, not only the '
                         'ones an intent cites -- a much larger sample of the same question')
    ap.add_argument('--json-out')
    a = ap.parse_args()

    seqs = {k: v['seq'] if isinstance(v, dict) else v
            for k, v in json.loads(Path(a.seqs).read_text()).items()}
    cx = sqlite3.connect(a.chembl_db)

    out, verdicts = [], Counter()
    for f in sorted(Path(a.intents).glob('*.json')):
        d = json.loads(f.read_text())
        doc = d.get('paper', {}).get('doc_id')
        pk = Path(a.packets) / f'doc_{doc}.json'
        if not pk.exists():
            pk = Path(a.packets) / f'{f.stem}.json'
        packet = json.loads(pk.read_text()) if pk.exists() else {}

        strings = []
        for it in d.get('intents', []):
            for rv in it.get('residues_verbatim') or []:
                strings.append((it.get('intent_id'), rv))
        if a.all_mentioned:
            for rv in packet.get('residues_mentioned_body') or []:
                strings.append(('body', rv))

        parsed, unparsed = [], []
        for iid, rv in strings:
            p = parse_residue(rv)
            (parsed if p else unparsed).append((iid, rv, p))

        tgt = paper_target(cx, [p['assay_id'] for p in packet.get('pairs', [])])
        seq = seqs.get(tgt)
        seq_src = 'w4' if seq else None
        if not seq and tgt:
            seq = chembl_sequence(cx, tgt)
            seq_src = 'chembl' if seq else None
        res = [p for _, _, p in parsed]

        row = dict(file=f.name, doc=doc, target=tgt, have_seq=bool(seq), seq_src=seq_src,
                   n_strings=len(strings), n_parsed=len(parsed), n_unparsed=len(unparsed),
                   direct=0, offset=0, offset_k=None, neither=0, verdict='no_sequence',
                 frames=[], multi=0, null1=0.0, null3=0.0)
        if seq and res:
            row['direct'] = sum(1 for aa, i in res if 0 <= i - 1 < len(seq) and seq[i - 1] == aa)
            k, n = best_offset(res, seq)
            row['offset'], row['offset_k'] = n, k
            frames, placed = frame_cover(res, seq)
            row['frames'] = frames
            row['multi'] = placed
            row['null1'], row['null3'] = null_placement(res, seq)
            frac_d, frac_o = row['direct'] / len(res), n / len(res)
            row['neither'] = len(res) - max(row['direct'], n)
            # Verdict against the NULL, not against len(res). 'CHANCE' is a real verdict:
            # a 2-residue paper places both at some offset every single time.
            margin = row['null1'] + 2 * max(1.0, row['null1'] ** 0.5)
            if frac_d >= 0.8:
                row['verdict'] = 'DIRECT'
            elif n <= margin:
                row['verdict'] = 'CHANCE'
            elif frac_o >= 0.8:
                row['verdict'] = 'OFFSET'
            elif len(frames) > 1 and placed / len(res) >= 0.8:
                row['verdict'] = 'MIXED_FRAME'
            else:
                row['verdict'] = 'PARTIAL'
        verdicts[row['verdict']] += 1
        row['unparsed'] = [rv for _, rv, _ in unparsed][:8]
        out.append(row)

    hdr = (f"{'file':26} {'target':14} {'seq':4} {'res':>4} {'unp':>4} {'direct':>7} "
           f"{'offset':>7} {'k':>5} {'verdict':9}")
    print(hdr)
    print('-' * len(hdr))
    for r in out:
        print(f"{r['file'][:26]:26} {str(r['target'])[:14]:14} {'y' if r['have_seq'] else '-':4} "
              f"{r['n_parsed']:4d} {r['n_unparsed']:4d} {r['direct']:7d} {r['offset']:7d} "
              f"{str(r['offset_k']):>5} {r['null1']:6.1f} {r['verdict']:12} "
              f"{','.join('%+d:%d' % fr for fr in r['frames'])[:14]:14}")
    print('-' * len(hdr))
    nres = sum(r['n_parsed'] for r in out)
    print(f"{len(out)} papers, {nres} residue citations parsed, "
          f"{sum(r['n_unparsed'] for r in out)} unparseable")
    print(f"  sequence on hand        {sum(1 for r in out if r['have_seq'])}/{len(out)} papers")
    if nres:
        print(f"  placed at stated index  {sum(r['direct'] for r in out)}/{nres}")
        print(f"  placed after one shift  {sum(r['offset'] for r in out)}/{nres}")
        print(f"    vs shuffled null       {sum(r['null1'] for r in out):.0f}/{nres}")
        print(f"  <=3 frames (DIAGNOSTIC)  {sum(r['multi'] for r in out)}/{nres}"
              f"  vs null {sum(r['null3'] for r in out):.0f} -- net negative, do not quote")
        mf = [r for r in out if len(r['frames']) > 1]
        if mf:
            print('  papers needing more than one frame: ' + ', '.join(
                f"{r['file'].replace('doc_','').replace('.json','')} "
                f"({','.join('%+d' % fr[0] for fr in r['frames'])})" for r in mf))
    print('  per-paper verdicts: ' + ', '.join(f'{k} {v}' for k, v in verdicts.most_common()))
    bad = [r['unparsed'] for r in out if r['unparsed']]
    if bad:
        print('  unparseable examples: ' + ', '.join(sum(bad, [])[:14]))

    if a.json_out:
        Path(a.json_out).write_text(json.dumps(out, indent=1))
        print(f'wrote {a.json_out}')


if __name__ == '__main__':
    main()
