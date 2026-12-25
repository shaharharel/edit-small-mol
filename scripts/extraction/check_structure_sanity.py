#!/usr/bin/env python
"""Catch upstream structure errors in resolved molecules, using the paper's own series.

WHAT THIS CATCHES AND WHY NOTHING ELSE DOES. The molecule-identity review found exactly one
contradiction in 50 compounds: the paper says compound 110d has an amide linker, and the
structure filed for it has a ketone and a dearomatized indomethacin indole. Pulling the whole
series showed the cause is not our lookup --

    110a  ester   indole AROMATIC        <- correct
    110b  amide   indole AROMATIC        <- correct
    110c  ester   indole DEAROMATIZED    <- drawing error
    110d  ketone  indole DEAROMATIZED    <- drawing error

-- it is a deposition error upstream, in two of four analogues of one series. Our retrieval was
right; the structure was wrong.

That failure is invisible to every other gate we have. A mis-drawn structure parses cleanly,
carries a real potency value, sits at a believable Tanimoto from its analogue and reads as an
ordinary SAR pair. Quote checks cannot see it because the quote is fine. Identity checks cannot
see it because the identity is fine.

THE SIGNAL. A paper's series is the same scaffold with substituents varied, so its members
should agree on how many aromatic rings that scaffold has. A molecule with the SAME total ring
count but FEWER aromatic rings than its siblings is the scaffold drawn saturated -- a drawing
error, not an analogue. Requiring equal total ring count is what keeps a genuine
ring-saturation analogue (which changes the ring count too) from being flagged.

Measured on the 98-paper corpus: 18 of 4,691 molecules (0.38%) over 8 papers, and it recovered
both members of the 110c/110d pair from structure alone, with no reviewer and no paper text.

WHAT IT IS NOT. It needs three or more members to have a series opinion at all, so it is silent
on singletons and pairs, and it will miss a drawing error replicated across a whole series. It
is a cheap floor, not a proof of correctness. Treat a flag as "quarantine and look", not as
"delete": the sibling majority can in principle be the wrong one.

Usage:
  python scripts/extraction/check_structure_sanity.py --resolved <resolved.csv>
  python scripts/extraction/check_structure_sanity.py --resolved <csv> --drop-to clean.csv
"""
import argparse
import collections
import csv
import re
import statistics as st
import sys

from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')
PROSE = re.compile(r'^(?:analogu?e|compound|cpd|cmpd|derivative)s?\s+', re.I)


def ring_profile(smi):
    """-> (aromatic ring count, total ring count) or (None, None) if unparseable."""
    m = Chem.MolFromSmiles(smi or '')
    if m is None:
        return None, None
    ri = m.GetRingInfo()
    na = sum(1 for ring in ri.AtomRings()
             if all(m.GetAtomWithIdx(i).GetIsAromatic() for i in ring))
    return na, ri.NumRings()


def series_key(label):
    """The paper's own series: the leading number of the label ('110d' -> '110')."""
    m = re.match(r'\s*(\d+)', PROSE.sub('', str(label or '')))
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--resolved', required=True)
    ap.add_argument('--min-series', type=int, default=3,
                    help='a series smaller than this has no majority opinion')
    ap.add_argument('--drop-to', help='write the rows whose molecules are NOT flagged')
    a = argparse.Namespace(**vars(ap.parse_args()))

    rows = list(csv.DictReader(open(a.resolved)))
    if not rows:
        sys.exit('no rows')
    mols = {}
    for r in rows:
        for lab, cid, smi in ((r['label_a'], r['mol_a_id'], r['mol_a']),
                              (r['label_b'], r['mol_b_id'], r['mol_b'])):
            mols[(r['doc_id'], lab, cid)] = smi

    ser = collections.defaultdict(list)
    unparseable = 0
    for (doc, lab, cid), smi in mols.items():
        k = series_key(lab)
        ar, tot = ring_profile(smi)
        if ar is None:
            unparseable += 1
            continue
        if k:
            ser[(doc, k)].append((lab, cid, ar, tot))

    flagged, checked = {}, 0
    for (doc, k), v in ser.items():
        if len(v) < a.min_series:
            continue
        checked += 1
        med_ar = st.median([x[2] for x in v])
        med_tot = st.median([x[3] for x in v])
        for lab, cid, ar, tot in v:
            if ar < med_ar and tot == med_tot:
                flagged[cid] = dict(doc=doc, label=lab, series=k, aromatic=ar,
                                    series_aromatic=med_ar, rings=tot)

    print(f'{len(mols):,} distinct molecules, {unparseable} unparseable')
    print(f'{checked} series with >={a.min_series} members carry a majority opinion')
    print(f'{len(flagged)} molecules flagged '
          f'({len(flagged)/max(len(mols),1):.2%}) across '
          f'{len(set(f["doc"] for f in flagged.values()))} papers')
    for cid, f in sorted(flagged.items(), key=lambda x: (x[1]['doc'], x[1]['label']))[:25]:
        print(f'  doc_{f["doc"]:<8} {f["label"]:<12} {cid:<16} '
              f'aromatic {f["aromatic"]} vs series {f["series_aromatic"]:g} '
              f'(rings {f["rings"]})')

    if a.drop_to:
        keep = [r for r in rows
                if r['mol_a_id'] not in flagged and r['mol_b_id'] not in flagged]
        with open(a.drop_to, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(keep)
        print(f'\nwrote {a.drop_to}: {len(keep):,} of {len(rows):,} pair rows '
              f'({len(rows)-len(keep)} dropped for touching a flagged molecule)')


if __name__ == '__main__':
    main()
