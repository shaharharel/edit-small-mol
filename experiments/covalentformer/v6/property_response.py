#!/usr/bin/env python3
"""Does a PROPERTY-DIRECTED reason actually move that property in the generated cohort?

Tanimoto-to-reference answers "did it land on the molecule the chemists made". It cannot answer
the question that matters for a design tool: if the stated reason is "reduce lipophilicity",
does the cohort generated under that reason actually have a lower cLogP than the input -- and
lower than the cohort generated with NO reason, or with a reason aimed at something else?

So each row is classified by what its oracle reason TARGETS (from the reason text, not from the
assay), and then the SIGNED property change (generated - input) is compared across arms on
exactly those rows. The arms are paired on identical inputs, so the comparison is within-row.

    oracle    the chemists' own reason           -- the instruction we want followed
    rarm      R's generated reason               -- the real pipeline
    mismatch  a reason belonging to another pair  -- should move the property the WRONG way,
                                                     or at least not the right way
    none      no reason                          -- the drift of the model's own preferences

A reason that controls the molecule should show: oracle moves the targeted property in the
stated direction, by more than none, and more than mismatch.
"""
import argparse, json, os, re, statistics as st, collections

from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
RDLogger.DisableLog('rdApp.*')

# what the reason targets -> (property, wanted direction)
TARGETS = [
    ('lipophilicity', re.compile(r'lipophilic|logp|log d|logd|greasy|hydrophobic(?:ity)?', re.I), 'cLogP', -1),
    ('solubility',    re.compile(r'solubilit|aqueous|dissolution', re.I),                        'cLogP', -1),
    ('polarity_up',   re.compile(r'polar(?:ity)?|hydrophilic|hydrogen[- ]bond donor|h-bond donor', re.I), 'TPSA', +1),
    ('basicity',      re.compile(r'basicit|pka|protonat|ionis|ioniz', re.I),                     'basicN', -1),
    ('size_down',     re.compile(r'reduce (?:the )?size|smaller|truncat|trim|less bulky', re.I),  'MW', -1),
    ('size_up',       re.compile(r'extend|elongat|larger|bulkier|fill the pocket|occupy', re.I),  'MW', +1),
    ('rigidity',      re.compile(r'rigid|conformational(?:ly)? (?:restrict|constrain)|lock', re.I), 'RotB', -1),
]
BASIC_N = Chem.MolFromSmarts('[NX3;H2,H1,H0;!$(N[#6]=[O,N,S]);!$(n)]')


def props(s):
    m = Chem.MolFromSmiles(s) if s else None
    if m is None:
        return None
    return {'cLogP': Crippen.MolLogP(m), 'TPSA': rdMolDescriptors.CalcTPSA(m),
            'MW': Descriptors.MolWt(m), 'RotB': rdMolDescriptors.CalcNumRotatableBonds(m),
            'basicN': len(m.GetSubstructMatches(BASIC_N))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens', required=True, help='dir of <arm>.jsonl generation files')
    ap.add_argument('--arms', nargs='+', default=['M_oracle', 'M_rarm', 'M_mismatch', 'M_none'])
    ap.add_argument('--corpus', required=True,
                    help='the pocket corpus: generations carry neither the stated reason nor '
                         'the input SMILES, so both are joined back by `pair`')
    a = ap.parse_args()

    G = {}
    for arm in a.arms:
        p = os.path.join(os.path.expanduser(a.gens), arm + '.jsonl')
        if os.path.exists(p):
            G[arm] = {r['pair']: r for r in (json.loads(l) for l in open(p))}
    src = {}
    for line in open(os.path.expanduser(a.corpus)):
        r = json.loads(line)
        if r.get('pair'):
            src.setdefault(r['pair'], r)
    if 'M_oracle' not in G:
        raise SystemExit('need M_oracle as the row set')
    shared = sorted(set.intersection(*[set(v) for v in G.values()]))
    print('arms: %s | %d paired rows\n' % (', '.join(G), len(shared)))

    buckets = collections.defaultdict(list)
    for p in shared:
        reason = (src.get(p, {}).get('sentence') or '')
        for name, rx, prop, want in TARGETS:
            if rx.search(reason):
                buckets[(name, prop, want)].append(p)

    hdr = '%-14s %-7s %4s' % ('reason targets', 'prop', 'n')
    for arm in G:
        hdr += '%14s' % arm.replace('M_', '')
    print(hdr)
    for (name, prop, want), pairs in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
        if len(pairs) < 8:
            continue
        line = '%-14s %-7s %4d' % (name + (' ↓' if want < 0 else ' ↑'), prop, len(pairs))
        for arm in G:
            d = []
            for p in pairs:
                r = G[arm][p]
                inp = props(src.get(p, {}).get('input_smiles'))
                gen = props(r.get('gen_smiles_canonical') or r.get('gen_smiles'))
                if inp and gen:
                    d.append(gen[prop] - inp[prop])
            line += '%+13.2f' % (st.mean(d) if d else float('nan'))
        print(line)
    print('\nvalues are mean (generated - input) for the targeted property.')
    print('a reason that steers should move it in the arrow direction, and further than `none`.')


if __name__ == '__main__':
    main()
