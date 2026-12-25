#!/usr/bin/env python
"""Turn the ChEMBL-resolved v6 pairs into triplets for build_pocketpair_literature.py.

This is the hinge between the external labelling round and training. The resolver gave us
74,472 identity-resolved pairs, 30,356 of them with a signed same-assay potency delta; this
script emits them in the shape the existing corpus builder reads, so the v6 arms use the SAME
prompt, the SAME contact table and the SAME code path as the v5.3 arms. A prompt that differed
even in wording would confound the data-version comparison with a formatting change -- which is
the whole question the user asked.

WHAT THE SIX-JUDGE COHORT CHANGED. Every filter below was proposed by chemists reading 300 of
these pairs, and the ones they told us NOT to apply matter more than the ones they did:

  applied, near-zero cost
    * endpoint sanity -- either value >100 uM or <1 pM is not a binding delta (j1,j3,j4,j5)
    * desalt before comparing -- a counterion in one SMILES and not the other makes the diff
      the counterion (j4's doc_11555 is a hydrobromide against a free base)
    * furniture in the quote -- our own Bar-Ilan watermark reached INSIDE reason_verbatim and
      survived two scrub passes (j3 found "R-ILAN UNIV user on 11 November 2026" mid-sentence)
    * size cap -- one 221->319 heavy-atom row would otherwise dominate the encoder (j4)
    * dedup on (reason, input) and split by PAPER -- j3 found doc_13753 three times; without
      this the same rationale sits in train and eval

  NOT applied, unanimously
    * direction consistency. 12-22% of rows have the rationale pointing one way and the delta
      the other, and three judges independently found those rows carry the BEST rationales.
      j5 revised its own proposal to "hold them out as a prediction benchmark" instead.
    * a |delta| floor. 31% of rows are inside the 0.3-log noise band and j1 and j4 both argued
      they are the only rows that penalise over-prediction; j2's single best row was a
      crystallographic H-bond deletion at delta ~ 0. They are labelled `neutral`, never dropped.
    * tanimoto / MCS thresholds. j4: "Tc 0.353 = a 2-atom CN addition; Tc 0.96 = a 98-atom
      extension. Anti-correlated with edit size here." Measured corpus-wide: only 2.3% of rows
      are below Tc 0.4, so the filter removes known-good rows to catch almost nothing.
    * `single_site`. Wrong in both directions -- false on MCS artefacts, symmetry and salts;
      true while hiding a second edit (j4's doc_50279 changes a chain C10->C14 AND reduces an
      amide). 81.8% corpus-wide and not trustworthy either way.
    * `basis_claimed` as a stratifier. ~50-75% of `experimental_structure` labels have no
      structural content in the quote at all (j1,j3,j4,j6), so it cannot carry the pocket case.

THE CAP IS STILL LIVE, and I was wrong about this yesterday. Measured on episodes the v6
rationales look unique (36,176 distinct over 36,187 episodes), so I said cap3 would be a no-op.
Wrong unit: after resolution one rationale covers 2.99 PAIRS on average and up to 58, so cap3
cuts 30,356 -> 19,654. The cap is applied by the downstream builder's --max-per-prompt-reason,
not here, because it must act on the rendered prompt.

    python experiments/covalentformer/build_v6_triplets.py \
        --pairs data/lit_extract/v6_pairs_resolved.csv --intents data/lit_extract/v6_intents \
        --out-dir data/v6_triplets
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import random
import re
import sqlite3

from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog('rdApp.*')

# our own publisher furniture, found INSIDE reason_verbatim by judge_3 and judge_5
FURNITURE = re.compile(r'(BAR[- ]?ILAN|R-ILAN|UNIV user on|Downloaded (via|from)|unauthenticated'
                       r'|ScienceDirect|see front matter|© \d{4}|pubs\.acs\.org'
                       r'|Elsevier Ltd|All rights reserved)', re.I)
NOISE_BAND = 0.3          # log units; assay reproducibility, per judge_3
MAX_HEAVY = 100           # judge_4's cap
HI_nM, LO_nM = 1e5, 1e-3  # 100 uM and 1 pM


def desalt(smi):
    """-> (largest-fragment SMILES, had_salt). A counterion on one side only makes the diff the
    counterion; judge_4 and judge_5 both hit this independently."""
    m = Chem.MolFromSmiles(smi or '')
    if m is None:
        return None, False
    frags = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=False)
    if len(frags) == 1:
        return Chem.MolToSmiles(m), False
    big = max(frags, key=lambda f: f.GetNumHeavyAtoms())
    return Chem.MolToSmiles(big), True


def outcome_label(d):
    return 'improved' if d >= NOISE_BAND else 'worsened' if d <= -NOISE_BAND else 'neutral'


def specificity(reason, before, after):
    """Does the intent name the actual incoming group? judge_2 and judge_5 both said this must be
    a FIELD that routes rows, never a filter -- 36-58% of the corpus is series-level, and a series
    intent is legitimately one-to-many for a generative model."""
    r = (reason or '').lower()
    if not r:
        return 'none'
    named = sum(1 for g in ('methyl', 'chloro', 'fluoro', 'bromo', 'cyano', 'hydroxy', 'methoxy',
                            'amino', 'nitro', 'trifluoromethyl', 'ethyl', 'phenyl', 'pyridine',
                            'carboxamide', 'sulfonamide', 'ester', 'acid', 'amide')
                if g in r)
    positional = bool(re.search(r'\b(position|at C-?\d|ortho|meta|para|N-?\d|C\d\b|R\d\b)', r, re.I))
    if named and positional:
        return 'specific'
    if named or positional:
        return 'partial'
    return 'series'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--intents', required=True)
    ap.add_argument('--chembl-db', default='data/chembl_db/chembl/36/chembl_36.db')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--val-papers', type=int, default=150,
                    help='papers held out ENTIRELY. The old shared benchmark had 33 of its 34 '
                         'papers inside M1v2fix training, with 64.4%% of exact pairs and 83.7%% '
                         'of reference rationales, so no arm was ever scored out of distribution.')
    ap.add_argument('--seed', type=int, default=20261129)
    a = ap.parse_args()

    cx = sqlite3.connect(a.chembl_db)
    ttype, tname = {}, {}
    for cid, tt, nm in cx.execute('SELECT chembl_id, target_type, pref_name FROM target_dictionary'):
        ttype[cid] = tt
        if nm:
            tname[cid] = nm

    epi = {}
    for fn in os.listdir(a.intents):
        if fn.endswith('.json'):
            d = json.loads(open(os.path.join(a.intents, fn)).read())
            for i, e in enumerate(d.get('episodes') or []):
                epi['%s#%d' % (fn[:-5], i)] = e

    st = collections.Counter()
    rows = []
    seen = set()
    for r in csv.DictReader(open(a.pairs)):
        st['read'] += 1
        e = epi.get(r['intent_id'], {})
        reason = ' '.join((e.get('purpose') or '').split())
        if not reason:
            st['drop_no_reason'] += 1
            continue
        quote = e.get('reason_verbatim') or ''
        if FURNITURE.search(quote) or FURNITURE.search(reason):
            st['drop_publisher_furniture'] += 1
            continue
        a_s, a_salt = desalt(r['mol_a'])
        b_s, b_salt = desalt(r['mol_b'])
        if not a_s or not b_s:
            st['drop_unparseable'] += 1
            continue
        if a_s == b_s:
            st['drop_identical_after_desalt'] += 1
            continue
        ma = Chem.MolFromSmiles(a_s)
        if ma.GetNumHeavyAtoms() > MAX_HEAVY:
            st['drop_too_large'] += 1
            continue
        d = None if r['delta'] in ('', 'None') else float(r['delta'])
        if d is not None:
            va, vb = float(r['value_a']), float(r['value_b'])
            if max(va, vb) > HI_nM or min(va, vb) < LO_nM:
                st['drop_endpoint_implausible'] += 1
                continue
        # DEDUP ON THE WHOLE TRIPLET, not on (reason, input). Keying without the analogue
        # collapses a series rationale covering ten analogues of one input into a single row and
        # cut 30,356 delta pairs to 16,307 on the first run -- destroying precisely the
        # one-to-many structure judge_2 and judge_5 said to keep as a routable FIELD. What
        # judge_3 actually reported was exact duplicate rows (doc_13753 appearing three times).
        # Multiplicity is handled downstream by the tunable cap, deliberately.
        key = (reason[:160], a_s, b_s)
        if key in seen:
            st['drop_exact_duplicate_triplet'] += 1
            continue
        seen.add(key)
        tgt = r['target_chembl_id']
        rows.append({
            'doc_id': r['doc_id'],
            'intent_id': r['intent_id'],
            # the downstream builder composes `pair` as doc::label_a->label_b for provenance
            'label_a': r['label_a'],
            'label_b': r['label_b'],
            'input_smiles': a_s,
            'analogue_smiles': b_s,
            'input_chembl_id': r['mol_a_id'],
            'analogue_chembl_id': r['mol_b_id'],
            'reason': reason,
            'reason_verbatim': quote,
            'target_chembl_id': tgt,
            'target_type': ttype.get(tgt, '?'),
            'target_name': tname.get(tgt, tgt),
            'assay_id': r['assay_id'],
            'std_type': r['std_type'],
            'delta': d,
            'potency_gain_log': d,
            'outcome': None if d is None else outcome_label(d),
            'specificity': specificity(reason, a_s, b_s),
            'intent_class': r['intent_type'],
            'had_salt': bool(a_salt or b_salt),
            'source': 'lit_v6',
        })
        st['kept'] += 1

    # PAPER-LEVEL HOLDOUT, chosen before any arm is built so every arm shares one eval set.
    papers = sorted({x['doc_id'] for x in rows})
    rnd = random.Random(a.seed)
    rnd.shuffle(papers)
    val = set(papers[:a.val_papers])
    for x in rows:
        x['split'] = 'val' if x['doc_id'] in val else 'train'

    # A PAPER SPLIT IS NOT ENOUGH. qa_v6_corpus.py caught 24 exact (input, analogue) pairs and one
    # rationale present on BOTH sides: the same compound pair is studied in two different papers,
    # and a generic sentence recurs. Splitting by paper cannot see either. An exact pair either
    # side of the split means the model has literally seen the answer -- the defect that made the
    # old shared benchmark unreadable -- so the colliding rows are dropped from VAL, never from
    # train, keeping the training set maximal and the eval honest.
    tr_pairs = {(x['input_smiles'], x['analogue_smiles']) for x in rows if x['split'] == 'train'}
    tr_reasons = {x['reason'][:160] for x in rows if x['split'] == 'train'}
    dropped = 0
    for x in rows:
        if x['split'] != 'val':
            continue
        if (x['input_smiles'], x['analogue_smiles']) in tr_pairs or x['reason'][:160] in tr_reasons:
            x['split'] = 'excluded_val_leak'
            dropped += 1
    st['val_rows_dropped_for_leak'] = dropped

    os.makedirs(a.out_dir, exist_ok=True)

    def dump(name, sel):
        p = os.path.join(a.out_dir, name + '.jsonl')
        n = nd = 0
        with open(p, 'w') as fh:
            for x in rows:
                if x['split'] == 'excluded_val_leak' or not sel(x):
                    continue
                fh.write(json.dumps(x) + '\n')
                n += 1
                nd += x['split'] == 'val'
            return name, n, nd

    # THE ARMS. Each is a row SELECTION over one shared pool; the cap and the prompt rendering
    # happen downstream so that nothing but the row set differs between them.
    has_d = lambda x: x['delta'] is not None
    variants = [
        ('v6_all', lambda x: True),                                  # incl. no-delta: molecules
        ('v6_delta', has_d),                                         # arm 3: raw, uncapped
        ('v6_improved', lambda x: x['outcome'] == 'improved'),       # arm 7
        ('v6_noworse', lambda x: x['outcome'] in ('improved', 'neutral')),   # arm 6
        ('v6_worsened_benchmark', lambda x: x['outcome'] == 'worsened'),     # held out, not SFT
    ]
    out = [dump(n, s) for n, s in variants]

    json.dump({'val_papers': sorted(val), 'n_val_papers': len(val),
               'seed': a.seed, 'counts': dict(st)},
              open(os.path.join(a.out_dir, 'SPLIT.json'), 'w'), indent=1)

    print('rows read %d, kept %d' % (st['read'], st['kept']))
    for k, v in st.most_common():
        if k.startswith('drop'):
            print('  %-32s %6d' % (k, v))
    print('\nheld-out papers: %d of %d' % (len(val), len(papers)))
    print('%-24s %8s %8s' % ('variant', 'rows', 'val rows'))
    for n, c, nd in out:
        print('%-24s %8d %8d' % (n, c, nd))
    print('\nspecificity: %s' % collections.Counter(x['specificity'] for x in rows).most_common())
    print('outcome    : %s' % collections.Counter(x['outcome'] for x in rows).most_common())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
