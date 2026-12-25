#!/usr/bin/env python
"""Cut the resolved v6 pairs into disjoint judging packets, one per expert.

WHAT THE JUDGES ARE FOR. Every quality number on this corpus so far is automatic: 100% of pairs
carry a rationale because an episode cannot exist without one, 100% of quotes are verbatim because
the checker enforces it, and 95.4% of names agree with ChEMBL because a parser said so. None of
that asks whether the rationale is a MEDICINAL-CHEMISTRY REASON, whether it describes THE CHANGE
THESE TWO MOLECULES ACTUALLY MAKE, or whether a structural claim has any structure behind it. The
cohort round on the earlier corpus is the warning: `would_make` scored 0.61 while "explanation
sound" scored 0.08 on the same candidates, so an automatic pass rate tells us almost nothing about
the thing we want to train on.

WHAT EACH PACKET CARRIES. The judge needs to see the change, not infer it, so every record ships
the computed structural difference alongside the prose: Tanimoto, heavy-atom delta, an MCS-based
before/after fragment pair, and whether the edit is single-site. A judge given only SMILES strings
grades the prose; a judge given the diff can say whether the prose and the diff are about the same
edit, which is the second axis the user asked for.

SAMPLES ARE DISJOINT AND STRATIFIED THE SAME WAY, so between-judge spread measures judge
disagreement rather than sample composition. Strata: `basis` (sar_only / model /
experimental_structure), `intent_class`, |delta| band, and whether a cofolded pocket exists for the
input. experimental_structure is 4.8% of the corpus and is the stratum the pocket-conditioning
claim rests on, so it is deliberately over-sampled -- each packet's prevalence numbers are
therefore PER-STRATUM and must not be read as corpus-wide rates without reweighting (the weights
are written into each packet).

    python experiments/covalentformer/build_v6_judge_packets.py \
        --pairs data/lit_extract/v6_pairs_resolved.csv --intents data/lit_extract/v6_intents \
        --have /tmp/pose_keys.txt --n-judges 6 --per-judge 50 --out-dir data/v6_judge
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
from collections import Counter, defaultdict

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFMCS, rdMolDescriptors

RDLogger.DisableLog('rdApp.*')


def diff_of(sa, sb):
    """-> dict describing the edit, or None. The judge must SEE the change, not infer it.

    AN MCS-LEFTOVER DIFF CANNOT EXPRESS A POSITIONAL CHANGE, and 8.3% of the first judging round
    hit exactly that: `changed_from == changed_to`, often `[H] -> [H]`. judge_5 caught it in its
    sample before I measured it. 20 of those 25 pairs have the SAME MOLECULAR FORMULA -- they are
    regiochemical or stereochemical moves, where the leftover fragments are identical by
    construction and only the attachment differs. Relaxing the MCS ring constraints repairs 1 of
    25, so this is not a tuning problem; the descriptor is the wrong shape for the edit.

    So the fragment pair is reported WITH a verdict on whether it means anything
    (`diff_expressible`), plus `same_formula` and `stereo_only`. Any intent-vs-diff filter must
    read `diff_expressible` first, or it will silently judge prose against an empty diff.
    """
    ma, mb = Chem.MolFromSmiles(sa or ''), Chem.MolFromSmiles(sb or '')
    if ma is None or mb is None:
        return None
    fa = rdMolDescriptors.GetMorganFingerprintAsBitVect(ma, 2, 2048)
    fb = rdMolDescriptors.GetMorganFingerprintAsBitVect(mb, 2, 2048)
    out = {'tanimoto': round(DataStructs.TanimotoSimilarity(fa, fb), 3),
           'heavy_atoms': [ma.GetNumHeavyAtoms(), mb.GetNumHeavyAtoms()]}
    out['same_formula'] = (rdMolDescriptors.CalcMolFormula(ma)
                           == rdMolDescriptors.CalcMolFormula(mb))
    # stereo-only pairs are invisible to a graph diff; site_of_change was stereo-blind for the
    # same reason (see site_of_change_is_stereo_blind), so name it rather than emit an empty edit
    flat = (Chem.MolToSmiles(ma, isomericSmiles=False)
            == Chem.MolToSmiles(mb, isomericSmiles=False))
    out['stereo_only'] = bool(flat and Chem.MolToSmiles(ma) != Chem.MolToSmiles(mb))
    try:
        # ringMatchesRingOnly keeps an MCS from mapping a ring atom onto a chain atom, which is
        # what turns a ring-replacement into a nonsense one-atom "edit".
        res = rdFMCS.FindMCS([ma, mb], timeout=5, ringMatchesRingOnly=True,
                             completeRingsOnly=True)
        if res and res.numAtoms:
            core = Chem.MolFromSmarts(res.smartsString)
            out['mcs_atoms'] = res.numAtoms
            frags = []
            for m in (ma, mb):
                hit = m.GetSubstructMatch(core)
                rest = [a.GetIdx() for a in m.GetAtoms() if a.GetIdx() not in set(hit)]
                frags.append(Chem.MolFragmentToSmiles(m, rest) if rest else '[H]')
            out['changed_from'], out['changed_to'] = frags[0], frags[1]
            # a single-site edit leaves one contiguous fragment on each side. BEWARE: judge_2
            # found three different artefacts behind a false `single_site` -- an MCS that kept
            # OMe and added three F, the symmetry of a disulfide dimer, and sodium salts on both
            # sides. Do not filter on this flag alone.
            out['single_site'] = all(len(f.split('.')) == 1 for f in frags)
            out['diff_expressible'] = (frags[0] != frags[1]
                                       and not (frags[0] == '[H]' and frags[1] == '[H]'))
    except Exception:
        pass
    out.setdefault('diff_expressible', False)
    return out


def band(d):
    a = abs(d)
    return '<0.3' if a < 0.3 else '0.3-1' if a < 1 else '1-2' if a < 2 else '>=2'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--intents', required=True)
    ap.add_argument('--have')
    ap.add_argument('--n-judges', type=int, default=6)
    ap.add_argument('--per-judge', type=int, default=50)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()

    have = set(open(a.have).read().split()) if a.have and os.path.exists(a.have) else set()

    # episode index -> the fields the resolver does not carry into the CSV
    epi = {}
    for fn in os.listdir(a.intents):
        if not fn.endswith('.json'):
            continue
        d = json.load(open(os.path.join(a.intents, fn)))
        for i, e in enumerate(d.get('episodes') or []):
            epi['%s#%d' % (fn[:-5], i)] = e

    rows = []
    for r in csv.DictReader(open(a.pairs)):
        if r['delta'] in ('', 'None'):
            continue
        d = float(r['delta'])
        if d == 0:
            continue
        e = epi.get(r['intent_id'], {})
        rows.append((r, d, e))

    strata = defaultdict(list)
    for r, d, e in rows:
        pk = ('%s__%s' % (r['mol_a_id'], r['target_chembl_id'])) in have
        strata[(e.get('basis') or '?', r['intent_type'] or '?', band(d), pk)].append((r, d, e))

    # over-sample the thin, decision-critical strata: experimental_structure, and pairs that
    # already have a pocket (the only ones a pocket-conditioned model can train on today)
    def weight(key):
        basis, _ic, _b, pk = key
        w = 1.0
        if basis == 'experimental_structure':
            w *= 4
        if pk:
            w *= 2
        return w

    rnd = random.Random(a.seed)
    pool = []
    for k, v in strata.items():
        rnd.shuffle(v)
        take = max(1, int(round(len(v) ** 0.5 * weight(k))))
        pool += [(k, x) for x in v[:take]]
    rnd.shuffle(pool)

    need = a.n_judges * a.per_judge
    if len(pool) < need:                      # top up from the largest strata, still disjoint
        seen = {id(x[1]) for x in pool}
        extra = [(k, x) for k, v in strata.items() for x in v if id(x) not in seen]
        rnd.shuffle(extra)
        pool += extra[:need - len(pool)]
    pool = pool[:need]

    os.makedirs(a.out_dir, exist_ok=True)
    nstrat = Counter(k for k, _ in pool)
    corpus = Counter()
    for r, d, e in rows:
        pk = ('%s__%s' % (r['mol_a_id'], r['target_chembl_id'])) in have
        corpus[(e.get('basis') or '?', r['intent_type'] or '?', band(d), pk)] += 1

    for j in range(a.n_judges):
        recs = []
        for k, (r, d, e) in pool[j * a.per_judge:(j + 1) * a.per_judge]:
            pk = ('%s__%s' % (r['mol_a_id'], r['target_chembl_id'])) in have
            recs.append({
                'id': r['intent_id'] + '|' + r['label_a'] + '>' + r['label_b'],
                'paper_doc_id': r['doc_id'],
                'target_chembl_id': r['target_chembl_id'],
                'label_before': r['label_a'], 'label_after': r['label_b'],
                'smiles_before': r['mol_a'], 'smiles_after': r['mol_b'],
                'structural_change': diff_of(r['mol_a'], r['mol_b']),
                'assay_id': r['assay_id'], 'endpoint': r['std_type'],
                'value_before_nM': r['value_a'], 'value_after_nM': r['value_b'],
                'delta_log10_improvement': d,
                'design_rationale': e.get('purpose'),
                'reason_verbatim': e.get('reason_verbatim'),
                'outcome_as_reported': e.get('outcome'),
                'basis_claimed': e.get('basis'),
                'intent_class': r['intent_type'],
                'input_has_cofolded_pocket': pk,
                'stratum': '|'.join(map(str, k)),
                'stratum_corpus_count': corpus[k],
            })
        json.dump({'judge': 'judge_%d' % (j + 1), 'n': len(recs),
                   'note': 'Samples are STRATIFIED, not random: experimental_structure and '
                           'pocket-bearing rows are over-sampled 4x and 2x. Report rates per '
                           'stratum; stratum_corpus_count gives the corpus weight.',
                   'records': recs},
                  open(os.path.join(a.out_dir, 'judge_%d.json' % (j + 1)), 'w'), indent=1)

    print('delta pairs available : %d' % len(rows))
    print('strata                : %d' % len(strata))
    print('packets               : %d x %d -> %s' % (a.n_judges, a.per_judge, a.out_dir))
    print('basis mix in packets  : %s'
          % Counter(k[0] for k, _ in pool).most_common())
    print('pocket-bearing rows   : %d of %d' % (sum(1 for k, _ in pool if k[3]), len(pool)))
    print('corpus basis mix      : %s' % Counter(k[0] for k in corpus.elements()).most_common())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
