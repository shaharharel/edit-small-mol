#!/usr/bin/env python
"""Are the OTHER k-1 molecules good hit-to-lead candidates? Metrics DEFINED BEFORE RUNNING.

WHY THIS FILE EXISTS. Exact-match retrieval answers "did you produce THE held-out analogue".
On this build that is 0/2669 at k=1 (#246), and a bare zero says nothing about whether the
cohort is useful. A medicinal chemist does not need the one crystallographic analogue -- they
need a handful of plausible next compounds. So this scores the WHOLE cohort, not just the hit.

EVERY METRIC HAS A FLOOR, AND THE FLOOR IS THE POINT. Two floors are computed for each:
    COPY      the seed hit itself, scored as if it were the generated molecule. A model that
              echoes its input inherits this. #231/#246 measured 36-70% verbatim copies, so this
              is the live failure mode and not a hypothetical.
    RANDOM    a molecule drawn from another row of the same fold, i.e. a real covalent ligand
              that is simply the WRONG answer for this pocket. This is the "any plausible
              covalent molecule" floor -- it separates "the model knows chemistry" from "the
              model knows THIS target".
A metric where the cohort does not beat BOTH floors is not evidence of candidate quality.

THE METRICS.
 1. nn_true     Tanimoto (ECFP4) of the BEST of k to the true held-out analogue. The near-miss
                measure. 0.0 and 0.9 are both "exact match failed" and mean completely different
                things. Reported as a distribution, not a mean alone.
 2. hit_sim     Tanimoto to the SEED hit, per generated molecule. Hit-to-lead wants a BAND:
                too high is a trivial edit or a copy, too low is a scaffold hop. Pre-registered
                band 0.40-0.70; fraction inside it is reported.
 3. warhead     Does the generated molecule retain a covalent warhead at all, and the SAME
                electrophile class as the hit? Losing the warhead makes it not a covalent lead.
 4. novelty     Absent from the training corpus, AND not a copy of its own hit. #235 showed the
                naive version calls a pure copier 100% novel.
 5. drug_like   QED and heavy-atom drift vs the hit. Not a pass/fail -- a distribution, because
                "lead-like" is a range, and a model that only shrinks molecules will look good
                on QED while being useless.
 6. diversity   Distinct canonical molecules per k, and mean pairwise Tanimoto WITHIN the k.
                A cohort of 10 near-identical strings is a k=1 cohort wearing a k=10 label --
                exactly the failure the --k/--temp refusal in gen_ladder.py guards at generation
                time, checked again here at scoring time.

NOT SCORED HERE, DELIBERATELY: anything claiming covalent FIT, pose, or affinity. No metric on
disk supports such a claim (standing constraint), and a docking score would invite one.
"""
from __future__ import annotations
import os, sys, json, argparse, random, statistics as st
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import AllChem, QED, Descriptors
RDLogger.DisableLog('rdApp.*')

# Electrophile classes, coarse. Same family -> "kept the warhead kind", not just "has one".
WARHEADS = [
    ('acrylamide',      Chem.MolFromSmarts('C=CC(=O)[NX3]')),
    ('vinyl_sulfon',    Chem.MolFromSmarts('C=CS(=O)(=O)')),
    ('chloroacetamide', Chem.MolFromSmarts('ClCC(=O)[NX3]')),
    ('nitrile',         Chem.MolFromSmarts('[CX2]#[NX1]')),
    ('epoxide',         Chem.MolFromSmarts('C1OC1')),
    ('aldehyde',        Chem.MolFromSmarts('[CX3H1](=O)[#6]')),
    ('boronic',         Chem.MolFromSmarts('B(O)O')),
    ('sulfonyl_F',      Chem.MolFromSmarts('S(=O)(=O)F')),
]
BAND = (0.40, 0.70)          # pre-registered hit-similarity band for an analogue


def mol(s):
    return Chem.MolFromSmiles(s) if s else None


def canon(s):
    m = mol(s)
    return Chem.MolToSmiles(m) if m is not None else None


def fp(m):
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)


def tan(a, b):
    if a is None or b is None:
        return None
    return DataStructs.TanimotoSimilarity(fp(a), fp(b))


def wclass(m):
    if m is None:
        return None
    for name, patt in WARHEADS:
        if patt is not None and m.HasSubstructMatch(patt):
            return name
    return 'none'


def score_one(gen_smis, hit, ref, train_set):
    """One row: its k generated molecules against its own hit and its own true analogue."""
    hm, rm = mol(hit), mol(ref)
    gs = [g for g in gen_smis if g]
    ms = [(g, mol(g)) for g in gs]
    ms = [(g, m) for g, m in ms if m is not None]
    if not ms:
        return None
    hit_c = canon(hit)
    out = {}
    out['n_valid'] = len(ms)
    out['n_uniq'] = len({g for g, _ in ms})
    # 1. near-miss to the true analogue: BEST of k
    sims = [tan(m, rm) for _, m in ms]
    sims = [s for s in sims if s is not None]
    out['nn_true'] = max(sims) if sims else None
    # 2. similarity to the seed hit, and the pre-registered band
    hsim = [tan(m, hm) for _, m in ms]
    hsim = [s for s in hsim if s is not None]
    out['hit_sim_mean'] = st.mean(hsim) if hsim else None
    out['in_band'] = (sum(1 for s in hsim if BAND[0] <= s <= BAND[1]) / len(hsim)) if hsim else None
    # 3. warhead retention, same class as the hit
    hw = wclass(hm)
    gw = [wclass(m) for _, m in ms]
    out['has_warhead'] = sum(1 for w in gw if w != 'none') / len(gw)
    out['same_wclass'] = (sum(1 for w in gw if w == hw) / len(gw)) if hw and hw != 'none' else None
    # 4. novelty, copy-excluded
    noncopy = [(g, m) for g, m in ms if g != hit_c]
    out['copy_rate'] = 1.0 - len(noncopy) / len(ms)
    out['novel_noncopy'] = (sum(1 for g, _ in noncopy if g not in train_set) / len(noncopy)) if noncopy else None
    # 5. lead-likeness drift
    if hm is not None:
        out['d_heavy'] = st.mean(m.GetNumHeavyAtoms() - hm.GetNumHeavyAtoms() for _, m in ms)
        try:
            qh = QED.qed(hm)
            out['qed_gen'] = st.mean(QED.qed(m) for _, m in ms)
            out['qed_hit'] = qh
        except Exception:
            pass
    # 6. within-cohort diversity
    if len(ms) > 1:
        ps = [tan(a[1], b[1]) for i, a in enumerate(ms) for b in ms[i + 1:]]
        ps = [x for x in ps if x is not None]
        out['intra_sim'] = st.mean(ps) if ps else None
    return out


# FIXED DENOMINATOR. score_one returns None when NOT ONE of the k generations parses, and the
# first version simply dropped those rows. That makes the denominator depend on k: at k=5, 42 of
# 373 test rows produced nothing parseable and vanished; at k=10 only 26 did. A larger k therefore
# got a more forgiving denominator, and "k=10 beats k=5" would partly be that artifact rather than
# better chemistry. Same defect class as #235 (a failure excluded from its own denominator) and
# #239 (copies excluded from theirs).
#
# A row that produced no usable molecule is a FAILURE of the model on that row, not a row the
# metric does not apply to. It now scores 0 on every RATE metric. Metrics that are undefined
# rather than zero for a non-answer -- d_heavy, qed_gen, intra_sim, and the nn_true DISTRIBUTION
# shape -- keep the parseable-only denominator, and both n are printed so the two can never be
# confused for each other.
ZERO_ON_FAIL = {'nn_true', 'hit_sim_mean', 'in_band', 'has_warhead', 'same_wclass',
                'novel_noncopy'}


def agg(rows, key, n_total=None):
    xs = [r[key] for r in rows if r and r.get(key) is not None]
    if key in ZERO_ON_FAIL and n_total is not None:
        xs = xs + [0.0] * (n_total - len(xs))          # non-answers count as zero
        return (st.mean(xs), len(xs)) if xs else (None, 0)
    return (st.mean(xs), len(xs)) if xs else (None, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gen', required=True, help='gen_ladder .json with records[].gen_smiles_k')
    ap.add_argument('--train', default='data/ladder/rung3_train.jsonl')
    ap.add_argument('--seed', type=int, default=20260922)
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    rng = random.Random(a.seed)

    train_set = set()
    for l in open(a.train):
        d = json.loads(l)
        for k in ('hit', 'analogue'):
            c = canon(d.get(k))
            if c:
                train_set.add(c)

    d = json.load(open(a.gen))
    recs = d['records']
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gen_ladder import ref_smiles

    model, copyf, randf = [], [], []
    pool = [r for r in recs if r.get('input')]
    n_elig = 0
    for i, r in enumerate(recs):
        hit = r.get('input'); ref = ref_smiles(r['ref'])
        if not hit or not ref:
            continue
        n_elig += 1          # eligibility depends on the ROW, never on what the model emitted
        model.append(score_one(r.get('gen_smiles_k') or [r.get('gen_smiles')], hit, ref, train_set))
        # FLOOR 1: the model emits the hit, k times.
        copyf.append(score_one([canon(hit)], hit, ref, train_set))
        # FLOOR 2: a real covalent ligand from ANOTHER row of the same fold -- right chemistry,
        # wrong target. Drawn without replacement from the row's own index to stay reproducible.
        j = (i + 1 + rng.randrange(len(pool) - 1)) % len(pool)
        randf.append(score_one([canon(pool[j]['input'])], hit, ref, train_set))

    keys = ['nn_true', 'hit_sim_mean', 'in_band', 'has_warhead', 'same_wclass',
            'copy_rate', 'novel_noncopy', 'd_heavy', 'qed_gen', 'intra_sim', 'n_uniq']
    print('%-15s %12s %12s %12s' % ('metric', 'MODEL', 'copy floor', 'random floor'))
    n_ans = sum(1 for r in model if r)
    print('eligible rows %d | rows with >=1 parseable generation %d | non-answers %d '
          '(scored as 0 on rate metrics)' % (n_elig, n_ans, n_elig - n_ans))
    res = {'n_eligible': n_elig, 'n_answered': n_ans}
    for k in keys:
        m, nm = agg(model, k, n_elig); c, _ = agg(copyf, k, n_elig); rf, _ = agg(randf, k, n_elig)
        res[k] = {'model': m, 'copy_floor': c, 'random_floor': rf, 'n': nm}
        f = lambda x: ('%12.3f' % x) if x is not None else '%12s' % '-'
        print('%-15s %s %s %s' % (k, f(m), f(c), f(rf)))
    # nn_true distribution -- the near-miss shape, which a mean hides
    xs = sorted(r['nn_true'] for r in model if r and r.get('nn_true') is not None)
    if xs:
        q = lambda p: xs[min(len(xs) - 1, int(p * len(xs)))]
        res['nn_true_dist'] = {'p10': q(.10), 'p50': q(.50), 'p90': q(.90), 'max': xs[-1],
                               'frac_ge_0.40': sum(1 for x in xs if x >= .40) / len(xs),
                               'frac_ge_0.70': sum(1 for x in xs if x >= .70) / len(xs)}
        print('\nnn_true distribution (best-of-k vs TRUE analogue), n=%d' % len(xs))
        print('  p10 %.3f | median %.3f | p90 %.3f | max %.3f | >=0.40 %.1f%% | >=0.70 %.1f%%'
              % (q(.10), q(.50), q(.90), xs[-1],
                 100 * res['nn_true_dist']['frac_ge_0.40'],
                 100 * res['nn_true_dist']['frac_ge_0.70']))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        json.dump(res, open(a.out, 'w'), indent=2)
        print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
