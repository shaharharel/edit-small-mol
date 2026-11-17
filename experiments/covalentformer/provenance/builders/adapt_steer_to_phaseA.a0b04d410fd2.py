"""Convert a steer_pairs.csv into the CSV shape train_phaseA.py already reads, for FOUR arms.

WHY AN ADAPTER AND NOT A NEW TRAINER. train_phaseA.PhaseA already supports mode='geom', which
prepends one MLP-over-scalars row to the cross-attention memory -- structurally identical to what
steering needs. RoleData already reads anchor/target from a CSV. So the whole experiment is a column
rename plus a conditioning value. Writing a second trainer would fork the architecture, and a forked
architecture is how `cond_repeat` silently evaluated a k=8 model as k=1.

THE ONE ARCHITECTURAL LANDMINE, AND HOW THIS AVOIDS IT. geom's head is nn.Linear(2, 64) and reads
(d, cos_theta). Our conditioning is ONE scalar. Widening that Linear would be exactly the silent
switch that bug class is made of: a checkpoint trained at width 1 loads cleanly into a width-2 model
and scores wrong. So the scalar goes in slot 0 and slot 1 is held at a constant 0.0. NO code in
train_phaseA changes, every checkpoint stays shape-compatible, and the arms differ ONLY in the value
of slot 0. That also makes the arms exactly comparable -- same parameter count, same init path.

THE FOUR ARMS, and why the third is the one that decides the project:

  none        no conditioning. The control.
  extent      delta(ensemble extent). The channel we built the dataset for.
  topodiam    delta(topological diameter) -- ONE INTEGER, longest shortest-path in bonds, NO
              conformer anywhere. THIS IS THE ARM THAT MATTERS, and the defensible claim is about
              INVARIANCE, not about a margin.

              MEASURED ACROSS EVERY CONSTRUCTION TWO INDEPENDENT AUDITORS RAN on the 798-pair
              steer_smoke2 set -- varying split rule (parent-scaffold / union-find over parent+
              variant scaffolds / random), estimator (pooled-OOF / mean-per-fold), lambda selection
              (one inner fold / full inner grouped CV), standardisation (on / off) and fingerprint
              parameterisation (binary 4096 r=2 / 2048 / r=3 / count-based):

                ONE INTEGER  +0.4271, +0.4272, +0.4276   <- INVARIANT to all of the above
                ECFP4        +0.2362 .. +0.4869          <- spans 0.25 R2 depending on the harness

              CORRECTED A FOURTH TIME, AND THIS ONE REVERSES THE ORDERING. "ECFP4 lands at or
              below the integer under every standardised construction" was measured on the
              798-pair smoke2 set and IS FALSE AT SCALE. On steer_k8 (8,957 rows, 828 components,
              component-disjoint GroupKFold with matched inner CV) ECFP4 gets +0.5374 against the
              integer's +0.4242 -- a +0.1133 WIN for the fingerprint, independently reproduced by a
              second auditor at +0.5092 vs +0.4105 (+0.0987).
              WHAT ACTUALLY SURVIVES, and it is the part that was always the point: THE INTEGER IS
              INVARIANT. +0.4272 at n=798 and +0.4242 at n=8,957 -- unchanged across an 11x change
              in dataset size and a different dataset, on top of the +0.4271/+0.4276/+0.4282 from
              three other constructions. ECFP4 moves +0.15 to +0.23 over the same change. The
              earlier "tie" was ECFP4 being DATA-STARVED at 798 rows, not equivalent: 4096 columns
              cannot be fitted on 798 rows and can be on 8,957. So "ECFP4's score is mostly a
              property of the fitting harness" stands, and SAMPLE SIZE was the piece of the harness
              I had not varied.
              THIS DOES NOT WEAKEN THE topodiam ARM -- IT SHARPENS IT. Predicting extent_delta and
              being a steerable channel are different questions. ECFP4 predicts extent_delta better
              than the integer does, yet conditioning the MODEL on the integer steers 3.4-5.2x
              better than conditioning it on extent itself (GAP_neg +0.0146/+0.0160 vs
              +0.0043/+0.0031, two seeds). So the integer's advantage is NOT that it is a better
              proxy for extent. A low-entropy discrete channel is easier to learn to obey than a
              noisy continuous one, which is a claim about learnability, not about chemistry.

              QUOTE NO SINGLE MARGIN FROM THIS COMPARISON. Three successive versions of this
              docstring did exactly that and all three are withdrawn:
                v1  "ECFP4 adds +0.0055 over the integer" (0.4048 vs 0.3993) -- neither number has
                    ANY producer in the repo; they appear only at the claim sites themselves.
                v2  "indistinguishable, -0.0127 +- 0.0722, t=-0.50" -- mine. I predicted my own
                    split leaked and that tightening it would flip the sign; it did NOT, it widened
                    ECFP4's lead, so that hypothesis is refuted and not the explanation.
                v3  "the integer beats ECFP4 by +0.118" -- also mine, and the reason it is wrong is
                    the point of this whole block: it is one ECFP4 draw out of a 0.25-wide range.
              The margin moved under every knob we turned while the integer never did. That is the
              result; a difference of two numbers, one of which is harness-dependent, is not.

              WHAT THE ARM RESTS ON IS UNAFFECTED BY ALL OF IT: ~0.43 of delta_extent is recovered
              by one topological integer with no conformer anywhere, so the 30-conformer MMFF
              pipeline must beat a free integer to justify its cost.
              If a model conditioned on this integer steers
              as well as one conditioned on delta_extent, then the 30-conformer MMFF pipeline -- the
              reason the dataset takes hours to build -- buys nothing, and we should drop it.
              Omitting this arm would let any steering result be attributed to 3D shape when
              topology explains it. Six prior geometry channels in this project died exactly there.
  resid       delta_extent minus its best 2D-descriptor fit, i.e. the ~0.295 of variance that is
              both reliable (pair-delta ICC 0.8888) and NOT 2D-predictable (0.5933). If steering
              survives here it is genuinely conformational; if it vanishes, `extent` was topology
              wearing a conformer costume.

CONTINUOUS, NOT THREE-CLASS. extent_dir flips on 27.7% of rows under a master-seed redraw at a 0.5 A
deadband, and widening to 0.9 A makes "same" 63% of rows so a constant predictor scores 63%. Both
ends of that trade are bad. extent_delta itself is the reliable quantity, so the arms condition on
it directly and the discretisation is dropped.

THE 2D FIT IS FITTED ON TRAIN ROWS ONLY. Fitting the residual on all rows would leak held-out
information into the training conditioning -- the same class of error as selecting lambda on the
evaluation split, which cost 0.60 R2 of self-deception earlier in this project.
"""
from __future__ import annotations
import os, sys, json, argparse
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdmolops
from sklearn.linear_model import Ridge

RDLogger.DisableLog('rdApp.*')
ARMS = ('none', 'extent', 'topodiam', 'resid')


def descriptors(smi, _cache={}):
    """6 conformer-free descriptors. topological diameter FIRST -- it is the baseline arm's value."""
    if smi in _cache:
        return _cache[smi]
    m = Chem.MolFromSmiles(smi)
    if m is None:
        _cache[smi] = None
        return None
    dm = rdmolops.GetDistanceMatrix(m)
    v = np.array([dm.max(), m.GetNumHeavyAtoms(), Descriptors.MolWt(m),
                  Descriptors.NumRotatableBonds(m), Descriptors.RingCount(m),
                  Descriptors.TPSA(m)], dtype=float)
    _cache[smi] = v
    return v


def _canon(smi, _c={}):
    """RDKit-canonical SMILES, or the input unchanged if it will not parse.

    WHY THIS EXISTS -- it is the difference between four training arms and four instant exits.
    train_phaseA refuses to start if more than 2% of anchors are non-canonical. The `parent` column
    is 24.0% non-canonical (89 of 371 unique on the smoke set) because parents come from the
    paper/reproducibility planar_2d pool and were never canonicalised, while `variant` is 0.0%
    because CReM emits canonical output. 24% against a 2% bar is 12x over: main() returns 2, no
    checkpoint, no history. VERIFIED by running the real trainer -- it FATALs before step 0, and
    canonicalising makes the identical launch run clean to EPOCH 0 train 0.4222 / valid 0.3203.
    The difference is pure atom ordering (...Nc4ncn(C(C)C)c4 vs ...Nc4cn(C(C)C)cn4), same molecule,
    so this costs 0 rows and creates 0 new duplicate pairs.

    SCOPE LIMIT THIS DOES NOT FIX, recorded rather than papered over: build_steer_pairs' union-find
    component split runs over RAW STRINGS. A molecule spelled non-canonically as a PARENT and
    canonically as a VARIANT is TWO nodes to union-find, so the "a molecule is on one side whatever
    role it plays" guarantee does not hold for it, and G6's cross-role check compares raw strings
    too and cannot see the case. On the smoke set the intersection is empty, but that is n=2 luck.
    At 30k, with ~7% of variants also in the parent pool, roughly 24% of dual-role molecules would
    be invisible to the split rule. Canonicalising must move INTO build_steer_pairs before the next
    build; it is not done here because that file is mid-run and the edit would be behavioural.
    """
    if smi not in _c:
        m = Chem.MolFromSmiles(smi)
        _c[smi] = Chem.MolToSmiles(m) if m is not None else smi
    return _c[smi]


def build(src, outdir, seed=20260915):
    d = pd.read_csv(src)
    need = {'parent', 'variant', 'extent_delta', 'split'}
    missing = need - set(d.columns)
    if missing:
        raise SystemExit('FATAL: %s lacks columns %s' % (src, sorted(missing)))
    d = d[d.extent_delta.notna()].reset_index(drop=True)
    _nc_before = float(np.mean([_canon(x) != x for x in d.parent]))
    d['parent'] = [_canon(x) for x in d.parent]
    d['variant'] = [_canon(x) for x in d.variant]
    _n0 = len(d); d = d.drop_duplicates(subset=['parent', 'variant']).reset_index(drop=True)
    print('  canonicalised: %.1f%% of parents were non-canonical; %d duplicate pairs created by '
          'canonicalisation (expected 0)' % (100 * _nc_before, _n0 - len(d)))

    D = []
    for p, v in zip(d.parent, d.variant):
        a, b = descriptors(p), descriptors(v)
        D.append(None if (a is None or b is None) else b - a)
    ok = np.array([x is not None for x in D])
    d = d[ok].reset_index(drop=True)
    D = np.array([x for x in D if x is not None])
    y = d.extent_delta.values.astype(float)

    _labels = set(d.split.unique())
    if not _labels <= {'train', 'valid'}:
        raise SystemExit('FATAL: split column has labels %s; `va = ~tr` would silently route '
                         'everything not exactly "train" into valid.' % sorted(_labels))
    tr = (d.split == 'train').values
    if tr.sum() < 50:
        raise SystemExit('FATAL: only %d train rows' % tr.sum())

    # 2D fit on TRAIN ONLY -- lambda by a train-internal split, never touching valid.
    rng = np.random.default_rng(seed)
    idx = np.where(tr)[0]; rng.shuffle(idx)
    cut = int(0.8 * len(idx)); fit_i, in_i = idx[:cut], idx[cut:]
    best, bl = -9e9, 1.0
    for lam in [0.1, 1, 10, 100, 1000]:
        r = Ridge(alpha=lam).fit(D[fit_i], y[fit_i]); p = r.predict(D[in_i])
        s = -((y[in_i] - p) ** 2).mean()
        if s > best:
            best, bl = s, lam
    fit2d = Ridge(alpha=bl).fit(D[tr], y[tr])
    pred2d = fit2d.predict(D)
    resid = y - pred2d
    r2_tr = 1 - ((y[tr] - pred2d[tr]) ** 2).sum() / ((y[tr] - y[tr].mean()) ** 2).sum()
    va = ~tr
    r2_va = (1 - ((y[va] - pred2d[va]) ** 2).sum() / ((y[va] - y[va].mean()) ** 2).sum()
             if va.sum() > 5 else float('nan'))

    os.makedirs(outdir, exist_ok=True)
    cond = dict(none=np.zeros(len(d)), extent=y, topodiam=D[:, 0], resid=resid)
    report = {}
    for arm in ARMS:
        c = cond[arm]
        for part, mask in (('train', tr), ('valid', va)):
            out = pd.DataFrame(dict(anchor=d.parent[mask].values,
                                    target=d.variant[mask].values,
                                    d=c[mask],          # slot 0 carries the conditioning value
                                    cos_theta=0.0,      # slot 1 pinned: NO architecture change
                                    role='EDIT_SCAFFOLD'))
            # CARRY THE CLUSTER ID. score_steer_arms bootstraps GAP_neg over INDEPENDENT units, and
            # the true unit is the union-find component from build_steer_pairs -- two parents joined
            # by a shared variant are ONE cluster, not two. Without this column the scorer falls
            # back to `anchor`, which is an approximation that cannot be verified from the arm CSV.
            # Demonstrated cost of getting the unit wrong: on 811 rows in 121 clusters with a TRUE
            # effect of zero, a row-level CI EXCLUDES zero while the clustered one covers it.
            # RoleData reads with csv.DictReader and addresses columns BY NAME, so an extra column
            # is inert to the trainer -- verified against train_phaseA.RoleData.__getitem__.
            if '_comp' in d.columns:
                out['_comp'] = d._comp[mask].values
            out.to_csv(os.path.join(outdir, '%s_%s.csv' % (arm, part)), index=False)
        # PER-SPLIT, not pooled. The pooled version hid a real conditioning shift between what the
        # model trains on and what it is scored on -- measured on smoke, extent train mean -0.019
        # vs valid -0.162, an 8.5x difference, structurally invisible in the artifact.
        report[arm] = dict(
            pooled=dict(mean=float(np.mean(c)), sd=float(np.std(c)),
                        min=float(np.min(c)), max=float(np.max(c))),
            train=dict(mean=float(np.mean(c[tr])), sd=float(np.std(c[tr]))),
            valid=dict(mean=float(np.mean(c[va])), sd=float(np.std(c[va]))))
        print('  %-9s n_tr=%-6d n_va=%-5d  cond mean %+.4f sd %.4f  range [%+.3f, %+.3f]'
              % (arm, tr.sum(), va.sum(), np.mean(c), np.std(c), np.min(c), np.max(c)))

    stamp = dict(source=os.path.abspath(src), seed=seed, arms=list(ARMS),
                 n_rows=int(len(d)), n_train=int(tr.sum()), n_valid=int(va.sum()),
                 two_d_fit=dict(lam=bl, r2_train=float(r2_tr), r2_valid=float(r2_va),
                                features=['topo_diameter', 'heavy', 'MolWt', 'rotB', 'rings', 'TPSA'],
                                fitted_on='train rows only'),
                 cond_slot='d (slot 0); cos_theta pinned to 0.0 so nn.Linear(2,64) is unchanged',
                 conditioning=report,
                 measured_on_THIS_dataset=dict(
                     two_d_r2_train=float(r2_tr), two_d_r2_valid=float(r2_va),
                     note='computed here, from these rows'),
                 INHERITED_not_remeasured=dict(
                     claim=('delta-topological-diameter predicts extent_delta at R2 ~+0.427, and '
                            'that value is INVARIANT across every construction two independent '
                            'auditors ran: +0.4271/+0.4272/+0.4276 over 3 split rules, 2 '
                            'estimators and 2 lambda regimes. ECFP4 on the SAME data spans '
                            '+0.2362 to +0.4869 depending on the harness, and lands AT OR BELOW '
                            'the integer under every properly standardised construction -- '
                            'closest is count-based Morgan at +0.4236, a tie. '
                            'stacked conformer-free features reach 0.6429; '
                            'reliable-and-not-2D-predictable is 27.4%'),
                     DO_NOT_QUOTE_A_MARGIN=(
                         'the integer-minus-ECFP4 DIFFERENCE is not a stable quantity: it moved '
                         'under standardisation, lambda-selection depth and fingerprint '
                         'parameterisation, while the integer itself never moved. Quote the '
                         'invariance and the standardised upper bound on ECFP4. A difference of '
                         'two numbers, one of which is harness-dependent, is not a finding -- '
                         'three successive versions of this stamp learned that the hard way.'),
                     estimator=('pooled out-of-fold R2 against the GLOBAL mean, which is what '
                                'qa37/model_v2.py reports. The mean-per-fold statistic is a '
                                'DIFFERENT number and the two must never be mixed in one '
                                'comparison -- this project has produced a wrong SIGN from '
                                'exactly that mixing before (#55/#59/#151).'),
                     RETRACTED=('THREE superseded values, all kept so none can be requoted. '
                                '(a) "0.3993 vs ECFP4 0.4048, ECFP4 adds +0.0055" -- NO PRODUCER '
                                'exists for either number anywhere in the repo; they appear only '
                                'at the claim sites. (b) my own "indistinguishable, -0.0127 '
                                '+- 0.0722, t=-0.50, 4/8". (c) my own "integer beats ECFP4 by '
                                '+0.118 (0.4272 vs 0.3092)" -- +0.3092 IS reproducible under its '
                                'stated construction, but it is ONE draw from a 0.25-wide range, '
                                'so the margin built on it was never a property of the data. '
                                'My stated CAUSE for (b) was also wrong: I blamed a leak, '
                                'predicted that tightening the split would flip the sign, and it '
                                'did not -- it widened ECFP4 lead. The lever was standardisation.'),
                     producer='experiments/covalentformer/provenance/qa37/model_v2.py -> res_v2.json',
                     measured_on='the 798-pair steer_smoke2 set, NOT this dataset',
                     why_flagged=('the previous version stamped this sentence unconditionally into '
                                  'every run as though re-established. A measured number and an '
                                  'inherited assertion were sitting in one JSON with nothing '
                                  'marking which was which.')))
    json.dump(stamp, open(os.path.join(outdir, 'adapt_stamp.json'), 'w'), indent=1)
    print('\n  2D fit (train-only): lam=%g  R2_train %+.4f  R2_valid %+.4f' % (bl, r2_tr, r2_va))
    print('  written -> %s' % outdir)
    return stamp


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=20260915)
    a = ap.parse_args()
    build(a.src, a.out, a.seed)
