"""The six covalent steering parameters, each with ONE definition and a stamped version.

WHY THIS FILE EXISTS. Two failures this session both trace to a metric with no single producer:

  (1) the de-leak filter was retyped in four places and a fifth clause landed in only one of them.
  (2) phi LOOKED unreproducible for an hour because I searched for its producer with a broken
      command. `xargs -a` is GNU-only; macOS xargs rejects it outright. With stderr sent to
      /dev/null, three separate "exhaustive" searches printed nothing and I reported that as
      "no file on this machine computes a dihedral". The producer -- scripts/compute_planar_2d_e2.py
      -- was present in the working tree, tracked in git, and listed in both file lists I had just
      built. On the strength of that non-search I also reimplemented the metric, got mean 0.49 deg
      against a stored 32.93, and treated the disagreement as evidence about the DATA rather than
      about my code. An empty result from a command that never ran is indistinguishable from a
      real negative unless you check the exit status.

THE RULE THIS FILE ENFORCES: a param used as a training label must be produced by exactly one piece
of code, imported rather than retyped, and verified PER ROW against whatever it claims to reproduce.

So: every param below is defined EXACTLY ONCE, carries its own VERSION, and is stamped into any
artifact built from it. A steering label the model is trained on MUST be regenerable at eval time
by the same code, or the training target and the scoring target are two different quantities --
which is the estimator-straddle that produced four wrong numbers in one night.

PHI IS OURS, NOT THEIRS. phi_planar_dev below does NOT reproduce paper/reproducibility's column and
does not try to. It is a new, seeded, recomputable definition. Numbers from it are comparable to
each other and NOT to the manuscript's 24.15/2.62 panel. Do not mix them in one table.

FAILURE RETURNS None, NEVER A DEFAULT. A bare except that emits 0.0 turns an RDKit failure into a
confident wrong label, and a cohort of those reads as a real distribution. Callers must filter.
"""
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolTransforms as _T
from rdkit.Chem import rdMolDescriptors as _rdmd

RDLogger.DisableLog('rdApp.*')

# Bumping ANY of these invalidates every artifact stamped with the old value. That is the point.
VERSIONS = dict(phi=2, path=2, wclass=1, exitang=2, extent=3, flex=2)  # extent 2->3: ensemble
ETKDG_SEED = 20260915          # fixed: conformer params must not vary run to run
CONF_ATTEMPTS = 1              # single deterministic embed; raise only with a version bump
MMFF_MAXITERS = 2000           # 200 leaves 96.8% of molecules UNCONVERGED; see _embed
N_CONF = 30                    # ENSEMBLE SIZE IS PART OF THE DEFINITION, not a tuning knob.
                               # A single embed makes any conformer-derived DELTA a seed lottery:
                               # measured on the 295 CReM pairs, single-seed d_extent has
                               # reliability 0.143 (86% of it is the RNG) and sign agreement
                               # 0.505-0.620 across four ETKDG seeds -- i.e. which molecule is
                               # "longer" is a coin flip. Ensemble-mean over 30 conformers:
                               # reliability 0.923, sign agreement 0.900, corr +0.925 between two
                               # independent master seeds. Cost 2.58 s/mol single-core.
                               # Changing N changes the quantity for MIN-type statistics (a sample
                               # minimum is a biased estimator of the true minimum: cohort median
                               # falls 4.4x from N=10 to N=200 and has not converged). It does NOT
                               # bias MEAN-type statistics, which is why `extent` uses the mean.
                               # N is stamped so two label sets built under different N are
                               # distinguishable on disk.

# CReM scaffold-swap pairs CANNOT move these four: the swap never touches the warhead, so
# warhead-internal topology is identical in parent and variant -- measured 0/295 pairs changed the
# warhead->scaffold path. They are not broken, they are INAPPLICABLE to that pair source and need
# pairs that edit the warhead or its linker. Recorded so nobody re-enables them expecting coverage.
CREM_SCAFFOLD_SWAP_INAPPLICABLE = ('path', 'exitang', 'flex', 'wclass')

_ACR = Chem.MolFromSmarts('C=CC(=O)N')
# Warhead classes, ordered. Order is STAMPED by callers -- a reordering silently relabels a
# discrete conditioning channel, which is the ROLES-order hazard in a new costume.
WARHEAD_SMARTS = [
    ('acrylamide',     Chem.MolFromSmarts('C=CC(=O)N')),
    ('vinylsulfone',   Chem.MolFromSmarts('C=CS(=O)(=O)')),
    ('haloacetamide',  Chem.MolFromSmarts('[Cl,Br,I]CC(=O)N')),
    ('cyanoacrylamide',Chem.MolFromSmarts('N#CC=CC(=O)N')),
    ('propiolamide',   Chem.MolFromSmarts('C#CC(=O)N')),
]
WARHEAD_CLASSES = [n for n, _ in WARHEAD_SMARTS] + ['other']


def _embed(mol):
    """Deterministic 3D conformer, MINIMISED TO CONVERGENCE, or None.

    TWO BUGS LIVED HERE, both found by audit, both of the silently-wrong-number kind:

    1. `except Exception: return None` COULD NOT FIRE. MMFFOptimizeMolecule does not raise when MMFF
       lacks parameters for a molecule -- it RETURNS -1. Measured: 8/8 dummy-atom fragments gave
       MMFFHasAllMoleculeParams=False and rc=-1 with no exception, so the guard was decorative and
       _embed returned the RAW ETKDG conformer -- precisely the fallback its old comment forbade in
       capitals. Whole molecules were minimised, fragments were not: one column, two quantities.
       Worth 0.220 A mean on `extent`, up to 0.604 A.

    2. rc == 1 means NOT CONVERGED IN maxIters, and that was discarded too. In the sibling producer
       (maxIters=200) this fired on 298/308 rows -- 96.8%. A non-converged conformer is deterministic,
       so it reproduces bit-exactly while not being the minimum: reproducibility without validity.
       Raising to 2000 moved the acrylamide dihedral by MAE 4.46 deg, which is larger than the 2 deg
       deadband our three-class steering labels are defined against.

    So both non-zero return codes are now refusals. A caller gets a converged conformer or nothing.
    """
    if mol is None or mol.GetNumAtoms() == 0:
        return None            # MolFromSmiles('') returns a VALID 0-atom Mol, not None, and
                               # EmbedMolecule then raises OUTSIDE the try -- killing a whole
                               # ProcessPool build with no partial save.
    m = Chem.AddHs(Chem.Mol(mol))
    p = AllChem.ETKDGv3()
    p.randomSeed = ETKDG_SEED
    if AllChem.EmbedMolecule(m, p) != 0:
        return None
    try:
        rc = AllChem.MMFFOptimizeMolecule(m, maxIters=MMFF_MAXITERS)
    except Exception:
        return None
    if rc != 0:                # rc=1 not converged, rc=-1 no MMFF params. Neither is a conformer.
        return None
    return m


def _embed_ensemble(mol, n_conf=None, master_seed=None):
    """N converged conformers, or None. The ENSEMBLE analogue of _embed.

    Exists because a single conformer makes every derived DELTA an RNG readout. Only rc==0
    conformers are kept -- a non-converged geometry is not a minimum and must not vote. Returns
    (mol_with_confs, [conf_ids]); the caller decides which statistic to take, and that choice
    matters: MEAN-type statistics are unbiased in N and seed-stable, MIN/ENERGY-RANK-type ones are
    not (global-energy-minimum phi gives ICC 0.430 and Boltzmann-weighted 0.486, versus 0.878 for
    a plain ensemble mean -- near-degenerate conformers swap energy rank between ensembles).
    """
    if mol is None or mol.GetNumAtoms() == 0:
        return None, []
    n_conf = N_CONF if n_conf is None else n_conf
    m = Chem.AddHs(Chem.Mol(mol))
    p = AllChem.ETKDGv3()
    p.randomSeed = ETKDG_SEED if master_seed is None else int(master_seed)
    ids = list(AllChem.EmbedMultipleConfs(m, numConfs=n_conf, params=p))
    if not ids:
        return None, []
    try:
        res = AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=MMFF_MAXITERS)
    except Exception:
        return None, []
    good = [cid for cid, (rc, _e) in zip(ids, res) if rc == 0]
    return (m, good) if good else (None, [])


# ---------------------------------------------------------------- pocket-free params

def phi_planar_dev(smi, i_know_this_is_a_seed_lottery=False):
    """Deviation of the vinyl-amide dihedral from planarity, in degrees, 0..90.

    *** DO NOT USE AS A TRAINING LABEL. THIS QUANTITY IS A SEED LOTTERY, NOT A MOLECULAR PROPERTY. ***

    Two independent audits established this and I am recording it here because the number looks
    completely reasonable and reproduces bit-exactly, which is exactly what makes it dangerous.

    THE KILL. Holding the molecules fixed and changing ONLY p.randomSeed, the v2_cond cohort median
    goes 3.47 (seed 42, the published one), 62.74 (seed 1), 3.56 (seed 7), 12.78 (seed 2024). The
    mol2mol_base baseline over ten seeds: 63.5, 2.2, 2.2, 34.3, 62.9, 5.0, 2.8, 6.6, 63.5, 64.0. So
    seed 42 gives "2.62 vs 63.51, 24x better" and seed 1 gives "62.74 vs 2.2", i.e. 28x the other
    way. 88% of molecules change basin across four seeds; per-molecule sd 27.3 deg.

    MECHANISM. ETKDG emits a PLANAR acrylamide essentially always (pre-MMFF deviation 0.19-0.62 deg).
    MMFF is local gradient descent and cannot cross the torsional barrier, so the score records which
    basin the embedding happened to land in. For acryloyl-isoindoline, the dominant v2_cond scaffold:
    seeded single conformer 64.1 deg, best of 50 conformers 0.0 deg, E(planar) - E(min) = 0.00
    kcal/mol. A molecule scored at 64 deg is not non-planar -- the planar conformer is isoenergetic.
    Consequence: canonicalising the input SMILES moves the score by 15.5 deg on average.

    AND THE STATISTIC IS A VOTE. The distribution is two-state (46.6% within 10 deg, 40.2% in a 55-70
    deg well). The median only reports which state won. Restated as planar fraction the cohort
    difference is 1.40x-1.44x, not 24x. Size-matching removes even that.

    TWO CLAIMS THAT USED TO BE IN THIS DOCSTRING WERE FALSE, both refuted with numbers:
      - "the ORIGINAL producer of every planar_dev_deg value in .../planar_2d/*.csv". FALSE for
        covalentformer.csv, which carries msg='unparseable' -- a string compute_planar_2d_e2.py
        cannot emit (it emits 'smi_parse_fail') -- and is dated Sep 13 against Jun 29-Jul 2 for the
        five that DO reproduce. Its producer is not on disk. The 24.15 figure comes from that file.
      - "the ~18% non-exact rows are the useRandomCoords retry". FALSE three ways: disabling the
        retry changes nothing bit-for-bit; the retry fires on 0 of 9,771 v1_DAP rows; covalentformer
        has zero embed_fail rows, so it has no retry population at all. 100% of the 4,945 non-exact
        rows are inside covalentformer.
      What IS true: the other five cohorts reproduce on EVERY ROW, not merely in mean and median.

    TO MAKE THIS USABLE: embed an ensemble (50-100 conformers), minimise to convergence, and report
    the Boltzmann-weighted or global-minimum deviation. Then it is a property of the molecule. Until
    then it is a property of the RNG, and a steering model trained on it learns to predict a seed.

    Covalent relevance IF fixed: twisting the amide out of conjugation with the vinyl changes the
    Michael acceptor's electrophilicity -- a warhead-intrinsic property, NO protein involved.
    """
    if not i_know_this_is_a_seed_lottery:
        raise RuntimeError(
            'phi_planar_dev is DISABLED as a training label. It is a conformer-seed lottery: '
            'holding molecules fixed and changing only the RNG seed moves the v2_cond cohort median '
            'from 3.47 to 62.74 deg, and 88%% of molecules change torsional basin across four seeds. '
            'The planar and twisted conformers are ISOENERGETIC (dE = 0.00 kcal/mol), so a 64 deg '
            'score records an unlucky embedding, not non-planarity. A DO-NOT-USE note in this '
            'docstring did NOT stop build_steer_pairs.py from writing phi_dir columns -- an audit '
            'found it live, 100%% covered, with a clean 38/38/24 three-class split, i.e. the '
            'best-behaved and most dangerous column in the file. Hence a guard rather than a note. '
            'Pass i_know_this_is_a_seed_lottery=True only for diagnostics, never to build labels.')
    import os as _os, sys as _sys
    _sc = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(
        _os.path.abspath(__file__)))), 'scripts')
    if _sc not in _sys.path:
        _sys.path.insert(0, _sc)
    from compute_planar_2d_e2 import _compute_2d_one
    s = smi if isinstance(smi, str) else Chem.MolToSmiles(smi)
    out = _compute_2d_one((0, s))
    v = out.get('planar_dev_deg')
    return None if v is None else float(v)


def attach_electrophile_path(smi, attach_idx=None):
    """Topological bond count from the attachment point to the electrophilic carbon.

    HONESTY NOTE, carried from #143: this ONE INTEGER explained delta_reach at R2 0.943 and beat a
    full ECFP4 fingerprint. It is included here NOT as a shape channel but because "move the warhead
    further from the attachment" is a real hit-to-lead instruction. It must never be described as
    conformational -- it is topology, and its descriptor null will say so."""
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else smi
    if m is None:
        return None
    hit = m.GetSubstructMatches(_ACR)
    if not hit:
        return None
    eidx = hit[0][0]           # BETA carbon = the terminal CH2 the cysteine thiolate attacks.
    # This was hit[0][1] -- the ALPHA carbon -- on every molecule. For SMARTS 'C=CC(=O)N' index 0 is
    # the terminal CH2 (2 H) and index 1 is the internal CH (1 H); verified against the repo's own
    # reachability.electrophile_index, which returns 0 where this returned 1, 2/2 molecules. The
    # effect was silent and systematic: `path` one bond short, `exitang` measured to the wrong atom,
    # `flex` missing the final on-path bond -- all still plausible-looking numbers.
    if attach_idx is None:
        dummies = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0]
        if not dummies:
            return None
        attach_idx = dummies[0]
    try:
        return int(len(Chem.GetShortestPath(m, attach_idx, eidx)) - 1)
    except Exception:
        return None


def warhead_class(smi):
    """Discrete 5-way + 'other'. First match wins, so ORDER IS SEMANTIC and is stamped."""
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else smi
    if m is None:
        return None
    for name, patt in WARHEAD_SMARTS:
        if patt is not None and m.HasSubstructMatch(patt):
            return name
    return 'other'


def exit_vector_angle(smi, attach_idx=None):
    """Angle (deg) at the attachment atom between the bond into the fragment and the vector to the
    electrophile. A shape descriptor that is NOT a length: it is scale-invariant by construction,
    which is the property every channel killed this session lacked."""
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else smi
    if m is None:
        return None
    hit = m.GetSubstructMatches(_ACR)
    if not hit:
        return None
    eidx = hit[0][0]   # BETA carbon, see attach_electrophile_path
    if attach_idx is None:
        dummies = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0]
        if not dummies:
            return None
        attach_idx = dummies[0]
    nbrs = [a.GetIdx() for a in m.GetAtomWithIdx(attach_idx).GetNeighbors()]
    if not nbrs:
        return None
    mm = _embed(m)
    if mm is None:
        return None
    try:
        return float(_T.GetAngleDeg(mm.GetConformer(), nbrs[0], attach_idx, eidx))
    except Exception:
        return None


def fragment_extent(smi, n_conf=None, master_seed=None):
    """ENSEMBLE-MEAN max heavy-atom interatomic distance (A), over N converged conformers.

    WAS a single-conformer measurement and that made it unusable as a pair label. Measured on the
    295 CReM scaffold-swap pairs under four ETKDG seeds: single-seed d_extent reliability 0.143,
    sign agreement 0.505-0.620, per-pair across-seed sd 1.635 A against a median |d_extent| of
    1.17 A -- the seed noise was LARGER than the signal. Ensemble mean over 30 conformers:
    reliability 0.923, sign agreement 0.900. Same function, same units, different regime.

    TWO SCOPE LIMITS THAT MUST TRAVEL WITH ANY NUMBER FROM THIS CHANNEL:

    1. IT IS MOSTLY 2D. A conformer-free ECFP4 fingerprint predicts extent at scaffold-disjoint
       held-out R2 0.7172 (shuffled null -0.0009); heavy-atom count alone gives 0.6179. So ~59% of
       single-seed variance is topological, ~17% is RNG, and the genuinely conformational remainder
       is roughly 11-20%. Real at MOLECULE level, but do not call this a shape channel unqualified.
    2. MW+TC MATCHING DOES NOT PROTECT IT ON CReM PAIRS. CReM scaffold swaps are already size- and
       similarity-constrained, so matching on top is REDUNDANT, not wrong: matched-minus-unmatched
       median d_extent is -0.006 A, 95% CI [-0.537, +0.922]. On random molecule pairs matching does
       halve |d_extent| (1.412 vs 2.907 A) -- but most of that runs through size, and once MW is
       matched the size-residual is essentially the whole remaining delta.

    The implementation itself was verified correct independently (max abs diff 3.55e-15 against a
    from-scratch reimplementation over 1,000 molecules). The defect was never the code.
    """
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else smi
    if m is None:
        return None
    mm, cids = _embed_ensemble(m, n_conf=n_conf, master_seed=master_seed)
    if mm is None or not cids:
        return None
    heavy = [a.GetIdx() for a in mm.GetAtoms() if a.GetAtomicNum() > 1]
    if len(heavy) < 2:
        return None
    vals = []
    for cid in cids:
        try:
            dm = AllChem.Get3DDistanceMatrix(mm, confId=cid)
        except Exception:
            continue
        vals.append(max(dm[i][j] for i in heavy for j in heavy))
    return float(sum(vals) / len(vals)) if vals else None


def linker_flexibility(smi):
    """Rotatable bonds on the attachment->electrophile path only (not the whole molecule).

    Whole-molecule rotB was already measured as useless (R2 +0.0001 on phi). Restricting to the path
    is a different quantity: it is the flexibility of the linkage the warhead is presented on."""
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else smi
    if m is None:
        return None
    hit = m.GetSubstructMatches(_ACR)
    if not hit:
        return None
    eidx = hit[0][0]   # BETA carbon, see attach_electrophile_path
    dummies = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0]
    if not dummies:
        return None
    try:
        path = Chem.GetShortestPath(m, dummies[0], eidx)
    except Exception:
        return None
    if len(path) < 2:
        return None
    rot = Chem.MolFromSmarts('[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]')
    onpath = set(zip(path[:-1], path[1:]))
    n = 0
    for a, b in m.GetSubstructMatches(rot):
        if (a, b) in onpath or (b, a) in onpath:
            n += 1
    return int(n)


PARAMS = dict(
    phi=phi_planar_dev,
    path=attach_electrophile_path,
    wclass=warhead_class,
    exitang=exit_vector_angle,
    extent=fragment_extent,
    flex=linker_flexibility,
)
CONTINUOUS = ('phi', 'exitang', 'extent')
DISCRETE = ('path', 'wclass', 'flex')


def stamp():
    """Goes into every artifact. Without it, two label sets built either side of a version bump are
    indistinguishable on disk -- which is exactly how conv/ep2 and s3/ep2 came to carry byte-identical
    provenance while being opposite arms of a deliberate contrast."""
    # phi delegates to compute_planar_2d_e2, which hardcodes randomSeed=42 and TWO embed attempts.
    # Reporting one seed for all six params was false: bumping ETKDG_SEED left phi bit-identical
    # (28.027407 both ways) while invalidating every artifact. The regimes are now named separately.
    return dict(versions=dict(VERSIONS),
                conformer_regimes=dict(
                    phi=dict(producer='scripts/compute_planar_2d_e2.py', etkdg_seed=42,
                             embed_attempts=2, mmff_maxiters=200, note='EXTERNAL producer; its '
                             'maxIters=200 leaves ~97% of molecules unconverged -- see _embed'),
                    others=dict(etkdg_seed=ETKDG_SEED, embed_attempts=CONF_ATTEMPTS,
                                mmff_maxiters=MMFF_MAXITERS, note='converged or refused')),
                n_conf=N_CONF,
                warhead_classes=list(WARHEAD_CLASSES),
                crem_scaffold_swap_inapplicable=list(CREM_SCAFFOLD_SWAP_INAPPLICABLE))


def self_test(smis, verbose=True):
    """REPRODUCIBILITY, PER ROW, NOT ON MEANS. phi's stored column matched its manuscript mean while
    correlating +0.09 per molecule -- a distribution check would have passed it. So this compares
    value-by-value across two independent calls and reports exact agreement."""
    out = {}
    for name, fn in PARAMS.items():
        a = [fn(s) for s in smis]
        b = [fn(s) for s in smis]
        both = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
        n_def = len(both)
        if not n_def:
            out[name] = dict(defined=0, coverage=0.0, exact=None)
            if verbose:
                # MUST print. Previously this branch `continue`d before the print, so a param at 0%%
                # coverage emitted NOTHING and a reader saw three clean 1.0000 lines and concluded the
                # module was healthy while path/exitang/flex were all structurally dead.
                print('  %-8s defined %4d/%4d (  0%%)   *** ZERO COVERAGE -- CHANNEL IS DEAD ***'
                      % (name, 0, len(smis)))
            continue
        exact = sum(1 for x, y in both if x == y) / n_def
        out[name] = dict(defined=n_def, coverage=n_def / len(smis), exact=exact)
        if verbose:
            print('  %-8s defined %4d/%4d (%.0f%%)   exact-reproduce %.4f'
                  % (name, n_def, len(smis), 100 * n_def / len(smis), exact))
    return out


if __name__ == '__main__':
    import sys, pandas as pd
    src = sys.argv[1] if len(sys.argv) > 1 else \
        '/Users/shaharharel/Documents/github/edit-small-mol/paper/reproducibility/metrics/planar_2d/covalentformer.csv'
    smis = pd.read_csv(src).smi.dropna().head(200).tolist()
    print('steer_params self-test on %d molecules from %s' % (len(smis), src.split('/')[-1]))
    print('stamp: %s\n' % stamp())
    self_test(smis)
