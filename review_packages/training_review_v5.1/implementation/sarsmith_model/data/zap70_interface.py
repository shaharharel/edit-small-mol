"""ZAP70 Mol1 evaluation interface: the reference side, prepared but not run.

WHAT THIS IS NOT. ZAP70 Mol1 is a **lead-design showcase**, and absent ground truth there
is NO exact success metric for it. Nothing here reports whether a proposed molecule is
good, potent, or a successful design. It reports only what can be checked against a
reference set that exists: whether a candidate matches a molecule the programme actually
produced, how novel the misses are, and against what denominator. A reader must not be
able to mistake a recovery rate for a potency prediction, so the words are refused as well
as the numbers -- see ``FORBIDDEN_CLAIMS``.

THE RESERVE IS THE REFERENCE, AND THAT IS THE ONE LEGITIMATE USE. Reserved cases must
never reach a development artifact; they are exactly what evaluation scores against. The
two directions are kept apart by two different entry points: ``Reserve.assert_absent`` for
anything developmental, and ``ReferenceSet`` here for scoring. Scoring is handed the
reference explicitly rather than reaching into the reserve, so a development caller cannot
acquire it by accident.

THE EMPTY-REFERENCE RULE. Scoring against an empty or unreachable reference set raises.
A missing reference produces the same clean zero as a model that recovered nothing, and
the zero is the more comfortable reading. Base-owner lost a 12/46 to exactly this shape
this afternoon, and the guard that was in place missed it because it checked the
DECLARING side rather than the FILING side.
"""

from __future__ import annotations

import collections
from typing import Dict, List, Optional, Sequence

from .loader import LoadError
from .reserve import molecule_key


#: Claims this interface must never make, whatever the numbers say. ZAP70 Mol1 has no
#: ground truth, so a recovery is a match against a known molecule and nothing more.
FORBIDDEN_CLAIMS = (
    'successful prediction of potency',
    'predicted the next compound',
    'the model designed a better molecule',
    'validated lead',
)


class ReferenceUnavailable(LoadError):
    """The reference set is empty or unreachable. NEVER scored as a zero."""


class ReferenceSet:
    """The molecules a programme actually produced, as the scoring reference."""

    def __init__(self, programme: str, molecules: Sequence[str],
                 *, source: str, is_reserved: bool = True):
        if not molecules:
            raise ReferenceUnavailable(
                '%s reference set is empty. An empty reference scores every candidate as '
                'a miss and reads exactly like a model that recovered nothing. Refusing.'
                % programme)
        keys = {}
        for m in molecules:
            k = molecule_key(m)
            if k:
                keys[k] = m
        if not keys:
            raise ReferenceUnavailable(
                '%s reference holds %d molecules but NONE of them produced a key: the '
                'comparison vocabulary is unreachable, so every result would be a vacuous '
                'miss. Refusing.' % (programme, len(molecules)))
        self.programme = programme
        self.source = source
        self.is_reserved = is_reserved
        self.by_key = keys
        self.unkeyable = len(molecules) - len(keys)

    def __len__(self) -> int:
        return len(self.by_key)

    def describe(self) -> dict:
        return {'programme': self.programme, 'source': self.source,
                'molecules': len(self.by_key), 'unkeyable': self.unkeyable,
                'is_reserved_evaluation_material': self.is_reserved,
                'what_a_match_means': (
                    'the candidate IS a molecule this programme produced. It is NOT '
                    'evidence that the candidate is potent, better, or a successful '
                    'design -- this programme has no ground truth to support that')}


def _tanimoto_max(smiles: str, ref_smiles: Sequence[str]) -> Optional[float]:
    try:
        from rdkit import Chem, DataStructs, RDLogger
        from rdkit.Chem import rdFingerprintGenerator
        RDLogger.DisableLog('rdApp.*')
    except Exception:                                         # pragma: no cover
        return None
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    m = Chem.MolFromSmiles(smiles or '')
    if m is None:
        return None
    fp = gen.GetFingerprint(m)
    best = 0.0
    seen = False
    for r in ref_smiles:
        rm = Chem.MolFromSmiles(r or '')
        if rm is None:
            continue
        seen = True
        best = max(best, DataStructs.TanimotoSimilarity(fp, gen.GetFingerprint(rm)))
    return best if seen else None


def score_candidates(candidates: Sequence[str], reference: ReferenceSet,
                     *, ks: Sequence[int] = (1, 5, 10, 50),
                     parent_smiles: Optional[str] = None,
                     served_support: Sequence[str] = ()) -> dict:
    """Score an ORDERED candidate list against a reference set.

    ``candidates`` must be in the order the system emitted them: Hit@K reads a prefix, so
    an unordered list makes every K meaningless.

    ``served_support`` is whatever the system was shown. Those molecules are excluded from
    credit: recovering a molecule you were handed is retrieval, not design, and counting
    it would make the metric reward echoing the input.
    """
    if not isinstance(reference, ReferenceSet):
        raise ReferenceUnavailable(
            'scoring requires a ReferenceSet, which refuses to be empty. A bare list '
            'would let an empty reference through as a clean zero.')
    support_keys = {k for k in (molecule_key(s) for s in served_support) if k}
    seen_keys: List[Optional[str]] = []
    invalid = 0
    for c in candidates:
        k = molecule_key(c)
        if k is None:
            invalid += 1
        seen_keys.append(k)

    excluded_as_support = sum(1 for k in seen_keys if k and k in support_keys)
    creditable = [k for k in seen_keys if k and k not in support_keys]
    hits_at = {}
    for K in ks:
        prefix = [k for k in seen_keys[:K] if k and k not in support_keys]
        # A depth holding no CREDITABLE candidate is undetermined, not a miss. Reporting
        # False there conflates "emitted a wrong molecule" with "emitted a molecule we
        # refuse to score" -- the same absent-versus-zero confusion this file exists to
        # prevent, and it would read as a model failure at rank 1.
        if not seen_keys[:K]:
            why = 'no candidate was emitted at this depth'
        elif not prefix:
            why = ('every candidate at this depth was served support or unparseable, so '
                   'there was nothing creditable to hit')
        else:
            why = None
        hits_at['hit_at_%d' % K] = {
            'value': (None if why else any(k in reference.by_key for k in prefix)),
            'candidates_in_prefix': len(seen_keys[:K]),
            'creditable_in_prefix': len(prefix),
            'value_is_none_because': why,
        }
    recovered = {k for k in creditable if k in reference.by_key}
    misses = [c for c, k in zip(candidates, seen_keys)
              if k and k not in reference.by_key and k not in support_keys]
    ref_smiles = list(reference.by_key.values())
    maxtan = [t for t in (_tanimoto_max(c, ref_smiles) for c in misses[:200])
              if t is not None]
    parent_baseline = None
    if parent_smiles:
        pk = molecule_key(parent_smiles)
        parent_baseline = {
            'parent_is_itself_in_the_reference': bool(pk and pk in reference.by_key),
            'parent_maxtan_to_reference': _tanimoto_max(parent_smiles, ref_smiles),
            'why': ('a candidate must beat the molecule it started from; a MaxTan below '
                    'the parent\'s own is not progress toward the reference'),
        }
    n_cred = len(creditable)
    return {
        'programme': reference.programme,
        'reference': reference.describe(),
        'candidates_submitted': len(candidates),
        'candidates_invalid': invalid,
        'candidates_excluded_as_served_support': excluded_as_support,
        'candidates_creditable': n_cred,
        'distinct_reference_molecules_recovered': len(recovered),
        'recall': (round(len(recovered) / len(reference), 4) if len(reference) else None),
        'recall_denominator': len(reference),
        'precision': (round(len(recovered) / n_cred, 4) if n_cred else None),
        'precision_is_none_because': (None if n_cred else
                                      'no creditable candidate was emitted; a rate with '
                                      'a zero denominator is None, never 0.0'),
        **hits_at,
        'novelty': {
            'misses': len(misses),
            'maxtan_median': (sorted(maxtan)[len(maxtan) // 2] if maxtan else None),
            'maxtan_sampled': len(maxtan),
            'note': ('MaxTan is reported on MISSES only: how far a non-recovery sits from '
                     'anything the programme made. It is a descriptive distance, not a '
                     'quality score'),
        },
        'parent_baseline': parent_baseline,
        'applicability': {
            'served_support_molecules': len(support_keys),
            'comparison_is_like_for_like': bool(served_support) or None,
            'caveat': ('if the system saw a support set, only a system shown the same '
                       'support is comparable to it'),
        },
        'what_this_does_NOT_establish': (
            'that any recovered molecule is potent, selective, synthesisable or better '
            'than the parent. %s has no ground truth for that, so a recovery is a match '
            'against a known molecule and nothing more' % reference.programme),
        'forbidden_claims': list(FORBIDDEN_CLAIMS),
    }


def zap70_reference_from_splits(splits: dict) -> ReferenceSet:
    """Build the ZAP70 reference from the authoritative closure list.

    Built from the molecule list, NOT from the excluded papers: 132 of ZAP70's 185
    closure molecules live in publications the closure does not name, so the paper-derived
    construction -- the one anybody reaches for first -- would miss 71% of them.
    """
    node = ((splits or {}).get('closures') or {}).get('ZAP70_MOL1')
    if not node:
        raise ReferenceUnavailable(
            'ZAP70_MOL1 closure not present in SPLITS.json; refusing to score against a '
            'reference that could not be loaded')
    comb = (node.get('closures') or {}).get('combined') or {}
    mols = comb.get('molecules') or []
    declared = comb.get('n_molecules')
    if declared is not None and len(mols) != declared:
        raise ReferenceUnavailable(
            'ZAP70 declares %s molecules but the list holds %d' % (declared, len(mols)))
    return ReferenceSet('ZAP70_MOL1', mols,
                        source='SPLITS.json closures.ZAP70_MOL1.closures.combined.molecules')
