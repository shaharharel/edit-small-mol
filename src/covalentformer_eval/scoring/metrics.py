"""Scoring core for the CovalentFormer v2 evaluation (spec §3, §7).

The unit of scoring is a *query*: one parent (mode A) or one parent+objective (modes B/C), with
one ordered stream of generation attempts. Attempts are read as prefixes of length K.

U_K is defined by the spec as the distinct valid non-parent outputs in the first K attempts.
Everything else is derived from it. Three rules are load-bearing and easy to get wrong:

* Invalid strings, duplicates and parent copies are NOT backfilled. An attempt that produced
  nothing usable still consumes one of the K slots, so validity and yield fall. Backfilling would
  turn a broken generator into a merely slower one.
* Hit/Recall are computed per reference level (D, S, P) and an EMPTY reference level yields
  ``None``, not 0. Spec §3: "Keep missing references out of denominators and generation failures
  in them." A query with no series label is unavailable at S, not a failure at S.
* Tanimoto never decides success. ``max_tanimoto_at_k`` exists for §7's fixed-budget
  nearest-neighbour *diagnostic* and is deliberately kept out of the hit/recall path.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import median
from typing import Dict, Iterable, List, Optional, Sequence, Set

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator

from ..molkey import accept_generated, mol_key

RDLogger.DisableLog("rdApp.*")

# Spec §3: Morgan radius 2, 2048 bits, fixed chirality settings. Used for diagnostics only.
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=2048, includeChirality=True
)


def _fp(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else _MORGAN.GetFingerprint(mol)


#: Reference levels, narrowest first (approved 2026-12-23).
#:   D direct   -- published directed products of this parent
#:   E episode  -- products in the same reasoning episode; the main literature benchmark level,
#:                 used because the corpus carries NO reviewed series membership
#:   S series   -- VERIFIED series membership only (curated historical programs). Usually None.
#:   P paper    -- eligible products across the publication
#: E and S are distinct names and must never be reported as one another, nor substituted for a
#: missing level: an absent level is unavailable (None), never zero.
REFERENCE_LEVELS = ("D", "E", "S", "P")


@dataclass
class AttemptStream:
    """One method's ordered attempts for one query."""

    query_id: str
    parent_smiles: str
    attempts: List[str] = field(default_factory=list)   # raw strings, in generation order

    def prefix(self, k: int) -> List[str]:
        return self.attempts[:k]


@dataclass
class QueryScore:
    """Scores for one query at one K. ``None`` means unavailable, never zero."""

    query_id: str
    k: int
    n_attempts_read: int
    n_valid: int
    n_parent_copies: int
    n_invalid: int
    u_k: List[str]
    hit: Dict[str, Optional[int]]
    recall: Dict[str, Optional[float]]
    n_reference: Dict[str, int]
    validity: float
    uniqueness: Optional[float]
    non_parent_yield: float
    training_novelty: Optional[float] = None
    internal_diversity: Optional[float] = None
    # Incremental hits: a hit at a broader level that the narrower level did not already get.
    # Each is None when either level is unavailable -- never False by default.
    episode_only_hit: Optional[bool] = None  # episode hit with no direct hit
    series_only_hit: Optional[bool] = None   # series hit with no direct hit
    paper_only_hit: Optional[bool] = None    # paper hit beyond episode (or series, if present)


def unique_non_parent(stream: AttemptStream, k: int):
    """U_K plus the bookkeeping the quality columns need.

    Returns (u_k, n_valid, n_parent_copies, n_invalid). A *valid* attempt is one that parses,
    is connected and non-empty. A parent copy is valid but excluded from U_K.
    """
    parent = mol_key(stream.parent_smiles)
    parent_key = parent.key
    seen: Set[str] = set()
    u_k: List[str] = []
    n_valid = n_parent = n_invalid = 0
    for s in stream.prefix(k):
        mk = accept_generated(s)
        if not mk.ok:
            n_invalid += 1
            continue
        n_valid += 1
        if parent_key is not None and mk.key == parent_key:
            n_parent += 1
            continue
        if mk.key not in seen:
            seen.add(mk.key)
            u_k.append(mk.key)
    return u_k, n_valid, n_parent, n_invalid


def score_query(
    stream: AttemptStream,
    references: Dict[str, Set[str]],
    k: int,
    training_keys: Optional[Set[str]] = None,
) -> QueryScore:
    """Score one query at one K against reference levels (keys 'D', 'S', 'P').

    ``references`` holds canonical keys with the parent already removed. A level that is absent
    or empty scores ``None`` at that level.
    """
    u_k, n_valid, n_parent, n_invalid = unique_non_parent(stream, k)
    u_set = set(u_k)
    n_delivered = len(stream.prefix(k))

    # Denominators are the SCHEDULED budget, not what came back.
    #
    # Using the delivered count let a method that returned 1 of 50 attempts report validity 1.0
    # instead of 0.02 -- a 50x flattery, and precisely backwards: the method that returns least
    # scored best. A missing trailing attempt consumes its slot exactly as a failed one does.
    # Returning fewer attempts is a worse result, never a smaller denominator.
    n_read = k

    hit: Dict[str, Optional[int]] = {}
    rec: Dict[str, Optional[float]] = {}
    nref: Dict[str, int] = {}
    for level in REFERENCE_LEVELS:
        R = references.get(level) or set()
        nref[level] = len(R)
        if not R:
            hit[level] = None
            rec[level] = None
            continue
        inter = u_set & R
        hit[level] = 1 if inter else 0
        rec[level] = len(inter) / len(R)

    novelty = None
    if training_keys is not None and u_k:
        novelty = sum(1 for x in u_k if x not in training_keys) / len(u_k)

    diversity = None
    if len(u_k) >= 2:
        fps = [f for f in (_fp(x) for x in u_k) if f is not None]
        if len(fps) >= 2:
            tot = cnt = 0.0
            for i in range(len(fps)):
                for j in range(i + 1, len(fps)):
                    tot += 1.0 - DataStructs.TanimotoSimilarity(fps[i], fps[j])
                    cnt += 1
            diversity = tot / cnt if cnt else None

    # Incremental hits. Each needs BOTH levels available, otherwise it stays None: an
    # unavailable level must never be read as "no hit there".
    e_only = s_only = p_only = None
    if hit.get("E") is not None and hit.get("D") is not None:
        e_only = bool(hit["E"] == 1 and hit["D"] == 0)
    if hit.get("S") is not None and hit.get("D") is not None:
        s_only = bool(hit["S"] == 1 and hit["D"] == 0)
    # Paper's increment is measured over whichever mid level exists: series when it has been
    # verified, otherwise episode. They are never merged or substituted for one another.
    mid = "S" if hit.get("S") is not None else ("E" if hit.get("E") is not None else None)
    if hit.get("P") is not None and mid is not None:
        p_only = bool(hit["P"] == 1 and hit[mid] == 0)

    return QueryScore(
        query_id=stream.query_id,
        k=k,
        n_attempts_read=n_read,
        n_valid=n_valid,
        n_parent_copies=n_parent,
        n_invalid=n_invalid,
        u_k=u_k,
        hit=hit,
        recall=rec,
        n_reference=nref,
        validity=(n_valid / n_read) if n_read else 0.0,
        uniqueness=(len(set(u_k)) / n_valid) if n_valid else None,
        non_parent_yield=(len(u_k) / n_read) if n_read else 0.0,
        training_novelty=novelty,
        internal_diversity=diversity,
        episode_only_hit=e_only,
        series_only_hit=s_only,
        paper_only_hit=p_only,
    )


def max_tanimoto_at_k(
    stream: AttemptStream, references: Iterable[str], k: int
) -> Optional[float]:
    """DEPRECATED shim. Use ``scoring.maxtan.max_tan_at_k``, which implements §7 in full.

    This returned ``None`` both when the reference set was empty and when nothing was generated,
    conflating "nothing to be close to" (NA) with "produced nothing" (a failure scored 0). That
    dropped generation failures out of the denominator. It now delegates, and returns ``None``
    only for the genuine NA case.
    """
    from .maxtan import max_tan_at_k

    r = max_tan_at_k(stream, references, k)
    return None if r.na else r.value


def parent_distance_summary(stream: AttemptStream, k: int) -> Dict[str, Optional[float]]:
    """Median and IQR of 1-Tanimoto from parent, plus median |ΔHeavyAtoms| (spec §3).

    Reported as distributions only; never a success criterion.
    """
    u_k, *_ = unique_non_parent(stream, k)
    pfp = _fp(stream.parent_smiles)
    pmol = Chem.MolFromSmiles(stream.parent_smiles)
    if pfp is None or pmol is None or not u_k:
        return {"median_dist": None, "iqr_dist": None, "median_abs_dheavy": None}
    dists, dheavy = [], []
    p_heavy = pmol.GetNumHeavyAtoms()
    for g in u_k:
        gf = _fp(g)
        gm = Chem.MolFromSmiles(g)
        if gf is not None:
            dists.append(1.0 - DataStructs.TanimotoSimilarity(pfp, gf))
        if gm is not None:
            dheavy.append(abs(gm.GetNumHeavyAtoms() - p_heavy))
    if not dists:
        return {"median_dist": None, "iqr_dist": None, "median_abs_dheavy": None}
    ds = sorted(dists)
    n = len(ds)

    def q(frac):
        if n == 1:
            return ds[0]
        pos = frac * (n - 1)
        lo = int(pos)
        hi = min(lo + 1, n - 1)
        return ds[lo] + (ds[hi] - ds[lo]) * (pos - lo)

    return {
        "median_dist": median(ds),
        "iqr_dist": q(0.75) - q(0.25),
        "median_abs_dheavy": float(median(dheavy)) if dheavy else None,
    }


def qed_sa_distribution(keys: Sequence[str]) -> Dict[str, Optional[float]]:
    """QED and a Crippen-logP stand-in reported independently (spec §3 diagnostics, and the
    2026-12-23 decision that QED and MW are reported independently, never inside a cascade)."""
    from rdkit.Chem import QED

    qeds, mws, logps = [], [], []
    for s in keys:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        try:
            qeds.append(QED.qed(m))
        except Exception:
            pass
        mws.append(Descriptors.MolWt(m))
        logps.append(Crippen.MolLogP(m))
    return {
        "median_qed": median(qeds) if qeds else None,
        "median_mw": median(mws) if mws else None,
        "median_clogp": median(logps) if logps else None,
        "n_scored": len(mws),
    }
