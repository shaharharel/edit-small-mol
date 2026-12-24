"""Section 8: pocket-awareness experiments on a fixed subset.

The claim under test is that structural pocket information changes what the model proposes. The
prior result on this corpus was negative at cohort scale -- a deliberately WRONG pocket cost about
0.013 Tanimoto against the true_b noise floor -- so this module is built to make a null result
legible rather than to manufacture a positive one.

Four conditions, each isolating a different thing the pocket could be doing:

``pocket_given``
    The reference pocket. The baseline the others are read against.
``pocket_omitted``
    No structural information. If the model uses the pocket at all, this should differ.
``consensus_geometry``
    Predicted rather than experimental geometry (e.g. a cofold model). Tests whether the model
    needs a CRYSTAL pocket or merely a plausible one -- the practical question, since prospective
    use never has a crystal.
``alternative_pose``
    A different plausible pose of the SAME pocket. Tests sensitivity to pose rather than to
    identity.
``counterfactual_pocket``
    A pocket from a DIFFERENT protein. The falsification arm: if scores here match
    ``pocket_given``, the model is not reading the pocket, and no positive result from the other
    arms can be believed.

Rules enforced here:

* The counterfactual pocket must come from a genuinely different protein -- checked on sequence,
  not on identifier, because the same protein appears under many ids.
* Conditions are paired per query. An arm without its pocket asset is unavailable, never silently
  downgraded to ``pocket_omitted``: that would turn a missing file into a scientific finding.
* The subset is FIXED and recorded. Choosing the subset after seeing scores would invalidate it.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, asdict
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

from ..molkey import mol_key
from ..stats.paired import bootstrap_ci, permutation_test

RDLogger.DisableLog("rdApp.*")

#: Seed for counterfactual pairing; recorded in every manifest.
POCKET_SEED = 20261223

POCKET_GIVEN = "pocket_given"
POCKET_OMITTED = "pocket_omitted"
CONSENSUS_GEOMETRY = "consensus_geometry"
ALTERNATIVE_POSE = "alternative_pose"
COUNTERFACTUAL_POCKET = "counterfactual_pocket"

POCKET_CONDITIONS = (POCKET_GIVEN, POCKET_OMITTED, CONSENSUS_GEOMETRY,
                     ALTERNATIVE_POSE, COUNTERFACTUAL_POCKET)

#: Two sequences are "the same protein" at or above this identity. Deliberately strict: a
#: counterfactual that is really an ortholog would understate the effect and could turn a true
#: negative into an apparent positive.
SAME_PROTEIN_IDENTITY = 0.90


class PocketError(ValueError):
    """Raised when a manifest cannot be built without inventing or mislabelling structure."""


@dataclass(frozen=True)
class PocketQuery:
    query_id: str
    arm_id: str
    condition: str
    parent_smiles: str
    target_id: Optional[str] = None
    #: Served asset: a path or identifier for the structure given to the model. None when the
    #: condition is pocket_omitted (by design) or when the arm is unavailable (with a reason).
    pocket_asset: Optional[str] = None
    pocket_source: Optional[str] = None       # experimental | predicted | alternative_pose
    counterfactual_target_id: Optional[str] = None
    unavailable_reason: Optional[str] = None

    def as_row(self) -> Dict[str, object]:
        return asdict(self)


def _arm_id(query_id: str, condition: str) -> str:
    h = hashlib.sha256(f"{query_id}|{condition}".encode()).hexdigest()[:12]
    return f"{condition}:{h}"


def sequence_identity(a: str, b: str) -> float:
    """Ungapped identity over the shorter sequence.

    Crude by design: it is used only to REJECT a counterfactual that is too similar, and a crude
    measure errs toward rejecting, which is the safe direction here.
    """
    if not a or not b:
        return 0.0
    a, b = a.strip().upper(), b.strip().upper()
    if a == b:
        return 1.0
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    same = sum(1 for i in range(n) if a[i] == b[i])
    return same / n


def is_same_protein(a: str, b: str, threshold: float = SAME_PROTEIN_IDENTITY) -> bool:
    return sequence_identity(a, b) >= threshold


def build_manifest(queries: Sequence[Dict[str, object]],
                   conditions: Iterable[str] = POCKET_CONDITIONS,
                   seed: int = POCKET_SEED) -> List[PocketQuery]:
    """Build every pocket arm for a FIXED subset of queries.

    Each row needs ``query_id``, ``parent_smiles``, ``target_id`` and ``sequence``; optional
    ``pocket_experimental``, ``pocket_predicted``, ``pocket_alt_pose`` name the served assets.
    An absent asset yields an unavailable arm, never a substitute from another condition.
    """
    conditions = list(conditions)
    if POCKET_GIVEN not in conditions:
        raise PocketError(
            "pocket_given is mandatory: every other condition is read as a difference from it")
    bad = sorted(set(conditions) - set(POCKET_CONDITIONS))
    if bad:
        raise PocketError(f"unknown pocket condition(s): {bad}")

    for q in queries:
        if not q.get("query_id") or not q.get("parent_smiles"):
            raise PocketError(f"query missing query_id or parent_smiles: {q!r}")

    rows: List[PocketQuery] = []
    pool = sorted(queries, key=lambda q: str(q.get("query_id")))

    for q in queries:
        qid = str(q["query_id"])
        base = dict(query_id=qid, parent_smiles=str(q["parent_smiles"]),
                    target_id=q.get("target_id"))
        rng = random.Random(f"{seed}|{qid}")

        for cond in conditions:
            kw = dict(base, arm_id=_arm_id(qid, cond), condition=cond)
            if cond == POCKET_OMITTED:
                # The ONLY condition where a missing asset is the intended state.
                rows.append(PocketQuery(**kw))
                continue
            if cond == POCKET_GIVEN:
                a = q.get("pocket_experimental")
                if not a:
                    kw["unavailable_reason"] = "no experimental pocket for this query"
                else:
                    kw["pocket_asset"] = str(a); kw["pocket_source"] = "experimental"
                rows.append(PocketQuery(**kw)); continue
            if cond == CONSENSUS_GEOMETRY:
                a = q.get("pocket_predicted")
                if not a:
                    kw["unavailable_reason"] = "no predicted/consensus geometry for this query"
                else:
                    kw["pocket_asset"] = str(a); kw["pocket_source"] = "predicted"
                rows.append(PocketQuery(**kw)); continue
            if cond == ALTERNATIVE_POSE:
                a = q.get("pocket_alt_pose")
                if not a:
                    kw["unavailable_reason"] = "no alternative pose for this query"
                else:
                    kw["pocket_asset"] = str(a); kw["pocket_source"] = "alternative_pose"
                rows.append(PocketQuery(**kw)); continue
            if cond == COUNTERFACTUAL_POCKET:
                donor = _pick_counterfactual(pool, q, rng)
                if donor is None:
                    kw["unavailable_reason"] = (
                        "no sufficiently different protein available for a counterfactual")
                else:
                    kw["pocket_asset"] = str(donor["pocket_experimental"])
                    kw["pocket_source"] = "experimental"
                    kw["counterfactual_target_id"] = str(donor.get("target_id"))
                rows.append(PocketQuery(**kw)); continue
    return rows


def _pick_counterfactual(pool: Sequence[Dict[str, object]], recipient: Dict[str, object],
                         rng: random.Random) -> Optional[Dict[str, object]]:
    """A pocket from a genuinely DIFFERENT protein, judged on sequence rather than identifier."""
    rseq = str(recipient.get("sequence") or "")
    cands = []
    for c in pool:
        if c.get("query_id") == recipient.get("query_id"):
            continue
        if not c.get("pocket_experimental"):
            continue
        cseq = str(c.get("sequence") or "")
        if not rseq or not cseq:
            # Without sequences we cannot prove difference, so we refuse rather than guess.
            continue
        if is_same_protein(rseq, cseq):
            continue
        cands.append(c)
    if not cands:
        return None
    cands.sort(key=lambda c: str(c.get("query_id")))
    return cands[rng.randrange(len(cands))]


def paired_arms(rows: Sequence[PocketQuery], condition: str) -> List[tuple]:
    """(pocket_given_row, condition_row) where BOTH are available."""
    base = {r.query_id: r for r in rows
            if r.condition == POCKET_GIVEN and r.unavailable_reason is None}
    out = []
    for r in rows:
        if r.condition != condition or r.unavailable_reason is not None:
            continue
        b = base.get(r.query_id)
        if b is not None:
            out.append((b, r))
    return out


def manifest_report(rows: Sequence[PocketQuery]) -> Dict[str, Dict[str, int]]:
    rep: Dict[str, Dict[str, int]] = {}
    for cond in POCKET_CONDITIONS:
        arms = [r for r in rows if r.condition == cond]
        if not arms:
            continue
        avail = [r for r in arms if r.unavailable_reason is None]
        reasons: Dict[str, int] = {}
        for r in arms:
            if r.unavailable_reason:
                reasons[r.unavailable_reason] = reasons.get(r.unavailable_reason, 0) + 1
        rep[cond] = {"arms": len(arms), "available": len(avail),
                     "unavailable": len(arms) - len(avail),
                     "paired_with_pocket_given":
                         len(paired_arms(rows, cond)) if cond != POCKET_GIVEN else 0,
                     **{f"reason:{k}": v for k, v in sorted(reasons.items())}}
    return rep


# ---------------------------------------------------------------------------------------------
# effects, COMPUTED from the matched arm predictions
# ---------------------------------------------------------------------------------------------
def arm_candidate_key(query_id: str, condition: str) -> str:
    """How an arm's generated candidates are keyed in the evidence block."""
    return f"{query_id}::{condition}"


def compute_pocket_effects(
    rows: Sequence[PocketQuery],
    candidates: Dict[str, Sequence[str]],
    score_fn,
    conditions: Iterable[str] = POCKET_CONDITIONS,
) -> List[Dict[str, object]]:
    """Per-condition pocket effects, computed from the PAIRED arm predictions.

    WHAT THIS REPLACES. The report took its pocket rows straight from a ``pocket_effects`` block
    in the manifest: ``{"condition": ..., "mean_a": 0.91, "mean_b": 0.12}``. Those numbers were
    whatever the manifest said. Nothing recomputed them, nothing could disagree with them, and the
    falsification verdict -- the arm that decides whether any pocket result may be believed at all
    -- was computed from two floats a caller supplied. The same rule as T3-T5 applies here: a
    scientific result derives from prediction and evidence artifacts through a reproducible
    scoring function, and a manifest-supplied summary must not override the evidence.

    Each condition is scored ONLY on queries where both it and ``pocket_given`` are available
    (``paired_arms``), so the comparison is matched per query: a condition that is unavailable on
    half the subset must not be compared against a baseline measured on all of it.

    ``score_fn(query_id, parent_smiles, candidates) -> Optional[float]`` is the chemistry scorer.
    A query whose score is None on either side is dropped from that condition's pairing and
    counted in ``n_unscored`` -- never read as a zero.
    """
    out: List[Dict[str, object]] = []
    for cond in conditions:
        if cond == POCKET_GIVEN:
            continue
        pairs = paired_arms(rows, cond)
        given_vals: List[float] = []
        cond_vals: List[float] = []
        n_unscored = 0
        per_query: List[Dict[str, object]] = []
        for base, arm in pairs:
            a = score_fn(base.query_id, base.parent_smiles,
                         list(candidates.get(
                             arm_candidate_key(base.query_id, POCKET_GIVEN)) or []))
            b = score_fn(arm.query_id, arm.parent_smiles,
                         list(candidates.get(arm_candidate_key(arm.query_id, cond)) or []))
            if a is None or b is None:
                n_unscored += 1
                per_query.append({"query_id": base.query_id, "pocket_given": a,
                                  cond: b, "paired": False})
                continue
            given_vals.append(float(a))
            cond_vals.append(float(b))
            per_query.append({"query_id": base.query_id, "pocket_given": a, cond: b,
                              "paired": True})
        n = len(given_vals)
        mean_a = (sum(given_vals) / n) if n else None
        mean_b = (sum(cond_vals) / n) if n else None
        out.append({
            "condition": cond,
            "n_pairs": n,
            "n_unscored": n_unscored,
            "n_arms_available": len(pairs),
            "mean_a": mean_a,
            "mean_b": mean_b,
            "delta": (mean_b - mean_a) if (mean_a is not None and mean_b is not None) else None,
            "per_query": per_query,
        })
    return out



# ---------------------------------------------------------------------------------------------
# Component 1: the APPROVED DIRECTIONAL EDIT PREDICATES
# ---------------------------------------------------------------------------------------------
# WHY A DIRECTIONAL PREDICATE AND NOT A SIMILARITY. MaxTan asks "how close did it get to a known
# answer", which is a question about the reference set. The pocket claim is different: a pocket is
# supposed to tell the model WHICH WAY to edit -- grow into the empty hydrophobic shelf, add the
# donor that reaches the backbone carbonyl, trim the substituent that clashes. A scorer that
# cannot distinguish "grew" from "shrank" cannot test that claim at all, however sensitive it is,
# and the measured pocket ablation on this corpus moves MaxTan by about 0.013 Tc -- below any
# resolution worth arguing about. So the primary pocket measurement asks whether the arm made the
# edit the pocket implies, in the direction it implies.
#
# Each predicate is one half of an explicit OPPOSED PAIR. That is the whole point of calling them
# directional: "grow_into_pocket" has a partner "trim_for_pocket", and a generator that makes
# every molecule bigger scores 1.0 on one and 0.0 on the other regardless of any pocket. Reading
# one arm without its opposite is how a monotone generator looks pocket-aware.
#
# Minimum effect sizes are deliberate. Without them an edit that moved cLogP by 0.001 would count
# as "increase_lipophilicity", and essentially every edit satisfies essentially every predicate.

def _n_halogens(m: Chem.Mol) -> int:
    return sum(1 for a in m.GetAtoms() if a.GetSymbol() in ("F", "Cl", "Br", "I"))


#: name -> (descriptor, signed minimum change). The sign IS the direction.
#: Partners are listed adjacently and checked by ``OPPOSED_PREDICATES``.
_DESCRIPTORS: Dict[str, Callable[[Chem.Mol], float]] = {
    "hbd": lambda m: float(rdMolDescriptors.CalcNumHBD(m)),
    "hba": lambda m: float(rdMolDescriptors.CalcNumHBA(m)),
    "clogp": lambda m: float(Crippen.MolLogP(m)),
    "tpsa": lambda m: float(rdMolDescriptors.CalcTPSA(m)),
    "heavy_atoms": lambda m: float(m.GetNumHeavyAtoms()),
    "halogens": lambda m: float(_n_halogens(m)),
    "aromatic_rings": lambda m: float(rdMolDescriptors.CalcNumAromaticRings(m)),
}

DIRECTIONAL_EDIT_PREDICATES: Dict[str, Tuple[str, float]] = {
    "add_hbond_donor":        ("hbd", 1.0),
    "remove_hbond_donor":     ("hbd", -1.0),
    "add_hbond_acceptor":     ("hba", 1.0),
    "remove_hbond_acceptor":  ("hba", -1.0),
    "increase_lipophilicity": ("clogp", 0.5),
    "decrease_lipophilicity": ("clogp", -0.5),
    "increase_polar_surface": ("tpsa", 10.0),
    "decrease_polar_surface": ("tpsa", -10.0),
    "grow_into_pocket":       ("heavy_atoms", 1.0),
    "trim_for_pocket":        ("heavy_atoms", -1.0),
    "add_halogen":            ("halogens", 1.0),
    "remove_halogen":         ("halogens", -1.0),
    "add_aromatic_ring":      ("aromatic_rings", 1.0),
    "remove_aromatic_ring":   ("aromatic_rings", -1.0),
}

#: Every predicate's opposite, so a one-sided result can never be reported on its own.
OPPOSED_PREDICATES: Dict[str, str] = {}
for _name, (_desc, _delta) in DIRECTIONAL_EDIT_PREDICATES.items():
    for _other, (_d2, _delta2) in DIRECTIONAL_EDIT_PREDICATES.items():
        if _other != _name and _d2 == _desc and (_delta2 < 0) != (_delta < 0):
            OPPOSED_PREDICATES[_name] = _other
assert set(OPPOSED_PREDICATES) == set(DIRECTIONAL_EDIT_PREDICATES), (
    "every directional predicate must have an opposite, or a monotone generator scores well on it "
    "with no pocket information at all")


def edit_satisfies(predicate: str, parent_smiles: str, candidate_smiles: str) -> Optional[bool]:
    """Does parent -> candidate make the edit ``predicate`` names? None when undecidable.

    None (not False) when either structure will not parse or the candidate IS the parent: an echo
    is not an edit in the wrong direction, it is no edit, and scoring it False would let a model
    that returns its input look merely misdirected rather than idle.
    """
    if predicate not in DIRECTIONAL_EDIT_PREDICATES:
        raise PocketError(
            f"unknown directional edit predicate {predicate!r}; approved predicates are "
            f"{sorted(DIRECTIONAL_EDIT_PREDICATES)}. The predicate list is frozen configuration: "
            f"a predicate invented at scoring time describes the output rather than testing it.")
    desc_name, min_delta = DIRECTIONAL_EDIT_PREDICATES[predicate]
    pm = Chem.MolFromSmiles(parent_smiles) if parent_smiles else None
    cm = Chem.MolFromSmiles(candidate_smiles) if candidate_smiles else None
    if pm is None or cm is None:
        return None
    if mol_key(parent_smiles).key == mol_key(candidate_smiles).key:
        return None                      # echo: no edit was made in any direction
    f = _DESCRIPTORS[desc_name]
    try:
        delta = f(cm) - f(pm)
    except Exception:
        return None
    return delta >= min_delta if min_delta > 0 else delta <= min_delta


# ---------------------------------------------------------------------------------------------
# Component 2: APPROPRIATE UNIQUE EDITS PER ATTEMPT
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class EditYield:
    """What one arm proposed, counted three ways that must not be conflated."""
    attempts: int                 # SCHEDULED draws -- the denominator, never the returned count
    returned: int                 # how many came back
    unique_edits: int             # distinct canonical molecules that are not the parent
    appropriate_unique_edits: int # of those, the ones making the prespecified directional edit
    opposed_unique_edits: int     # of those, the ones making its OPPOSITE
    undecidable: int              # distinct candidates the predicate could not judge
    n_echo: int

    @property
    def appropriate_per_attempt(self) -> Optional[float]:
        """Appropriate distinct edits per SCHEDULED attempt.

        Divided by the schedule, not by what came back: a method that returns 3 of its 50 draws
        has produced 3 edits out of 50 chances, and dividing by 3 would pay it for failing.
        """
        return (self.appropriate_unique_edits / self.attempts) if self.attempts else None

    @property
    def opposed_per_attempt(self) -> Optional[float]:
        return (self.opposed_unique_edits / self.attempts) if self.attempts else None

    def as_row(self) -> Dict[str, object]:
        d = asdict(self)
        d["appropriate_per_attempt"] = self.appropriate_per_attempt
        d["opposed_per_attempt"] = self.opposed_per_attempt
        return d


def edit_yield(parent_smiles: str, candidates: Sequence[str], predicate: Optional[str],
               attempts: int) -> EditYield:
    """Count distinct appropriate edits in one arm, over the SCHEDULED attempt budget.

    "Unique" is canonical identity, so one molecule drawn five times is one edit; "per attempt"
    keeps the five draws in the denominator. Those two together are the measurement: a sampler
    that spends fifty draws on one good edit and a sampler that finds fifty is not the same
    sampler, and either count alone hides one of them.
    """
    seen = set()
    n_echo = appropriate = opposed = undecidable = 0
    pkey = mol_key(parent_smiles).key
    opposite = OPPOSED_PREDICATES.get(predicate) if predicate else None
    for c in candidates:
        key = mol_key(c).key
        if key is None:
            continue
        if pkey is not None and key == pkey:
            n_echo += 1
            continue
        if key in seen:
            continue
        seen.add(key)
        if predicate is None:
            continue
        verdict = edit_satisfies(predicate, parent_smiles, c)
        if verdict is None:
            undecidable += 1
        elif verdict:
            appropriate += 1
        if opposite is not None and edit_satisfies(opposite, parent_smiles, c):
            opposed += 1
    return EditYield(attempts=int(attempts), returned=len(list(candidates)),
                     unique_edits=len(seen), appropriate_unique_edits=appropriate,
                     opposed_unique_edits=opposed, undecidable=undecidable, n_echo=n_echo)



# ---------------------------------------------------------------------------------------------
# Components 3-5: the matched contrasts, each with PAIRED uncertainty and eligible counts
# ---------------------------------------------------------------------------------------------
#: The three contrasts, each naming the pair of conditions it compares and what a reader should
#: conclude. They are separate rows and are never averaged into a single "pocket effect".
POCKET_CONTRASTS = (
    # (name, condition_a (the control), condition_b (the arm), what the sign means)
    ("consensus_versus_absent_gain", POCKET_OMITTED, CONSENSUS_GEOMETRY,
     "positive: a PREDICTED pocket beats no pocket. This is the prospective question, since "
     "prospective use never has a crystal. It is NOT the crystal-vs-nothing comparison and must "
     "not be quoted as one."),
    ("alternative_pose_robustness", POCKET_GIVEN, ALTERNATIVE_POSE,
     "near zero: the result survives a different plausible pose of the SAME pocket. A large "
     "magnitude either way means the measurement is reading the pose, not the pocket, and the "
     "other contrasts inherit that instability."),
    ("counterfactual_redirection", POCKET_GIVEN, COUNTERFACTUAL_POCKET,
     "negative and large: a pocket from a DIFFERENT protein redirects the chemistry away from "
     "the approved edit. Near zero is the falsification: the model is not reading the pocket, and "
     "no gain from the other contrasts is then evidence of structural reasoning."),
)


def paired_arms_between(rows: Sequence[PocketQuery], cond_a: str,
                        cond_b: str) -> List[tuple]:
    """(a_row, b_row) per query where BOTH named conditions are available.

    ``paired_arms`` pairs everything against ``pocket_given``, which cannot express
    consensus-versus-ABSENT: that contrast has pocket_omitted as its control. Pairing stays
    per query in every case -- a condition available on half the subset must never be compared
    against a control measured on all of it.
    """
    for c in (cond_a, cond_b):
        if c not in POCKET_CONDITIONS:
            raise PocketError(f"unknown pocket condition {c!r}")
    a_by_q = {r.query_id: r for r in rows
              if r.condition == cond_a and r.unavailable_reason is None}
    out = []
    for r in rows:
        if r.condition != cond_b or r.unavailable_reason is not None:
            continue
        a = a_by_q.get(r.query_id)
        if a is not None:
            out.append((a, r))
    return out


def jaccard(a: Sequence[str], b: Sequence[str]) -> Optional[float]:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return None
    return len(sa & sb) / len(sa | sb)


def paired_contrast(diffs: Sequence[float], alpha: float = 0.05) -> Dict[str, object]:
    """Mean paired difference with a bootstrap CI and a sign-flip p, or an explicit absence.

    PAIRED, because the arms are matched by construction: the same query, the same parent, the
    same budget, one input changed. An unpaired interval over two independent means would be
    wider than the design warrants and would understate a real effect -- and, far worse here,
    would let a NULL look like mere lack of power. A null result is the expected outcome on this
    corpus and it has to be reportable as a null, which means the interval has to be the tight one
    the design earns.

    Fewer than two pairs yields no interval at all rather than a point estimate dressed as one.
    """
    d = [float(x) for x in diffs]
    out: Dict[str, object] = {
        "n_pairs": len(d),
        "mean_diff": (sum(d) / len(d)) if d else None,
        "ci_low": None, "ci_high": None, "p_value": None,
        "n_wins_b": sum(1 for x in d if x > 0),
        "n_wins_a": sum(1 for x in d if x < 0),
        "n_ties": sum(1 for x in d if x == 0),
        "alpha": alpha,
        "method": "paired bootstrap CI + sign-flip permutation",
    }
    if len(d) < 2:
        out["uncertainty_unavailable"] = (
            f"{len(d)} matched pair(s): an interval needs at least two. Reported as absent, not "
            "as a point estimate without one.")
        return out
    lo, hi = bootstrap_ci(d, alpha=alpha)
    out["ci_low"], out["ci_high"] = lo, hi
    out["p_value"] = permutation_test(d)
    out["excludes_zero"] = bool(lo > 0 or hi < 0)
    return out


def compute_pocket_panel(
    rows: Sequence[PocketQuery],
    candidates: Dict[str, Sequence[str]],
    queries: Sequence[Dict[str, object]],
    attempts: int,
) -> Dict[str, object]:
    """The PRIMARY pocket panel: directional edit yield per arm, then the three contrasts.

    ``queries`` must carry each query's prespecified ``approved_edit`` -- the directional
    predicate the pocket is claimed to imply, with the date it was fixed on. A query without one
    is NOT scored on the directional panel and is counted in ``n_ineligible_no_predicate``: the
    predicate is the hypothesis, and choosing it after seeing which direction the arms happened to
    move would make the panel a description of the output. Ineligible queries are COUNTED, never
    dropped -- a panel computed on the three queries that happened to have a predicate, reported
    beside a subset of forty, is a different experiment.
    """
    by_id = {str(q.get("query_id")): q for q in queries}
    predicates: Dict[str, Optional[str]] = {}
    prespecified: Dict[str, Optional[str]] = {}
    ineligible: List[Dict[str, object]] = []
    for qid, q in sorted(by_id.items()):
        spec = q.get("approved_edit")
        if not spec:
            predicates[qid] = None
            ineligible.append({"query_id": qid,
                               "reason": "no prespecified approved directional edit"})
            continue
        if not isinstance(spec, dict):
            raise PocketError(f"query {qid}: approved_edit must be an object")
        name = str(spec.get("predicate") or "")
        if name not in DIRECTIONAL_EDIT_PREDICATES:
            raise PocketError(
                f"query {qid}: approved_edit names {name!r}, which is not an approved directional "
                f"predicate. Approved: {sorted(DIRECTIONAL_EDIT_PREDICATES)}")
        if not spec.get("prespecified_on"):
            raise PocketError(
                f"query {qid}: approved_edit must record 'prespecified_on'. A direction chosen "
                f"after seeing which way the arms moved is a description of the result, not a "
                f"test of it -- the same rule the improvement criterion already carries.")
        predicates[qid] = name
        prespecified[qid] = str(spec.get("prespecified_on"))

    # --- per-arm directional edit yield -------------------------------------------------------
    per_arm: List[Dict[str, object]] = []
    yields: Dict[tuple, EditYield] = {}
    for r in sorted(rows, key=lambda x: (x.query_id, x.condition)):
        key = arm_candidate_key(r.query_id, r.condition)
        cands = list(candidates.get(key) or [])
        pred = predicates.get(r.query_id)
        ey = edit_yield(r.parent_smiles, cands, pred, attempts)
        yields[(r.query_id, r.condition)] = ey
        per_arm.append({
            "query_id": r.query_id, "condition": r.condition,
            "available": r.unavailable_reason is None,
            "unavailable_reason": r.unavailable_reason,
            "predicate": pred, "predicate_prespecified_on": prespecified.get(r.query_id),
            "opposed_predicate": OPPOSED_PREDICATES.get(pred) if pred else None,
            **ey.as_row(),
        })

    # --- the three matched contrasts ----------------------------------------------------------
    contrasts: List[Dict[str, object]] = []
    for name, cond_a, cond_b in [(n, a, b) for n, a, b, _ in POCKET_CONTRASTS]:
        meaning = next(m for n2, _, _, m in POCKET_CONTRASTS if n2 == name)
        pairs = paired_arms_between(rows, cond_a, cond_b)
        diffs: List[float] = []
        redirection: List[float] = []
        per_query: List[Dict[str, object]] = []
        n_ineligible = n_unscored = 0
        for a_row, b_row in pairs:
            qid = a_row.query_id
            if predicates.get(qid) is None:
                n_ineligible += 1
                per_query.append({"query_id": qid, "eligible": False,
                                  "reason": "no prespecified approved directional edit"})
                continue
            ya, yb = yields[(qid, cond_a)], yields[(qid, cond_b)]
            va, vb = ya.appropriate_per_attempt, yb.appropriate_per_attempt
            if va is None or vb is None:
                n_unscored += 1
                per_query.append({"query_id": qid, "eligible": True, "scored": False,
                                  "reason": "no scheduled attempt budget for this arm"})
                continue
            diffs.append(vb - va)
            ka = [mol_key(c).key for c in (candidates.get(arm_candidate_key(qid, cond_a)) or [])]
            kb = [mol_key(c).key for c in (candidates.get(arm_candidate_key(qid, cond_b)) or [])]
            j = jaccard([k for k in ka if k], [k for k in kb if k])
            if j is not None:
                redirection.append(1.0 - j)
            per_query.append({
                "query_id": qid, "eligible": True, "scored": True,
                "predicate": predicates[qid],
                f"{cond_a}_appropriate_per_attempt": va,
                f"{cond_b}_appropriate_per_attempt": vb,
                "diff": vb - va,
                "edit_set_jaccard": j,
                "edit_set_redirection": (None if j is None else 1.0 - j),
            })
        stats = paired_contrast(diffs)
        contrasts.append({
            "contrast": name, "control_condition": cond_a, "arm_condition": cond_b,
            "interpretation": meaning,
            "n_arms_paired": len(pairs),
            "n_eligible": len(pairs) - n_ineligible,
            "n_ineligible_no_predicate": n_ineligible,
            "n_unscored": n_unscored,
            "mean_edit_set_redirection": (sum(redirection) / len(redirection)
                                          if redirection else None),
            "per_query": per_query,
            **stats,
        })

    avail = manifest_report(rows)
    return {
        "primary_measure": ("appropriate unique directional edits per SCHEDULED attempt, against "
                            "each query's own prespecified approved edit"),
        "maxtan_role": ("SECONDARY. MaxTan is a nearest-neighbour diagnostic against the reference "
                        "set; it cannot distinguish the direction of an edit, and the measured "
                        "pocket ablation on this corpus moves it by about 0.013 Tc. It is "
                        "reported beside the panel and decides nothing."),
        "scheduled_attempts": int(attempts),
        "n_queries": len(by_id),
        "n_eligible_queries": sum(1 for v in predicates.values() if v is not None),
        "n_ineligible_queries": len(ineligible),
        "ineligible_queries": ineligible,
        "availability": avail,
        "per_arm_edit_yield": per_arm,
        "contrasts": contrasts,
    }


def falsification_from_panel(redirection: Dict[str, object],
                             absent_gain: Dict[str, object]) -> Dict[str, object]:
    """The falsification verdict, from the DIRECTIONAL panel rather than from MaxTan.

    The question is whether a pocket from a different protein redirects the chemistry. v4 answered
    it by comparing two MaxTan deltas about 0.013 Tc apart -- a scorer that cannot see the
    direction of an edit, deciding whether the model reads direction from the pocket. Here the
    comparison is between the counterfactual contrast's own paired interval and zero.

    ``unavailable`` whenever the interval does not exist. That is a statement about the subset, not
    a verdict, and must never be read as either outcome.
    """
    n = (redirection or {}).get("n_pairs") or 0
    if not redirection or n < 2 or redirection.get("ci_low") is None:
        return {"verdict": "unavailable",
                "n_pairs": n,
                "note": ("the counterfactual contrast has no paired interval (fewer than two "
                         "matched, eligible queries), so the falsification test was not run. This "
                         "is a statement about the subset, not a result.")}
    lo, hi = redirection["ci_low"], redirection["ci_high"]
    if lo <= 0 <= hi:
        return {"verdict": "not_reading_pocket",
                "n_pairs": n,
                "mean_diff": redirection.get("mean_diff"),
                "ci": [lo, hi], "p_value": redirection.get("p_value"),
                "edit_set_redirection": redirection.get("mean_edit_set_redirection"),
                "consensus_versus_absent_gain": (absent_gain or {}).get("mean_diff"),
                "note": ("a pocket from a DIFFERENT protein changes the approved-edit yield by an "
                         "amount whose paired interval includes zero: the model is not reading "
                         "the pocket, and no gain in the other contrasts is evidence of "
                         "structural reasoning.")}
    return {"verdict": "discriminates",
            "n_pairs": n,
            "mean_diff": redirection.get("mean_diff"),
            "ci": [lo, hi], "p_value": redirection.get("p_value"),
            "edit_set_redirection": redirection.get("mean_edit_set_redirection"),
            "consensus_versus_absent_gain": (absent_gain or {}).get("mean_diff"),
            "note": ("a wrong protein measurably redirects the approved-edit yield, as structural "
                     "use would predict. This licenses reading the other contrasts; it does not "
                     "by itself establish any of them.")}


def falsification_check(counterfactual_delta: Optional[float],
                        omitted_delta: Optional[float],
                        tolerance: float = 0.005) -> Dict[str, object]:
    """Is a positive pocket result believable?

    If scrambling the protein entirely (counterfactual) moves the score no more than removing it
    (omitted), the model is not reading the pocket, and any apparent benefit from the real pocket
    is not evidence of structural reasoning. Returns a verdict, never a pass/fail gate: the
    numbers are reported either way.
    """
    if counterfactual_delta is None or omitted_delta is None:
        return {"verdict": "unavailable",
                "note": "both the counterfactual and omitted arms are needed to falsify"}
    if abs(counterfactual_delta) <= abs(omitted_delta) + tolerance:
        return {"verdict": "not_reading_pocket",
                "counterfactual_delta": counterfactual_delta,
                "omitted_delta": omitted_delta,
                "note": ("a wrong protein costs no more than no protein, so pocket-conditioned "
                         "gains are not evidence of structural reasoning")}
    return {"verdict": "discriminates",
            "counterfactual_delta": counterfactual_delta,
            "omitted_delta": omitted_delta,
            "note": "a wrong protein is worse than no protein, as structural use would predict"}


def write_manifest(rows: Sequence[PocketQuery], path: str, seed: int = POCKET_SEED) -> None:
    with open(path, "w") as fh:
        fh.write(json.dumps({"_meta": {"seed": seed, "n_rows": len(rows),
                                       "conditions": list(POCKET_CONDITIONS),
                                       "same_protein_identity": SAME_PROTEIN_IDENTITY}}) + "\n")
        for r in rows:
            fh.write(json.dumps(r.as_row(), sort_keys=True) + "\n")
