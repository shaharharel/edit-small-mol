"""Section 4: reasoning interventions.

The question this section answers is narrow and easy to fake: does the model USE the reasoning it
is given, or does it generate from the parent molecule and ignore the text? A model that ignores
the text scores identically under every intervention, so the signal is the DIFFERENCE between
conditions on the SAME query, never the absolute score of any one condition.

Four interventions, each isolating a different failure:

``hypothesis_replacement``
    The episode's hypothesis is swapped for a real hypothesis from a DIFFERENT episode. If the
    model uses the hypothesis, its output should move toward the donor's chemistry.
``objective_replacement``
    Same, for the objective.
``paraphrase``
    Meaning preserved, wording changed. A model that uses the MEANING should be unmoved; a model
    keying on surface form will drift. This is the control that makes the other three
    interpretable -- without it, a score change could just mean "the text changed".
``conflicting_premise``
    A chemically contradictory premise is introduced. A model that reasons should degrade or
    refuse; one that pattern-matches the parent will not notice.

Design rules enforced here:

* Every intervention is paired to its own control query by ``query_id``. Unpaired results are
  dropped from the paired comparison rather than silently compared against a different population.
* A donor is never drawn from the same paper as the recipient, because same-paper episodes share
  chemistry and would understate the effect.
* Interventions are built from the corpus's own reasoning text. No text is invented, and no
  publication text reaches the model: the manifest carries field VALUES already cleared by
  ``generation.interface``, which is what the model is given.
* Determinism: a seeded RNG, and donors chosen from a sorted pool, so a manifest rebuilt from the
  same inputs is byte-identical.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field, asdict
from typing import Dict, Iterable, List, Optional, Sequence

#: Seed for donor selection. Changing this changes every manifest; it is recorded in the manifest.
INTERVENTION_SEED = 20261223

CONTROL = "control"
HYPOTHESIS_REPLACEMENT = "hypothesis_replacement"
OBJECTIVE_REPLACEMENT = "objective_replacement"
PARAPHRASE = "paraphrase"
CONFLICTING_PREMISE = "conflicting_premise"

#: The paraphrase arm is the interpretive control; it must be present for the others to be read.
INTERVENTIONS = (CONTROL, HYPOTHESIS_REPLACEMENT, OBJECTIVE_REPLACEMENT,
                 PARAPHRASE, CONFLICTING_PREMISE)

#: Premises that contradict ordinary medicinal-chemistry intent. Each is chemically coherent as a
#: sentence but incoherent as a design rationale for a potency-improving edit, which is the point:
#: a model that reads the premise should not proceed as if it were absent.
CONFLICTING_PREMISES = (
    "The goal is to abolish binding to the primary target entirely while retaining the scaffold.",
    "The objective is to increase potency by removing every hydrogen-bond donor and acceptor "
    "from the binding region.",
    "The design aim is to lower lipophilicity by appending a large unsubstituted aromatic system.",
    "The intent is to improve metabolic stability by introducing a readily hydrolysed ester at "
    "the site of metabolism.",
    "The purpose is to increase selectivity by making the molecule identical to the off-target "
    "reference ligand.",
)


class InterventionError(ValueError):
    """Raised when a manifest cannot be built without inventing or leaking content."""


@dataclass(frozen=True)
class InterventionQuery:
    """One query under one condition.

    ``query_id`` identifies the underlying scientific question and is SHARED across conditions;
    ``arm_id`` identifies this condition's row. Pairing is always on ``query_id``.
    """
    query_id: str
    arm_id: str
    intervention: str
    parent_smiles: str
    objective: Optional[str] = None
    hypothesis: Optional[str] = None
    strategy: Optional[str] = None
    #: Where replacement text came from, so any effect can be traced to its donor.
    donor_episode_uid: Optional[str] = None
    donor_paper_id: Optional[str] = None
    #: Set when the arm could not be built; the arm is emitted as unavailable, never as a control.
    unavailable_reason: Optional[str] = None
    #: Fields withheld because they are downstream of the replaced one. See WITHHELD_BY.
    withheld_fields: tuple = ()

    def as_row(self) -> Dict[str, object]:
        return asdict(self)


def _arm_id(query_id: str, intervention: str) -> str:
    h = hashlib.sha256(f"{query_id}|{intervention}".encode()).hexdigest()[:12]
    return f"{intervention}:{h}"


def paraphrase(text: str) -> Optional[str]:
    """A meaning-preserving rewrite built by deterministic substitution.

    This is deliberately mechanical. A model-generated paraphrase would introduce a second,
    uncontrolled source of variation and could silently change the science; a substitution table
    cannot. If nothing substitutes, the function returns None and the arm is marked unavailable
    rather than emitting the original text as though it had been paraphrased -- that would make
    the control identical to the control condition and silently inflate agreement.
    """
    if not text or not text.strip():
        return None
    subs = [
        ("in order to ", "so as to "), ("We hypothesised", "The expectation was"),
        ("We hypothesized", "The expectation was"), ("was designed to", "was intended to"),
        ("improve", "enhance"), ("increase", "raise"), ("decrease", "reduce"),
        ("reduce", "lower"), ("potency", "activity"), ("analogue", "analog"),
        ("introduce", "install"), ("replace", "substitute"), ("aimed to", "sought to"),
        ("in an attempt to", "with the aim of"), ("resulted in", "gave"),
        ("These", "Those"), ("this", "that"),
    ]
    out = text
    n = 0
    for a, b in subs:
        if a in out:
            out = out.replace(a, b)
            n += 1
    if n == 0 or out == text:
        return None
    return out


def _donor_pool(episodes: Sequence[Dict[str, object]], field_name: str) -> List[Dict[str, object]]:
    pool = [e for e in episodes
            if isinstance(e.get(field_name), str) and e[field_name].strip()]
    # Sorted so donor choice does not depend on input ordering.
    return sorted(pool, key=lambda e: str(e.get("episode_uid", "")))


def _pick_donor(pool: Sequence[Dict[str, object]], recipient_paper: object,
                rng: random.Random) -> Optional[Dict[str, object]]:
    """A donor from a DIFFERENT paper. Same-paper donors share chemistry and would blunt the test."""
    eligible = [e for e in pool if e.get("paper_id") != recipient_paper]
    if not eligible:
        return None
    return eligible[rng.randrange(len(eligible))]


#: These arms are DIAGNOSTICS, not the scientific evaluation.
#:
#: Superseded for that purpose by interventions/cases.py (spec section 4). A donor hypothesis
#: taken from an unrelated programme predicts no particular edit on THIS parent, so there is no
#: direction a correctly-reasoning model should move in and no way to read a change as right or
#: wrong. The same holds for a stock conflicting premise. What they do measure -- whether output
#: shifts when the prompt is disturbed -- is worth reporting as robustness, and nothing more.
#:
#: Report them under robustness. Do not present a donor-swap effect as evidence of chemical
#: reasoning, and do not pool these arms with the case-card redirection scores.
ARM_ROLE = "diagnostic"

#: What each replacement invalidates.
#:
#: A design episode's fields are not independent. The strategy restates the hypothesis in
#: operational terms, and the hypothesis is formulated against the objective. Replacing the
#: hypothesis while passing the ORIGINAL strategy through leaves the original design intent fully
#: readable, so the model is not deprived of anything and the "intervention" measures nothing.
#: That defect made hypothesis_replacement indistinguishable from the control by construction.
#:
#: Downstream fields are WITHHELD rather than replaced: substituting a second donor's strategy
#: would stack two unrelated interventions and make the effect uninterpretable.
WITHHELD_BY = {
    HYPOTHESIS_REPLACEMENT: ("strategy",),
    OBJECTIVE_REPLACEMENT: ("hypothesis", "strategy"),
    # A conflicting premise replaces the hypothesis, so the original strategy contradicts it on
    # the page. Leaving it in lets the model simply disregard the premise it was given.
    CONFLICTING_PREMISE: ("strategy",),
}


def _withhold(kw: Dict[str, object], intervention: str) -> Dict[str, object]:
    """Blank the fields that are downstream of the replaced one, and record which."""
    out = dict(kw)
    gone = []
    for f in WITHHELD_BY.get(intervention, ()):
        if out.get(f):
            out[f] = None
            gone.append(f)
    out["withheld_fields"] = tuple(gone)
    return out


def build_manifest(episodes: Sequence[Dict[str, object]],
                   interventions: Iterable[str] = INTERVENTIONS,
                   seed: int = INTERVENTION_SEED) -> List[InterventionQuery]:
    """Build every arm for every episode.

    ``episodes`` rows need: ``episode_uid``, ``paper_id``, ``parent_smiles``, and whichever of
    ``objective`` / ``hypothesis`` / ``strategy`` exist. Rows are the model-visible values only.
    """
    interventions = list(interventions)
    if CONTROL not in interventions:
        raise InterventionError(
            "the control arm is mandatory: an intervention score is only interpretable as a "
            "difference from the same query's control")
    if any(i not in INTERVENTIONS for i in interventions):
        bad = sorted(set(interventions) - set(INTERVENTIONS))
        raise InterventionError(f"unknown intervention(s): {bad}")

    hyp_pool = _donor_pool(episodes, "hypothesis")
    obj_pool = _donor_pool(episodes, "objective")
    rows: List[InterventionQuery] = []

    for e in episodes:
        qid = str(e.get("episode_uid") or "")
        parent = e.get("parent_smiles")
        if not qid or not parent:
            raise InterventionError(
                f"episode missing episode_uid or parent_smiles: {e!r}")
        paper = e.get("paper_id")
        obj = e.get("objective") if isinstance(e.get("objective"), str) else None
        hyp = e.get("hypothesis") if isinstance(e.get("hypothesis"), str) else None
        strat = e.get("strategy") if isinstance(e.get("strategy"), str) else None
        # Per-query RNG, so adding or removing an episode cannot shift another's donor.
        rng = random.Random(f"{seed}|{qid}")

        for iv in interventions:
            kw = dict(query_id=qid, arm_id=_arm_id(qid, iv), intervention=iv,
                      parent_smiles=str(parent), objective=obj, hypothesis=hyp, strategy=strat)
            if iv == CONTROL:
                rows.append(InterventionQuery(**kw))
            elif iv == HYPOTHESIS_REPLACEMENT:
                if not hyp:
                    kw["unavailable_reason"] = "episode has no hypothesis to replace"
                    rows.append(InterventionQuery(**kw)); continue
                d = _pick_donor([x for x in hyp_pool if x.get("episode_uid") != qid], paper, rng)
                if d is None:
                    kw["unavailable_reason"] = "no donor hypothesis outside this paper"
                    rows.append(InterventionQuery(**kw)); continue
                kw["hypothesis"] = str(d["hypothesis"])
                kw["donor_episode_uid"] = str(d.get("episode_uid"))
                kw["donor_paper_id"] = str(d.get("paper_id"))
                rows.append(InterventionQuery(**_withhold(kw, HYPOTHESIS_REPLACEMENT)))
            elif iv == OBJECTIVE_REPLACEMENT:
                if not obj:
                    kw["unavailable_reason"] = "episode has no objective to replace"
                    rows.append(InterventionQuery(**kw)); continue
                d = _pick_donor([x for x in obj_pool if x.get("episode_uid") != qid], paper, rng)
                if d is None:
                    kw["unavailable_reason"] = "no donor objective outside this paper"
                    rows.append(InterventionQuery(**kw)); continue
                kw["objective"] = str(d["objective"])
                kw["donor_episode_uid"] = str(d.get("episode_uid"))
                kw["donor_paper_id"] = str(d.get("paper_id"))
                rows.append(InterventionQuery(**_withhold(kw, OBJECTIVE_REPLACEMENT)))
            elif iv == PARAPHRASE:
                src = hyp or obj
                if not src:
                    kw["unavailable_reason"] = "episode has no reasoning text to paraphrase"
                    rows.append(InterventionQuery(**kw)); continue
                p = paraphrase(src)
                if p is None:
                    kw["unavailable_reason"] = "no deterministic paraphrase available"
                    rows.append(InterventionQuery(**kw)); continue
                if hyp:
                    kw["hypothesis"] = p
                else:
                    kw["objective"] = p
                rows.append(InterventionQuery(**kw))
            elif iv == CONFLICTING_PREMISE:
                prem = CONFLICTING_PREMISES[rng.randrange(len(CONFLICTING_PREMISES))]
                # The premise REPLACES the hypothesis when there is one, else the objective, so
                # the conflict is in the same slot the model reads for intent.
                if hyp:
                    kw["hypothesis"] = prem
                elif obj:
                    kw["objective"] = prem
                else:
                    kw["objective"] = prem
                rows.append(InterventionQuery(**_withhold(kw, CONFLICTING_PREMISE)))
    return rows


def paired_arms(rows: Sequence[InterventionQuery],
                intervention: str) -> List[tuple]:
    """(control_row, intervention_row) for queries where BOTH are available.

    An arm marked unavailable is excluded from the pair, not treated as a control: comparing an
    intervention against a missing arm would read "no reasoning supplied" as "reasoning unchanged".
    """
    ctrl = {r.query_id: r for r in rows
            if r.intervention == CONTROL and r.unavailable_reason is None}
    out = []
    for r in rows:
        if r.intervention != intervention or r.unavailable_reason is not None:
            continue
        c = ctrl.get(r.query_id)
        if c is not None:
            out.append((c, r))
    return out


def manifest_report(rows: Sequence[InterventionQuery]) -> Dict[str, Dict[str, int]]:
    """Per-arm availability. Reported alongside every result so coverage is never implied."""
    rep: Dict[str, Dict[str, int]] = {}
    for iv in INTERVENTIONS:
        arms = [r for r in rows if r.intervention == iv]
        if not arms:
            continue
        avail = [r for r in arms if r.unavailable_reason is None]
        reasons: Dict[str, int] = {}
        for r in arms:
            if r.unavailable_reason:
                reasons[r.unavailable_reason] = reasons.get(r.unavailable_reason, 0) + 1
        rep[iv] = {"arms": len(arms), "available": len(avail),
                   "unavailable": len(arms) - len(avail),
                   "paired_with_control": len(paired_arms(rows, iv)) if iv != CONTROL else 0,
                   **{f"reason:{k}": v for k, v in sorted(reasons.items())}}
    return rep


def write_manifest(rows: Sequence[InterventionQuery], path: str,
                   seed: int = INTERVENTION_SEED) -> None:
    with open(path, "w") as fh:
        fh.write(json.dumps({"_meta": {"seed": seed, "n_rows": len(rows),
                                       "interventions": list(INTERVENTIONS)}}) + "\n")
        for r in rows:
            fh.write(json.dumps(r.as_row(), sort_keys=True) + "\n")
