"""The two rule baselines: `random_edit` and `frequent_edit`.

They share everything except the sampling weights. `random_edit` draws uniformly among applicable
transforms; `frequent_edit` draws proportional to the number of DISTINCT TRAINING PAPERS supporting
each transform. Site selection, legality, serialisation and budget accounting are identical, so a
difference between the two is a difference in the prior and nothing else.

THE BUDGET RULES, which are what make these honest controls rather than flattering ones:

* An attempt is SPENT whatever it returns. An invalid product, a no-match, a duplicate and a parent
  copy each consume one of the K scheduled attempts. Re-drawing until something valid appears would
  report the retry loop's validity rate, not the method's.
* Every attempt is emitted, including failures. A caller counting only the successes would compute
  yield against a denominator that silently shrank.
* Seeds are per (query, condition, seed, attempt_index). Two seeds must not share a stream, or
  their results are correlated in a way that defeats the point of running three.

These are deliberately weak baselines. The point is to establish what a method with NO understanding
of the objective recovers from the same parent, so that a goal-conditioned method's recovery can be
read against it. A rule baseline that quietly re-drew, or that knew the test transforms, would set
that floor too high and make every real method look worse than it is.
"""
from __future__ import annotations

import random
from collections import Counter

from .ids import attempt_rng_seed
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .vocabulary import (TransformVocabulary, fragment_query, normalise_dummy,
                         reaction_pattern)

#: Status values written for every scheduled attempt. "ok" is the ONLY one that may score.
STATUS_OK = "ok"
STATUS_NO_MATCH = "no_match"          # nothing in the vocabulary applied at the chosen site
STATUS_INVALID = "invalid"            # a product WAS built and it is chemically unusable

#: Reasons that mean "this transform does not apply here", NOT "the method produced garbage".
#:
#: A mined fragment does not carry its local environment: "[1*]S >> [1*]O" learned from a thioether
#: cannot apply to a sulfonamide sulfur, because that S bears (N)(=O)=O which the edit would drop.
#: Charging that as an INVALID product understates the control's validity -- the spec counts
#: no-match and invalid separately, and conflating them reports the vocabulary's coverage as the
#: method's chemistry.
INAPPLICABLE_REASONS = ("no_product", "atoms_not_conserved", "no_match_at_site")
STATUS_ERROR = "error"                # the adapter itself failed

#: TWO DIFFERENT FACTS WEAR THE `no_match` STATUS, and which one a residual belongs to decides
#: whose defect it is. Merging them is not a rounding error; it inverts the verdict.
#:
#: UNCOVERED    the vocabulary offered NOTHING for this parent. That is vocabulary coverage.
#: INCONSISTENT the vocabulary offered something and execution then disagreed with it. That is
#:              OUR defect -- eligibility and the reaction were built from different premises.
#:
#: Recorded on the attempt rather than re-derived downstream. It was re-derived downstream, by
#: each consumer separately, from `status == "no_match" and n_applicable_transforms > 0`; a rule
#: spelled out in three places is a rule that holds in two of them.
NO_MATCH_UNCOVERED = "uncovered"
NO_MATCH_INCONSISTENT = "inconsistent"


@dataclass
class Attempt:
    """One scheduled attempt. Emitted whatever happened, so the denominator stays honest."""

    query_id: str
    method: str
    condition: str
    seed: int
    attempt_index: int
    status: str
    product_smiles_raw: str = ""
    transform_before: str = ""
    transform_after: str = ""
    n_applicable_transforms: int = 0
    n_sites_for_chosen: int = 0
    is_parent_copy: bool = False
    note: str = ""
    #: Empty for every status but ``no_match``; then one of the two constants above.
    no_match_kind: str = ""

    def as_dict(self) -> dict:
        return dict(self.__dict__)


# =================================================================================================
# Accounting
#
# THE DEFECT THIS EXISTS TO PREVENT. `run_rule_baseline_yield.py` kept a single `zero_applicable`
# counter and incremented it inside `for cond in ("random_edit", "frequent_edit")`. A parent the
# vocabulary cannot touch was therefore counted once per METHOD, and the doubled total was
# published under the name `parents_with_zero_applicable`. The shipped full-build artifact reports
# TWO uncovered parents where the per-parent rows hold ONE, and the reduced artifact reports FOUR
# where they hold TWO.
#
# The number was wrong in two compounding ways: it counted method rows, and it was then read
# against a denominator of parents. So the counts below each carry the UNIT they count and the
# denominator they are over, and `as_dict` refuses to emit a count whose unit and denominator unit
# disagree. A bare integer is what let a row count be read as a parent count.
# =================================================================================================

@dataclass
class RuleBaselineAccounting:
    """The rule-baseline no-match accounting, with every denominator stated.

    Parents are counted by DISTINCT PARENT and attempts by ATTEMPT. The two never share a
    denominator, which is the whole point.
    """

    n_attempts: int = 0
    n_parents: int = 0
    n_methods: int = 0
    n_method_rows: int = 0
    ok_attempts: int = 0
    invalid_attempts: int = 0
    error_attempts: int = 0
    no_match_attempts: int = 0
    uncovered_attempts: int = 0
    inconsistent_attempts: int = 0
    uncovered_parents: int = 0
    uncovered_parent_ids: Tuple[str, ...] = ()
    inconsistent_parents: int = 0
    unclassified_no_match: int = 0

    def as_dict(self) -> dict:
        def rec(value: int, unit: str) -> dict:
            den = {"attempts": self.n_attempts, "parents": self.n_parents,
                   "method_rows": self.n_method_rows}[unit]
            return {"value": value, "unit": unit, "denominator": den,
                    "denominator_unit": unit,
                    "rate": (value / den) if den else None}

        return {
            "denominators": {
                "attempts": self.n_attempts,
                "parents": self.n_parents,
                "methods": self.n_methods,
                "method_rows": self.n_method_rows,
            },
            "counts": {
                "ok_attempts": rec(self.ok_attempts, "attempts"),
                "invalid_attempts": rec(self.invalid_attempts, "attempts"),
                "error_attempts": rec(self.error_attempts, "attempts"),
                "no_match_attempts": rec(self.no_match_attempts, "attempts"),
                "uncovered_attempts": rec(self.uncovered_attempts, "attempts"),
                "inconsistent_attempts": rec(self.inconsistent_attempts, "attempts"),
                "uncovered_parents": rec(self.uncovered_parents, "parents"),
                "inconsistent_parents": rec(self.inconsistent_parents, "parents"),
            },
            "uncovered_parent_ids": list(self.uncovered_parent_ids),
            "note": (
                "uncovered = the vocabulary offered nothing for that parent (vocabulary "
                "coverage). inconsistent = it offered something and execution disagreed (our "
                "defect). They are reported separately because the verdict depends on which. "
                "Parent counts are over DISTINCT PARENTS; a parent run under two methods is one "
                "parent, not two."
            ),
        }


def account_attempts(attempts, *, parent_key=None) -> RuleBaselineAccounting:
    """Account a population of attempts without ever conflating a row with a parent.

    ``parent_key`` maps an attempt to the identity of its parent and defaults to ``query_id``.
    It is a parameter rather than an assumption because the yield script keyed parents on
    ``smiles[:24]``; two parents sharing a 24-character prefix would merge into one and the
    accounting would under-report with no sign that it had. Supplying the key makes that choice
    the caller's, and visible.
    """
    if parent_key is None:
        def parent_key(a):                                    # noqa: ANN001
            return a.query_id

    attempts = list(attempts)
    parents, methods, rows = set(), set(), set()
    uncovered_parents, inconsistent_parents = set(), set()
    n = Counter()
    for a in attempts:
        p = parent_key(a)
        parents.add(p)
        methods.add(a.method)
        rows.add((p, a.method))
        n[a.status] += 1
        if a.status == STATUS_NO_MATCH:
            if a.no_match_kind == NO_MATCH_UNCOVERED:
                n["uncovered"] += 1
                uncovered_parents.add(p)
            elif a.no_match_kind == NO_MATCH_INCONSISTENT:
                n["inconsistent"] += 1
                inconsistent_parents.add(p)
            else:
                # Never silently folded into either bucket: an unlabelled no_match is exactly
                # the ambiguity this module exists to remove, so it is surfaced as its own count.
                n["unclassified"] += 1

    return RuleBaselineAccounting(
        n_attempts=len(attempts),
        n_parents=len(parents),
        n_methods=len(methods),
        n_method_rows=len(rows),
        ok_attempts=n[STATUS_OK],
        invalid_attempts=n[STATUS_INVALID],
        error_attempts=n[STATUS_ERROR],
        no_match_attempts=n[STATUS_NO_MATCH],
        uncovered_attempts=n["uncovered"],
        inconsistent_attempts=n["inconsistent"],
        uncovered_parents=len(uncovered_parents),
        uncovered_parent_ids=tuple(sorted(uncovered_parents)),
        inconsistent_parents=len(inconsistent_parents),
        unclassified_no_match=n["unclassified"],
    )


def _mapped(frag: str, attach: str = "*") -> str:
    """Rewrite a fragment's attachment point as mapped atom :1 for a reaction SMARTS.

    Delegates to `vocabulary.reaction_pattern` so that the template which FIRES and the query which
    decides ELIGIBILITY are built by one routine. They were built by two near-identical copies,
    which is a difference waiting to happen and did happen: the query substituted only the first
    attachment spelling, the reaction substituted all of them.
    """
    return reaction_pattern(frag, attach)


def _apply(parent: str, before: str, after: str, site_index: int, attach: str = "*"):
    """Apply one directed transform at one site. Returns (smiles, "") or (None, reason).

    Implemented as a MAPPED REACTION, not a substructure replacement.

    ReplaceSubstructs was wrong here and wrong in a way that passed every obvious check. The
    attachment point in a fragment is a MARKER, not an atom to be replaced: a query of "[*]C"
    matches two atoms -- the wildcard and the carbon -- so the replacement overwrote the
    scaffold's own ring carbon with a dummy. It produced molecules like "Nc1cc*(Cl)cc1": a broken
    aromatic ring with a dummy atom welded into it.

    Those strings are VALID SMILES and parse and sanitise without complaint, so validity and
    uniqueness would both have looked healthy while every generated molecule was chemically
    meaningless. Writing the transform as "[*:1]C>>[*:1]Cl" keeps the mapped attachment atom and
    changes only the fragment, which is what a directed local substitution means.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")

    mol = Chem.MolFromSmiles(parent)
    if mol is None:
        return None, "parent_unparseable"
    try:
        rxn = AllChem.ReactionFromSmarts(f"{_mapped(before, attach)}>>{_mapped(after, attach)}")
    except Exception as exc:
        return None, f"transform_unparseable:{exc}"
    if rxn is None:
        return None, "transform_unparseable"

    try:
        products = rxn.RunReactants((mol,))
    except Exception as exc:                                  # pragma: no cover - rdkit internals
        return None, f"reaction_failed:{exc}"
    if not products:
        return None, "no_product"

    # ---- site selection happens BEFORE validation, and that order is the point.
    #
    # This loop used to sanitise every product, DROP the ones that failed, deduplicate what was
    # left and only then index into it. Three separate forms of retrospective selection hid in
    # those four lines: a site whose product would not sanitise was silently skipped so the draw
    # landed on a different site's product; symmetry-collapsing the survivors changed the
    # denominator the draw was taken over; and an attempt that should have been SPENT on invalid
    # chemistry came back carrying a valid molecule from elsewhere in the molecule. The baseline's
    # validity rate would then have described the filter, not the chemistry -- the same error the
    # module docstring forbids for resampling, committed one level down.
    #
    # So: order the raw products deterministically, pick one, and judge that one. A product that
    # does not sanitise is the answer to the draw that selected it.
    # RDKit enumerates products in MATCH order, and `site_index` is a position in exactly that
    # enumeration (see TransformVocabulary._clean_matches). So the list is used AS RETURNED.
    #
    # It was briefly sorted by product SMILES "for determinism", which silently undid the whole
    # point: sorting permutes the list the index refers to, so the attempt lands on a different
    # site than the one that was drawn and recorded. RunReactants is already deterministic for a
    # given molecule and template because GetSubstructMatches is, so the sort bought nothing and
    # cost the correspondence.
    if site_index >= len(products):
        # The eligible-site enumeration and the reaction's product enumeration disagree. Wrapping
        # with a modulo would hide that behind a plausible-looking result at the wrong site, so it
        # is reported as OUR failure (STATUS_ERROR), never as the baseline's chemistry.
        return None, (f"site_enumeration_mismatch:site_{site_index}_but_"
                      f"{len(products)}_products")
    chosen = products[site_index][0]

    try:
        Chem.SanitizeMol(chosen)
        smi = Chem.MolToSmiles(chosen, isomericSmiles=True)
    except Exception as exc:
        return None, f"product_invalid:{type(exc).__name__}"
    if not smi:
        return None, "product_invalid:empty"
    if "*" in smi:
        # A dummy reaching the product means the mapping failed; such a molecule must never score.
        return None, "product_contains_dummy"

    # ---- multi-component parents: RunReactants returns ONLY the component it matched.
    #
    # A salted parent such as "CCO.Cl" comes back as "CCN", not "CCN.Cl" -- the counterion is
    # dropped wholesale. The conservation gate below then subtracts the fragment from the WHOLE
    # parent, finds the product short by exactly the counterion, and rejects a perfectly correct
    # edit as `atoms_not_conserved`. Measured consequence on the shipped rule streams: 198 of 420
    # residual attempts, concentrated in just 2 of 48 parents, both of which scored 0/50 on BOTH
    # rule methods for this reason alone. The vocabulary had offered 55 and 586 applicable
    # transforms respectively; none of them could ever have produced a scored row.
    #
    # The reacting component is identified from the product's own `react_atom_idx` back-pointers
    # rather than guessed, and the untouched components are carried through verbatim. The
    # reaction is still run on the WHOLE molecule so that RunReactants' enumeration -- which
    # `site_index` indexes into -- is byte-for-byte the one it was before; running it per
    # component would permute that enumeration and land the draw on a different site, which is
    # the exact failure the comment above warns about.
    #
    # For a SINGLE-component parent `untouched` is empty and every line below reduces to the
    # original computation. That is the property the regression test pins.
    react_scope, untouched, scope_err = _react_scope(mol, chosen, parent)
    if scope_err:
        return None, scope_err

    # ---- atom conservation: the edit must replace the fragment, not consume the molecule.
    #
    # The attachment wildcard is unconstrained, so a reaction template can match with [*:1] on the
    # FRAGMENT side instead of the scaffold side. The unmapped atom then deleted carries the whole
    # molecule away with it: a 20-heavy-atom parent came back as "C[N+](=O)[O-]" (nitromethane),
    # and "[1*]O >> [1*]C" returned "CC".
    #
    # Those are valid, sanitisable molecules. They pass every structural check and would be counted
    # toward validity, uniqueness, diversity and novelty -- a baseline emitting ethane would score
    # as diverse. Only the atom count reveals it, so the count is a hard gate rather than a warning.
    #
    # The gate is applied WITHIN the reacting component. It keeps its full strength there: the
    # nitromethane case is a single-component collapse and is still caught.
    exp = _heavy(react_scope) - _frag_heavy(before) + _frag_heavy(after)
    got = _heavy(smi)
    if got != exp:
        return None, f"atoms_not_conserved:expected_{exp}_got_{got}"
    if untouched:
        smi = ".".join([smi] + untouched)
    return smi, ""


def _react_scope(mol, chosen, parent: str):
    """Resolve which component of ``mol`` the reaction edited.

    Returns ``(react_scope_smiles, untouched_component_smiles, error)``. Extracted from
    ``_apply`` so the unresolvable case can be tested directly -- inline, its only test was a
    reimplementation of the same arithmetic, which cannot fail when the production code breaks.

    For a single-component parent this returns ``(parent, [], "")`` and the caller's arithmetic
    is bit-for-bit what it was before multi-component support existed.
    """
    from rdkit import Chem
    frags = Chem.GetMolFrags(mol)
    if len(frags) <= 1:
        return parent, [], ""
    touched = {int(a.GetProp("react_atom_idx")) for a in chosen.GetAtoms()
               if a.HasProp("react_atom_idx")}
    owning = [i for i, grp in enumerate(frags) if touched & set(grp)]
    if len(owning) != 1:
        # Either nothing mapped back, or the edit spans components. Neither is a salt, and
        # neither may be silently reassembled: reported rather than guessed.
        return None, [], ("multicomponent_scope_unresolved:%d_components_touched_of_%d"
                          % (len(owning), len(frags)))
    parts = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    return (Chem.MolToSmiles(parts[owning[0]]),
            [Chem.MolToSmiles(f) for i, f in enumerate(parts) if i != owning[0]],
            "")


def _heavy(smiles: str) -> int:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles)
    return m.GetNumHeavyAtoms() if m is not None else -1


def _frag_heavy(frag: str) -> int:
    """Heavy atoms in a fragment, EXCLUDING its attachment dummy."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    import re as _re
    m = Chem.MolFromSmiles(_re.sub(r"\[[A-Za-z*]+:1\]", "[*]", _mapped(frag)))
    if m is None:
        return -1
    return sum(1 for a in m.GetAtoms() if a.GetAtomicNum() > 0)


def generate(
    vocab: TransformVocabulary,
    parent_smiles: str,
    *,
    query_id: str,
    method: str,
    condition: str = "direct",
    seed: int = 20261222,
    k: int = 100,
) -> List[Attempt]:
    """Run K scheduled attempts for one parent.

    ``method`` selects the prior: "random_edit" (uniform) or "frequent_edit" (paper support).
    Nothing else differs between them.
    """
    if method == "random_edit":
        weights_all = vocab.weights_uniform()
    elif method == "frequent_edit":
        weights_all = vocab.weights_by_paper_support()
    else:
        raise ValueError(f"unknown rule method {method!r}")

    # `applicable_detailed` carries each eligible site's POSITION in the reaction's own product
    # enumeration. Without it a site drawn here indexes a different site there.
    applicable = vocab.applicable_detailed(parent_smiles)
    out: List[Attempt] = []

    for i in range(k):
        # One stream per (query, condition, seed, attempt). Deriving each attempt's randomness from
        # the full tuple keeps seeds independent; a single shared generator would correlate them.
        #
        # The seed comes from ids.attempt_rng_seed rather than from the id STRING. Those were one
        # and the same before 2026-12-25, so a truncated query_id merged two parents in the counts
        # and fused their random streams at once. See baselines/ids.py.
        rng = random.Random(attempt_rng_seed(query_id, condition, seed, i))

        if not applicable:
            out.append(Attempt(query_id=query_id, method=method, condition=condition, seed=seed,
                               attempt_index=i, status=STATUS_NO_MATCH,
                               n_applicable_transforms=0,
                               no_match_kind=NO_MATCH_UNCOVERED,
                               note="no transform in the vocabulary matches this parent"))
            continue

        idxs = [t[0] for t in applicable]
        w = [weights_all[j] for j in idxs]
        chosen_pos = rng.choices(range(len(applicable)), weights=w, k=1)[0]
        _, transform, site_positions, _matches = applicable[chosen_pos]
        n_sites = len(site_positions)
        # Uniform over THIS transform's eligible sites, then translated to the position the
        # reaction will enumerate it at.
        site = site_positions[rng.randrange(n_sites)] if n_sites else 0

        smi, reason = _apply(parent_smiles, transform.before, transform.after, site,
                             getattr(transform, "attach", "*"))
        if smi is None:
            # Spent either way -- a free re-draw would measure the retry loop, not the method.
            # But WHY it failed decides which rate it belongs to.
            inapplicable = any(reason.startswith(x) for x in INAPPLICABLE_REASONS)
            if reason.startswith("site_enumeration_mismatch"):
                status = STATUS_ERROR
            elif inapplicable:
                status = STATUS_NO_MATCH
            else:
                status = STATUS_INVALID
            out.append(Attempt(query_id=query_id, method=method, condition=condition, seed=seed,
                               attempt_index=i,
                               status=status,
                               # `applicable` was non-empty to reach here, so a no_match at this
                               # site is eligibility and execution disagreeing -- ours, not the
                               # vocabulary's coverage.
                               no_match_kind=(NO_MATCH_INCONSISTENT
                                              if status == STATUS_NO_MATCH else ""),
                               transform_before=transform.before, transform_after=transform.after,
                               n_applicable_transforms=len(applicable), n_sites_for_chosen=n_sites,
                               note=reason))
            continue

        is_copy = _same_molecule(smi, parent_smiles)
        out.append(Attempt(query_id=query_id, method=method, condition=condition, seed=seed,
                           attempt_index=i, status=STATUS_OK, product_smiles_raw=smi,
                           transform_before=transform.before, transform_after=transform.after,
                           n_applicable_transforms=len(applicable), n_sites_for_chosen=n_sites,
                           is_parent_copy=is_copy,
                           note="product equals parent" if is_copy else ""))
    return out


def _same_molecule(a: str, b: str) -> bool:
    """Structure comparison, not string comparison: two spellings of one molecule are one copy."""
    from ..molkey import mol_key
    try:
        return mol_key(a).key == mol_key(b).key
    except Exception:
        return a == b
