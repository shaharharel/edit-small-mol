"""Edit region E -- OPTIONAL, DISABLED BY DEFAULT.

E IS A SET OF POSITIONS IN X TOUCHED BY THE TRANSFORMATION.
It is not a reaction template, not a unique edit string, and not a requirement that
the pair be a matched molecular pair.  Nothing here produces a transform rule, and
nothing here rejects an example from the rest of training: a pair that cannot be
E-labelled is still a perfectly good M1/M2/M3 example (see ``EditRegionLabel.scored``
and the ``preserved_for_other_losses`` field of the coverage report).

STATUS: off.  ``EditRegionConfig.enabled`` defaults to False and
``edit_region_aux_loss`` returns ``None`` in that state.  ``apply_aux`` returns the
*same tensor object* it was given, so a trainer that opts in with::

    aux = edit_region_aux_loss(cfg, ...)          # None while disabled
    total = apply_aux(total, cfg, aux)            # returns `total` unchanged

is bit-identical to a trainer that has never heard of this file.  That identity is
what ``test_edit_region.py::test_disabled_is_bit_identical`` asserts, by object
identity rather than by numeric comparison.

THE MASKED / NEGATIVE DISTINCTION IS IN THE DATA STRUCTURE, NOT A CONVENTION
---------------------------------------------------------------------------
An unassigned atom is NOT a negative.  Writing that down as a comment and then
building a target vector with ``zeros()`` is the single easiest way to produce a
quietly wrong metric here: every atom the mapper could not resolve silently becomes
"definitely not edited", the head is rewarded for predicting nothing, and precision
looks excellent.  So ``EditRegionLabel`` carries three *disjoint* sets --
``positive``, ``negative``, ``masked`` -- whose union is checked in ``__post_init__``
to be exactly ``range(n_parent_atoms)``.  There is no constructor path that produces
a label without stating, for every atom, which of the three it is.  ``as_target()``
returns ``(target, mask)`` and the mask is derived from the sets, never defaulted.

Deleted parent atoms are recorded SEPARATELY in ``deleted_parent_atoms``.  The spec
labels *retained* atoms adjacent to added/removed fragments, so a deleted atom is not
a positive by that definition -- but it is obviously touched, so it cannot be a
negative either.  Default ``deleted_policy='mask'``; ``'positive'`` is available and
the choice is recorded on the label.

LEFT UNSCORED, DELIBERATELY
---------------------------
pure stereo changes, scaffold replacement with little common core, unresolved salts /
multi-fragment inputs, mapping timeout, and non-equivalent ambiguous maps.  Each gets
an explicit ``unscored_reason``.  ``site_of_change`` in the W4 pipeline was stereo-
blind and let counterions become ligand atoms; both of those are refused here up
front rather than mapped badly.

PREDICTION SIDE
---------------
Only X and permitted plan/context features.  E is derived from Y offline, FOR LABELS
ONLY -- ``derive_edit_region`` is never called on the inference path, and
``EditRegionHead.forward`` has no argument that could carry Y.  Parent-atom hidden
states are pooled over a VERIFIED span map (``build_parent_atom_span_map`` +
``verify_parent_atom_span_map``, which refuse rather than guess) and scored against a
projected end-of-plan state.  That plan state is included explicitly because a causal
parent token sits BEFORE the hypothesis in the sequence and therefore cannot see it:
without it the head would be scoring "which atom looks editable", not "which atom
this plan edits".

NEVER PASS TRUE E TO THE GENERATOR AT EVALUATION.  The head predicts; the generator
is conditioned on predicted positions only if that second step is ever enabled, and
``assert_no_true_e_at_eval`` exists to make a violation loud.

MEASURED MAP COVERAGE ON D5K (Claude arm, 2026-12-25)
-----------------------------------------------------
SUPERSESSION: these are 77.2% / 72.3%.  An earlier round of this measurement reported
74.5% / 69.9% for the same two quantities and those numbers are WITHDRAWN -- they were
taken before ``max_candidate_maps`` was raised to 24**2, when the total cap rejected
adamantane-class parents the per-side cap claimed to allow.  Nothing about the corpus
changed; a cap in this file did.  If two figures for map coverage are in circulation,
77.2% is the live one.

Source ``data/v93_claude2k_ingest/reference/pairs.csv`` via the snapshot at
``data/v93_d5k/claude_snapshot/pairs.csv`` (sha256 1821c1ec...): 66,395 pair rows,
61,623 pass use_structural AND structures_resolved AND NOT null_edit, 61,121 unique
directed (parent, product).  Random sample of 1,000, seed 20261222::

    scored (map coverage)                772 / 1,000   77.2%
      with a confident atom positive     723 / 1,000   72.3%   <- what the loss can use
      symmetry-class only                 49
    multi_fragment (unresolved salt)      71     <- see SALTS below
    mapping_timeout (at mcs_timeout_s=5)  47     <- a COMPUTE SETTING, not chemistry
    ambiguous_map (non-equivalent)        46
    ambiguous_map_unbounded               24
    little_common_core                    22
    pure_stereo_change                    18
    preserved for the other losses     1,000 / 1,000   100%

985 positive atoms over 772 scored pairs = 1.28 per pair, 1.08 regions per pair: the
labels are localized, which is what E is supposed to be.  Cost ~450 ms/pair, roughly
half of it spent on the 4.7% that exhaust the MCS budget.

The 47 timeouts are a function of ``mcs_timeout_s``, which defaults to 5.0 s on CPU.
They are not a statement that those transformations are unmappable; they are a
statement about a budget, and raising it would convert some of them at linear cost.
The budget was not tuned, because 4.7% is not where the headline is lost.

SALTS ARE A CROSS-CUTTING WEAKNESS, NOT A LOCAL ONE.
The 71 multi-fragment rejections (7.1%, the single largest unscored bucket) are
unresolved salts: a parent that parses as two fragments has no single frame to label
atoms in, so E declines rather than guessing which fragment is the ligand.  This is
worth stating once in the backlog rather than three times locally, because it has now
surfaced independently in at least two places that share no code: the baselines owner
found two of 48 baseline parents are salts whose counterion the applier silently
drops, costing 4.2% of that denominator.  Dropping a counterion and declining to label
are different failure modes of one missing capability -- the corpus has no canonical
desalting step.  A shared desalter would pay in both places at once; until there is
one, E's refusal is the conservative behaviour and the applier's drop is not.

Tightening the symmetry gate to cover deletion disagreements (not only positives)
changed these counts by nothing at all -- the same 772/723 before and after.  Real
chemistry does not produce that case often, because the product fixes the retained
element multiset, so disagreeing deletions are nearly always symmetry images.  The gate
is still correct to have; it is simply not what the remaining 22.8% is made of.

MEASURED SPAN-MAP CEILING ON THE PINNED TOKENIZER (same date)
-------------------------------------------------------------
``build_parent_atom_span_map`` + ``verify_parent_atom_span_map`` run against the
pinned Qwen2TokenizerFast (``data/covf_v93_runs/_tokenizer/ChemDFM-v2.0-14B``,
vocab 151,665) on 300 random real D5K parents, seed 20261222: 300/300 verified, 0
failed, and every atom's tokens decode to text carrying that atom's symbol.

But 5,844 of 10,726 atoms -- 54.5% -- sit in a ``span_map_collisions`` group, i.e.
share a BPE token with a neighbour.  Qwen2 merges ``CC``, ``CCC``, ``c1cc`` and the
like into single tokens, so for more than half of all atoms the head receives one
pooled vector for two or more atoms and MUST give them the same logit.  That is a
ceiling on per-atom precision with nothing to do with learning, and it is not a small
one.  Any per-atom E number must be read against it.

(This measurement also found a real defect in ``verify_parent_atom_span_map``: it used
to require monotonic token starts in atom-INDEX order, which ``_smilesAtomOutputOrder``
does not guarantee, and that rejected 5 of the 300 valid maps.  Fixed; see that
function's docstring and ``test_verify_accepts_atom_index_order_that_is_not_string_order``.)

77.2% is usable but it is NOT high enough to make E a load-bearing part of anything,
and the 22.8% that fails is not random -- salts, symmetric scaffolds and big
transformations are over-represented in it, so an E-conditioned model would be trained
on a biased slice.  It breaks down as 7.1% unresolved salts, 4.7% MCS timeouts, 7.0%
ambiguous maps and 4.0% scaffold-scale or stereo-only changes.

THE TWO CEILINGS COMPOUND, AND THE PRODUCT IS THE NUMBER TO QUOTE
-----------------------------------------------------------------
Map coverage and token addressability are ceilings on different axes, so a reader who
sees 77.2% alone will believe E is three-quarters usable.  It is not.  Both were
therefore re-measured TOGETHER on ONE sample of 400 pairs, seed 20261222, rather than
multiplied across two, because the product that matters is not "coverage x
addressability".  What the loss needs is a POSITIVE atom that does not share a BPE
token with a NEGATIVE one: two atoms in one token get one pooled vector and one logit,
so if their labels disagree no parameter setting satisfies both and the balanced BCE
just averages them.  A positive sharing a token with a MASKED atom is still perfectly
learnable, which a naive product wrongly counts as lost::

    pairs sampled                                400
    scored with at least one positive atom       297   74.3%   (72.3% on the 1,000)
    span map built AND verified                  297 / 297     0 failures
    atoms singleton (separately addressable)   3,677 / 8,394   43.8%
    positive atoms                               422
      learnable (no negative in their token)     252   59.7%
      sharing one logit with a NEGATIVE atom     170   40.3%   <- unlearnable, not hard
    PAIRS END-TO-END USABLE                      178 / 400     44.5%  +/- 4.9
    pairs losing every positive to a collision   119

44.5% is the number to quote.  Two wrong ways to reach it are worth naming, because
both are easy and both were nearly used.  Multiplying coverage by the COLLIDING share
(0.772 x 0.545) gives 42% and is simply the wrong factor -- that product is the mapped
AND colliding fraction, the bad part, and it lands near the right answer by accident.
Multiplying coverage by the ADDRESSABLE share (0.772 x 0.438 = 32.5%) uses the right
factors but still understates, because it assumes every collision destroys a positive
when only a collision with an opposite label does.  Only the joint measurement gets it
right, and the gap between 32.5% and 44.5% is a third of the usable corpus.

So E is roughly TWO-FIFTHS usable, not three-quarters, and the per-atom metrics are
capped on top of that: 40.3% of the positives that survive to the head cannot be
separated from a negative no matter what the model learns.

THE CORE STAYS INDEPENDENT OF E.  That is the reported outcome, not a defect queued
for repair.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field as _field
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Configuration.  DISABLED.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EditRegionConfig:
    """Off by default.  ``aux_weight`` is the spec's 0.1 starting point."""
    enabled: bool = False
    aux_weight: float = 0.1
    # Label derivation bounds.
    mcs_timeout_s: float = 5.0
    min_core_fraction: float = 0.5      # scaffold replacement -> unscored
    max_matches_per_side: int = 24
    # 24 ** 2: if both sides sit at the per-side cap, every combination is still
    # allowed.  A lower total cap makes the per-side cap a lie -- adamantane has 24
    # matches a side and 576 maps, and at a cap of 196 it came back
    # 'ambiguous_map_unbounded' despite being perfectly resolvable.  Each extra map
    # costs O(bonds), not O(atoms^2), so 576 of them is microseconds.
    max_candidate_maps: int = 576
    deleted_policy: str = 'mask'        # 'mask' | 'positive'
    # Second MCS pass with bond ORDER free (elements still exact).  Without it a
    # bond-order change never survives the strict core and the pair is thrown out as
    # "little common core" instead of labelled as the bond change it is.
    allow_any_bond_retry: bool = True
    # The relaxed pass runs when the strict core covers less than this fraction of the
    # parent.  1.0 (the default) means "whenever the strict core is not the whole
    # parent", which is nearly always and costs a second MCS per pair -- measured at
    # ~450 ms/pair over 1,000 real D5K pairs, of which roughly half is the 4.7% of
    # pairs that hit the 5 s MCS budget.  Lowering it to ~0.9 skips the retry for
    # ordinary single-atom edits; it also risks missing a bond-order change that sits
    # next to a substitution, so the safe default is 1.0 and the trade is explicit.
    any_bond_retry_core_fraction: float = 1.0
    # Head.
    proj_dim: int = 256
    # Second step, separate from the first: condition generation on PREDICTED sites.
    condition_generation_on_predicted: bool = False

    def __post_init__(self) -> None:
        if self.deleted_policy not in ('mask', 'positive'):
            raise ValueError("deleted_policy must be 'mask' or 'positive', got %r"
                             % (self.deleted_policy,))
        if self.condition_generation_on_predicted and not self.enabled:
            raise ValueError('cannot condition generation on predicted edit positions '
                             'while the edit-region head is disabled')


# ---------------------------------------------------------------------------
# The label.
# ---------------------------------------------------------------------------

UNSCORED_REASONS = (
    'parse_failure',
    'multi_fragment',          # unresolved salt / counterion
    'null_edit',               # X and Y identical
    'pure_stereo_change',      # graph-identical, stereo differs
    'mapping_timeout',
    'little_common_core',      # scaffold replacement
    'mcs_match_failed',
    'ambiguous_map',           # non-equivalent maps, nothing confident survives
    'ambiguous_map_unbounded', # too many candidate maps to compare
    'no_change_detected',      # mapped cleanly but no atom/bond difference found
)


@dataclass(frozen=True)
class EditRegionLabel:
    """Per-atom E labels over the PARENT (X) only.

    ``positive``, ``negative`` and ``masked`` partition ``range(n_parent_atoms)``.
    An unscored label puts every atom in ``masked`` -- it contributes nothing to the
    loss and nothing to the metrics, and it does NOT remove the example from the
    other losses.
    """
    n_parent_atoms: int
    positive: FrozenSet[int]
    negative: FrozenSet[int]
    masked: FrozenSet[int]
    deleted_parent_atoms: FrozenSet[int]
    # NOTE THE FRAME: these index the canonical PRODUCT, not the parent. They exist to
    # size the transformation (`change_size`), never to be scored -- the head only ever
    # predicts over parent positions, and E is defined over X.
    added_product_atoms: FrozenSet[int]
    changed_bonds: Tuple[Tuple[int, int, str], ...]   # (parent_i, parent_j, kind)
    n_regions: int
    scored: bool
    unscored_reason: Optional[str]
    deleted_policy: str
    map_source: Optional[str]   # 'mmp_core' | 'bounded_mcs' | 'bounded_mcs_any_bond'
    n_mapped_atoms: int
    # The canonical SMILES every atom index in this label refers to.  A span map built
    # from a different spelling of the same molecule is a different frame; pass this
    # string to `smiles_atom_char_spans` / `build_parent_atom_span_map`, or check with
    # `assert_label_matches_span_map`.
    parent_canonical_smiles: Optional[str] = None
    ambiguous_atoms: FrozenSet[int] = frozenset()
    # Symmetry-equivalent alternatives.  Each frozenset holds atoms that the candidate
    # maps disagree about but that are interchangeable by the parent's own graph
    # automorphisms (identical canonical rank), e.g. the two meta carbons of benzoic
    # acid.  These atoms are MASKED in the per-atom loss -- the spec permits either
    # masking them or scoring the class, and a per-atom BCE cannot express "exactly one
    # of these" -- and the CLASS is scored in `edit_region_metrics`, where a top-site
    # prediction landing anywhere in the class counts as a hit.  Picking one map
    # instead would make half the labels silently wrong.
    equivalence_classes: Tuple[FrozenSet[int], ...] = ()
    notes: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        all_atoms = set(range(self.n_parent_atoms))
        pos, neg, msk = set(self.positive), set(self.negative), set(self.masked)
        if pos & neg or pos & msk or neg & msk:
            raise ValueError('positive/negative/masked overlap: pos&neg=%r pos&msk=%r '
                             'neg&msk=%r' % (sorted(pos & neg), sorted(pos & msk),
                                             sorted(neg & msk)))
        union = pos | neg | msk
        if union != all_atoms:
            raise ValueError(
                'the three sets must partition every parent atom; missing %r, extra %r. '
                'An atom with no stated status would be silently defaulted somewhere '
                'downstream, and the default is always "negative".'
                % (sorted(all_atoms - union), sorted(union - all_atoms)))
        if self.scored and self.unscored_reason is not None:
            raise ValueError('scored label carries unscored_reason %r' % self.unscored_reason)
        if not self.scored:
            if self.unscored_reason not in UNSCORED_REASONS:
                raise ValueError('unscored_reason must be one of %r, got %r'
                                 % (UNSCORED_REASONS, self.unscored_reason))
            if pos or neg:
                raise ValueError('an unscored label must leave every atom masked; it has '
                                 '%d positive and %d negative' % (len(pos), len(neg)))

    # -- derived views -----------------------------------------------------
    @property
    def change_size(self) -> int:
        """Scale of the transformation: atoms removed + atoms added + bonds changed."""
        return (len(self.deleted_parent_atoms) + len(self.added_product_atoms)
                + len(self.changed_bonds))

    @property
    def change_stratum(self) -> str:
        n = self.change_size
        if not self.scored:
            return 'unscored'
        if n <= 2:
            return 'small_1_2'
        if n <= 6:
            return 'medium_3_6'
        return 'large_7plus'

    def as_target(self):
        """``(target, mask)`` float lists of length ``n_parent_atoms``.

        ``mask[i] == 0.0`` for every masked atom.  ``target[i]`` at a masked position
        is 0.0 only because something has to go there; the mask is what keeps it out
        of the loss, and ``masked_balanced_bce`` multiplies by it before any reduction.
        """
        target = [0.0] * self.n_parent_atoms
        mask = [0.0] * self.n_parent_atoms
        for i in self.positive:
            target[i], mask[i] = 1.0, 1.0
        for i in self.negative:
            target[i], mask[i] = 0.0, 1.0
        return target, mask

    def to_dict(self) -> dict:
        return {
            'n_parent_atoms': self.n_parent_atoms,
            'positive': sorted(self.positive),
            'negative': sorted(self.negative),
            'masked': sorted(self.masked),
            'deleted_parent_atoms': sorted(self.deleted_parent_atoms),
            'added_product_atoms': sorted(self.added_product_atoms),
            'changed_bonds': [list(b) for b in self.changed_bonds],
            'n_regions': self.n_regions,
            'scored': self.scored,
            'unscored_reason': self.unscored_reason,
            'deleted_policy': self.deleted_policy,
            'map_source': self.map_source,
            'n_mapped_atoms': self.n_mapped_atoms,
            'parent_canonical_smiles': self.parent_canonical_smiles,
            'ambiguous_atoms': sorted(self.ambiguous_atoms),
            'equivalence_classes': [sorted(c) for c in self.equivalence_classes],
            'change_size': self.change_size,
            'change_stratum': self.change_stratum,
            'notes': list(self.notes),
        }


def _unscored(n_atoms: int, reason: str, map_source: Optional[str] = None,
              notes: Sequence[str] = (),
              parent_canonical_smiles: Optional[str] = None) -> EditRegionLabel:
    return EditRegionLabel(
        n_parent_atoms=n_atoms, positive=frozenset(), negative=frozenset(),
        masked=frozenset(range(n_atoms)), deleted_parent_atoms=frozenset(),
        added_product_atoms=frozenset(), changed_bonds=(), n_regions=0,
        scored=False, unscored_reason=reason, deleted_policy='mask',
        map_source=map_source, n_mapped_atoms=0, notes=tuple(notes),
        parent_canonical_smiles=parent_canonical_smiles)


# ---------------------------------------------------------------------------
# Label derivation -- OFFLINE, FROM Y, FOR LABELS ONLY.
# ---------------------------------------------------------------------------


def _load_fast_mapper():
    """The repo's existing MMP atom mapper, imported under either layout.

    Tests run with ``PYTHONPATH=src`` (so the package is ``data.*``); scripts run from
    the repo root (so it is ``src.data.*``).  Both are tried rather than assuming one,
    because a silent ImportError here would send every MMP pair down the slow path
    and nothing would say so.
    """
    try:
        from data.mmp_atom_mapping_fast import extract_atom_mapping_fast
    except ImportError:
        from src.data.mmp_atom_mapping_fast import extract_atom_mapping_fast
    return extract_atom_mapping_fast


def _find_mcs(mol_a, mol_b, timeout_s: float, bond_mode: str = 'exact',
              ring_matches_ring_only: bool = True, complete_rings_only: bool = True):
    """Bounded common-subgraph match with conservative ring and bond handling.

    Module-level so a test can monkeypatch it to force the timeout branch; the
    timeout is enforced by RDKit itself (a Python-level budget), because macOS has
    no ``timeout`` binary and a subprocess per pair would cost more than the match.

    Conservative means: elements must match exactly (in BOTH modes), a ring atom only
    maps to a ring atom, and only complete rings are allowed in the core -- a
    permissive match would map a saturated ring onto an aromatic one and then report
    the whole ring as unchanged.  ``bond_mode='exact'`` additionally requires bond
    order and aromaticity to match; ``'any'`` frees bond order only, and is used only
    as the fallback described in ``derive_edit_region``.
    """
    from rdkit.Chem import rdFMCS
    bond_compare = (rdFMCS.BondCompare.CompareOrderExact if bond_mode == 'exact'
                    else rdFMCS.BondCompare.CompareAny)
    return rdFMCS.FindMCS(
        [mol_a, mol_b],
        timeout=max(1, int(math.ceil(timeout_s))),
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=bond_compare,
        ringMatchesRingOnly=ring_matches_ring_only,
        completeRingsOnly=complete_rings_only,
        matchValences=False,
        matchChiralTag=False,
    )


def _bond_kind(mol_a, mol_b, i, j, pi, pj) -> Optional[str]:
    """Compare the bond between two MAPPED parent atoms with the bond between their
    images.  Returns None when the bond is the same in both molecules."""
    ba = mol_a.GetBondBetweenAtoms(i, j)
    bb = mol_b.GetBondBetweenAtoms(pi, pj)
    if ba is None and bb is None:
        return None
    if ba is None:
        return 'bond_formed'
    if bb is None:
        return 'bond_broken'
    if ba.GetBondType() != bb.GetBondType():
        return 'bond_order_changed'
    if ba.GetIsAromatic() != bb.GetIsAromatic():
        return 'bond_aromaticity_changed'
    return None


def _label_from_map(mol_a, mol_b, amap: Dict[int, int]) -> Tuple[Set[int], Set[int],
                                                                 Set[int],
                                                                 List[Tuple[int, int, str]]]:
    """One candidate mapping -> (positive, deleted_parent, added_product, changed_bonds).

    positive = retained parent atoms adjacent to a deleted parent atom, retained parent
    atoms whose image is adjacent to an added product atom, and the endpoints of
    changed bonds between two mapped atoms.
    """
    retained = set(amap)
    deleted = set(range(mol_a.GetNumAtoms())) - retained
    image = set(amap.values())
    added = set(range(mol_b.GetNumAtoms())) - image

    positive: Set[int] = set()
    # retained atom adjacent to a removed fragment
    for i in retained:
        for nb in mol_a.GetAtomWithIdx(i).GetNeighbors():
            if nb.GetIdx() in deleted:
                positive.add(i)
                break
    # retained atom whose image is adjacent to an added fragment
    for i in retained:
        for nb in mol_b.GetAtomWithIdx(amap[i]).GetNeighbors():
            if nb.GetIdx() in added:
                positive.add(i)
                break
    # Endpoints of confidently mapped changed bonds.  Only pairs bonded in at least one
    # molecule can differ, so the candidates come from the two bond lists -- O(E), not
    # O(V^2) over every retained pair, which matters because this runs once per
    # candidate map and a symmetric molecule has dozens of those.
    inv = {v: k for k, v in amap.items()}
    candidates: Set[Tuple[int, int]] = set()
    for bond in mol_a.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i in retained and j in retained:
            candidates.add((min(i, j), max(i, j)))
    for bond in mol_b.GetBonds():
        bi, bj = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if bi in inv and bj in inv:
            i, j = inv[bi], inv[bj]
            candidates.add((min(i, j), max(i, j)))

    changed: List[Tuple[int, int, str]] = []
    for i, j in sorted(candidates):
        kind = _bond_kind(mol_a, mol_b, i, j, amap[i], amap[j])
        if kind is not None:
            changed.append((i, j, kind))
            positive.add(i)
            positive.add(j)
    return positive, deleted, added, changed


def _count_regions(mol_a, positive: Iterable[int]) -> int:
    """Connected components of the positive set in the parent graph.  Multiple
    disjoint regions are allowed and are counted, not merged."""
    pos = set(positive)
    seen: Set[int] = set()
    n = 0
    for start in sorted(pos):
        if start in seen:
            continue
        n += 1
        stack = [start]
        seen.add(start)
        while stack:
            cur = stack.pop()
            for nb in mol_a.GetAtomWithIdx(cur).GetNeighbors():
                k = nb.GetIdx()
                if k in pos and k not in seen:
                    seen.add(k)
                    stack.append(k)
    return n


def derive_edit_region(parent_smiles: str, product_smiles: str,
                       cfg: Optional[EditRegionConfig] = None,
                       mmp: Optional[dict] = None) -> EditRegionLabel:
    """Derive E for one (X, Y) pair.  OFFLINE.  LABELS ONLY.

    ``mmp`` -- when the caller already has MMP fragmentation for this pair
    (``core_smiles``, ``removed_fragment``, ``added_fragment``, ``num_cuts``) the
    existing fast mapper in ``src/data/mmp_atom_mapping_fast.py`` is used for the
    retained/removed/added split, which is ~84x faster than a fresh MCS.  The v9.3
    corpus is SAR pairs rather than MMP pairs, so this is the exception, not the rule,
    and the bounded MCS below is the normal path.
    """
    from rdkit import Chem

    cfg = cfg or EditRegionConfig()

    mol_a = Chem.MolFromSmiles(parent_smiles) if isinstance(parent_smiles, str) else None
    mol_b = Chem.MolFromSmiles(product_smiles) if isinstance(product_smiles, str) else None
    if mol_a is None or mol_b is None:
        return _unscored(mol_a.GetNumAtoms() if mol_a is not None else 0, 'parse_failure')

    # EVERY ATOM INDEX BELOW IS IN THE CANONICAL FRAME, and the label carries the
    # canonical string that defines it.  Without this the indices would follow whatever
    # order the INPUT string happened to use, while `smiles_atom_char_spans` only works
    # on the canonical string -- so a caller that canonicalized before building the span
    # map would attach every label to the wrong atom, silently.  Re-parsing the
    # canonical SMILES makes the two frames the same frame by construction, and
    # `assert_label_matches_span_map` lets a caller check it rather than assume it.
    parent_canonical = Chem.MolToSmiles(mol_a)
    product_canonical = Chem.MolToSmiles(mol_b)
    mol_a = Chem.MolFromSmiles(parent_canonical)
    mol_b = Chem.MolFromSmiles(product_canonical)
    if mol_a is None or mol_b is None:
        return _unscored(0, 'parse_failure', notes=['canonical SMILES did not re-parse'],
                         parent_canonical_smiles=parent_canonical)

    n_a = mol_a.GetNumAtoms()
    if n_a == 0:
        return _unscored(0, 'parse_failure', parent_canonical_smiles=parent_canonical)

    # Unresolved salts / mixtures.  A counterion mapped as a ligand atom is how
    # site_of_change went wrong before; refuse instead of mapping.
    if len(Chem.GetMolFrags(mol_a)) > 1 or len(Chem.GetMolFrags(mol_b)) > 1:
        return _unscored(n_a, 'multi_fragment', parent_canonical_smiles=parent_canonical)

    if parent_canonical == product_canonical:
        return _unscored(n_a, 'null_edit', parent_canonical_smiles=parent_canonical)
    flat_a = Chem.MolToSmiles(mol_a, isomericSmiles=False)
    flat_b = Chem.MolToSmiles(mol_b, isomericSmiles=False)
    if flat_a == flat_b:
        # Graph-identical, stereochemistry differs.  E is a set of POSITIONS; a graph
        # mapper cannot see this change at all, so it is left unscored rather than
        # reported as "no atoms edited".
        return _unscored(n_a, 'pure_stereo_change', parent_canonical_smiles=parent_canonical)

    # ---- candidate atom maps -------------------------------------------------
    map_source: str
    parent_matches: List[Tuple[int, ...]]
    product_matches: List[Tuple[int, ...]]

    fast_check: Optional[dict] = None
    if mmp and mmp.get('core_smiles'):
        extract_atom_mapping_fast = _load_fast_mapper()
        # The CANONICAL strings, not the inputs: the fast mapper returns atom indices
        # in the frame of whatever string it is handed, and every index in this function
        # is canonical-frame. Handing it `parent_smiles` made its `removed_atoms_A`
        # incomparable with `del_inter`, which the cross-check below then reported as a
        # mapper disagreement -- the same frame defect this canonicalization exists to
        # prevent, caught by its own guard.
        fast = fast_check = extract_atom_mapping_fast(
            parent_canonical, product_canonical, mmp['core_smiles'],
            mmp.get('removed_fragment', ''), mmp.get('added_fragment', ''),
            int(mmp.get('num_cuts', 1)))
        # The fast mapper FILTERS mapped_pairs to the edit neighbourhood once the core
        # exceeds 20 atoms, so its pair list is not a full correspondence; we take the
        # core query from MMP and match it ourselves to keep every mapped atom, then
        # cross-check the removed-atom split against the mapper's own answer below
        # (`fast_check`) so a disagreement is recorded rather than averaged away.
        core_clean = mmp['core_smiles']
        for k in range(1, 6):
            core_clean = core_clean.replace('[*:%d]' % k, '[H]')
        core_mol = Chem.MolFromSmiles(core_clean)
        if core_mol is None or not fast['mapped_pairs']:
            map_source = 'bounded_mcs'
            parent_matches, product_matches = [], []
        else:
            map_source = 'mmp_core'
            parent_matches = list(mol_a.GetSubstructMatches(
                core_mol, uniquify=False, maxMatches=cfg.max_matches_per_side + 1))
            product_matches = list(mol_b.GetSubstructMatches(
                core_mol, uniquify=False, maxMatches=cfg.max_matches_per_side + 1))
    else:
        map_source = 'bounded_mcs'
        parent_matches, product_matches = [], []

    extra_notes: List[str] = []
    if map_source == 'bounded_mcs':
        if cfg.mcs_timeout_s <= 0:
            return _unscored(n_a, 'mapping_timeout', 'bounded_mcs',
                             ['non-positive MCS budget'], parent_canonical_smiles=parent_canonical)
        min_core = max(1, cfg.min_core_fraction * n_a)
        # Pass 1 keeps bond order and aromaticity exact.  Pass 2 frees bond ORDER while
        # keeping elements exact: that is the only way a bond-order change (ring
        # saturation, alkyne->alkene) stays mappable, and every retained bond that
        # differs then lands in `changed_bonds` instead of being thrown away as a
        # scaffold replacement.  Recorded as a distinct map_source so a relaxed map is
        # never mistaken for a strict one.
        res = _find_mcs(mol_a, mol_b, cfg.mcs_timeout_s, bond_mode='exact')
        if getattr(res, 'canceled', False):
            return _unscored(n_a, 'mapping_timeout', 'bounded_mcs', parent_canonical_smiles=parent_canonical)
        # The relaxed pass can only ever match MORE atoms (it allows a superset of bond
        # pairings), so it is worth running whenever the strict core is not already the
        # whole parent, and the larger core wins.  Taking the first core that merely
        # clears min_core_fraction would accept a half-molecule map of CCCC#CCCC ->
        # CCCC=CCCC and then report the two halves as non-equivalently ambiguous,
        # instead of the one changed bond that it is.
        if cfg.allow_any_bond_retry and res.numAtoms < cfg.any_bond_retry_core_fraction * n_a:
            alt = _find_mcs(mol_a, mol_b, cfg.mcs_timeout_s, bond_mode='any')
            if getattr(alt, 'canceled', False):
                return _unscored(n_a, 'mapping_timeout', 'bounded_mcs_any_bond', parent_canonical_smiles=parent_canonical)
            if alt.smartsString and alt.numAtoms > res.numAtoms:
                extra_notes.append('bond order relaxed: core %d -> %d atoms'
                                   % (res.numAtoms, alt.numAtoms))
                res, map_source = alt, 'bounded_mcs_any_bond'
        if res is None or not res.smartsString or res.numAtoms == 0:
            return _unscored(n_a, 'little_common_core', map_source, ['MCS is empty'], parent_canonical_smiles=parent_canonical)
        if res.numAtoms < min_core:
            return _unscored(
                n_a, 'little_common_core', map_source,
                ['core %d/%d atoms < %.2f' % (res.numAtoms, n_a, cfg.min_core_fraction)], parent_canonical_smiles=parent_canonical)
        query = Chem.MolFromSmarts(res.smartsString)
        if query is None:
            return _unscored(n_a, 'mcs_match_failed', map_source,
                             ['MCS SMARTS did not parse'], parent_canonical_smiles=parent_canonical)
        parent_matches = list(mol_a.GetSubstructMatches(
            query, uniquify=False, maxMatches=cfg.max_matches_per_side + 1))
        product_matches = list(mol_b.GetSubstructMatches(
            query, uniquify=False, maxMatches=cfg.max_matches_per_side + 1))

    if not parent_matches or not product_matches:
        return _unscored(n_a, 'mcs_match_failed', map_source, parent_canonical_smiles=parent_canonical)
    if (len(parent_matches) > cfg.max_matches_per_side
            or len(product_matches) > cfg.max_matches_per_side):
        return _unscored(n_a, 'ambiguous_map_unbounded', map_source,
                         ['%d parent / %d product matches above the per-side cap %d'
                          % (len(parent_matches), len(product_matches),
                             cfg.max_matches_per_side)])
    if len(parent_matches) * len(product_matches) > cfg.max_candidate_maps:
        return _unscored(n_a, 'ambiguous_map_unbounded', map_source,
                         ['%d candidate maps above the cap %d'
                          % (len(parent_matches) * len(product_matches),
                             cfg.max_candidate_maps)])

    # ---- one label per candidate map, then reconcile -------------------------
    results = []
    seen_maps = set()
    n_size_mismatch = 0
    for pa in parent_matches:
        for pb in product_matches:
            if len(pa) != len(pb):
                n_size_mismatch += 1
                continue
            amap = dict(zip(pa, pb))
            key = tuple(sorted(amap.items()))
            if key in seen_maps:
                continue
            seen_maps.add(key)
            results.append(_label_from_map(mol_a, mol_b, amap))
    if not results:
        return _unscored(n_a, 'mcs_match_failed', map_source,
                         ['parent and product core matches have different sizes'], parent_canonical_smiles=parent_canonical)

    pos_sets = [r[0] for r in results]
    del_sets = [r[1] for r in results]
    add_sets = [r[2] for r in results]
    bond_sets = [frozenset((min(i, j), max(i, j), k) for i, j, k in r[3]) for r in results]

    pos_inter = set.intersection(*[set(s) for s in pos_sets])
    pos_union = set.union(*[set(s) for s in pos_sets])
    del_inter = set.intersection(*[set(s) for s in del_sets])
    del_union = set.union(*[set(s) for s in del_sets])

    ambiguous = (pos_union - pos_inter) | (del_union - del_inter)
    notes: List[str] = list(extra_notes)
    if len(results) > 1:
        notes.append('%d candidate maps' % len(results))

    # Are the alternatives symmetry-equivalent, or genuinely different answers?
    # ``CanonicalRankAtoms(breakTies=False)`` gives equal ranks to atoms interchangeable
    # by the molecule's own automorphisms, so this is a graph fact, not a guess.  If
    # every candidate map produces the same MULTISET of ranks, the maps differ only by
    # a symmetry of X and the disagreement is an equivalence class.  If the rank
    # multisets differ, the maps are making different claims and the pair is left
    # unscored, because masking cannot repair a wrong answer.
    equivalence_classes: Tuple[FrozenSet[int], ...] = ()
    if ambiguous:
        ranks = list(Chem.CanonicalRankAtoms(mol_a, breakTies=False))
        # THE SIGNATURE MUST COVER EVERY DISAGREEMENT IT IS GATING.  An earlier version
        # built it from the positive sets alone, so two maps that agreed on every
        # positive atom but deleted DIFFERENT atoms produced one signature trivially,
        # passed the gate, and emitted scored=True with a deletion set intersected down
        # to whatever the maps happened to share -- wrong change_size, wrong stratum,
        # and a negative set derived from an unvetted map family.  Added atoms and
        # changed bonds live in the product, where parent ranks say nothing, so those
        # are compared by count, which is enough to catch a disagreement.
        def _sig(k):
            pos, dele, add, bonds = results[k]
            return (tuple(sorted(ranks[i] for i in pos)),
                    tuple(sorted(ranks[i] for i in dele)),
                    len(add), len(bonds))
        sigs = {_sig(k) for k in range(len(results))}
        if len(sigs) != 1:
            return _unscored(
                n_a, 'ambiguous_map', map_source,
                notes + ['%d candidate maps disagree non-equivalently (%d distinct '
                         'canonical-rank signatures over positives, deletions, added '
                         'count and bond-change count)' % (len(results), len(sigs))],
                parent_canonical_smiles=parent_canonical)
        # Classes are built from the POSITIVE disagreement only.  Deletion-derived
        # ambiguity stays masked and out of `equivalence_classes`, because
        # `edit_region_metrics` credits a top-site prediction landing anywhere in a
        # class -- and under deleted_policy='mask' a deleted atom is explicitly not a
        # positive, so crediting one would inflate the class metric with exactly the
        # atoms the policy excludes.
        pos_ambiguous = pos_union - pos_inter
        by_rank: Dict[int, Set[int]] = {}
        for i in pos_ambiguous:
            by_rank.setdefault(ranks[i], set()).add(i)
        equivalence_classes = tuple(frozenset(v) for _, v in sorted(by_rank.items())
                                    if len(v) > 1)
        notes.append('%d atoms masked as mapping-ambiguous, of which %d in %d '
                     'symmetry-equivalent positive classes'
                     % (len(ambiguous), sum(len(c) for c in equivalence_classes),
                        len(equivalence_classes)))

    if not pos_inter and not equivalence_classes and pos_union:
        return _unscored(n_a, 'ambiguous_map', map_source,
                         notes + ['no atom is positive under every candidate map'], parent_canonical_smiles=parent_canonical)
    if not pos_union and not del_union and not set.union(*[set(s) for s in add_sets]):
        return _unscored(n_a, 'no_change_detected', map_source, notes, parent_canonical_smiles=parent_canonical)

    # Everything agreed on is confident; `deleted` follows the configured policy.
    positive = set(pos_inter)
    deleted = set(del_inter)
    if cfg.deleted_policy == 'positive':
        positive |= deleted
        masked = set(ambiguous) - positive
    else:
        masked = (set(ambiguous) | deleted) - positive
    negative = set(range(n_a)) - positive - masked

    # Atoms every candidate map retains.  del_union is "deleted under at least one
    # map", so its complement is the set mapped under every map.
    n_mapped = n_a - len(del_union)

    added_inter = set.intersection(*[set(s) for s in add_sets])
    bonds_inter = frozenset.intersection(*bond_sets) if bond_sets else frozenset()

    if fast_check is not None:
        # The repo's MMP mapper and this core match must agree on which parent atoms
        # left.  They can disagree when the MMP core and the substructure match pick
        # different symmetry images; that is information, so it is recorded, not hidden.
        fast_removed = set(fast_check.get('removed_atoms_A') or ())
        if fast_removed != del_inter:
            notes.append('mmp mapper removed %d atoms, core match %d; symmetric '
                         'difference %d' % (len(fast_removed), len(del_inter),
                                            len(fast_removed ^ del_inter)))

    return EditRegionLabel(
        n_parent_atoms=n_a,
        positive=frozenset(positive),
        negative=frozenset(negative),
        masked=frozenset(masked),
        deleted_parent_atoms=frozenset(deleted),
        added_product_atoms=frozenset(added_inter),
        changed_bonds=tuple(sorted(bonds_inter)),
        n_regions=_count_regions(mol_a, positive),
        scored=True,
        unscored_reason=None,
        deleted_policy=cfg.deleted_policy,
        map_source=map_source,
        n_mapped_atoms=n_mapped,
        ambiguous_atoms=frozenset(ambiguous),
        equivalence_classes=equivalence_classes,
        notes=tuple(notes),
        parent_canonical_smiles=parent_canonical,
    )


def derive_edit_region_table(pairs: Sequence[dict],
                             cfg: Optional[EditRegionConfig] = None) -> dict:
    """Derive E for many pairs and report MAP COVERAGE WITH ITS DENOMINATOR.

    ``pairs`` -- dicts with ``parent_smiles``, ``product_smiles`` and any identifiers
    to carry through (``pair_uid``, ``paper_id``, ...).

    Zero labelled atoms is a bug until proven real, so the report prints the count of
    every unscored reason next to the denominator rather than a single rate.
    ``preserved_for_other_losses`` is always the full denominator: an example that
    cannot be E-labelled is still trained on by M1/M2/M3.
    """
    cfg = cfg or EditRegionConfig()
    labels: List[Tuple[dict, EditRegionLabel]] = []
    reasons: Dict[str, int] = {}
    strata: Dict[str, int] = {}
    sources: Dict[str, int] = {}
    n_pos_atoms = 0
    n_neg_atoms = 0
    n_masked_atoms = 0
    n_atoms = 0
    n_class_only = 0
    for row in pairs:
        lab = derive_edit_region(row.get('parent_smiles'), row.get('product_smiles'),
                                 cfg, row.get('mmp'))
        labels.append((row, lab))
        if lab.scored:
            reasons['scored'] = reasons.get('scored', 0) + 1
            sources[lab.map_source or 'none'] = sources.get(lab.map_source or 'none', 0) + 1
            if not lab.positive:
                # Every positive it has is inside a symmetry class, so the per-atom loss
                # skips this label entirely.  Counted separately: calling it "covered"
                # without saying so would overstate the trainable label count.
                n_class_only += 1
        else:
            reasons[lab.unscored_reason] = reasons.get(lab.unscored_reason, 0) + 1
        strata[lab.change_stratum] = strata.get(lab.change_stratum, 0) + 1
        n_pos_atoms += len(lab.positive)
        n_neg_atoms += len(lab.negative)
        n_masked_atoms += len(lab.masked)
        n_atoms += lab.n_parent_atoms

    n = len(pairs)
    n_scored = reasons.get('scored', 0)
    report = {
        'n_pairs': n,
        'n_scored': n_scored,
        'map_coverage': (n_scored / n) if n else None,
        'map_coverage_denominator': n,
        # Labels the per-atom loss can actually use: scored AND holding at least one
        # confident positive atom outside a symmetry class.
        'n_scored_with_atom_positives': n_scored - n_class_only,
        'n_scored_class_only': n_class_only,
        'trainable_label_coverage': ((n_scored - n_class_only) / n) if n else None,
        'reason_counts': reasons,
        'map_source_counts': sources,
        'change_stratum_counts': strata,
        'atoms': {'total': n_atoms, 'positive': n_pos_atoms, 'negative': n_neg_atoms,
                  'masked': n_masked_atoms},
        'mean_positive_atoms_per_scored_pair': (n_pos_atoms / n_scored) if n_scored else None,
        'mean_regions_per_scored_pair': (
            sum(l.n_regions for _, l in labels if l.scored) / n_scored) if n_scored else None,
        'preserved_for_other_losses': n,
        'config': {'mcs_timeout_s': cfg.mcs_timeout_s,
                   'min_core_fraction': cfg.min_core_fraction,
                   'deleted_policy': cfg.deleted_policy},
    }
    return {'report': report, 'labels': labels}


# ---------------------------------------------------------------------------
# Verified parent-atom span map.
# ---------------------------------------------------------------------------

# Canonical RDKit SMILES uses only the organic subset outside brackets, so this
# alternation is exhaustive for text we produced ourselves.  Bracket atoms first, then
# two-letter elements before their one-letter prefixes.
_ATOM_RE = r'\[[^\]]+\]|Br|Cl|Si|Se|se|as|B|C|N|O|P|S|F|I|b|c|n|o|p|s|\*'
_NON_ATOM_RE = r'%\d{2}|\d|\(|\)|\.|=|#|-|\+|\\|/|:|~|>'
_SMILES_TOKEN_RE = re.compile('(' + _ATOM_RE + ')|(?:' + _NON_ATOM_RE + ')')
_ATOM_ONLY_RE = re.compile(_ATOM_RE)


def smiles_atom_char_spans(smiles: str, mol=None) -> List[Tuple[int, int, int]]:
    """``[(atom_index, char_start, char_end)]`` for a canonical SMILES string.

    The SMILES is tokenized with an exhaustive alternation and the concatenation of
    the tokens is asserted to reproduce the input exactly, so an unrecognized
    character raises instead of silently shifting every later atom by one.  Atom
    tokens in output order are mapped to RDKit atom indices through
    ``_smilesAtomOutputOrder``.
    """
    from rdkit import Chem

    if mol is None:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError('parent SMILES does not parse: %r' % (smiles,))
    out_smiles = Chem.MolToSmiles(mol)
    if out_smiles != smiles:
        raise ValueError(
            'span map needs the canonical output SMILES; got %r, canonical is %r. '
            'Mapping output order onto a differently written string would attach every '
            'label to the wrong atom.' % (smiles, out_smiles))
    try:
        order = [int(x) for x in mol.GetProp('_smilesAtomOutputOrder').strip('[],').split(',')
                 if x.strip() != '']
    except KeyError:
        raise ValueError('_smilesAtomOutputOrder missing; call MolToSmiles first')

    spans: List[Tuple[int, int, int]] = []
    pos = 0
    k = 0
    covered = []
    for m in _SMILES_TOKEN_RE.finditer(smiles):
        if m.start() != pos:
            raise ValueError('unrecognized SMILES character(s) %r at %d in %r'
                             % (smiles[pos:m.start()], pos, smiles))
        pos = m.end()
        covered.append(m.group(0))
        if m.group(1) is not None:
            if k >= len(order):
                raise ValueError('more atom tokens than atoms in %r' % smiles)
            spans.append((order[k], m.start(), m.end()))
            k += 1
    if pos != len(smiles):
        raise ValueError('unrecognized trailing SMILES character(s) %r in %r'
                         % (smiles[pos:], smiles))
    if k != mol.GetNumAtoms():
        raise ValueError('tokenized %d atom tokens for a %d-atom molecule %r'
                         % (k, mol.GetNumAtoms(), smiles))
    return sorted(spans)


def build_parent_atom_span_map(tok, prompt_text: str, parent_smiles: str,
                               mol=None) -> List[Tuple[int, int, int]]:
    """``[(atom_index, token_start, token_end)]`` into the tokenized prompt.

    The parent SMILES must occur EXACTLY ONCE in the prompt; two occurrences make the
    span map ambiguous and that is refused rather than resolved by taking the first.
    A token belongs to an atom iff its character interval overlaps the atom's by at
    least one character -- the same rule ``collate.py`` documents for field spans,
    because Qwen2 BPE merges across boundaries and a fully-contained-only rule drops
    the token that actually carries the atom.
    """
    if not getattr(tok, 'is_fast', False):
        raise ValueError('a verified span map needs offset mapping, i.e. a fast '
                         'tokenizer; got %s' % type(tok).__name__)
    n = prompt_text.count(parent_smiles)
    if n != 1:
        raise ValueError('parent SMILES occurs %d times in the prompt; a span map needs '
                         'exactly one occurrence' % n)
    base = prompt_text.index(parent_smiles)
    enc = tok(prompt_text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = list(enc['offset_mapping'])

    out: List[Tuple[int, int, int]] = []
    for atom_idx, c0, c1 in smiles_atom_char_spans(parent_smiles, mol):
        a, b = base + c0, base + c1
        idx = [i for i, (s, e) in enumerate(offsets) if e > s and s < b and e > a]
        if not idx:
            raise ValueError('atom %d (chars %d:%d) matched no tokens' % (atom_idx, a, b))
        out.append((atom_idx, idx[0], idx[-1] + 1))
    return sorted(out)


def span_map_collisions(span_map: Sequence[Tuple[int, int, int]]) -> List[FrozenSet[int]]:
    """Groups of atoms whose token spans overlap, i.e. atoms the head CANNOT separate.

    This is not a defect to fix, it is a ceiling to report.  A BPE vocabulary merges
    ``CC`` into one token, so two carbons share one hidden state, ``pool_atoms`` gives
    them identical vectors and the head necessarily gives them identical logits.  Every
    such group puts an upper bound on per-atom precision that has nothing to do with
    learning, so ``edit_region_metrics`` numbers must be read next to this count rather
    than on their own.
    """
    overlap: Dict[int, Set[int]] = {}
    items = list(span_map)
    for i in range(len(items)):
        ai, s_i, e_i = items[i]
        for j in range(i + 1, len(items)):
            aj, s_j, e_j = items[j]
            if s_i < e_j and e_i > s_j:
                overlap.setdefault(ai, {ai}).add(aj)
                overlap.setdefault(aj, {aj}).add(ai)
    groups: List[FrozenSet[int]] = []
    seen: Set[int] = set()
    for a in sorted(overlap):
        if a in seen:
            continue
        comp, stack = set(), [a]
        while stack:
            cur = stack.pop()
            if cur in comp:
                continue
            comp.add(cur)
            stack.extend(overlap.get(cur, ()))
        seen |= comp
        groups.append(frozenset(comp))
    return groups


def verify_parent_atom_span_map(span_map: Sequence[Tuple[int, int, int]],
                                n_atoms: int, n_prompt_tokens: int) -> None:
    """Refuse a span map that cannot be trusted.  Called before any pooling.

    Checks every atom is present exactly once, spans are non-empty, and spans sit
    inside the prompt -- E is predicted from X and permitted context ONLY, so a span
    reaching into the completion would be reading the answer.

    WHAT IS DELIBERATELY NOT CHECKED, AND WHY
    -----------------------------------------
    * Monotonic token STARTS.  An earlier version asserted that and it was wrong:
      ``_smilesAtomOutputOrder`` means atom 13 can be written before atom 12, so token
      starts are monotonic in STRING position, not in atom index, and the rows are in
      atom-index order.  Measured against the pinned Qwen2TokenizerFast on 300 real D5K
      parents, that false assertion rejected 5 perfectly good span maps.  Removed --
      but the ROW ORDER requirement below is not the same thing and is still enforced.
    * Overlap BETWEEN atoms.  One BPE token covers ``CC``, so two carbons legitimately
      share it; dropping the token would leave both atoms unscorable.  The overlap is a
      ceiling, not an error -- ``span_map_collisions`` reports it, and on those same 300
      parents 54.6% of atoms (5,776/10,582) sit in a collision group.
    """
    # ROW ORDER IS LOAD-BEARING, so the comparison is deliberately unsorted.
    # ``pool_atoms`` emits one vector per ROW in row order and the head's logits inherit
    # that order, while ``as_target`` and ``edit_region_metrics`` index by ATOM INDEX.
    # A permuted span map therefore attaches every label to the wrong atom -- silently,
    # with no NaN and no shape error, which is the exact failure this function exists to
    # prevent.  An earlier version called sorted() here and threw that property away.
    seen = [a for a, _, _ in span_map]
    if seen != list(range(n_atoms)):
        raise ValueError(
            'span map rows must be atom 0..%d in that order; got %r. Row order is how '
            'pooled vectors are matched to atoms, so a permutation mislabels everything '
            'without raising anywhere.' % (n_atoms - 1, seen))
    for a, t0, t1 in span_map:
        if t1 <= t0:
            raise ValueError('atom %d has empty token span [%d, %d)' % (a, t0, t1))
        if t0 < 0:
            raise ValueError('atom %d has a negative token start %d' % (a, t0))
        if t1 > n_prompt_tokens:
            raise ValueError('atom %d span ends at %d, past the %d prompt tokens; E must '
                             'be predicted from X and plan/context only'
                             % (a, t1, n_prompt_tokens))


# ---------------------------------------------------------------------------
# Prediction head.
# ---------------------------------------------------------------------------


def _torch():
    import torch
    return torch


class EditRegionHead:
    """Per-atom edit-position scorer.  Instantiated lazily as an ``nn.Module``.

    Deliberately a thin factory rather than a module subclass at import time, so this
    file imports without torch (the label half runs on CPU in data preparation, where
    torch may not be loaded).  ``EditRegionHead(hidden_size)`` returns the real module.
    """

    def __new__(cls, hidden_size: int, proj_dim: int = 256):
        torch = _torch()
        import torch.nn as nn

        class _Head(nn.Module):
            """Pools parent-atom hidden states and scores each against a PROJECTED
            END-OF-PLAN state.

            The plan state is a separate input because the parent SMILES tokens sit
            before the hypothesis in a causal sequence and therefore cannot attend to
            it.  Without it the head answers "which atom is editable at all", which is
            a property of X alone and says nothing about the plan.  Tasks with no plan
            (M1, P-XY) use a learned ``no_plan`` vector so the same head serves both
            and the absence is explicit rather than a zero vector.
            """

            def __init__(self):
                super().__init__()
                self.atom_proj = nn.Linear(hidden_size, proj_dim)
                self.plan_proj = nn.Linear(hidden_size, proj_dim)
                # Small random init, not zeros: at zeros the docstring's "explicit
                # absence" would be indistinguishable from a zero vector, and
                # `atoms * plan` would be identically zero for every no-plan row.
                self.no_plan = nn.Parameter(torch.randn(proj_dim) * 0.02)
                self.score = nn.Sequential(
                    nn.Linear(3 * proj_dim, proj_dim), nn.GELU(), nn.Linear(proj_dim, 1))

            def pool_atoms(self, hidden, span_map):
                """Mean-pool hidden states over each atom's VERIFIED token span."""
                vecs = [hidden[t0:t1].mean(dim=0) for _, t0, t1 in span_map]
                return torch.stack(vecs, dim=0) if vecs else hidden.new_zeros((0, hidden.size(-1)))

            def forward(self, hidden_states, span_maps, plan_positions=None):
                """``hidden_states`` [B, T, H]; ``span_maps`` one verified span map per
                row; ``plan_positions`` the index of the last plan token per row, or
                None for a row with no plan.  Returns a list of [n_atoms] logit
                tensors, one per row.  No argument can carry Y."""
                if hidden_states.dim() == 2:
                    hidden_states = hidden_states.unsqueeze(0)
                B = hidden_states.size(0)
                if plan_positions is None:
                    plan_positions = [None] * B
                outs = []
                for b in range(B):
                    atoms = self.atom_proj(self.pool_atoms(hidden_states[b], span_maps[b]))
                    p = plan_positions[b]
                    if p is None:
                        plan = self.no_plan
                    else:
                        if not (0 <= p < hidden_states.size(1)):
                            raise ValueError(
                                'plan position %r outside 0..%d; a negative index would '
                                'wrap to the end of the sequence and read product tokens'
                                % (p, hidden_states.size(1) - 1))
                        plan = self.plan_proj(hidden_states[b, p])
                    plan = plan.unsqueeze(0).expand(atoms.size(0), -1)
                    feats = torch.cat([atoms, plan, atoms * plan], dim=-1)
                    outs.append(self.score(feats).squeeze(-1))
                return outs

        return _Head()


def masked_balanced_bce(logits, target, mask):
    """Masked, class-balanced binary cross entropy over atoms.

    ``mask`` zeroes every atom whose status is unknown.  Balancing is per example:
    positives share weight 0.5 and negatives share weight 0.5, so a 3-atom edit on a
    40-atom molecule is not drowned by 37 easy negatives.  An example with no
    positives OR no negatives among its unmasked atoms contributes nothing and is
    counted in ``n_skipped`` -- averaging it in at an arbitrary weight would make the
    loss depend on molecule size.
    """
    torch = _torch()
    import torch.nn.functional as F

    if not isinstance(logits, (list, tuple)):
        logits = [logits]
        target = [target]
        mask = [mask]
    if not (len(logits) == len(target) == len(mask)):
        # zip() would truncate to the shortest and the loss would quietly be computed
        # over fewer examples than the batch holds, with nothing downstream able to tell
        # "31 examples had both classes" from "one got dropped".
        raise ValueError('masked_balanced_bce got %d logit rows, %d targets and %d '
                         'masks; zip would silently drop the surplus'
                         % (len(logits), len(target), len(mask)))
    terms = []
    n_skipped = 0
    n_pos = n_neg = 0
    for lg, tg, mk in zip(logits, target, mask):
        tg = tg if torch.is_tensor(tg) else torch.tensor(tg, dtype=lg.dtype, device=lg.device)
        mk = mk if torch.is_tensor(mk) else torch.tensor(mk, dtype=lg.dtype, device=lg.device)
        tg = tg.to(lg.dtype)
        mk = mk.to(lg.dtype)
        keep = mk > 0
        # INDEX the scored atoms out before computing anything, rather than computing
        # everywhere and multiplying the rest by zero: 0 * nan is nan, so a single
        # non-finite logit on a MASKED atom would otherwise poison the whole loss, and
        # masked atoms are exactly the ones nothing else constrains.
        lg_s, tg_s = lg[keep], tg[keep]
        pos = tg_s > 0.5
        neg = ~pos
        np_, nn_ = int(pos.sum()), int(neg.sum())
        if np_ == 0 or nn_ == 0:
            n_skipped += 1
            continue
        n_pos += np_
        n_neg += nn_
        bce = F.binary_cross_entropy_with_logits(lg_s, tg_s, reduction='none')
        w = torch.zeros_like(bce)
        w[pos] = 0.5 / np_
        w[neg] = 0.5 / nn_
        terms.append((bce * w).sum())
    if not terms:
        # A detached zero, NOT logits[0].sum() * 0.0: a non-finite logit anywhere in row
        # zero -- including on a masked atom, the very case the indexing above exists
        # for -- would make that product NaN and `edit_region_aux_loss` would hand NaN
        # to the trainer.  Nothing was scored, so nothing should enter the graph either;
        # `edit_region_aux_loss` turns n_scored == 0 into None.
        dev = logits[0].device if len(logits) else None
        z = torch.zeros((), dtype=torch.float32, device=dev)
        return {'loss': z, 'n_scored': 0, 'n_skipped': n_skipped,
                'n_pos': 0, 'n_neg': 0}
    loss = torch.stack(terms).mean()
    return {'loss': loss, 'n_scored': len(terms), 'n_skipped': n_skipped,
            'n_pos': n_pos, 'n_neg': n_neg}


# ---------------------------------------------------------------------------
# Opt-in surface for the trainer.  DISABLED BY DEFAULT.
# ---------------------------------------------------------------------------


def edit_region_aux_loss(cfg: EditRegionConfig, logits=None, target=None, mask=None):
    """Returns ``None`` while disabled -- not 0.0, and not a zero tensor.

    ``None`` is the point: a trainer that writes ``if aux is not None`` adds nothing to
    its graph, allocates nothing and changes no RNG draw while E is off.  A zero tensor
    would still enter the autograd graph and could still change a reduction.
    """
    if not cfg.enabled:
        return None
    if logits is None:
        return None
    out = masked_balanced_bce(logits, target, mask)
    if out['loss'] is None or out['n_scored'] == 0:
        # Nothing was scorable. Return None rather than a zero: a zero would still be a
        # term in the trainer's sum, and this branch is reached routinely (a batch of
        # all-masked labels is normal at this coverage).
        return None
    return out['loss'] * cfg.aux_weight


def apply_aux(total_loss, cfg: EditRegionConfig, aux):
    """``total_loss`` unchanged, BY OBJECT IDENTITY, while E is disabled."""
    if not cfg.enabled or aux is None:
        return total_loss
    return total_loss + aux


def assert_no_true_e_at_eval(payload) -> None:
    """Raise if anything resembling a true E label reaches an evaluation payload.

    True E comes from Y.  Handing it to the generator at evaluation would make the
    autonomous run a supplied-reasoning diagnostic wearing its name.
    """
    bad = []
    if isinstance(payload, dict):
        for k, v in payload.items():
            if isinstance(v, EditRegionLabel):
                bad.append(k)
            elif k in ('edit_region', 'true_e', 'E', 'edit_positions_true',
                       'edit_region_label'):
                bad.append(k)
    elif isinstance(payload, EditRegionLabel):
        bad.append('<payload>')
    if bad:
        raise AssertionError('true E reached an evaluation payload via %r; E is derived '
                             'from Y and must never be given to the generator at '
                             'evaluation' % (bad,))


# ---------------------------------------------------------------------------
# Metrics.  SCALE AND LOCALIZATION REPORTED INDEPENDENTLY.
# ---------------------------------------------------------------------------


def edit_region_metrics(labels: Sequence[EditRegionLabel],
                        scores: Sequence[Sequence[float]],
                        threshold: float = 0.0) -> dict:
    """Per-atom precision/recall, top-site accuracy and region overlap, STRATIFIED BY
    CHANGE SIZE, with every denominator printed.

    ``scores`` are logits (threshold 0.0 == probability 0.5), one list per label.
    Masked atoms are excluded from every count -- including from the top-site argmax,
    because a confident prediction on an atom whose status is unknown is neither right
    nor wrong.

    SCALE vs LOCALIZATION.  ``pred_size``/``true_size`` describe how many atoms each
    side thinks changed; ``iou`` and ``top_site_accuracy`` describe whether they are
    the SAME atoms.  A head that learns "edits are about 3 atoms" scores well on scale
    and at chance on localization, so the two are never combined into one number.
    """
    if len(labels) != len(scores):
        raise ValueError('%d labels against %d score rows' % (len(labels), len(scores)))

    buckets: Dict[str, dict] = {}

    def bucket(name: str) -> dict:
        return buckets.setdefault(name, {
            'n_pairs': 0, 'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0,
            'top_site_hits': 0, 'top_site_denominator': 0,
            'top_site_class_hits': 0, 'top_site_class_denominator': 0,
            'iou_sum': 0.0, 'iou_denominator': 0,
            'pred_size_sum': 0, 'true_size_sum': 0,
            'n_regions_sum': 0, 'n_with_equivalence_classes': 0,
        })

    for lab, row in zip(labels, scores):
        if not lab.scored:
            continue
        if len(row) != lab.n_parent_atoms:
            raise ValueError('score row of %d for a %d-atom parent'
                             % (len(row), lab.n_parent_atoms))
        unmasked = [i for i in range(lab.n_parent_atoms) if i not in lab.masked]
        pred = {i for i in unmasked if row[i] > threshold}
        true = set(lab.positive)
        # Equivalence-class atoms are masked for per-atom scoring but ARE scorable as a
        # class: a top-site prediction landing anywhere in the class is correct, because
        # the maps disagree only by a symmetry of X.
        class_union = set().union(*lab.equivalence_classes) if lab.equivalence_classes \
            else set()
        rankable = unmasked + sorted(class_union)
        for name in ('all', lab.change_stratum):
            b = bucket(name)
            b['n_pairs'] += 1
            b['tp'] += len(pred & true)
            b['fp'] += len(pred - true)
            b['fn'] += len(true - pred)
            b['tn'] += len([i for i in unmasked if i not in pred and i not in true])
            b['pred_size_sum'] += len(pred)
            b['true_size_sum'] += len(true)
            b['n_regions_sum'] += lab.n_regions
            if lab.equivalence_classes:
                b['n_with_equivalence_classes'] += 1
            if (true or class_union) and rankable:
                top = max(rankable, key=lambda i: row[i])
                acceptable = true | class_union
                b['top_site_class_hits'] += int(top in acceptable)
                b['top_site_class_denominator'] += 1
                if true and unmasked:
                    strict_top = max(unmasked, key=lambda i: row[i])
                    b['top_site_hits'] += int(strict_top in true)
                    b['top_site_denominator'] += 1
            if true:
                union = pred | true
                b['iou_sum'] += (len(pred & true) / len(union)) if union else 0.0
                b['iou_denominator'] += 1

    out: Dict[str, dict] = {}
    for name, b in buckets.items():
        tp, fp, fn = b['tp'], b['fp'], b['fn']
        out[name] = {
            'n_pairs': b['n_pairs'],
            'atom_precision': (tp / (tp + fp)) if (tp + fp) else None,
            'atom_precision_denominator': tp + fp,
            'atom_recall': (tp / (tp + fn)) if (tp + fn) else None,
            'atom_recall_denominator': tp + fn,
            'atom_f1': (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else None,
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': b['tn'],
            'top_site_accuracy': (b['top_site_hits'] / b['top_site_denominator'])
                                 if b['top_site_denominator'] else None,
            'top_site_denominator': b['top_site_denominator'],
            'top_site_accuracy_class': (b['top_site_class_hits']
                                        / b['top_site_class_denominator'])
                                       if b['top_site_class_denominator'] else None,
            'top_site_class_denominator': b['top_site_class_denominator'],
            'n_with_equivalence_classes': b['n_with_equivalence_classes'],
            'region_overlap_iou': (b['iou_sum'] / b['iou_denominator'])
                                  if b['iou_denominator'] else None,
            'region_overlap_denominator': b['iou_denominator'],
            'scale_mean_predicted_atoms': (b['pred_size_sum'] / b['n_pairs'])
                                          if b['n_pairs'] else None,
            'scale_mean_true_atoms': (b['true_size_sum'] / b['n_pairs'])
                                     if b['n_pairs'] else None,
            'mean_true_regions': (b['n_regions_sum'] / b['n_pairs'])
                                 if b['n_pairs'] else None,
        }
    out['_note'] = ('scale (mean atom counts) and localization (iou, top_site) are '
                    'separate columns on purpose; do not combine them')
    return out


__all__ = [
    'EditRegionConfig', 'EditRegionLabel', 'UNSCORED_REASONS',
    'derive_edit_region', 'derive_edit_region_table',
    'smiles_atom_char_spans', 'build_parent_atom_span_map',
    'verify_parent_atom_span_map', 'span_map_collisions',
    'EditRegionHead', 'masked_balanced_bce',
    'edit_region_aux_loss', 'apply_aux', 'assert_no_true_e_at_eval',
    'edit_region_metrics',
]
