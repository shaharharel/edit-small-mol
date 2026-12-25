"""The shared directed-transform vocabulary for the rule baselines.

`random_edit` and `frequent_edit` differ ONLY in how they sample from this vocabulary. Everything
else -- fragmentation, attachment, legality, stereochemistry, site enumeration -- is shared, so a
difference between the two baselines is a difference in sampling and nothing else. Two rule
baselines that each built their own vocabulary would not be comparable with each other, let alone
with a learned method.

WHAT A TRANSFORM IS HERE. A directed local substitution: one attachment point, a `before` fragment
and an `after` fragment, learned from pairs where exactly one local region changed. Direction
matters -- (H -> F) and (F -> H) are different transforms, because the literature applies them for
different reasons and at different rates.

THREE RULES THAT DECIDE WHETHER THE BASELINE IS HONEST

1. TRAIN-ONLY. The vocabulary is learned from the training partition alone. A transform mined from
   the test set hands the baseline the answer, and a "random" baseline that quietly knows the
   answer is the strongest baseline in the table for the wrong reason.

2. DEDUPLICATED BY PAPER. One paper that applies (Me -> CF3) to forty analogues is one piece of
   evidence that medicinal chemists do this, not forty. `frequent_edit` weights by the number of
   DISTINCT PAPERS supporting a transform, so a single prolific SAR table cannot dominate the
   distribution. Without this the frequency prior mostly encodes which papers had the biggest
   tables.

3. AN INVALID DRAW IS SPENT. If a sampled transform produces an unparseable molecule, that attempt
   is recorded and consumed. Re-drawing until something valid appears would report a validity rate
   that belongs to the retry loop rather than the method.

Because the final train/validation/test membership is deliberately not frozen until the current
campaign completes, the vocabulary is built from a documented PROVISIONAL development partition
that excludes every reserved component. It is rebuilt once membership freezes; the provenance
record below exists so a vocabulary built from the wrong partition cannot be mistaken for a frozen
one.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

#: Attachment-point marker in fragment SMILES. RDKit's ReplaceCore, which does the fragmentation,
#: labels attachment dummies by ISOTOPE ("[1*]"), not by atom map ("[*:1]"). Both spellings are
#: accepted on input and normalised, because a mismatch here is silent: an unparseable query makes
#: `applicable` return nothing, so every transform looks inapplicable to every molecule and the
#: baseline emits no edits at all rather than raising.
DUMMY = "[*:1]"
_DUMMY_SPELLINGS = ("[*:1]", "[1*]", "[*]")


def _substitute_dummy(frag: str, replacement: str) -> str:
    """Replace EVERY accepted attachment spelling with one replacement token.

    Every spelling and every occurrence, because the eligibility query and the reaction template
    are both built from this one routine. They used to be built by two: the query replaced only the
    FIRST `[*]`, the reaction replaced all of them, so for any fragment carrying more than one
    dummy the two disagreed about what the transform even was -- eligibility answered for a
    different pattern than the one that fired.
    """
    out = frag
    for d in _DUMMY_SPELLINGS:
        out = out.replace(d, replacement)
    return out


def normalise_dummy(frag: str) -> str:
    """Rewrite any accepted attachment spelling to a plain [*] wildcard."""
    return _substitute_dummy(frag, "[*]")


def attachment_primitive(attach: str) -> str:
    """The SMARTS primitive the attachment atom must satisfy ("c", "C", "n", ... or "*")."""
    return attach if attach and attach != "*" else "*"


def query_pattern(frag: str, attach: str = "*") -> str:
    """The SMARTS string used to decide ELIGIBILITY."""
    return _substitute_dummy(frag, f"[{attachment_primitive(attach)}]")


def reaction_pattern(frag: str, attach: str = "*") -> str:
    """The SMARTS string used as one side of the reaction that EXECUTES the transform.

    Identical to `query_pattern` apart from the atom map on the attachment atom. That identity is
    the invariant the rule baselines rest on: a transform is eligible exactly when the template
    that will fire can match. Both strings come from this one substitution so they cannot drift
    apart, and `tests/test_baseline_rules.py` pins the equality.
    """
    return _substitute_dummy(frag, f"[{attachment_primitive(attach)}:1]")


def fragment_query(frag: str, attach: str = "*"):
    """A substructure query for a fragment, parsed as SMARTS.

    SMARTS, not SMILES, and the distinction is the whole point: in SMILES `[*]` is a DUMMY ATOM
    (atomic number 0) and matches only another dummy, so a query built from SMILES never matches a
    real molecule. In SMARTS `[*]` is the any-atom wildcard, which is what an attachment point
    means. Parsed as SMILES, every applicability test silently returned no matches.
    """
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    return Chem.MolFromSmarts(query_pattern(frag, attach))

def anchor_query_index(frag: str, attach: str = "*") -> Optional[int]:
    """Which atom of the fragment query is the ATTACHMENT atom.

    Found by parsing the mapped (reaction) spelling and reading the atom map, not by assuming the
    attachment comes first: a fragment may be written "C[*]" as readily as "[*]C", and index 0 is
    then the wrong atom. Query and reaction patterns are the same string apart from the map, so
    atom ORDER is identical and the index transfers.
    """
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    patt = Chem.MolFromSmarts(reaction_pattern(frag, attach))
    if patt is None:
        return None
    for a in patt.GetAtoms():
        if a.GetAtomMapNum() == 1:
            return a.GetIdx()
    return None


def is_clean_substitution_site(mol, match: Sequence[int], anchor_qidx: int) -> bool:
    """Whether this match is a WHOLE substituent rather than part of a larger group.

    THE DEFECT THIS CLOSES. A mined fragment carries no record of its own environment, so its query
    matches any molecule containing those atoms -- including as a PIECE of something bigger. The
    fragment "[*]O", mined from a phenol, matches the ether oxygen of an anisole. Eligibility then
    says yes; the reaction fires, deletes the unmapped oxygen, and the methyl that hung off it
    leaves with it. The product is short by an atom the transform never mentioned, the conservation
    gate rejects it, and the attempt is charged to the baseline as a no-match.

    Measured on 48 development parents against a 1,011-transform vocabulary: 1,182 of 1,182
    no-match outcomes -- every single one -- failed as `atoms_not_conserved`, while not one parent
    lacked an applicable transform. The eligibility test was strictly weaker than the condition
    execution imposes, which is the definition of an implementation fault rather than thin coverage.

    The test is PURELY STRUCTURAL and is applied to the PARENT: every matched atom other than the
    attachment must have all of its heavy neighbours inside the match. No product is built, nothing
    is sanitised, and no candidate is judged after the fact, so this restricts the eligible set
    without reweighting it and without becoming retrospective selection.
    """
    keep = set(match)
    anchor = match[anchor_qidx]
    for idx in keep:
        if idx == anchor:
            continue                      # the scaffold hangs off this one; it stays
        atom = mol.GetAtomWithIdx(idx)
        for nb in atom.GetNeighbors():
            if nb.GetAtomicNum() > 1 and nb.GetIdx() not in keep:
                return False
    return True


#: Maximum heavy atoms in a learned fragment. A "local substitution" that replaces half the
#: molecule is a scaffold hop wearing a transform's clothes, and it lets the baseline reach
#: products it has no business reaching.
MAX_FRAGMENT_HEAVY_ATOMS = 12

#: Bumped whenever the on-disk transform record changes shape. v2 added `attach`, whose absence in
#: v1 silently disarmed every attachment constraint.
VOCAB_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class Transform:
    """One directed local substitution."""

    before: str                  # fragment SMILES with a single attachment point
    after: str
    #: SMARTS for the atom the fragment hangs off ("c", "C", "n", ...), or "*" when unrecorded.
    #:
    #: ReplaceCore emits a bare dummy and throws this away. Without it the attachment wildcard is
    #: unconstrained and the reaction template can match with the dummy on the FRAGMENT side,
    #: deleting the scaffold; the atom-conservation gate then rejects the attempt. That wasted
    #: 75-85% of a smoke run's budget and would have been reported as the baseline's validity
    #: rather than as our own imprecision.
    attach: str = "*"
    n_papers: int = 0            # DISTINCT training papers supporting it -- the sampling weight
    n_pairs: int = 0             # raw supporting pairs, for reporting only, never for weighting
    papers: frozenset = frozenset()

    @property
    def key(self) -> Tuple[str, str]:
        return (self.before, self.after)

    @property
    def reversed(self) -> "Transform":
        """The opposite direction, which is a DIFFERENT transform and carries its own support."""
        return Transform(before=self.after, after=self.before)


@dataclass
class VocabularyProvenance:
    """Where a vocabulary came from. Written beside it so the two cannot be separated."""

    partition: str                       # "provisional_development" or "frozen_train"
    n_papers: int = 0
    n_pairs_considered: int = 0
    n_transforms: int = 0
    excluded_components: List[str] = field(default_factory=list)
    excluded_papers: Set[str] = field(default_factory=set)
    #: Diagnostics the spec asks to be recorded rather than smoothed away.
    n_pairs_no_single_region: int = 0    # more than one region changed -> not a local substitution
    #: The MCS search was CANCELLED by its own timeout. Separated from `no_single_region` because
    #: the two say opposite things: one is a statement about the chemistry ("these molecules differ
    #: in two places"), the other is a statement about our compute budget ("we stopped looking").
    #: Merged, a timeout that fires on the largest molecules reads as a corpus full of multi-region
    #: pairs, and the fix for that diagnosis is to change the data rather than the timeout.
    n_pairs_mcs_timeout: int = 0
    n_pairs_fragment_too_large: int = 0
    n_pairs_unparseable: int = 0
    n_pairs_addition_at_matched_atom: int = 0
    n_pairs_identity_transform: int = 0
    seed: Optional[int] = None

    @property
    def is_frozen(self) -> bool:
        return self.partition == "frozen_train"

    def as_dict(self) -> dict:
        d = {k: (sorted(v) if isinstance(v, set) else v) for k, v in self.__dict__.items()}
        d["is_frozen"] = self.is_frozen
        return d

    def fingerprint(self) -> str:
        """Stable hash of the provenance, so a report can prove which vocabulary it used."""
        return hashlib.sha256(
            json.dumps(self.as_dict(), sort_keys=True, default=str).encode()
        ).hexdigest()[:16]


class TransformVocabulary:
    """A frozen, ordered collection of directed transforms.

    Ordering is deterministic and explicit: sampling with a fixed seed must reproduce exactly, and
    a dict's insertion order is not a guarantee anybody should rely on for a published number.
    """

    def __init__(self, transforms: Sequence[Transform], provenance: VocabularyProvenance):
        self._transforms = tuple(sorted(transforms, key=lambda t: (t.before, t.after)))
        self.provenance = provenance

    def __len__(self) -> int:
        return len(self._transforms)

    def __iter__(self):
        return iter(self._transforms)

    def __getitem__(self, i):
        return self._transforms[i]

    @property
    def transforms(self) -> Tuple[Transform, ...]:
        return self._transforms

    def weights_uniform(self) -> List[float]:
        """random_edit: every applicable transform equally likely."""
        return [1.0] * len(self._transforms)

    def weights_by_paper_support(self) -> List[float]:
        """frequent_edit: proportional to DISTINCT supporting papers, never to pair count.

        A transform with zero recorded papers would silently become unreachable, so it is an
        error rather than a zero -- it means the vocabulary was built without paper provenance.
        """
        out = []
        for t in self._transforms:
            if t.n_papers <= 0:
                raise ValueError(
                    f"transform {t.key} has no paper support recorded; weighting by paper support "
                    "would silently drop it. Rebuild the vocabulary with paper provenance."
                )
            out.append(float(t.n_papers))
        return out

    def applicable(self, smiles: str) -> List[Tuple[int, Transform, int]]:
        """Transforms whose `before` fragment matches, with the number of distinct matching sites.

        Returns (index, transform, n_sites). Site ambiguity is surfaced rather than resolved here:
        the caller samples a site and records that there was a choice, because "one applicable
        transform with six candidate sites" and "six applicable transforms" are different
        situations that a flat count would merge.
        """
        from rdkit import Chem
        from rdkit import RDLogger
        RDLogger.DisableLog("rdApp.*")

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return []
        out = []
        for i, t in enumerate(self._transforms):
            # Same template the reaction will use. These were built differently -- a plain SMARTS
            # wildcard here against a constrained attachment there -- so applicability answered
            # "yes" for transforms the reaction then refused, and 25 of 40 attempts were spent on
            # matches that could never fire.
            patt = fragment_query(t.before, getattr(t, "attach", "*"))
            if patt is None:
                # A fragment we cannot even parse must not be silently treated as inapplicable.
                raise ValueError(
                    f"transform {t.key} has an unparseable `before` fragment; the vocabulary is "
                    "unusable rather than merely inapplicable."
                )
            matches = self._clean_matches(mol, t, patt)
            if matches:
                out.append((i, t, len(matches)))
        return out

    @staticmethod
    def _clean_matches(mol, t: "Transform", patt):
        """Matches that are whole substituents, as (POSITION, match) pairs.

        The position is the match's index in the FULL, unfiltered match list, and carrying it is
        what keeps eligibility and execution talking about the same site. `RunReactants` enumerates
        products in match order over the whole list, so a site drawn from the filtered list and
        then used as an index into the products selects a DIFFERENT site -- which is how 402
        `atoms_not_conserved` outcomes survived the eligibility fix. Verified on this corpus's
        patterns: the query pattern and the reaction pattern return identical match tuples in
        identical order, and len(products) == len(matches).
        """
        raw = mol.GetSubstructMatches(patt, useChirality=True)
        if not raw:
            return ()
        aq = anchor_query_index(t.before, getattr(t, "attach", "*"))
        if aq is None:
            return ()
        return tuple((i, m) for i, m in enumerate(raw)
                     if is_clean_substitution_site(mol, m, aq))

    def applicable_sites(self, smiles: str) -> List[Tuple[int, "Transform", Tuple[tuple, ...]]]:
        """As `applicable`, but returns the matched ATOM INDEX TUPLES rather than a count.

        The count answers "is this eligible"; the tuples answer "where", which is what a site draw
        needs and what an audit needs to check that a draw landed where it was recorded as landing.
        """
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return []
        out = []
        for i, t in enumerate(self._transforms):
            patt = fragment_query(t.before, getattr(t, "attach", "*"))
            if patt is None:
                raise ValueError(
                    f"transform {t.key} has an unparseable `before` fragment; the vocabulary is "
                    "unusable rather than merely inapplicable."
                )
            matches = self._clean_matches(mol, t, patt)
            if matches:
                out.append((i, t, tuple(m for _, m in matches)))
        return out

    def applicable_detailed(self, smiles: str):
        """(index, transform, site_positions, matches) for every applicable transform.

        `site_positions` are indices into the reaction's own product enumeration, which is what a
        caller must pass to `_apply` to act on the site it believes it drew.
        """
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return []
        out = []
        for i, t in enumerate(self._transforms):
            patt = fragment_query(t.before, getattr(t, "attach", "*"))
            if patt is None:
                raise ValueError(
                    f"transform {t.key} has an unparseable `before` fragment; the vocabulary is "
                    "unusable rather than merely inapplicable."
                )
            pairs = self._clean_matches(mol, t, patt)
            if pairs:
                out.append((i, t, tuple(p for p, _ in pairs), tuple(m for _, m in pairs)))
        return out

    @staticmethod
    def content_sha256(rows: list) -> str:
        """Hash the TRANSFORMS, not the description of them.

        `provenance.fingerprint()` hashes the provenance dict -- counts and labels -- so it is a
        hash of the artifact's DESCRIPTION. It moves when nothing about the vocabulary moved, and,
        far worse, **it does not move when the transforms change while the counts hold.** A
        checkpoint id that cannot detect a content change is not pinning the thing it exists to
        pin. Measured: two builds from byte-identical input gave mcs_timeout 147 vs 144 and
        identity_transform 28 vs 27 while the transform set stayed at 528.
        """
        import hashlib

        return hashlib.sha256(
            json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]

    def to_json(self, path: str) -> None:
        rows = [
            {"before": t.before, "after": t.after, "attach": t.attach,
             "n_papers": t.n_papers, "n_pairs": t.n_pairs, "papers": sorted(t.papers)}
            for t in self._transforms
        ]
        payload = {
            "schema_version": VOCAB_SCHEMA_VERSION,
            "provenance": self.provenance.as_dict(),
            "fingerprint": self.provenance.fingerprint(),
            # THE ARTIFACT IS THE PIN, NOT THE RECIPE. RDKit's MCS limit is wall-clock bounded, so
            # the build is a function of machine load and cannot be made reproducible by seeding.
            # Consumers load this file and verify this hash; they do not rebuild and hope. A
            # rebuild that disagrees RAISES rather than quietly becoming the new vocabulary.
            "content_sha256": self.content_sha256(rows),
            "transforms_are_the_pin": (
                "content_sha256 covers the transforms; `fingerprint` covers only the provenance "
                "description and cannot detect a content change. Verify content_sha256."),
            "transforms": [
                # `attach` is written. It used not to be, and that single omission was the whole
                # defect behind 12-15 no-match outcomes per 20 attempts: every vocabulary reloaded
                # from disk had its attachment constraints reset to the bare wildcard, so the
                # reaction template could match with the mapped atom on the FRAGMENT side and
                # carry the scaffold away. The attempt was then charged to the baseline as a
                # failure of its chemistry rather than to us as a loss of our own metadata.
                r for r in rows
            ],
        }
        with open(path, "w") as fh:
            json.dump(payload, fh, indent=2)

    @classmethod
    def pin_existing(cls, path: str) -> dict:
        """Add a content pin to a vocabulary written before the pin existed. Does NOT rebuild.

        Rebuilding is the wrong remedy here and would defeat the purpose: the build is wall-clock
        nondeterministic, so a rebuild produces a DIFFERENT artifact and pins that instead of the
        one the baselines were actually scored against. This reads the transforms exactly as
        written and records their hash, leaving every byte of the transform list untouched.
        """
        with open(path) as fh:
            payload = json.load(fh)
        if "content_sha256" in payload:
            return {"path": path, "already_pinned": True,
                    "content_sha256": payload["content_sha256"]}
        rows = payload["transforms"]
        digest = cls.content_sha256(rows)
        payload["content_sha256"] = digest
        payload["transforms_are_the_pin"] = (
            "content_sha256 covers the transforms; `fingerprint` covers only the provenance "
            "description and cannot detect a content change. Verify content_sha256.")
        payload["pinned_retroactively"] = (
            "hash recorded over the transforms AS WRITTEN; this artifact was not rebuilt, because "
            "the build is wall-clock nondeterministic and a rebuild would pin a different "
            "vocabulary than the one already scored against.")
        with open(path, "w") as fh:
            json.dump(payload, fh, indent=2)
        return {"path": path, "already_pinned": False, "content_sha256": digest,
                "n_transforms": len(rows)}

    @classmethod
    def from_json(cls, path: str) -> "TransformVocabulary":
        with open(path) as fh:
            payload = json.load(fh)
        prov = VocabularyProvenance(**{k: v for k, v in payload["provenance"].items()
                                       if k != "is_frozen"})
        if isinstance(prov.excluded_papers, list):
            prov.excluded_papers = set(prov.excluded_papers)
        rows = payload["transforms"]
        # A vocabulary written before `attach` was serialised loads without error and behaves
        # differently. Refused rather than defaulted: defaulting to "*" is precisely the silent
        # degradation this guard exists to stop, and a rebuild is cheap next to a baseline whose
        # measured yield belongs to a vocabulary nobody can reconstruct.
        missing = [i for i, d in enumerate(rows) if "attach" not in d]
        if missing:
            raise ValueError(
                f"{path} was written by a vocabulary writer that did not serialise `attach` "
                f"({len(missing)} of {len(rows)} transforms). Loading it would reset every "
                "attachment constraint to the bare wildcard, which makes the reaction template "
                "match on the fragment side and charges the loss to the baseline. Rebuild the "
                f"vocabulary with schema {VOCAB_SCHEMA_VERSION}."
            )
        ts = [Transform(before=d["before"], after=d["after"], attach=d["attach"],
                        n_papers=d["n_papers"], n_pairs=d["n_pairs"],
                        papers=frozenset(d.get("papers", [])))
              for d in rows]
        vocab = cls(ts, prov)
        if vocab.provenance.fingerprint() != payload.get("fingerprint"):
            raise ValueError(
                f"vocabulary provenance fingerprint mismatch in {path}: the file was edited after "
                "it was written, so it no longer records which partition built it."
            )
        # The provenance check above validates the DESCRIPTION. It passes unchanged when every
        # transform in the file has been altered, which is the failure it most needs to catch, so
        # the content is verified separately and the absence of the hash is refused rather than
        # skipped -- an unverifiable artifact must not read as a verified one.
        recorded = payload.get("content_sha256")
        if recorded is None:
            raise ValueError(
                f"{path} carries no content_sha256, so its transforms cannot be verified. It was "
                "written before the content pin existed, and the provenance fingerprint it does "
                "carry would not change if every transform in it had been edited. Rebuild it, or "
                "pin it deliberately -- do not load an artifact whose content nothing checks.")
        actual = cls.content_sha256(rows)
        if actual != recorded:
            raise ValueError(
                f"vocabulary CONTENT mismatch in {path}: recorded {recorded}, found {actual}. The "
                "transforms are not the ones this file was written with. The build is wall-clock "
                "nondeterministic (RDKit's MCS limit), so a rebuild legitimately differs -- which "
                "is exactly why the artifact is the pin and a divergent rebuild raises here "
                "instead of silently becoming the vocabulary a baseline was scored against.")
        return vocab
