"""Held-out programme exclusion for the rule-baseline transform vocabulary.

WHY A DOCUMENT ID IS NOT ENOUGH. ``build_dev_vocabulary.py`` excluded the FGFR4 pilot by dropping
``doc_124539``. A document id excludes a DOCUMENT; the thing that must be held out is a PROGRAMME,
and a programme leaks into a corpus through three doors a document filter leaves open:

1. OTHER PAPERS ON THE SAME TARGET. The same compound series is reported across several papers --
   a hit paper, an optimisation paper, a DMPK paper. Each has its own document id. A transform
   mined from the sister paper is the same transform the pilot is asked to recover.
2. THE PAIR GRAPH. Papers share compounds. If a molecule of the pilot series appears as the parent
   of a pair in another paper, that pair teaches the pilot's chemistry under a different document
   id. Molecules link pairs, pairs link papers, and the relation is transitive.
3. SCAFFOLD IDENTITY. The same chemical series re-drawn, re-salted or reported as a different
   analogue shares a Murcko scaffold rather than a molecular key, so an exact-structure filter
   misses it.

WHAT THIS MODULE REFUSES TO DECIDE FOR YOU. Scaffold expansion is applied ONCE from the seed
molecules and is NOT re-applied to molecules reached later. Made transitive, "shares a scaffold
with something that shares a pair with something that shares a scaffold with the seed" walks the
whole corpus through any common hinge binder, and an exclusion that removes everything is
indistinguishable from one that removes nothing. The transitive variant is available and measured,
never the default, and the cascade size is reported so the choice is visible rather than implied.

Likewise, a paper that merely CONTRIBUTES an excluded pair is reported (``papers_touched``) but is
not excluded by default. Excluding it wholesale would propagate programme membership through a
single shared solvent-exposed analogue. The pairs themselves are always excluded; the question is
only whether their paper's unrelated pairs go too, and that is a judgement the caller records.

HOW EXCLUSION IS APPLIED. Returned sets are consumed by the miner BEFORE mining, never as a filter
over a finished vocabulary. A transform mined and then removed still existed in whatever
intermediate the build cached, and a cached intermediate is what the next build reads.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

#: REQUIRED FOLLOW-UP, not implemented here and not to be implemented before the split freezes.
#:
#: Everything in this module removes a HELD-OUT PROGRAMME from a PROVISIONAL development partition.
#: That is a different and weaker guarantee than the one the scored baselines need. Once the final
#: train/validation/test split is frozen, the vocabulary must be rebuilt from TRAINING DATA ONLY,
#: and the exclusion below becomes a redundant safety net rather than the mechanism.
#:
#: Until then every vocabulary this repository can build carries
#: ``provenance.partition`` beginning with PROVISIONAL or REDUCED and ``is_frozen == False``. A
#: scored result must assert ``vocab.provenance.is_frozen`` before it is quoted, because a
#: provisional vocabulary and a frozen one are indistinguishable once a number is in a table.
REBUILD_ON_SPLIT_FREEZE = (
    "Rebuild the transform vocabulary from the frozen TRAINING partition only. Until then "
    "provenance.is_frozen is False and no scored rule-baseline number may be published."
)

#: The FGFR4 pilot programme. Each entry needs a stated reason: an id with no reason cannot be
#: audited later, and cannot be removed later either, because nobody will know what it protected.
FGFR4_PILOT = {
    "documents": {
        "doc_124539": "FGFR4 / compound 7 -- the proposed first covalent programme",
    },
    #: Matched case-insensitively against assay/endpoint text, which is where this corpus records
    #: the target. There is no target id column, so a name match is the only available handle.
    #: 'FGFR-4' and 'FGFR 4' are the same target spelled by different journals.
    "target_names": ("FGFR4", "FGFR-4", "FGFR 4", "FGFR4 kinase"),
    #: Compound 7, CHEMBL5189310. Held as a ChEMBL id rather than a SMILES because the structure
    #: must be resolved from the corpus itself; a SMILES pasted here could silently disagree with
    #: the one the pairs table carries, and the filter would then protect a molecule that is not in
    #: the data.
    "compound_ids": ("CHEMBL5189310",),
}


@dataclass
class ExclusionSet:
    """What must not reach the miner, and the evidence for each part of it."""

    papers: FrozenSet[str] = frozenset()          # papers excluded outright
    pair_uids: FrozenSet[str] = frozenset()       # pairs excluded (incl. those in excluded papers)
    molecules: FrozenSet[str] = frozenset()       # canonical molecular keys in the component
    scaffolds: FrozenSet[str] = frozenset()       # Murcko scaffold keys used for expansion
    papers_touched: FrozenSet[str] = frozenset()  # papers contributing >=1 excluded pair
    reasons: Dict[str, List[str]] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict)
    #: Which `counts` fields overlap, stated so a reader cannot add them by mistake.
    counts_overlap_note: str = ""

    def excludes_pair(self, pair_uid: str, paper_id: str) -> bool:
        return pair_uid in self.pair_uids or paper_id in self.papers

    def as_dict(self) -> dict:
        return {
            "papers": sorted(self.papers),
            "n_pair_uids": len(self.pair_uids),
            "n_molecules": len(self.molecules),
            "n_scaffolds": len(self.scaffolds),
            "papers_touched": sorted(self.papers_touched),
            "reasons": {k: sorted(v) for k, v in sorted(self.reasons.items())},
            "counts": dict(sorted(self.counts.items())),
            "counts_overlap_note": self.counts_overlap_note,
        }


def _key(smiles: Optional[str]) -> Optional[str]:
    """Canonical molecular key, or None when the string is unusable.

    Uses the evaluation's own ``mol_key`` rather than a bare ``MolToSmiles`` so that a molecule is
    the same molecule here and in scoring. Two different notions of identity between the exclusion
    filter and the scorer is exactly how a held-out molecule gets through.
    """
    if not smiles or not isinstance(smiles, str):
        return None
    from ..molkey import mol_key
    try:
        return mol_key(smiles).key
    except Exception:
        return None


def _scaffold(smiles: Optional[str]) -> Optional[str]:
    if not smiles or not isinstance(smiles, str):
        return None
    from ..molkey import scaffold_key
    try:
        sk = scaffold_key(smiles)
    except Exception:
        return None
    # An empty scaffold is what an acyclic molecule returns. Kept out: every acyclic molecule in
    # the corpus shares it, so using it as a link would merge the entire aliphatic corpus into the
    # component in one step.
    return sk or None


def papers_naming_target(
    outcomes: "Sequence | object",
    target_names: Sequence[str],
    *,
    endpoint_col: str = "endpoint",
    paper_col: str = "paper_id",
) -> Dict[str, int]:
    """Papers whose assay/endpoint text names one of ``target_names``, with the hit count.

    Only the endpoint STRING is read. No measured value, direction or outcome judgement is touched:
    this answers "is this paper about that target", which is a membership question, and reading a
    value to answer it would make an exclusion filter into a peek at the data it protects.
    """
    import pandas as pd  # noqa: F401  (outcomes is a DataFrame; import documents the contract)

    ep = outcomes[endpoint_col].astype(str)
    mask = None
    for name in target_names:
        # Case-insensitive plain-substring match, NOT a regex: 'FGFR-4' contains regex-significant
        # characters and 'FGFR 4' contains a space, and a silently mis-escaped pattern here fails
        # open -- it would exclude nothing and look like it worked.
        m = ep.str.contains(name, case=False, na=False, regex=False)
        mask = m if mask is None else (mask | m)
    if mask is None:
        return {}
    hit = outcomes.loc[mask, paper_col].astype(str)
    return dict(hit.value_counts())


def resolve_compound_ids(
    pairs: "object",
    compound_ids: Sequence[str],
    *,
    label_cols: Sequence[str] = ("before_label", "after_label"),
    resolution_cols: Sequence[str] = ("parent_resolution", "product_resolution"),
) -> Dict[str, Set[str]]:
    """Map each ChEMBL compound id to the canonical molecular keys recorded against it.

    The corpus records how a structure was resolved; where that record names a ChEMBL id, the id
    gives the structure. Returns an empty set for an id the corpus does not mention -- which is
    information, not an error, and the caller must not treat "no structure found" as "nothing to
    exclude": it means the seed must come from somewhere else.
    """
    found: Dict[str, Set[str]] = {cid: set() for cid in compound_ids}
    cols = set(getattr(pairs, "columns", []))
    text_cols = [c for c in list(resolution_cols) + list(label_cols) if c in cols]
    if not text_cols:
        return found
    for cid in compound_ids:
        mask = None
        for c in text_cols:
            m = pairs[c].astype(str).str.contains(cid, case=False, na=False, regex=False)
            mask = m if mask is None else (mask | m)
        if mask is None or not mask.any():
            continue
        sub = pairs.loc[mask]
        for col, side in (("parent_smiles", "parent"), ("product_smiles", "product")):
            if col not in cols:
                continue
            for smi in sub[col].dropna().astype(str):
                k = _key(smi)
                if k:
                    found[cid].add(k)
    return found


def build_exclusion(
    pairs: "object",
    outcomes: Optional["object"] = None,
    *,
    seed_papers: Mapping[str, str] = (),
    target_names: Sequence[str] = (),
    seed_molecule_smiles: Sequence[str] = (),
    compound_ids: Sequence[str] = (),
    use_scaffold: bool = True,
    scaffold_transitive: bool = False,
    paper_contagion: bool = False,
    max_rounds: int = 64,
) -> ExclusionSet:
    """Compute the held-out programme's connected component over the pair graph.

    The graph: molecules are nodes; each pair is an edge between its parent and its product. Seeds
    are the molecules of the seed papers, plus any molecule named by ``compound_ids`` or supplied
    directly. The component is grown to fixed point.

    ``use_scaffold`` adds one scaffold-identity step from the seed molecules. With
    ``scaffold_transitive`` it is re-applied every round, which is measured and reported but is not
    the default -- see the module docstring.
    """
    cols = set(getattr(pairs, "columns", []))
    for req in ("pair_uid", "paper_id", "parent_smiles", "product_smiles"):
        if req not in cols:
            raise ValueError(f"pairs table is missing required column {req!r}")

    reasons: Dict[str, List[str]] = defaultdict(list)
    papers: Set[str] = set()
    for pid, why in dict(seed_papers).items():
        papers.add(str(pid))
        reasons[str(pid)].append(f"seed document: {why}")

    # --- papers on the held-out target, found by name in the endpoint text -------------------
    named: Dict[str, int] = {}
    if target_names and outcomes is not None:
        named = papers_naming_target(outcomes, target_names)
        for pid, n in named.items():
            papers.add(str(pid))
            reasons[str(pid)].append(f"endpoint text names the held-out target ({n} outcome rows)")

    # --- seed molecules ------------------------------------------------------------------------
    rows = pairs[["pair_uid", "paper_id", "parent_smiles", "product_smiles"]].copy()
    rows["paper_id"] = rows["paper_id"].astype(str)
    rows["pair_uid"] = rows["pair_uid"].astype(str)

    # Canonicalise once. Done per distinct string, not per row: the same molecule appears in
    # thousands of rows and mol_key is not free.
    uniq = set(rows["parent_smiles"].dropna().astype(str)) | set(
        rows["product_smiles"].dropna().astype(str))
    keymap: Dict[str, Optional[str]] = {s: _key(s) for s in uniq}

    edges: List[Tuple[str, str, Optional[str], Optional[str]]] = []
    by_molecule: Dict[str, List[int]] = defaultdict(list)
    for i, (puid, pid, a, b) in enumerate(rows.itertuples(index=False, name=None)):
        ka = keymap.get(str(a)) if isinstance(a, str) else None
        kb = keymap.get(str(b)) if isinstance(b, str) else None
        edges.append((puid, pid, ka, kb))
        if ka:
            by_molecule[ka].append(i)
        if kb:
            by_molecule[kb].append(i)

    seeds: Set[str] = set()
    for smi in seed_molecule_smiles:
        k = _key(smi)
        if k:
            seeds.add(k)
    resolved = resolve_compound_ids(pairs, compound_ids) if compound_ids else {}
    for cid, ks in resolved.items():
        for k in ks:
            seeds.add(k)
            reasons.setdefault(f"compound:{cid}", []).append("structure resolved from the corpus")
        if not ks:
            reasons.setdefault(f"compound:{cid}", []).append(
                "NOT FOUND in the corpus: no pair records this id, so it contributes no seed "
                "molecule and the component rests on the paper-level seeds alone")
    # Every molecule of an excluded paper is a seed: the programme's compounds are exactly the
    # compounds its papers wrote about.
    for puid, pid, ka, kb in edges:
        if pid in papers:
            if ka:
                seeds.add(ka)
            if kb:
                seeds.add(kb)

    # --- scaffold index ------------------------------------------------------------------------
    scaffolds_used: Set[str] = set()
    by_scaffold: Dict[str, Set[str]] = defaultdict(set)
    if use_scaffold:
        for k in by_molecule:
            sc = _scaffold(k)
            if sc:
                by_scaffold[sc].add(k)

    def scaffold_step(frontier: Set[str]) -> Set[str]:
        add: Set[str] = set()
        for k in frontier:
            sc = _scaffold(k)
            if not sc:
                continue
            scaffolds_used.add(sc)
            add |= by_scaffold.get(sc, set())
        return add

    # --- grow to fixed point ---------------------------------------------------------------
    component: Set[str] = set(seeds)
    if use_scaffold:
        component |= scaffold_step(seeds)
    frontier = set(component)
    excluded_pairs: Set[str] = set()
    rounds = 0
    while frontier and rounds < max_rounds:
        rounds += 1
        nxt: Set[str] = set()
        for k in frontier:
            for i in by_molecule.get(k, ()):
                puid, pid, ka, kb = edges[i]
                excluded_pairs.add(puid)
                for other in (ka, kb):
                    if other and other not in component:
                        nxt.add(other)
        if use_scaffold and scaffold_transitive and nxt:
            nxt |= scaffold_step(nxt) - component
        component |= nxt
        frontier = nxt
    if rounds >= max_rounds and frontier:
        raise RuntimeError(
            f"pair-graph closure did not settle in {max_rounds} rounds; refusing to report a "
            "partial component as if it were complete")

    # Pairs of an excluded paper are excluded even if neither structure resolved.
    touched: Set[str] = set()
    for puid, pid, ka, kb in edges:
        if pid in papers:
            excluded_pairs.add(puid)
        if puid in excluded_pairs:
            touched.add(pid)
    if paper_contagion:
        for pid in touched - papers:
            reasons[pid].append("contributes a pair in the held-out component (contagion enabled)")
        papers |= touched
        for puid, pid, ka, kb in edges:
            if pid in papers:
                excluded_pairs.add(puid)

    # COUNT FIELDS THAT A READER WILL ADD MUST PARTITION.
    #
    # `seed_papers` and `papers_named_by_target` OVERLAP: a seed document whose endpoint text also
    # names the held-out target falls in both. On the real FGFR4 corpus that is exactly what
    # happens -- doc_124539 is the seed AND its endpoints say FGFR4 -- so the two fields read
    # 1 and 4 beside a papers_excluded of 4, and adding them overstates the exclusion by a paper.
    # The two original fields are kept, because each answers a real question on its own; the
    # three fields below partition the excluded set and sum to it exactly.
    _seed_ids = {str(x) for x in dict(seed_papers)}
    _named_ids = {str(x) for x in named}
    _both = _seed_ids & _named_ids
    counts = {
        "seed_papers": len(dict(seed_papers)),
        "papers_named_by_target": len(named),
        "papers_seed_only": len(_seed_ids - _named_ids),
        "papers_named_only": len(_named_ids - _seed_ids),
        "papers_seed_and_named": len(_both),
        "papers_excluded": len(papers),
        "seed_molecules": len(seeds),
        "component_molecules": len(component),
        "pairs_excluded": len(excluded_pairs),
        "papers_touched": len(touched),
        "closure_rounds": rounds,
        "pairs_total": len(edges),
    }
    overlap_note = (
        "seed_papers and papers_named_by_target OVERLAP and must not be added: "
        f"{len(_both)} document(s) are both a seed and named by the target"
        + (f" ({', '.join(sorted(_both))})" if _both else "")
        + ". The partitioning fields are papers_seed_only + papers_named_only + "
          "papers_seed_and_named == papers_excluded."
    )
    return ExclusionSet(
        counts_overlap_note=overlap_note,
        papers=frozenset(papers),
        pair_uids=frozenset(excluded_pairs),
        molecules=frozenset(component),
        scaffolds=frozenset(scaffolds_used),
        papers_touched=frozenset(touched),
        reasons={k: list(v) for k, v in reasons.items()},
        counts=counts,
    )


def fgfr4_exclusion(reference, **kwargs) -> ExclusionSet:
    """The held-out FGFR4 pilot exclusion, from a ``V93Reference``.

    Thin on purpose: the programme definition lives in ``FGFR4_PILOT`` so that one edit changes
    every build, rather than each script carrying its own copy of the document id.
    """
    return build_exclusion(
        reference.pairs,
        reference.outcomes,
        seed_papers=FGFR4_PILOT["documents"],
        target_names=FGFR4_PILOT["target_names"],
        compound_ids=FGFR4_PILOT["compound_ids"],
        **kwargs,
    )
