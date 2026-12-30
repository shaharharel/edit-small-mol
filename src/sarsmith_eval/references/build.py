"""Reference sets D(q), S(q), P(q) per query (spec §2).

* **D(q), direct** -- published directed products of this parent. In modes B/C restricted to the
  approved goal. A different reported product from the same parent still counts as a direct hit.
* **S(q), series** -- all eligible tested or synthesised products in the parent's defined
  medicinal-chemistry series, even when compared against a different parent. Requires *explicit,
  reviewed* membership with source IDs.
* **P(q), paper** -- all eligible products across the corresponding publication(s), excluding the
  starting molecule, unrelated controls, precursors and non-designed species.

Three rules in the spec are easy to violate by accident and are enforced here:

1. **X is removed from every level.** A parent that reappears as its own product would make a
   copy-the-input generator look like a perfect recoverer.
2. **D ⊆ S ⊆ P is asserted, never imposed.** Spec §2: "Never add products solely to satisfy this
   check." ``validate_nesting`` therefore *reports* violations rather than repairing them -- a
   violation means the series or paper linkage is wrong and needs review, and silently unioning
   the sets would hide exactly that.
3. **No series label means unavailable, not empty.** ``S`` is ``None`` when the parent has no
   reviewed series, which propagates to a ``None`` score rather than a zero. Substituting the
   paper set for a missing series is explicitly forbidden.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from statistics import median
from typing import Dict, Iterable, List, Optional, Sequence, Set


class ReferenceMergeError(ValueError):
    """Raised when reference rows from different design problems would be pooled into one query.

    A ``ValueError`` because a merged reference set is an invalid *value* to score against, not a
    recoverable runtime state: every hit and recall computed from it is measured against a
    denominator that includes another design problem's answers.
    """


#: The context dimensions that make two rows DIFFERENT design problems even on the same parent.
#:
#: Publication was the first one found (a popular starting material is reused across unrelated
#: programmes), but it is not sufficient, and keying on it alone left two silent merges:
#:
#: ``episode``
#:     One paper runs several design episodes. Each has its own objective and hypothesis, and the
#:     products of episode 2 are not answers to episode 1's question. Pooling them credits a model
#:     for solving a problem it was not asked -- inside a single paper, so no cross-paper check
#:     can see it. ``E`` already treats the episode as the design unit; the QUERY KEY did not.
#: ``target``
#:     The same parent is optimised against different proteins (selectivity work does this by
#:     construction). A product designed for target T2 is not a right answer for a query about
#:     T1, and the two carry different measured endpoints.
#:
#: Each is detected from the rows whether or not it is part of the key, so an accidental merge is
#: an error rather than a wider denominator. Default field names are the corpus's own.
CONTEXT_DIMENSIONS = ("paper", "episode", "target")
DEFAULT_CONTEXT_FIELDS = {"paper": "paper_id", "episode": "episode_uid", "target": "target_id"}


@dataclass
class ReferenceSets:
    """Reference levels for one query. ``None`` marks a level that is unavailable."""

    query_id: str
    parent_key: str
    #: Which paper's design problem this query is. None when the caller did not supply paper_key.
    paper_id: Optional[str] = None
    #: Which episode and applicable target context this query is, when keyed by them.
    episode_id: Optional[str] = None
    target_id: Optional[str] = None
    #: Papers merged into this query. Non-empty means one parent spanned several papers and their
    #: products were pooled: each paper's answers are then reachable as the others' hits. Recorded
    #: rather than discarded so a caller can see the contamination instead of inheriting it.
    merged_papers: Set[str] = field(default_factory=set)
    #: dimension -> the distinct values pooled into this query, for EVERY context dimension.
    #: ``merged_papers`` is the paper entry, kept as its own attribute for existing callers.
    merged_contexts: Dict[str, Set[str]] = field(default_factory=dict)
    D: Set[str] = field(default_factory=set)
    E: Optional[Set[str]] = None
    S: Optional[Set[str]] = None
    P: Optional[Set[str]] = None
    sources: Dict[str, Set[str]] = field(default_factory=dict)   # level -> source record ids
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Optional[Set[str]]]:
        return {"D": self.D, "E": self.E, "S": self.S, "P": self.P}

    def assert_isolated(self) -> None:
        """Refuse to hand out a reference set that pooled several design problems.

        ``merged_papers``/``merged_contexts`` being recorded is not enough on its own: a caller
        that never looks at them scores against a union of design problems and reports the result
        as one. Any consumer that is about to SCORE against these sets calls this first, so an
        accidental merge stops the run instead of widening a denominator.

        Checks every context dimension, not publication alone. Two episodes of one paper, or two
        targets of one episode, are two design problems as surely as two papers are.
        """
        if self.merged_papers:
            raise ReferenceMergeError(
                f"reference set {self.query_id!r} pooled the products of "
                f"{sorted(self.merged_papers)} into one query. Each publication is a separate "
                "design problem with its own right answers, so this set credits a model for "
                "recovering another paper's product. Build with paper_key to isolate by "
                "publication, or pass merge_papers=True to request the pooled set deliberately.")
        for dim in CONTEXT_DIMENSIONS:
            vals = self.merged_contexts.get(dim)
            if dim != "paper" and vals:
                raise ReferenceMergeError(
                    f"reference set {self.query_id!r} pooled {dim} context {sorted(vals)} into "
                    f"one query. The same parent, publication and objective can still be two "
                    f"different design problems: a product designed in another {dim} is not a "
                    f"right answer here. Key by {dim} ({DEFAULT_CONTEXT_FIELDS[dim]}) to isolate, "
                    f"or pass allow_merge=('{dim}',) to aggregate at that level deliberately.")

    @property
    def expands_beyond_direct(self) -> Optional[bool]:
        """Whether S actually adds anything to D (spec §2 asks for the percentage of queries
        with real expansion; if S==D throughout, no claim of broader recovery may be made)."""
        if self.S is None:
            return None
        return len(self.S - self.D) > 0


def reference_query_id(parent_key: str, goal: Optional[str] = None,
                       paper: Optional[str] = None, episode: Optional[str] = None,
                       target: Optional[str] = None) -> str:
    """The key a design problem is filed under.

    One function, used by the builder and by every consumer that looks a query up, so a new
    context dimension cannot be added to the key in one place and missed in the other -- which
    would silently return "no reference set" for every query, indistinguishable from a query that
    genuinely has none.
    """
    key = parent_key
    if goal is not None:
        key = f"{key}||{goal}"
    if paper is not None:
        key = f"{key}@@{paper}"
    if episode is not None:
        key = f"{key}##{episode}"
    if target is not None:
        key = f"{key}%%{target}"
    return key


def build_reference_sets(
    pair_rows: Iterable[dict],
    series_members: Optional[Dict[str, Set[str]]] = None,
    paper_products: Optional[Dict[str, Set[str]]] = None,
    goal_key: Optional[str] = None,
    paper_key: Optional[str] = None,
    episode_key: Optional[str] = None,
    target_key: Optional[str] = None,
    merge_papers: Optional[bool] = None,
    allow_merge: Optional[Sequence[str]] = None,
    context_fields: Optional[Dict[str, str]] = None,
) -> Dict[str, ReferenceSets]:
    """Build one ReferenceSets per design problem.

    ``pair_rows`` rows carry ``paper_id``, ``parent_key``, ``product_key`` and optionally
    ``objective_id`` and ``pair_uid``. ``series_members`` maps a *reviewed* series id to its
    product keys; ``paper_products`` maps paper_id to its eligible product keys. Both are passed
    in rather than inferred: the spec forbids deriving series from the paper alone or from
    similarity.

    ``goal_key``, when given, names the row field that identifies the approved objective; queries
    are then keyed by (parent, goal) and D restricted to products linked to that objective, per
    the mode-B/C rule.

    ``paper_key`` names the row field identifying the publication. SUPPLY IT whenever a parent can
    appear in more than one paper, which in this corpus it does: a popular starting material is
    reused across unrelated programmes. Keyed by parent alone, those collapse into one query whose
    D is the union, so a model is credited for recovering the OTHER paper's product -- a silent
    inflation of Hit/Recall with no error raised and no data missing. When it is omitted the old
    (parent, goal) keying is preserved for compatibility, but any merge is recorded in
    ``merged_papers`` rather than passing unnoticed.

    ``merge_papers`` states what to do when rows from several publications land in one group.
    Recording the merge was not enough -- a caller who never reads ``merged_papers`` scores
    against the union and reports it as one result -- so the policy is now explicit:

      * ``False``  -- REFUSE. A cross-paper group raises ``ReferenceMergeError`` instead of
                      producing a wider denominator. This is what every scoring consumer passes.
      * ``True``   -- pool deliberately, recording the papers. Aggregation at the paper level is
                      a legitimate thing to ask for; it just has to be asked for.
      * ``None``   -- the pre-existing behaviour: pool and record. Retained only for callers that
                      inspect ``merged_papers`` themselves, and ``assert_isolated()`` is the
                      check they must run before scoring.

    So the rule is isolate by default, merge only when asked -- never merge by omission.

    ``episode_key`` and ``target_key`` complete that isolation. Publication was only the first
    context dimension found; within ONE publication, one parent and one approved objective, two
    design episodes and two applicable targets are still two different design problems, and
    keying on (parent, goal, paper) pooled them with no error and nothing missing. Supply these
    keys to isolate by episode and by target context.

    Whether or not a dimension is part of the key, an accidental pooling on it is DETECTED from
    the rows and raised (see ``allow_merge``): detection does not depend on remembering to key.

    ``allow_merge`` names the context dimensions this call may legitimately aggregate over, e.g.
    ``("episode",)`` for a paper-level reference set. Aggregation at the appropriate reference
    level is a legitimate thing to ask for; it just has to be asked for. ``merge_papers=True``
    allows every dimension, preserving the previous "pool deliberately" behaviour.

    ``context_fields`` overrides which row field carries each dimension (defaults:
    ``paper_id`` / ``episode_uid`` / ``target_id``).
    """
    series_members = series_members or {}
    paper_products = paper_products or {}
    fields = dict(DEFAULT_CONTEXT_FIELDS)
    fields.update(context_fields or {})
    if paper_key:
        fields["paper"] = paper_key
    if episode_key:
        fields["episode"] = episode_key
    if target_key:
        fields["target"] = target_key
    allowed = set(allow_merge or ())
    unknown_dim = sorted(allowed - set(CONTEXT_DIMENSIONS))
    if unknown_dim:
        raise ValueError(f"allow_merge names unknown context dimension(s): {unknown_dim}")
    if merge_papers:
        allowed |= set(CONTEXT_DIMENSIONS)

    # Episode products come from the rows themselves: every product recorded under an episode_uid
    # belongs to that episode's design problem, whichever parent it was tried on.
    pair_rows = list(pair_rows)
    episode_products: Dict[str, Set[str]] = defaultdict(set)
    for r in pair_rows:
        eid, pro = r.get("episode_uid"), r.get("product_key")
        if eid and pro:
            episode_products[eid].add(pro)

    grouped: Dict[tuple, List[dict]] = defaultdict(list)
    for r in pair_rows:
        par = r.get("parent_key")
        pro = r.get("product_key")
        if not par or not pro:
            continue
        goal = r.get(goal_key) if goal_key else None
        paper = r.get(paper_key) if paper_key else None
        episode = r.get(episode_key) if episode_key else None
        target = r.get(target_key) if target_key else None
        grouped[(par, goal, paper, episode, target)].append(r)

    out: Dict[str, ReferenceSets] = {}
    for (par, goal, paper, episode, target), rows in grouped.items():
        qid = reference_query_id(par, goal, paper, episode, target)
        # Context actually represented in this group, per dimension. With the dimension's key
        # supplied this is always one value; without it, more than one means the products of
        # several design problems were pooled into one denominator.
        merged: Dict[str, Set[str]] = {}
        for dim in CONTEXT_DIMENSIONS:
            seen = {r.get(fields[dim]) for r in rows if r.get(fields[dim]) not in (None, "")}
            if len(seen) > 1:
                if dim not in allowed and merge_papers is not None:
                    raise ReferenceMergeError(
                        f"pair rows spanning {dim} {sorted(seen)} share parent {par!r} and would "
                        f"be pooled into one reference set. Each {dim} is a separate design "
                        f"problem -- the same parent, publication and objective can still be two "
                        f"of them -- so pooling credits a model for recovering another "
                        f"{dim}'s product and widens every denominator silently. Supply "
                        f"{dim}_key to isolate, or pass allow_merge=('{dim}',) if the pooled set "
                        f"is what you actually want.")
                merged[dim] = {str(s) for s in seen}
        seen_papers = merged.get("paper", set())
        rs = ReferenceSets(query_id=qid, parent_key=par, paper_id=paper,
                           episode_id=episode, target_id=target,
                           merged_papers=set(seen_papers),
                           merged_contexts=merged)

        # ---- D: directed products of this parent (restricted to the goal in B/C)
        d_src: Set[str] = set()
        for r in rows:
            rs.D.add(r["product_key"])
            if r.get("pair_uid"):
                d_src.add(str(r["pair_uid"]))
        rs.sources["D"] = d_src

        # ---- E: every product of the SAME IDENTIFIED EPISODE
        #
        # The episode is the design unit: one objective, one hypothesis, several edits tried
        # against the same parent. Recovering a sibling edit from the same episode is a real
        # recovery of the design intent, which D alone cannot credit because D holds only the
        # products of THIS parent row.
        #
        # E is built from episode_uid, never inferred from the paper: two episodes in one paper
        # are two different design problems, and merging them would credit a model for solving a
        # problem it was not asked about. When no episode is identified, E stays None --
        # unavailable, not empty.
        eids = {r.get("episode_uid") for r in rows if r.get("episode_uid")}
        if eids:
            e: Set[str] = set()
            e_src: Set[str] = set()
            for eid in eids:
                members = episode_products.get(eid)
                if members:
                    e |= set(members)
                    e_src.add(str(eid))
            if e_src:
                rs.E = e
                rs.sources["E"] = e_src
            else:
                rs.notes.append("episode ids present but no episode products resolved")

        # ---- S: reviewed series membership, if any
        sids = {r.get("series_id") for r in rows if r.get("series_id")}
        if sids:
            s: Set[str] = set()
            s_src: Set[str] = set()
            for sid in sids:
                members = series_members.get(sid)
                if members:
                    s |= set(members)
                    s_src.add(str(sid))
            if s_src:
                rs.S = s
                rs.sources["S"] = s_src
            else:
                rs.notes.append("series ids present but no reviewed membership supplied")
        # else: S stays None -- unavailable, NOT empty

        # ---- P: eligible products across the paper(s)
        papers = {r.get("paper_id") for r in rows if r.get("paper_id")}
        p: Set[str] = set()
        p_src: Set[str] = set()
        for pid in papers:
            prods = paper_products.get(pid)
            if prods:
                p |= set(prods)
                p_src.add(str(pid))
        if p_src:
            rs.P = p
            rs.sources["P"] = p_src

        # ---- rule 1: the parent is never its own reference
        rs.D.discard(par)
        if rs.E is not None:
            rs.E.discard(par)
        if rs.S is not None:
            rs.S.discard(par)
        if rs.P is not None:
            rs.P.discard(par)

        out[qid] = rs
    return out


def validate_nesting(sets: ReferenceSets) -> List[str]:
    """Report D ⊄ S or S ⊄ P. Never repairs them (spec §2)."""
    problems: List[str] = []
    if sets.S is not None:
        extra = sets.D - sets.S
        if extra:
            problems.append(
                f"{len(extra)} direct products are absent from the series set "
                f"(e.g. {sorted(extra)[:2]}); series linkage needs review"
            )
    if sets.S is not None and sets.P is not None:
        extra = sets.S - sets.P
        if extra:
            problems.append(
                f"{len(extra)} series products are absent from the paper set "
                f"(e.g. {sorted(extra)[:2]}); expected for a cross-paper series, "
                "report these queries as non-nested"
            )
    if sets.S is None and sets.P is not None and sets.D - sets.P:
        problems.append("direct products absent from the paper set with no series to mediate")
    return problems


def coverage_report(all_sets: Sequence[ReferenceSets]) -> dict:
    """The denominators spec §2 requires to be stated alongside any recovery claim."""
    n = len(all_sets)
    with_s = [s for s in all_sets if s.S is not None]
    with_p = [s for s in all_sets if s.P is not None]
    expanding = [s for s in with_s if s.expands_beyond_direct]
    nonnested = [s for s in all_sets if validate_nesting(s)]
    d_sizes = [len(s.D) for s in all_sets if s.D]
    s_sizes = [len(s.S) for s in with_s if s.S]
    p_sizes = [len(s.P) for s in with_p if s.P]
    return {
        "n_queries": n,
        "n_with_series": len(with_s),
        "n_without_series_unavailable": n - len(with_s),
        "n_with_paper_set": len(with_p),
        "n_series_expands_beyond_direct": len(expanding),
        "pct_real_expansion_beyond_D": round(100 * len(expanding) / len(with_s), 2) if with_s else None,
        "median_reference_size": {
            "D": median(d_sizes) if d_sizes else None,
            "S": median(s_sizes) if s_sizes else None,
            "P": median(p_sizes) if p_sizes else None,
        },
        "n_queries_with_nesting_violation": len(nonnested),
        "warning_if_no_expansion": (
            "S equals D for every query with a series: no claim of broader recovery may be made"
            if with_s and not expanding else None
        ),
    }


def benchmark_exposure_universes(pair_rows, eligible_rows):
    """12K v1 audit only. A goal group may cover multiple recorded episodes in one paper.

    Keep D limited to complete pairs. Expand E and P to resolved, non-null,
    non-quarantined products for the linked episodes and publications.
    """
    ep, pp = defaultdict(set), defaultdict(set)
    for row in eligible_rows:
        if row['product_key']:
            pp[row['paper_id']].add(row['product_key'])
            ep[row['paper_id'], row['episode_uid']].add(row['product_key'])
    groups = defaultdict(list)
    for r in pair_rows:
        groups[r['prompt_group_M2']].append(r)
    result = {}
    for key, rows in groups.items():
        panel = build_reference_sets(rows, paper_products=pp, goal_key='prompt_group_M2',
                                     merge_papers=False, allow_merge=('episode',))
        if len(panel) != 1:
            raise ValueError('Prompt group does not identify a single design problem')
        rs = next(iter(panel.values()))
        rs.E = set().union(*(ep[r['paper_id'],r['episode_uid']] for r in rows)) - {rs.parent_key}
        if not rs.P or not rs.D or not rs.D <= rs.E <= rs.P:
            raise ValueError('Unresolved reference nesting')
        result[key] = rs
    return result
