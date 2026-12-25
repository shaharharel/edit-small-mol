"""Indivisible groups for the frozen split (spec §2).

The split is by paper, but a paper is not the unit of independence. Spec §2 requires groups that
link "duplicate papers, confirmed series, repeated and reversed comparisons and repeated parents",
and requires checking "cross-partition product reuse, parent/product crossover, close series and
copied rationale text".

This module builds those groups as connected components of an explicit edge set, so that every
reason two papers ended up inseparable is recorded and auditable rather than implied by a
clustering heuristic. Nothing here chooses train/val/test; ``assign.py`` does that, given these
components.

Edges, each tagged with why it exists:

``duplicate_reading``
    the same paper read twice (the declared internal duplicates)
``shared_parent``
    two papers whose eligible pairs share a parent molecular key
``shared_product``
    two papers that report the same product molecular key -- the direct route to
    cross-partition product reuse
``parent_product_crossover``
    one paper's parent is another paper's product; a model that saw the molecule as a product
    has seen the test query's starting point
``reversed_comparison``
    A->B in one paper and B->A in another

A deliberate omission: there is no similarity-threshold edge. Spec §2 forbids inferring series
from "paper alone or similarity thresholds", and a Tanimoto cutoff here would silently merge
unrelated chemistry into one giant component.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

EdgeReason = str


@dataclass
class GroupGraph:
    """Papers as nodes, inseparability reasons as edges."""

    nodes: Set[str] = field(default_factory=set)
    edges: Dict[Tuple[str, str], Set[EdgeReason]] = field(default_factory=dict)

    def add_node(self, paper: str) -> None:
        if paper:
            self.nodes.add(paper)

    def add_edge(self, a: str, b: str, reason: EdgeReason) -> None:
        if not a or not b or a == b:
            return
        self.nodes.add(a)
        self.nodes.add(b)
        key = (a, b) if a < b else (b, a)
        self.edges.setdefault(key, set()).add(reason)

    def components(self) -> List[Set[str]]:
        """Connected components, largest first. Deterministic for a fixed node set."""
        adj: Dict[str, Set[str]] = defaultdict(set)
        for (a, b) in self.edges:
            adj[a].add(b)
            adj[b].add(a)
        seen: Set[str] = set()
        out: List[Set[str]] = []
        for n in sorted(self.nodes):
            if n in seen:
                continue
            stack, comp = [n], set()
            while stack:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                comp.add(cur)
                stack.extend(sorted(adj[cur] - seen))
            out.append(comp)
        out.sort(key=lambda c: (-len(c), sorted(c)[0]))
        return out

    def reasons_within(self, comp: Set[str]) -> Dict[EdgeReason, int]:
        counts: Dict[EdgeReason, int] = defaultdict(int)
        for (a, b), rs in self.edges.items():
            if a in comp and b in comp:
                for r in rs:
                    counts[r] += 1
        return dict(counts)


def _usable_key(row, name):
    """Return a usable canonical key, or None -- and REFUSE a float NaN loudly.

    ``Series.map(dict)`` yields ``np.nan`` for an unmatched key, and **nan is truthy**.
    A caller that maps structures through a lookup and passes the result here therefore
    sends every unresolved row in under one shared key, and ``by_parent[nan]`` becomes a
    clique joining all of them. Measured on D5K before the caller was fixed: 161,573
    shared_parent edges, a largest component of 1,181 publications -- 25.0% of the
    corpus in one group -- which dragged the split to 0.677 / 0.028 / 0.295.

    The docstring already said keys must be canonical, and ``if par:`` is a correct
    guard against None and the empty string. It is not a guard against nan, and the
    failure is silent: a wrong split that looks like a split. So a non-string key
    raises here rather than being skipped, because skipping it silently would drop the
    row and this project has lost rows that way before. An unresolved structure should
    arrive as None.
    """
    v = row.get(name)
    if v is None or v == "":
        return None
    if not isinstance(v, str):
        raise TypeError(
            "%s is %r (%s), not a canonical string key. A float NaN here is almost "
            "always Series.map(dict) on an unmatched structure; nan is truthy, so it "
            "would group every unresolved row into one clique. Pass None for an "
            "unresolved structure." % (name, v, type(v).__name__))
    return v


def build_group_graph(
    pair_rows: Iterable[dict],
    duplicate_pairs: Iterable[Tuple[str, str]] = (),
    series_links: Iterable[Tuple[str, str]] = (),
) -> GroupGraph:
    """Build the graph from eligible pair rows.

    ``pair_rows`` needs only four fields per row: ``paper_id``, ``parent_key``, ``product_key``
    and optionally ``series_id``. Keys must already be canonical (see ``molkey``); passing raw
    SMILES here would miss reuse that differs only in spelling.

    ``series_links`` carries explicitly reviewed series membership as (paper_a, paper_b). Spec §2
    requires "explicit, reviewed membership with source IDs" -- this function will not invent it.
    """
    g = GroupGraph()

    by_parent: Dict[str, Set[str]] = defaultdict(set)
    by_product: Dict[str, Set[str]] = defaultdict(set)
    directed: Set[Tuple[str, str, str]] = set()   # (paper, parent, product)

    for r in pair_rows:
        paper = r.get("paper_id")
        if not paper:
            continue
        g.add_node(paper)
        par, pro = _usable_key(r, "parent_key"), _usable_key(r, "product_key")
        if par:
            by_parent[par].add(paper)
        if pro:
            by_product[pro].add(paper)
        if par and pro:
            directed.add((paper, par, pro))

    for papers in by_parent.values():
        ps = sorted(papers)
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                g.add_edge(ps[i], ps[j], "shared_parent")

    for papers in by_product.values():
        ps = sorted(papers)
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                g.add_edge(ps[i], ps[j], "shared_product")

    # a molecule that is a product in one paper and a parent in another
    product_papers = {k: v for k, v in by_product.items()}
    for key, parents in by_parent.items():
        for pa in sorted(parents):
            for pb in sorted(product_papers.get(key, ())):
                g.add_edge(pa, pb, "parent_product_crossover")

    # A->B here, B->A there
    rev: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    for paper, par, pro in directed:
        rev[(par, pro)].add(paper)
    for (par, pro), papers in rev.items():
        for other in sorted(rev.get((pro, par), ())):
            for p in sorted(papers):
                g.add_edge(p, other, "reversed_comparison")

    for a, b in duplicate_pairs:
        g.add_edge(a, b, "duplicate_reading")
    for a, b in series_links:
        g.add_edge(a, b, "confirmed_series")

    return g


def component_report(g: GroupGraph, large_threshold: int = 25) -> dict:
    """Summary the spec asks to be documented: sizes, and the large components called out.

    Spec §2: "Document ambiguous groups and large components." A component holding a large share
    of all papers means the split cannot really be 75/10/15 at the paper level, and saying so is
    required rather than optional.
    """
    comps = g.components()
    sizes = [len(c) for c in comps]
    n_papers = len(g.nodes)
    largest = comps[0] if comps else set()
    big = [c for c in comps if len(c) >= large_threshold]
    return {
        "n_papers": n_papers,
        "n_components": len(comps),
        "largest_component": len(largest),
        "largest_component_share": (len(largest) / n_papers) if n_papers else 0.0,
        "n_singletons": sum(1 for s in sizes if s == 1),
        "median_size": sorted(sizes)[len(sizes) // 2] if sizes else 0,
        "n_components_at_or_above_threshold": len(big),
        "large_threshold": large_threshold,
        "papers_in_large_components": sum(len(c) for c in big),
        "largest_component_reasons": g.reasons_within(largest) if largest else {},
        "edge_reason_totals": _edge_totals(g),
    }


def _edge_totals(g: GroupGraph) -> Dict[str, int]:
    tot: Dict[str, int] = defaultdict(int)
    for rs in g.edges.values():
        for r in rs:
            tot[r] += 1
    return dict(tot)
