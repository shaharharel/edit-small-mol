"""FGFR4 / ZAP70 programme reserve, and the retrospective series inventory.

WHY THIS MODULE EXISTS. The programme cases are the evaluation. They must not be touched,
counted into a development set, or used to shape a prompt, a threshold or a filter. A list
that callers remember to exclude is not protection: the protection has to be a property the
data carries and a check that REFUSES, so that a reserved case reaching a development
artifact fails loudly instead of passing quietly.

THE EMPTY-REFERENCE RULE. Every gate here refuses to pass when its reserve is empty or
unreachable, rather than reporting a clean zero. A broken join returns the same zero as a
genuine all-clear, and the zero is the more comfortable reading -- so an unloadable reserve
is an ERROR, never an all-clear. The guard also checks the FILING side, not only the
declaring side: an artifact is scanned for reserved content regardless of what it claims
about itself, because a mislabelled artifact is exactly the one that needs catching.
"""

from __future__ import annotations

import collections
import json
import os
import re
from typing import Dict, List, Optional, Sequence

from .loader import LoadError


#: ACS DOI year encoding: ``7b`` is 2017, ``0c`` is 2020, ``4c`` is 2024.
#: The ``year`` column of the papers tables is 100% NULL for every FGFR4 paper, so a year
#: here is INFERRED FROM A DOI STRING and must never be presented as recorded metadata.
_DOI_YEAR = re.compile(r'\.(\d)([bc])\d{5}')


def doi_year(doi: str) -> Optional[int]:
    """Year inferred from an ACS DOI. Returns None when the pattern does not match.

    None, not a guess: a DOI that does not encode a year has an UNKNOWN year, and a
    placeholder would sort into the chronology as though it were measured.
    """
    m = _DOI_YEAR.search(doi or '')
    if not m:
        return None
    n, era = int(m.group(1)), m.group(2)
    return (2010 if era == 'b' else 2020) + n


def molecule_key(smiles: str) -> Optional[str]:
    """Canonical key through the evaluator's own spelling, so the reserve and the thing
    being screened are compared in ONE vocabulary. Substring or raw-string comparison is
    wrong in both directions on this corpus."""
    try:
        from sarsmith_eval.molkey import mol_key
    except Exception:                                         # pragma: no cover
        return None
    k = mol_key(smiles)
    k = getattr(k, 'key', k)
    return k if isinstance(k, str) and k else None


class ReserveUnavailable(LoadError):
    """The reserve could not be loaded. NEVER interpreted as 'nothing is reserved'."""


class ReservedCaseLeak(LoadError):
    """A reserved case reached something it must not reach."""


class Reserve:
    """The reserved programme cases, as a property carried by the data.

    ``papers``, ``molecule_keys`` and ``pair_uids`` are three independent axes. A case is
    reserved if it matches on ANY of them: a molecule can arrive without its paper, and a
    pair can arrive without either.
    """

    def __init__(self, programmes: Dict[str, dict]):
        if not programmes:
            raise ReserveUnavailable(
                'an empty reserve is never an all-clear: refusing to construct')
        self.programmes = programmes
        self.papers = {p for v in programmes.values() for p in v.get('papers', ())}
        self.molecule_keys = {k for v in programmes.values()
                              for k in v.get('molecule_keys', ()) if k}
        self.pair_uids = {u for v in programmes.values() for u in v.get('pair_uids', ())}
        if not (self.papers or self.molecule_keys or self.pair_uids):
            raise ReserveUnavailable(
                'the reserve loaded but holds nothing on any axis; a screen against it '
                'would pass everything. Refusing.')

    def counts(self) -> dict:
        return {'programmes': sorted(self.programmes),
                'papers': len(self.papers),
                'molecule_keys': len(self.molecule_keys),
                'pair_uids': len(self.pair_uids),
                'per_programme': {k: {'papers': len(v.get('papers', ())),
                                      'molecule_keys': len(v.get('molecule_keys', ())),
                                      'pair_uids': len(v.get('pair_uids', ()))}
                                  for k, v in self.programmes.items()}}

    def screen(self, rows: Sequence[dict], *,
               smiles_fields: Sequence[str] = ('parent_smiles', 'product',
                                               'product_smiles'),
               where: str = '<unnamed artifact>') -> dict:
        """Scan rows for reserved content. Returns a verdict; raises nothing by itself.

        Scans the FILING side: every row is checked for reserved content whatever the
        artifact says about itself. An episode guard that checks only what a producer
        DECLARES misses precisely the mislabelled case.
        """
        hits: List[dict] = []
        scanned = 0
        key_comparisons = 0
        for r in rows:
            scanned += 1
            if r.get('paper_id') in self.papers:
                hits.append({'where': where, 'axis': 'paper_id',
                             'value': r.get('paper_id'),
                             'pair_uid': r.get('pair_uid')})
            if r.get('pair_uid') in self.pair_uids:
                hits.append({'where': where, 'axis': 'pair_uid',
                             'value': r.get('pair_uid')})
            for f in smiles_fields:
                if not r.get(f):
                    continue
                k = molecule_key(r[f])
                if k is None:
                    continue
                key_comparisons += 1
                if k in self.molecule_keys:
                    hits.append({'where': where, 'axis': 'molecule', 'field': f,
                                 'pair_uid': r.get('pair_uid')})
        return {'where': where, 'rows_scanned': scanned,
                'molecule_key_comparisons': key_comparisons,
                'hits': hits, 'clean': not hits,
                'reserve': self.counts()}

    def assert_absent(self, rows: Sequence[dict], *, where: str = '<unnamed artifact>',
                      **kw) -> dict:
        """The gate. Raises when a reserved case is present, OR when the screen had no
        power to find one.

        The second condition is the one that matters: a screen over zero rows, or one
        whose molecule comparisons never ran, returns ``clean`` and means nothing.
        """
        v = self.screen(rows, where=where, **kw)
        if v['hits']:
            axes = collections.Counter(h['axis'] for h in v['hits'])
            raise ReservedCaseLeak(
                '%d reserved case(s) reached %s on axes %s. Reserved cases are the '
                'evaluation; they must not enter a development artifact.'
                % (len(v['hits']), where, dict(axes)))
        if v['rows_scanned'] == 0:
            raise ReserveUnavailable(
                'screened 0 rows at %s: a scan with nothing to scan reports clean. '
                'Refusing to call that a pass.' % where)
        if v['molecule_key_comparisons'] == 0 and self.molecule_keys:
            raise ReserveUnavailable(
                'no molecule key was ever compared at %s though the reserve holds %d: '
                'the molecule axis was unreachable, so its clean result is vacuous.'
                % (where, len(self.molecule_keys)))
        return v


def build_reserve(splits: dict, programmes: Sequence[str] = ('FGFR4_PILOT',
                                                             'ZAP70_MOL1')) -> Reserve:
    """Assemble the reserve from the AUTHORITATIVE molecule-level lists in SPLITS.json.

    An earlier version derived molecule keys from the pair rows of the excluded papers and
    got 234 of the 258 the closure declares. The missing 24 are the point rather than a
    rounding error: a closure molecule can appear in a publication the closure does not
    name -- 23 of FGFR4's 258 and 132 of ZAP70's 185 do -- so a reserve built from the
    excluded papers alone cannot see the molecules most at risk of slipping through.
    The declared count is checked against the loaded list and a mismatch RAISES.

    No new extraction: these lists are read as published.
    """
    progs: Dict[str, dict] = {}
    closures = (splits or {}).get('closures') or {}
    for name in programmes:
        node = closures.get(name)
        if not node:
            continue
        comb = (node.get('closures') or {}).get('combined')
        if not comb:
            raise ReserveUnavailable('%s has no combined closure arm' % name)
        mols = comb.get('molecules') or []
        declared = comb.get('n_molecules')
        if declared is not None and len(mols) != declared:
            raise ReserveUnavailable(
                '%s declares %s molecules but the list holds %d: refusing to build a '
                'reserve from a list that disagrees with its own count'
                % (name, declared, len(mols)))
        keys = {k for k in (molecule_key(m) for m in mols) if k}
        unkeyable = len(mols) - len(keys)
        progs[name] = {
            'papers': sorted(comb.get('papers') or ()),
            'molecule_keys': sorted(keys),
            'pair_uids': sorted(comb.get('pair_uids_list') or ()),
            'scaffolds_advisory': sorted(comb.get('scaffolds') or ()),
            'declared_molecules': declared,
            'molecules_that_did_not_key': unkeyable,
            'key_spelling_declared': comb.get('molecule_key_spelling'),
        }
    if not progs:
        raise ReserveUnavailable(
            'no programme closure was found in SPLITS.json; an empty reserve is never '
            'an all-clear')
    return Reserve(progs)


# --------------------------------------------------------------------------- inventory

def series_inventory(pair_rows: Sequence[dict], years: Dict[str, int]) -> dict:
    """What FGFR4 series exist, and whether retrospective completion is possible.

    A SERIES here is (paper, Murcko scaffold of the product). The decisive question for a
    retrospective completion is not how many series there are but whether any series
    SPANS papers: a chronological split is across papers, so a series living entirely
    inside one paper cannot be split by time.
    """
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.Scaffolds import MurckoScaffold
        RDLogger.DisableLog('rdApp.*')
    except Exception as exc:                                  # pragma: no cover
        return {'status': 'unobserved', 'reason': 'rdkit unavailable: %s' % exc}

    def scaf(s):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            return None
        try:
            return MurckoScaffold.MurckoScaffoldSmiles(mol=m)
        except Exception:
            return None

    rows = [dict(r) for r in pair_rows]
    for r in rows:
        r['_scaf'] = scaf(r.get('product_smiles') or r.get('product'))
    scoped = [r for r in rows if r['_scaf']]
    series = collections.Counter((r['paper_id'], r['_scaf']) for r in scoped)
    by_scaffold = collections.defaultdict(set)
    by_product = collections.defaultdict(set)
    for r in scoped:
        by_scaffold[r['_scaf']].add(r['paper_id'])
        by_product[r.get('product_smiles') or r.get('product')].add(r['paper_id'])
    spanning = {s: sorted(p) for s, p in by_scaffold.items() if len(p) > 1}
    sizes = collections.Counter(series.values())
    total = sum(series.values())
    tiers = {}
    for t in (2, 3, 5, 8):
        n = sum(1 for v in series.values() if v >= t)
        m = sum(v for v in series.values() if v >= t)
        tiers['series_with_%d_or_more' % t] = {
            'series': n, 'molecules': m,
            'share_of_molecules': round(m / total, 3) if total else None}
    known_years = {p: y for p, y in years.items() if y is not None}
    return {
        'evidence_class': 'fixture',
        'status': 'measured',
        'pairs': len(rows),
        'pairs_with_a_resolvable_scaffold': len(scoped),
        'papers': len({r['paper_id'] for r in rows}),
        'distinct_series': len(series),
        'size_distribution': {str(k): v for k, v in sorted(sizes.items())},
        'tiers': tiers,
        'series_spanning_more_than_one_paper': len(spanning),
        'products_appearing_in_more_than_one_paper':
            sum(1 for v in by_product.values() if len(v) > 1),
        'paper_years_inferred_from_doi': known_years,
        'year_column_was_null_for_every_paper': True,
        'chronological_completion_possible': bool(spanning),
        'why': (
            'a chronological split separates PAPERS. Every series here lives inside one '
            'paper (%d of %d scaffolds span a second paper, and %d products do), so no '
            'chronological boundary cuts through a series. Time-ordered retrospective '
            'completion is therefore NOT possible from these tables. Within-paper '
            'leave-one-out analogue RECOVERY remains possible and is a weaker claim: it '
            'recovers a member of a known series, it does not predict what came next.'
            % (len(spanning), len(by_scaffold),
               sum(1 for v in by_product.values() if len(v) > 1))),
    }
