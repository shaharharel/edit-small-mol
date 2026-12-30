"""Learn the directed transform vocabulary from a training partition.

One deterministic fragmentation and attachment policy, shared by both rule baselines, applied to
training pairs only. The policy is the maximum common substructure between parent and product: the
atoms outside the MCS on each side are the `before` and `after` fragments, and the bond crossing
into the MCS is the attachment point.

WHY MCS AND NOT A FRAGMENTATION ENUMERATION. Our pairs are design pairs, not MMP pairs -- an
extractor read a paper and named the two compounds the authors went between. There is no enumerated
single transformation to recover, so a BRICS/RECAP enumeration would invent cut points the chemists
never used. The MCS asks the narrower question the data can answer: what actually differs between
these two molecules.

WHAT THIS REFUSES TO LEARN, and why each refusal matters:

* Pairs where the difference is not ONE contiguous region. A transform is a local substitution; a
  pair differing in two places teaches two transforms at once and we cannot tell which carried the
  effect.
* Fragments above MAX_FRAGMENT_HEAVY_ATOMS. Past that it is a scaffold hop, and a baseline armed
  with scaffold hops can reach products no local-edit method should reach.
* Pairs whose structures do not parse. Counted, never silently skipped.

Stereochemistry is preserved: the MCS is computed with chirality honoured, so an inversion is a
real transform rather than a no-op. A pair differing ONLY in stereochemistry yields an empty
fragment pair and is refused -- the earlier `site_of_change` work found exactly this class
returning zero site rows, and a silently empty transform would be sampled as a no-op edit.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .vocabulary import (DUMMY, MAX_FRAGMENT_HEAVY_ATOMS, Transform, TransformVocabulary,
                         VocabularyProvenance)


def _mcs_fragments(parent: str, product: str, timeout_s: int = 5):
    """(before_fragment, after_fragment) outside the MCS, or None with a reason."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFMCS
    RDLogger.DisableLog("rdApp.*")

    a, b = Chem.MolFromSmiles(parent), Chem.MolFromSmiles(product)
    if a is None or b is None:
        return None, "unparseable"

    res = rdFMCS.FindMCS([a, b], timeout=timeout_s,
                         atomCompare=rdFMCS.AtomCompare.CompareElements,
                         bondCompare=rdFMCS.BondCompare.CompareOrder,
                         matchChiralTag=True, ringMatchesRingOnly=True,
                         completeRingsOnly=True)
    if res.canceled:
        # Our timeout, not the pair's chemistry. See VocabularyProvenance.n_pairs_mcs_timeout.
        return None, "mcs_timeout"
    if not res.smartsString:
        return None, "no_mcs"
    patt = Chem.MolFromSmarts(res.smartsString)
    if patt is None:
        return None, "no_mcs"

    ma, mb = a.GetSubstructMatch(patt), b.GetSubstructMatch(patt)
    if not ma or not mb:
        return None, "no_mcs"

    def outside(mol, match):
        """Sidechains outside the MCS core, as parseable SMILES carrying [*:1].

        Uses RDKit's ReplaceCore, which exists for this and gets the two things hand-rolled
        surgery kept getting wrong: it keeps aromaticity valid (lifting a ring carbon out of its
        ring leaves something that is not a molecule) and it places the attachment dummy where the
        bond to the core was.
        """
        from rdkit import Chem
        try:
            side = Chem.ReplaceCore(mol, patt, labelByIndex=False)
        except Exception:
            return None
        if side is None:
            return ""                       # nothing outside the core on this side
        try:
            Chem.SanitizeMol(side)
            smi = Chem.MolToSmiles(side, isomericSmiles=True)
        except Exception:
            return None
        if not smi:
            return ""
        if smi.count(".") > 0:
            return None                     # several disconnected sidechains -> not one region
        return smi

    def attach_atom(mol, match):
        """The CORE atom the changed fragment hangs off, as a SMARTS primitive.

        Aromaticity is kept ("c" vs "C"): an aromatic-carbon attachment and an aliphatic one are
        different chemistry, and collapsing them is how a template ends up matching the wrong side.
        """
        keep = set(match)
        for at in mol.GetAtoms():
            if at.GetIdx() in keep:
                for nb in at.GetNeighbors():
                    if nb.GetIdx() not in keep:
                        sym = at.GetSymbol()
                        return sym.lower() if at.GetIsAromatic() else sym
        return "*"

    attach = attach_atom(a, ma)
    fa, fb = outside(a, ma), outside(b, mb)
    if fa is None or fb is None:
        return None, "not_single_region"
    if fa == "" and fb == "":
        # Identical heavy-atom graphs: a true null edit or a stereo-only difference.
        return None, "no_heavy_atom_change"
    if fa == fb:
        # Identical fragments on both sides: the recorded difference lies somewhere this
        # fragmentation does not see (stereochemistry, or a change at a different attachment).
        # Stored, it would be a GUARANTEED no-op -- applying it reproduces the parent, and parent
        # copies are counted against the attempt budget. 9 supporting pairs in a 1,500-pair sample
        # came through this path.
        return None, "identity_transform"
    if fa == "" or fb == "":
        # One side has nothing outside the core: the change sits ON a matched atom, e.g. Me->CF3
        # where the MCS pairs the two carbons. That is an addition at a matched atom, not a single
        # local substitution -- as a transform it would be three C-H -> C-F edits at once.
        #
        # It is refused rather than stored, because an empty `before` fragment used as a
        # substructure query MATCHES EVERY MOLECULE: the transform would be reported applicable
        # to anything and sampled everywhere.
        return None, "addition_at_matched_atom"
    return (fa, fb, attach), None


def _heavy_atoms(frag: str) -> Optional[int]:
    """Heavy atoms in a fragment, or None when it does not parse.

    None and "too large" are different failures and must not share a counter: a sentinel like 999
    made our own unparseable output look like oversized chemistry.
    """
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    if not frag:
        return 0
    m = Chem.MolFromSmiles(frag)
    return m.GetNumHeavyAtoms() if m is not None else None


def _mcs_worker(args):
    """Pool entry point. Top-level because macOS spawns workers and cannot pickle a closure."""
    par, pro, timeout_s = args
    try:
        return _mcs_fragments(par, pro, timeout_s=timeout_s)
    except Exception as exc:                                  # pragma: no cover - rdkit internals
        return None, f"worker_error:{type(exc).__name__}"


def mine(
    pairs: Iterable[dict],
    *,
    partition: str,
    excluded_papers: Optional[Set[str]] = None,
    excluded_components: Optional[Sequence[str]] = None,
    min_papers: int = 1,
    n_jobs: int = 1,
    mcs_timeout_s: int = 5,
) -> TransformVocabulary:
    """Build a vocabulary from training pairs.

    Each row needs ``parent_smiles``, ``product_smiles`` and ``paper_id``. Rows whose paper is
    excluded are dropped BEFORE mining, not filtered afterwards: a reserved programme must never
    contribute a transform, and filtering after the fact leaves its transforms in any intermediate
    anyone might cache.
    """
    excluded_papers = set(excluded_papers or ())
    prov = VocabularyProvenance(partition=partition,
                                excluded_components=list(excluded_components or []),
                                excluded_papers=excluded_papers)

    support: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    pair_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    papers: Set[str] = set()

    # Admission is decided first, serially, so that `n_pairs_considered` counts exactly the rows
    # whose chemistry was examined. Counting rows the exclusion filter dropped would inflate the
    # denominator with pairs the vocabulary was never allowed to see.
    admitted = []
    for row in pairs:
        pid = str(row.get("paper_id") or "")
        if pid in excluded_papers:
            continue
        par, pro = row.get("parent_smiles"), row.get("product_smiles")
        if not par or not pro:
            continue
        prov.n_pairs_considered += 1
        papers.add(pid)
        admitted.append((pid, par, pro))

    # The MCS is the whole cost -- measured at 9.4 s/pair on this corpus, which is 8.6 days for the
    # 79,502 structural pairs in one process. Only the MCS is parallelised; the aggregation below
    # stays serial and single-path, because two code paths for building the same vocabulary is how
    # a parallel build and a serial build come to disagree without anybody noticing.
    work = [(par, pro, mcs_timeout_s) for _, par, pro in admitted]
    if n_jobs and n_jobs > 1 and len(work) > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(n_jobs) as pool:
            results = pool.map(_mcs_worker, work, chunksize=8)
    else:
        results = [_mcs_worker(w) for w in work]

    for (pid, par, pro), (frags, reason) in zip(admitted, results):
        if frags is None:
            if reason == "unparseable":
                prov.n_pairs_unparseable += 1
            elif reason == "identity_transform":
                prov.n_pairs_identity_transform += 1
            elif reason == "addition_at_matched_atom":
                prov.n_pairs_addition_at_matched_atom += 1
            elif reason == "mcs_timeout":
                prov.n_pairs_mcs_timeout += 1
            elif reason in ("not_single_region", "no_mcs", "no_heavy_atom_change"):
                prov.n_pairs_no_single_region += 1
            continue
        fa, fb, attach = frags
        ha, hb = _heavy_atoms(fa), _heavy_atoms(fb)
        if ha is None or hb is None:
            prov.n_pairs_unparseable += 1
            continue
        if max(ha, hb) > MAX_FRAGMENT_HEAVY_ATOMS:
            prov.n_pairs_fragment_too_large += 1
            continue

        key = (fa, fb, attach)
        support[key].add(pid)
        pair_counts[key] += 1

    prov.n_papers = len(papers)
    transforms = [
        Transform(before=b, after=a, attach=at, n_papers=len(ps),
                  n_pairs=pair_counts[(b, a, at)], papers=frozenset(ps))
        for (b, a, at), ps in support.items() if len(ps) >= min_papers
    ]
    prov.n_transforms = len(transforms)
    return TransformVocabulary(transforms, prov)


def single_cut_index(smiles):
    """v1.1 single-cut edit proxy. Retain the larger side as core, preserve stereo.

    Only two connected fragments and a unique larger core qualify. Equal sizes,
    salts, multi-site changes and implicit H substitutions have no label here.
    """
    from rdkit import Chem
    from rdkit.Chem import rdMMPA
    mol = Chem.MolFromSmiles(smiles) if smiles and '.' not in smiles else None
    if mol is None:
        return {}
    out = {}
    for _, pair in rdMMPA.FragmentMol(mol, maxCuts=1, resultsAsMols=False):
        a, b = pair.split('.')
        ha = _heavy_atoms(a)
        hb = _heavy_atoms(b)
        if ha is None or hb is None or ha == hb:
            continue
        core, side = (a, b) if ha > hb else (b, a)
        out[core] = side
    return out


def single_cut_edits(parent_index, product_index):
    """Directional, context-independent side-chain replacements."""
    return {(parent_index[k],product_index[k]) for k in parent_index.keys() & product_index.keys()
            if parent_index[k]!=product_index[k]}
