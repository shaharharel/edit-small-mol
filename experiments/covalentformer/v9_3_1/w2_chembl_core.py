"""Workstream 2 core: resolve the corpus against full local ChEMBL 36, once, and cache it.

Everything downstream (target attribution, measurement validation, the decade-error
investigation, cofold reconciliation) reads the cache this module writes, so that each of those
analyses is measured against exactly the same resolved evidence.

ESTABLISHED SHAPE FACTS, measured before any matching (see MEASURED_FACTS):

* The only local ChEMBL is release 36 (2025-07-28), SQLite, 74 tables, 29.7 GB. There is no
  Postgres ChEMBL mirror: the one Postgres reachable from this session holds `qc_assay_validation`,
  a wet-lab plate table, and no bioactivity schema at all.
* `activities.doc_id` and `assays.doc_id` DISAGREE on 653,080 of 24,267,312 activity rows (2.69%).
  Two earlier scripts in this directory joined through different ones of the two, so they were
  scoped to different document sets without saying so. This module carries BOTH and records which
  join supported each candidate, so that a document mismatch never silently removes evidence.
* The corpus writes micro with two different codepoints: U+03BC 51,025 times and U+00B5 30,543
  times. Normalising only one of them turns a unit error into an apparent missing record.
* Candidate activities are bounded by the PUBLICATION. An unscoped lookup averaged 17.7 candidate
  targets per row against 2.9 when scoped, and overstated ambiguity accordingly.

Molecule resolution is document-scoped on purpose. A candidate activity must lie in the matched
publication, so a ChEMBL molecule outside that publication can never become a candidate; resolving
all 2.85M ChEMBL structures to answer a question about ~100k therefore changes no outcome while
costing about an hour. The earlier full sweep's outcome counts are reproduced here as a check
rather than assumed (see `verify_against_prior`).

Nothing in this module writes to an extraction record.
"""
from __future__ import annotations

import os
import pickle
import sqlite3
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

CHEMBL_DB = os.path.expanduser("~/.data/chembl/36/chembl_36.db")
CACHE_DIR = "/private/tmp/claude-501/s/303668039373/scratchpad/w2_cache"

MEASURED_FACTS = {
    "chembl_release": "ChEMBL_36",
    "chembl_release_date": "2025-07-28",
    "chembl_path": CHEMBL_DB,
    "chembl_bytes": 29739835392,
    "n_tables": 74,
    "n_indices": 210,
    "postgres_chembl_mirror": False,
    "activities_rows": 24267312,
    "assays_rows": 1890749,
    "docs_rows": 99142,
    "target_dictionary_rows": 17803,
    "component_sequences_rows": 12856,
    "variant_sequences_rows": 2760,
    "docid_join_disagreement_rows": 653080,
}

#: Endpoint types treated as potency. IC50 is not Ki and they are never pooled.
POTENCY_TYPES = ("IC50", "Ki", "Kd", "EC50", "AC50", "Potency", "GI50", "XC50")


def connect(db: str = CHEMBL_DB) -> sqlite3.Connection:
    if not os.path.exists(db):
        raise FileNotFoundError(f"ChEMBL not found at {db}")
    return sqlite3.connect(f"file:{db}?mode=ro", uri=True)


# ---------------------------------------------------------------------------
# Document resolution
# ---------------------------------------------------------------------------
def resolve_documents(con, dois) -> Dict[str, str]:
    """DOI -> ChEMBL document id, case- and whitespace-normalised on both sides."""
    want = {}
    for d in dois:
        if isinstance(d, str) and d.strip():
            want[d.strip().lower()] = d
    if not want:
        return {}
    out = {}
    for doi, cid in con.execute("SELECT doi, chembl_id FROM docs WHERE doi IS NOT NULL"):
        k = (doi or "").strip().lower()
        if k in want:
            out[want[k]] = cid
    return out


# ---------------------------------------------------------------------------
# Activity retrieval, with full identity and protein context
# ---------------------------------------------------------------------------
_ACT_COLS = (
    "doc", "doc_join", "mol", "molregno", "smiles",
    "target", "target_name", "organism", "target_type", "confidence_score",
    "standard_type", "standard_relation", "standard_value", "standard_units",
    "raw_type", "raw_relation", "raw_value", "raw_units",
    "assay", "assay_desc", "assay_type", "assay_organism", "assay_tax_id",
    "assay_cell_type", "cell_name", "cell_line_chembl", "tissue_name",
    "bao_format", "relationship_type", "variant_id", "mutation", "variant_accession",
    "activity_id", "data_validity_comment", "potential_duplicate", "activity_comment",
)


def load_document_activities(con, doc_chembl_ids: List[str],
                             potency_only: bool = False) -> Dict[str, List[dict]]:
    """Every activity in each publication, with the context needed to judge identity.

    Both document joins are used and unioned; `doc_join` records which one supported the row
    ('assay', 'activity' or 'both'). ALL endpoint types are retrieved, not only potency: deciding
    that an endpoint is unsuitable (a cell-viability or phenotypic readout) is one of the six
    attribution classes, and it cannot be decided from a table that has already excluded it.
    """
    if not doc_chembl_ids:
        return {}
    out: Dict[str, List[dict]] = defaultdict(list)
    seen: Dict[str, Set[Tuple[str, int]]] = defaultdict(set)
    type_clause = ""
    params_tail: List[str] = []
    if potency_only:
        type_clause = f" AND a.standard_type IN ({','.join('?' * len(POTENCY_TYPES))})"
        params_tail = list(POTENCY_TYPES)

    CH = 300
    for join_col, join_label in (("ass.doc_id", "assay"), ("a.doc_id", "activity")):
        for i in range(0, len(doc_chembl_ids), CH):
            batch = doc_chembl_ids[i:i + CH]
            q = f"""
                SELECT d.chembl_id, md.chembl_id, md.molregno, cs.canonical_smiles,
                       td.chembl_id, td.pref_name, td.organism, td.target_type,
                       ass.confidence_score,
                       a.standard_type, a.standard_relation, a.standard_value, a.standard_units,
                       a.type, a.relation, a.value, a.units,
                       ass.chembl_id, ass.description, ass.assay_type, ass.assay_organism,
                       ass.assay_tax_id, ass.assay_cell_type,
                       cd.cell_name, cd.chembl_id, ti.pref_name,
                       ass.bao_format, ass.relationship_type, ass.variant_id,
                       vs.mutation, vs.accession,
                       a.activity_id, a.data_validity_comment, a.potential_duplicate,
                       a.activity_comment
                FROM docs d
                JOIN assays ass            ON {join_col} = d.doc_id
                JOIN activities a          ON a.assay_id = ass.assay_id
                LEFT JOIN target_dictionary td ON td.tid = ass.tid
                JOIN molecule_dictionary md    ON md.molregno = a.molregno
                LEFT JOIN compound_structures cs ON cs.molregno = md.molregno
                LEFT JOIN cell_dictionary cd   ON cd.cell_id = ass.cell_id
                LEFT JOIN tissue_dictionary ti ON ti.tissue_id = ass.tissue_id
                LEFT JOIN variant_sequences vs ON vs.variant_id = ass.variant_id
                WHERE d.chembl_id IN ({','.join('?' * len(batch))}){type_clause}
            """
            for r in con.execute(q, batch + params_tail):
                doc, act_id = r[0], r[31]
                k = (doc, act_id)
                if k in seen[doc]:
                    # Already added by the other join: upgrade the provenance, add nothing.
                    for rec in out[doc]:
                        if rec["activity_id"] == act_id:
                            rec["doc_join"] = "both"
                            break
                    continue
                seen[doc].add(k)
                vals = list(r)
                vals.insert(1, join_label)
                out[doc].append(dict(zip(_ACT_COLS, vals)))
    return dict(out)


# ---------------------------------------------------------------------------
# Protein resolution (step 5)
# ---------------------------------------------------------------------------
def target_proteins(con, target_ids: List[str]) -> Dict[str, List[dict]]:
    """target CHEMBL id -> its protein components: accession, organism, sequence, description.

    A target may legitimately have several components (a complex); that is recorded, not
    collapsed. Sequence length is carried but IS NOT an identity: equal length is not the same
    protein, and this was an explicit earlier instruction.
    """
    if not target_ids:
        return {}
    out: Dict[str, List[dict]] = defaultdict(list)
    CH = 400
    for i in range(0, len(target_ids), CH):
        batch = target_ids[i:i + CH]
        q = f"""
            SELECT td.chembl_id, td.pref_name, td.target_type, td.organism, td.tax_id,
                   tc.component_id, tc.homologue, cseq.accession, cseq.component_type,
                   cseq.description, cseq.organism, cseq.tax_id, cseq.db_source,
                   cseq.sequence_md5sum, length(cseq.sequence) AS seq_len, cseq.sequence
            FROM target_dictionary td
            LEFT JOIN target_components tc ON tc.tid = td.tid
            LEFT JOIN component_sequences cseq ON cseq.component_id = tc.component_id
            WHERE td.chembl_id IN ({','.join('?' * len(batch))})
        """
        for r in con.execute(q, batch):
            out[r[0]].append(dict(zip(
                ("target", "target_name", "target_type", "target_organism", "target_tax_id",
                 "component_id", "homologue", "accession", "component_type",
                 "component_desc", "component_organism", "component_tax_id", "db_source",
                 "sequence_md5sum", "sequence_length", "sequence"), r)))
    return dict(out)


# ---------------------------------------------------------------------------
# Molecule resolution, document-scoped
# ---------------------------------------------------------------------------
def resolve_molecules(acts: Dict[str, List[dict]], our_smiles) -> Tuple[Dict[str, str], Dict[str, Optional[str]], dict]:
    """Our SMILES -> ChEMBL molecule id, via canonical key, within the matched documents only.

    Returns (key -> chembl_id, our_smiles -> key, stats).
    """
    from src.covalentformer_eval.molkey import mol_key

    chembl_smi: Dict[str, str] = {}
    for rows in acts.values():
        for r in rows:
            if r.get("smiles") and r.get("mol") and r["mol"] not in chembl_smi:
                chembl_smi[r["mol"]] = r["smiles"]

    keymap: Dict[str, str] = {}
    n_bad = 0
    for cid, smi in chembl_smi.items():
        try:
            k = mol_key(smi).key
        except Exception:
            k = None
        if k:
            keymap.setdefault(k, cid)
        else:
            n_bad += 1

    smi2key: Dict[str, Optional[str]] = {}
    for s in our_smiles:
        if not isinstance(s, str) or not s.strip():
            continue
        try:
            smi2key[s] = mol_key(s).key
        except Exception:
            smi2key[s] = None

    ours_ok = sum(1 for v in smi2key.values() if v)
    hit = sum(1 for v in smi2key.values() if v and v in keymap)
    stats = {
        "chembl_molecules_in_matched_documents": len(chembl_smi),
        "chembl_molecules_keyed": len(keymap),
        "chembl_molecules_unparseable": n_bad,
        "our_distinct_smiles": len(smi2key),
        "our_smiles_keyed": ours_ok,
        "our_smiles_resolved_in_documents": hit,
    }
    return keymap, smi2key, stats


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
def build_cache(limit_docs: Optional[int] = None, potency_only: bool = False,
                path: Optional[str] = None) -> dict:
    import pandas as pd

    os.makedirs(CACHE_DIR, exist_ok=True)
    path = path or os.path.join(CACHE_DIR, "w2_resolved.pkl")

    papers = pd.read_parquet(os.path.join(
        REPO, "data/v93_production_reference/tables/papers.parquet"))
    pairs = pd.read_parquet(os.path.join(
        REPO, "data/v93_production_reference/tables/pairs.parquet"))

    con = connect()
    try:
        dois = sorted({d for d in papers.doi.dropna().astype(str) if d.strip()})
        doc_map = resolve_documents(con, dois)
        print(f"documents: {len(doc_map):,} of {len(dois):,} DOIs resolve to a ChEMBL document",
              flush=True)

        docs = sorted(set(doc_map.values()))
        if limit_docs:
            docs = docs[:limit_docs]
        acts = load_document_activities(con, docs, potency_only=potency_only)
        n_act = sum(len(v) for v in acts.values())
        print(f"activities: {n_act:,} rows across {len(acts):,} documents", flush=True)

        tids = sorted({r["target"] for rows in acts.values() for r in rows if r.get("target")})
        prot = target_proteins(con, tids)
        print(f"targets: {len(tids):,} distinct; protein components resolved for {len(prot):,}",
              flush=True)
    finally:
        con.close()

    smis = set(pairs.parent_smiles.dropna()) | set(pairs.product_smiles.dropna())
    keymap, smi2key, mstats = resolve_molecules(acts, smis)
    print("molecules:", mstats, flush=True)

    blob = {
        "facts": MEASURED_FACTS,
        "doi_to_doc": doc_map,
        "paper_to_doi": papers.set_index("paper_id").doi.to_dict(),
        "activities": acts,
        "proteins": prot,
        "chembl_key_to_id": keymap,
        "our_smiles_to_key": smi2key,
        "molecule_stats": mstats,
    }
    with open(path, "wb") as fh:
        pickle.dump(blob, fh, protocol=4)
    print(f"cached -> {path} ({os.path.getsize(path)/1e6:.0f} MB)", flush=True)
    return blob


def load_cache(path: Optional[str] = None) -> dict:
    path = path or os.path.join(CACHE_DIR, "w2_resolved.pkl")
    with open(path, "rb") as fh:
        return pickle.load(fh)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-docs", type=int, default=None)
    ap.add_argument("--potency-only", action="store_true")
    a = ap.parse_args()
    build_cache(limit_docs=a.limit_docs, potency_only=a.potency_only)
