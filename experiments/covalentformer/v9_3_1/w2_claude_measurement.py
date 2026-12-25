"""W2 follow-up: the CF-v93-Claude-2K arm of the ChEMBL measurement validation.

The GPT arm (``measurement_validation.parquet``) covers CF-v93-GPT-3K only, so every rate W2
published is a GPT rate. This module builds the Claude arm through the SAME matcher, so the two
are comparable, and states exactly where the two paths are not identical.

WHAT IS IDENTICAL AND WHAT IS NOT
---------------------------------
Identical: ChEMBL release (36), document resolution by DOI, document-scoped molecule resolution
by canonical key, the admissibility rule (identity only, never value), ``classify()`` and the
seven agreement classes.

NOT identical, and this is a real limitation on the comparison:
* The Claude tables as ingested carry no parsed numeric columns, so values are parsed HERE with
  ``outcome_semantics.parse_value`` -- the same function the GPT ingest used, called at a
  different point in the pipeline.
* The Claude ingest is still being written by d5k-ingest. This module therefore SNAPSHOTS the
  three tables it reads and records each file's sha256 and mtime; the rates below belong to that
  snapshot and no other.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone

import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from experiments.covalentformer.v9_3_1 import outcome_semantics as OS  # noqa: E402
from experiments.covalentformer.v9_3_1.w2_chembl_core import (  # noqa: E402
    connect, load_document_activities, resolve_documents, resolve_molecules, target_proteins,
)
from experiments.covalentformer.v9_3_1.w2_measurement_validation import classify  # noqa: E402

D5K = os.path.join(REPO, "data", "v93_d5k")
SRC = os.path.join(REPO, "data", "v93_claude2k_ingest", "reference")
SNAP = os.path.join(D5K, "claude_snapshot")
CACHE = "/private/tmp/claude-501/s/633127510220/scratchpad/w2f/claude_resolved.pkl"
VERSION = "w2-measurement-1-claude"


def snapshot() -> dict:
    os.makedirs(SNAP, exist_ok=True)
    meta = {}
    for name in ("papers.csv", "pairs.csv", "outcomes.csv"):
        src = os.path.join(SRC, name)
        dst = os.path.join(SNAP, name)
        shutil.copy2(src, dst)
        h = hashlib.sha256()
        with open(dst, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        meta[name] = {"sha256": h.hexdigest(), "bytes": os.path.getsize(dst),
                      "source_mtime": datetime.fromtimestamp(
                          os.path.getmtime(src), timezone.utc).isoformat()}
    with open(os.path.join(SNAP, "SNAPSHOT.json"), "w") as fh:
        json.dump({"taken": datetime.now(timezone.utc).isoformat(),
                   "source": SRC, "files": meta,
                   "note": "d5k-ingest owns these tables and was still writing them. Every "
                           "Claude-arm number is scoped to this snapshot."}, fh, indent=2)
    return meta


def build_cache() -> dict:
    import pickle
    papers = pd.read_csv(os.path.join(SNAP, "papers.csv"), low_memory=False)
    pairs = pd.read_csv(os.path.join(SNAP, "pairs.csv"), low_memory=False,
                        usecols=["pair_uid", "paper_id", "parent_smiles", "product_smiles",
                                 "use_quantitative"])
    con = connect()
    try:
        dois = sorted({d.strip() for d in papers.doi.dropna().astype(str) if d.strip()})
        doc_map = resolve_documents(con, dois)
        print(f"documents: {len(doc_map):,} of {len(dois):,} DOIs resolve", flush=True)
        docs = sorted(set(doc_map.values()))
        acts = load_document_activities(con, docs)
        print(f"activities: {sum(len(v) for v in acts.values()):,} rows / {len(acts):,} docs",
              flush=True)
        tids = sorted({r["target"] for rows in acts.values() for r in rows if r.get("target")})
        prot = target_proteins(con, tids)
    finally:
        con.close()
    smis = set(pairs.parent_smiles.dropna()) | set(pairs.product_smiles.dropna())
    keymap, smi2key, mstats = resolve_molecules(acts, smis)
    print("molecules:", mstats, flush=True)
    blob = {"doi_to_doc": doc_map,
            "paper_to_doi": papers.set_index("paper_id").doi.to_dict(),
            "activities": acts, "proteins": prot,
            "chembl_key_to_id": keymap, "our_smiles_to_key": smi2key,
            "molecule_stats": mstats}
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, "wb") as fh:
        pickle.dump(blob, fh, protocol=4)
    print(f"cached -> {CACHE} ({os.path.getsize(CACHE)/1e6:.0f} MB)", flush=True)
    return blob


def run() -> dict:
    import pickle
    with open(CACHE, "rb") as fh:
        cache = pickle.load(fh)
    pairs = pd.read_csv(os.path.join(SNAP, "pairs.csv"), low_memory=False,
                        usecols=["pair_uid", "paper_id", "parent_smiles", "product_smiles",
                                 "use_quantitative"])
    oc = pd.read_csv(os.path.join(SNAP, "outcomes.csv"), low_memory=False)
    uq = pairs[pairs.use_quantitative.astype(str).str.strip().isin(("1", "1.0", "True", "true"))]
    oc = oc[oc.pair_uid.isin(set(uq.pair_uid))]
    ph = oc.outcome_is_placeholder.astype(str).str.strip().isin(("1", "1.0", "True", "true"))
    oc = oc[~ph]
    oc = oc.join(uq.set_index("pair_uid")[["parent_smiles", "product_smiles"]], on="pair_uid")
    print(f"claude: pairs use_quantitative {len(uq):,}; outcome rows kept {len(oc):,}", flush=True)

    acts, doc_map, paper_doi = cache["activities"], cache["doi_to_doc"], cache["paper_to_doi"]
    keymap, smi2key = cache["chembl_key_to_id"], cache["our_smiles_to_key"]
    by_doc_mol = {}
    for doc, rows in acts.items():
        for r in rows:
            by_doc_mol.setdefault((doc, r["mol"]), []).append(r)

    now = datetime.now(timezone.utc).isoformat()
    recs = []
    for row in oc.itertuples(index=False):
        doc = doc_map.get(paper_doi.get(row.paper_id))
        for side, smi, vstr in (("before", row.parent_smiles, getattr(row, "value_before", None)),
                                ("after", row.product_smiles, getattr(row, "value_after", None))):
            if not isinstance(vstr, str) or not vstr.strip():
                continue
            m = OS.parse_value(vstr)
            if m is None or m.point is None:
                continue
            k = smi2key.get(smi) if isinstance(smi, str) else None
            cid = keymap.get(k) if k else None
            cands = by_doc_mol.get((doc, cid), []) if (doc and cid) else []
            ours = {"endpoint": getattr(row, "endpoint", None),
                    "units": getattr(row, "units", None),
                    "value_numeric": float(m.point), "value_str": vstr,
                    "relation": getattr(m, "censor", None)}
            r = classify(ours, cands)
            r.update({"outcome_uid": row.outcome_uid, "pair_uid": row.pair_uid,
                      "episode_uid": getattr(row, "episode_uid", None),
                      "paper_id": row.paper_id, "side": side,
                      "our_endpoint": ours["endpoint"], "our_units": ours["units"],
                      "our_value_str": vstr, "our_value_numeric": float(m.point),
                      "our_relation": getattr(m, "censor", None),
                      "our_table_id": getattr(row, "table_id", None),
                      "our_source": getattr(row, "source", None),
                      "our_unit_suspect": getattr(row, "unit_suspect", None),
                      "chembl_doc": doc, "document_resolved": bool(doc),
                      "molecule_resolved": bool(cid), "chembl_molecule": cid,
                      "chembl_release": "ChEMBL_36", "matcher_version": VERSION,
                      "run_timestamp": now, "population": "CF-v93-Claude-2K quantitative"})
            recs.append(r)
    df = pd.DataFrame(recs)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype("string")
    out = os.path.join(D5K, "measurement_validation_claude.parquet")
    df.to_parquet(out, index=False)
    print(f"wrote {out}: {len(df):,} rows x {len(df.columns)} cols", flush=True)

    cls = Counter(df.agreement_class.dropna())
    comparable = int((df.match_state == "comparable").sum())
    nqc = int(cls.get("not_quantitatively_comparable", 0))
    defined = comparable - nqc
    same = int(cls.get("exact_agreement", 0) + cls.get("compatible_after_normalization", 0))
    s = {
        "population": "CF-v93-Claude-2K, snapshot in data/v93_d5k/claude_snapshot/",
        "n_sides": int(len(df)),
        "n_outcomes": int(df.outcome_uid.nunique()),
        "n_pairs": int(df.pair_uid.nunique()),
        "n_papers": int(df.paper_id.nunique()),
        "documents_resolved": int(df.document_resolved.sum()),
        "molecules_resolved": int(df.molecule_resolved.sum()),
        "match_state": {k: int(v) for k, v in Counter(df.match_state.dropna()).items()},
        "agreement_class": {k: int(v) for k, v in cls.items()},
        "headline": {"numerator_same_number": same,
                     "denominator_single_admissible_and_comparison_defined": defined,
                     "rate_pct": round(100 * same / defined, 2) if defined else None},
        "molecule_stats": cache["molecule_stats"],
    }
    with open(os.path.join(D5K, "measurement_validation_claude_summary.json"), "w") as fh:
        json.dump(s, fh, indent=2)
    return s


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("snapshot", "cache", "match", "all"), default="all")
    a = ap.parse_args()
    if a.stage in ("snapshot", "all"):
        print(json.dumps(snapshot(), indent=2))
    if a.stage in ("cache", "all"):
        build_cache()
    if a.stage in ("match", "all"):
        print(json.dumps(run(), indent=2))
