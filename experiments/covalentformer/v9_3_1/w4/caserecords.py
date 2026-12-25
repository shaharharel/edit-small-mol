#!/usr/bin/env python3
"""W4: full, engine-normalised case records for blinded reading.

The presented record carries ONLY fields that exist in both schemas (curated from the GPT
parquet columns and an enumeration of every key seen in the Claude submissions). A field
present on one side only would name the engine, so it is dropped and listed in the blinding
report. Structures come from the answer-key replay, which is the SAME resolver for both arms.

Read-only.
"""
from __future__ import annotations
import json, os, re, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
V931 = os.path.dirname(HERE); S300 = os.path.join(V931, "shared300")
sys.path.insert(0, V931); sys.path.insert(0, S300)
REPO = os.path.abspath(os.path.join(V931, "..", "..", ".."))

import common as C          # noqa: E402
import extract              # noqa: E402

PAIR_FIELDS = ["change_quote", "pair_evidence", "pair_source", "pair_basis",
               "intent_pair_link", "intent_pair_link_quote", "before_inferred", "ambiguous",
               "alternative", "relationship_type", "parent_basis", "direction_basis",
               "mechanism_quote", "table_ref", "naming_convention", "figure_scope",
               "assignment_by_order", "record_note"]
EPISODE_FIELDS = ["objective", "hypothesis", "strategy", "constraints", "intent_class",
                  "basis", "synthesis_status", "decision_type", "no_change_reason",
                  "episode_note"]
OUTCOME_FIELDS = ["endpoint", "value_before", "value_after", "units", "observed_direction",
                  "desired_direction", "objective_met", "objective_met_basis", "source",
                  "table_id", "column", "figure_ref", "fold_change", "note"]

DROPPED = {
    "gpt_only": ["comparison_quote", "interpretation", "pair_identity", "dedup_basis",
                 "duplicate_status", "checker_status", "exclusion_reasons", "use_structural",
                 "use_quantitative", "use_design_reasoning", "parent_resolution",
                 "product_resolution", "null_edit", "unresolved_outcomes", "reported_outcomes",
                 "uncompared_outcomes", "uncompared_measurements", "episode.hypothesis_role",
                 "episode.hypothesis_role_quote", "outcome.sem_*/sd_*/dispersion_kind",
                 "outcome.outcome_kind", "outcome.censor*/interval*/parse_failed*"],
    "claude_only": ["episode.source_remove", "pair.parent_quote", "pair.pair_basis_note",
                    "pair.decision_type", "pair.hypothesis_role", "pair.hypothesis_role_quote",
                    "pair.value_suspect", "outcome.quote", "outcome.fold_change_direction",
                    "outcome.fold_change_reference"],
    "both_but_pipeline_derived_so_withheld": ["outcome.unit_suspect", "outcome.value_suspect",
                                              "pair.order_counts", "pair.order_corroboration"],
}

_PATH = re.compile(r"(?:\./)?(?:pages|tasks|answers|workspaces|tools|pdfs)/[\w./-]+")
_WSID = re.compile(r"\bclaude_\d{3}\b")
SCRUBS = {"n": 0, "examples": []}


def scrub(v):
    if not isinstance(v, str):
        return v
    out = _PATH.sub("[rendered page]", v)
    out = _WSID.sub("[workspace]", out)
    if out != v:
        SCRUBS["n"] += 1
        if len(SCRUBS["examples"]) < 20:
            SCRUBS["examples"].append({"before": v[:200], "after": out[:200]})
    return out


def _clean(d):
    return {k: scrub(v) for k, v in d.items()
            if v is not None and v != "" and v != [] and str(v) != "nan"}


def _dictfield(text, quote):
    t, q = (text if C.nonempty(text) else None), (quote if C.nonempty(quote) else None)
    return {"text": scrub(t), "quote": scrub(q)} if (t or q) else None


# ---------------------------------------------------------------------------

def claude_records(papers: set) -> dict:
    """pair_key -> normalised case record (primary reading only)."""
    subs = C.claude_submission_paths()
    out = {}
    for doc in sorted(papers):
        paths = subs.get(doc) or []
        if not paths:
            continue
        path = C.claude_primary_path(paths)
        j = C.load_claude_submission(path)
        if j is None:
            continue
        ws = path.split(os.sep)[-3]
        for ei, ep in enumerate(j.get("episodes") or []):
            eid = ep.get("episode_id") or ei
            obj_t, obj_q = C.dict_field(ep.get("objective"))
            hyp_t, hyp_q = C.dict_field(ep.get("hypothesis"))
            str_t, str_q = C.dict_field(ep.get("strategy"))
            epi = _clean({
                "objective": _dictfield(obj_t, obj_q),
                "hypothesis": _dictfield(hyp_t, hyp_q),
                "strategy": _dictfield(str_t, str_q),
                "constraints": ep.get("constraints"), "intent_class": ep.get("intent_class"),
                "basis": ep.get("basis"), "synthesis_status": ep.get("synthesis_status"),
                "decision_type": ep.get("decision_type"),
                "no_change_reason": ep.get("no_change_reason"),
                "episode_note": scrub(ep.get("note")),
            })
            for pi, p in enumerate(ep.get("pair_changes") or []):
                mech = p.get("mechanism_quote") or ep.get("mechanism_quote")
                pair = _clean({**{f: p.get(f) for f in PAIR_FIELDS if f != "record_note"},
                               "mechanism_quote": mech, "record_note": p.get("note")})
                st = extract.structural(doc, p.get("before"), p.get("after"))
                key = f"{ws}|{eid}|{pi}"
                out[key] = {
                    "engine": "claude", "paper_id": doc, "pair_key": key,
                    "before_label": p.get("before"), "after_label": p.get("after"),
                    "parent_smiles": st["parent_smiles_replay"],
                    "product_smiles": st["product_smiles_replay"],
                    "identity": list(st["identity_replay"]) if st["identity_replay"] else None,
                    "episode": epi, "pair": pair,
                    "outcomes": [_clean({f: o.get(f) for f in OUTCOME_FIELDS})
                                 for o in (p.get("outcomes") or [])],
                }
    return out


def gpt_records(papers: set) -> dict:
    import pandas as pd
    T = os.path.join(REPO, "data", "v93_production_reference", "tables")
    pr = pd.read_parquet(os.path.join(T, "pairs.parquet"))
    pr = pr[pr.paper_id.isin(papers) & (pr.reading_role.astype(str) == "primary")]
    ep = pd.read_parquet(os.path.join(T, "episodes.parquet"))
    ep = ep[ep.episode_uid.isin(set(pr.episode_uid))].set_index("episode_uid")
    ou = pd.read_parquet(os.path.join(T, "outcomes.parquet"))
    ou = ou[ou.pair_uid.isin(set(pr.pair_uid))]
    obyp = defaultdict(list)
    for r in ou.to_dict("records"):
        obyp[r["pair_uid"]].append(r)
    out = {}
    for r in pr.to_dict("records"):
        e = ep.loc[r["episode_uid"]].to_dict() if r["episode_uid"] in ep.index else {}
        epi = _clean({
            "objective": _dictfield(e.get("objective"), e.get("objective_quote")),
            "hypothesis": _dictfield(e.get("hypothesis_text"), e.get("hypothesis_quote")),
            "strategy": _dictfield(e.get("strategy"), e.get("strategy_quote")),
            "constraints": list(e["constraints"]) if isinstance(e.get("constraints"), (list, tuple)) else e.get("constraints"),
            "intent_class": e.get("intent_class"), "basis": e.get("basis"),
            "synthesis_status": e.get("synthesis_status"), "decision_type": e.get("decision_type"),
            "no_change_reason": e.get("no_change_reason"),
            "episode_note": scrub(e.get("episode_note")),
        })
        pair = _clean({**{f: r.get(f) for f in PAIR_FIELDS if f != "record_note"},
                       "record_note": r.get("pair_note")})
        st = extract.structural(r["paper_id"], r["before_label"], r["after_label"])
        out[r["pair_uid"]] = {
            "engine": "gpt", "paper_id": r["paper_id"], "pair_key": r["pair_uid"],
            "before_label": r["before_label"], "after_label": r["after_label"],
            "parent_smiles": st["parent_smiles_replay"],
            "product_smiles": st["product_smiles_replay"],
            "identity": list(st["identity_replay"]) if st["identity_replay"] else None,
            "episode": epi, "pair": pair,
            "outcomes": [_clean({f: o.get(f) for f in OUTCOME_FIELDS}) for o in obyp.get(r["pair_uid"], [])],
        }
    return out
