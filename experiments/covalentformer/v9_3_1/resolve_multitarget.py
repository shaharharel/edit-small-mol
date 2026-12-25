"""Resolve which protein each multi-target reasoning pair was actually designed against.

THE PROBLEM. 7,425 quant+obj+hyp pair rows (42.1%) sit on molecules measured against several
proteins in the same publication. ChEMBL says "this molecule was measured against A, B and C". It
does not say which one the chemists were designing for. Cofolding against the wrong one yields a
structure indistinguishable from a right one.

WHAT THIS DOES. For each pair it scores every candidate protein on evidence drawn from BOTH
sides: the extraction's own design reasoning (objective, hypothesis, strategy -- the fields that
record intent) and ChEMBL's measurement structure (endpoints, assay descriptions, how many
proteins the molecule touches). Evidence of intent is weighted above evidence of measurement,
the same ordering role_v2 encodes.

WHAT THIS DOES NOT DO, deliberately:

  * It does not force a single target. A molecule profiled against a whole kinase family in a
    selectivity study genuinely has several design targets, and `resolution` says so
    (`multiple_legitimate`) rather than inventing a winner. Forcing one here would silently
    manufacture the exact attribution error the whole exercise exists to prevent.
  * It does not modify the extraction records. Output is a SEPARATE linked table keyed by
    pair_uid and episode_uid. The corpus stays frozen.
  * It does not use evidence quotes as a modeling input. Quotes are read here only to attribute a
    target, and no quote text is carried into the output table.

RESOLUTION VALUES
  confident_single        one protein carries design-reasoning evidence; the others do not
  measurement_single      no reasoning evidence anywhere, but only one protein was measured
  multiple_legitimate     several proteins carry comparable evidence -- a real multi-target design
  counter_screen_excluded the only candidates are counter-screens; no design target
  unresolved              candidates exist but nothing distinguishes them. NOT a guess.
"""
from __future__ import annotations

import os
import re
import sqlite3
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from experiments.covalentformer.v9_3_1.role_v2 import role_v2  # noqa: E402
from src.covalentformer_eval.molkey import mol_key  # noqa: E402

CHEMBL_DB = os.path.expanduser("~/.data/chembl/36/chembl_36.db")

#: Endpoints that indicate the assay measured potency AGAINST this protein, rather than
#: profiling it as an off-target.
POTENCY_ENDPOINTS = {"IC50", "Ki", "Kd", "EC50", "pIC50", "pKi", "pKd", "pEC50", "Potency"}

#: Assay-description language marking a selectivity or counter-screen panel.
COUNTER_SCREEN_RE = re.compile(r"selectiv|counter.?screen|off.?target|specificity|panel",
                               re.IGNORECASE)

#: A name must be this long to be matched in free text. Short synonyms ("AR", "ER", "CA2") match
#: inside unrelated words and produced false design-target attributions in testing.
MIN_NAME_LEN = 4

#: Evidence weights. Intent outranks measurement -- see the module docstring.
W_REASONING = 10      # the target is named in objective / hypothesis / strategy
W_ENDPOINT = 3        # a potency endpoint was measured against it
W_ASSAY_DESC = 1      # it appears in an assay description
P_COUNTER_SCREEN = -8  # it is described as a counter-screen

#: Two candidates within this score of each other are not distinguishable.
TIE_MARGIN = 2


def connect():
    if not os.path.exists(CHEMBL_DB):
        raise FileNotFoundError(
            f"ChEMBL not found at {CHEMBL_DB}. A missing database must NOT be read as a "
            f"molecule having no targets: that inference produced two withdrawn conclusions.")
    return sqlite3.connect(f"file:{CHEMBL_DB}?mode=ro", uri=True)


def target_names(con, targets):
    """Map each target to its matchable names: preferred name, synonyms and gene symbols."""
    con.execute("CREATE TEMP TABLE IF NOT EXISTS T(id TEXT PRIMARY KEY)")
    con.executemany("INSERT OR IGNORE INTO T VALUES (?)", [(t,) for t in targets])
    rows = con.execute("""
        SELECT T.id, td.pref_name, cs.component_synonym
        FROM T JOIN target_dictionary td ON td.chembl_id = T.id
        LEFT JOIN target_components tc ON tc.tid = td.tid
        LEFT JOIN component_synonyms cs ON cs.component_id = tc.component_id
    """).fetchall()
    out = {}
    for tid, pref, syn in rows:
        bag = out.setdefault(tid, set())
        for v in (pref, syn):
            if isinstance(v, str) and len(v) >= MIN_NAME_LEN:
                bag.add(v.lower())
    return out


def score_candidate(reasoning_text, names, endpoints, assay_desc, n_alt):
    """Score one candidate protein, and return its score with the evidence that produced it."""
    ev = []
    score = 0
    named = any(n in reasoning_text for n in names)
    if named:
        score += W_REASONING
        ev.append("named_in_design_reasoning")
    if endpoints & POTENCY_ENDPOINTS:
        score += W_ENDPOINT
        ev.append("potency_endpoint_measured")
    if assay_desc:
        score += W_ASSAY_DESC
        ev.append("appears_in_assay_description")
    is_cs = bool(COUNTER_SCREEN_RE.search(assay_desc)) and n_alt > 1 and not (
        endpoints & POTENCY_ENDPOINTS)
    if is_cs:
        score += P_COUNTER_SCREEN
        ev.append("counter_screen_language")
    tier = role_v2(in_reasoning=named,
                   in_endpoint=bool(endpoints & POTENCY_ENDPOINTS),
                   is_counter_screen=is_cs,
                   syn_matched=named,
                   n_alt_targets=n_alt)
    return score, ev, tier, is_cs


def resolve_one(candidates):
    """Pick among scored candidates, or decline to.

    `candidates` is a list of (target, score, evidence, tier, is_counter_screen).
    """
    if not candidates:
        return "unresolved", [], "no candidate proteins"
    live = [c for c in candidates if not c[4]]
    if not live:
        return "counter_screen_excluded", [], "every candidate is a counter-screen"
    live.sort(key=lambda c: -c[1])
    top = live[0][1]
    tied = [c for c in live if top - c[1] <= TIE_MARGIN]
    if len(tied) == 1:
        has_reasoning = "named_in_design_reasoning" in live[0][2]
        return ("confident_single" if has_reasoning else "measurement_single",
                [live[0][0]],
                "one protein carries design-reasoning evidence" if has_reasoning
                else "only one protein distinguishable, from measurement alone")
    if any("named_in_design_reasoning" in c[2] for c in tied):
        return ("multiple_legitimate", [c[0] for c in tied],
                f"{len(tied)} proteins carry comparable design evidence")
    return ("unresolved", [c[0] for c in tied],
            f"{len(tied)} candidates, nothing distinguishes them")


def build(population="quant_obj_hyp", out_csv=None):
    """Resolve every multi-target pair in `population` and write the linked table."""
    from src.covalentformer_eval.adapters.v93_reference import V93Reference
    ref = V93Reference()
    use = {"quant_obj_hyp": "quantitative"}.get(population, population)
    pairs = ref.eligible_pairs(use).copy()
    ep = ref._table("episodes")

    if population == "quant_obj_hyp":
        ok = set(ep[ep.objective.notna() & ep.hypothesis_text.notna()].episode_uid)
        pairs = pairs[pairs.episode_uid.isin(ok)]
    print(f"{population}: {len(pairs):,} pair rows", flush=True)

    # design-reasoning text per episode: the fields that record INTENT
    reasoning = {
        r.episode_uid: " ".join(str(x) for x in (r.objective, r.hypothesis_text, r.strategy)
                                if isinstance(x, str)).lower()
        for r in ep.itertuples()
    }

    pairs["parent_key"] = [mol_key(s).key if isinstance(s, str) and s else None
                           for s in pairs.parent_smiles]
    pairs = pairs[pairs.parent_key.notna()]

    con = connect()
    keys = sorted(pairs.parent_key.unique())

    # Match parents to ChEMBL molecules with INDEXED LOOKUPS, not a corpus-wide canonicalisation.
    #
    # The obvious implementation -- read all 2.8M compound_structures rows and mol_key() each one
    # -- was measured at >1.6 GB RSS and still unfinished after 4 minutes of saturated CPU, to
    # answer a question about 4,054 molecules. ChEMBL's canonical_smiles are already RDKit-written,
    # so the overwhelming majority match the canonical form directly; the rest are caught by the
    # InChIKey connectivity block, which is indexed and ignores protonation and stereo.
    inchi_block = {}
    for r in pairs.drop_duplicates("parent_key").itertuples():
        try:
            from rdkit import Chem
            m = Chem.MolFromSmiles(r.parent_smiles)
            if m:
                inchi_block[r.parent_key] = Chem.MolToInchiKey(m).split("-")[0]
        except Exception:
            pass

    con.execute("CREATE TEMP TABLE PK(smi TEXT)")
    con.executemany("INSERT INTO PK VALUES (?)", [(k,) for k in keys])
    direct = pd.read_sql("""SELECT md.chembl_id, cs.canonical_smiles AS smi
        FROM PK JOIN compound_structures cs ON cs.canonical_smiles = PK.smi
        JOIN molecule_dictionary md ON md.molregno = cs.molregno""", con)
    direct["k"] = direct.smi
    hit = set(direct.k)
    print(f"  parents matched by canonical SMILES : {len(hit):,}/{len(keys):,}", flush=True)

    missing = [k for k in keys if k not in hit]
    blocks = {inchi_block[k]: k for k in missing if k in inchi_block}
    extra = pd.DataFrame(columns=["chembl_id", "k"])
    if blocks:
        con.execute("CREATE TEMP TABLE IB(b TEXT PRIMARY KEY)")
        con.executemany("INSERT OR IGNORE INTO IB VALUES (?)", [(b,) for b in blocks])
        extra = pd.read_sql("""SELECT md.chembl_id, substr(cs.standard_inchi_key,1,14) AS b
            FROM IB JOIN compound_structures cs
                 ON substr(cs.standard_inchi_key,1,14) = IB.b
            JOIN molecule_dictionary md ON md.molregno = cs.molregno""", con)
        extra["k"] = extra.b.map(blocks)
        extra = extra[["chembl_id", "k"]].dropna()
        print(f"  further matched by InChIKey block  : {extra.k.nunique():,}", flush=True)

    allmol = pd.concat([direct[["chembl_id", "k"]], extra], ignore_index=True).drop_duplicates()
    ligs = sorted(allmol.chembl_id.unique())
    con.execute("CREATE TEMP TABLE L(id TEXT PRIMARY KEY)")
    con.executemany("INSERT OR IGNORE INTO L VALUES (?)", [(x,) for x in ligs])
    act = pd.read_sql("""
        SELECT md.chembl_id AS ligand, td.chembl_id AS target,
               act.standard_type AS endpoint, a.description AS assay_desc,
               d.doi AS doi
        FROM L JOIN molecule_dictionary md ON md.chembl_id = L.id
        JOIN activities act ON act.molregno = md.molregno
        JOIN assays a ON a.assay_id = act.assay_id
        JOIN target_dictionary td ON td.tid = a.tid
        LEFT JOIN docs d ON d.doc_id = a.doc_id
        WHERE td.target_type = 'SINGLE PROTEIN'""", con)
    print(f"  activity rows: {len(act):,}", flush=True)

    key2lig = allmol.groupby("k").chembl_id.apply(list).to_dict()
    nalt = act.groupby("ligand").target.nunique().to_dict()
    grp = act.groupby(["ligand", "target"]).agg(
        endpoints=("endpoint", lambda s: set(s.dropna())),
        desc=("assay_desc", lambda s: " ".join(sorted({x for x in s.dropna()})[:30]).lower()),
    )
    gd = {k: (v.endpoints, v.desc) for k, v in grp.iterrows()}
    tnames = target_names(con, sorted(act.target.unique()))
    con.close()

    # SCOPE CANDIDATES TO THE PAPER THAT RAN THE EXPERIMENTS.
    #
    # Scoring every protein the molecule has ever been measured against -- across all of ChEMBL --
    # made the problem look far more ambiguous than it is: unresolved rows averaged 20.2 candidates
    # and reached 587, because a well-studied compound accumulates decades of panel data. The
    # paper itself measured only a handful. Matching this corpus's DOI to ChEMBL's document and
    # keeping that document's targets is the difference between asking "what has this molecule
    # ever touched" and "what was this paper designing against".
    papers_tbl = ref._table("papers")
    doi2paper = {str(d).lower().strip(): p for p, d in
                 zip(papers_tbl.paper_id, papers_tbl.doi) if isinstance(d, str) and d.strip()}
    act["paper_id"] = act.doi.map(
        lambda x: doi2paper.get(str(x).lower().strip()) if isinstance(x, str) else None)
    paper_targets = act.dropna(subset=["paper_id"]).groupby("paper_id").target.apply(
        lambda s: set(s)).to_dict()
    n_scoped = sum(1 for v in paper_targets.values() if v)
    print(f"  papers with document-level targets: {n_scoped:,}", flush=True)

    recs = []
    for r in pairs.itertuples():
        text = reasoning.get(r.episode_uid, "")
        cands = []
        seen = set()
        # candidate targets = every protein any matching ChEMBL molecule was measured against
        tset = set()
        for lig in key2lig.get(r.parent_key, []):
            tset |= {t for (l2, t) in gd if l2 == lig}
        # keep only what THIS paper measured, when we know it; fall back to the full set rather
        # than returning nothing, so a missing DOI mapping never fabricates "no candidates"
        own = paper_targets.get(r.paper_id)
        if own:
            scoped = tset & own
            if scoped:
                tset = scoped
        for t in sorted(tset):
            if t in seen:
                continue
            seen.add(t)
            lig = next(l for l in key2lig[r.parent_key] if (l, t) in gd)
            eps, desc = gd[(lig, t)]
            s, ev, tier, cs = score_candidate(text, tnames.get(t, set()), eps, desc,
                                              nalt.get(lig, 1))
            cands.append((t, s, ev, tier, cs))
        res, targets, why = resolve_one(cands)
        recs.append({
            "pair_uid": r.pair_uid, "episode_uid": r.episode_uid, "paper_id": r.paper_id,
            "parent_key": r.parent_key, "n_candidate_targets": len(cands),
            "resolution": res, "resolved_targets": ";".join(targets),
            "n_resolved_targets": len(targets), "rationale": why,
            "top_tier": cands[0][3] if cands else "",
            "evidence": ";".join(cands[0][2]) if cands else "",
            "scoped_to_paper": bool(paper_targets.get(r.paper_id)),
        })

    out = pd.DataFrame(recs)
    if out_csv:
        out.to_csv(out_csv, index=False)
        print(f"wrote {out_csv}", flush=True)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--population", default="quant_obj_hyp")
    ap.add_argument("--out", default="data/v93_claude_cohort/multitarget_resolution.csv")
    a = ap.parse_args()
    df = build(a.population, a.out)
    print()
    print(df.resolution.value_counts().to_string())
    print()
    print(f"pairs with a single confident design target: "
          f"{(df.resolution == 'confident_single').sum():,}")
    print(f"genuinely multi-target (NOT forced)        : "
          f"{(df.resolution == 'multiple_legitimate').sum():,}")
    print(f"unresolved (declined to guess)             : "
          f"{(df.resolution == 'unresolved').sum():,}")
