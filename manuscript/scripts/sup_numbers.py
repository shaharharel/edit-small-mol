#!/usr/bin/env python3
"""Recompute every corpus statistic quoted in the Supplementary Information.

Writes manuscript/tables/sup_numbers.json. Each entry carries the artifact it was
computed from so that any figure in the prose can be traced to data on disk.
"""
import csv, json, os, statistics as st
from collections import Counter, defaultdict

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, DataStructs, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
csv.field_size_limit(10 ** 9)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "data", "v9_3_run_export")
PAIRS_CSV = os.path.join(EXP, "v9_2_all_pairs.csv")
EPS_CSV = os.path.join(EXP, "v9_2_all_episodes.csv")
OUT = os.path.join(ROOT, "manuscript", "tables", "sup_numbers.json")

LEVELS = ("objective", "hypothesis", "strategy", "constraints")
REASONING = ("objective", "hypothesis", "strategy")
STRONG_DIRECTION = {"explicit_design_progression", "contextual_progression"}
TIED = {"explicit", "paragraph_context"}

N = {}


def put(key, value, source, note=""):
    N[key] = {"value": value, "source": source, "note": note}


def nonempty(v):
    return v not in ("", None)


def multi(field_value):
    """Outcome-level fields are index-aligned and joined by ' || '."""
    return [x.strip() for x in (field_value or "").split("||")]


def main():
    pairs = list(csv.DictReader(open(PAIRS_CSV)))
    eps = list(csv.DictReader(open(EPS_CSV)))
    src_p = "data/v9_3_run_export/v9_2_all_pairs.csv"
    src_e = "data/v9_3_run_export/v9_2_all_episodes.csv"

    papers = sorted({e["paper_id"] for e in eps})
    put("n_papers", len(papers), src_e)
    put("n_pairs", len(pairs), src_p)
    put("n_episodes", len(eps), src_e)
    put("n_pair_bearing_episodes", len({p["episode_id"] for p in pairs}), src_p)
    put("n_episodes_no_pair", len(eps) - len({p["episode_id"] for p in pairs}), src_e)
    put("n_papers_with_pairs", len({p["paper_id"] for p in pairs}), src_p)

    both = [p for p in pairs if nonempty(p["parent_smiles"]) and nonempty(p["product_smiles"])]
    put("n_pairs_both_structures", len(both), src_p)
    put("n_pairs_parent_missing", sum(1 for p in pairs if not nonempty(p["parent_smiles"])), src_p)
    put("n_pairs_product_missing", sum(1 for p in pairs if not nonempty(p["product_smiles"])), src_p)
    put("pct_pairs_both_structures", round(100 * len(both) / len(pairs), 1), src_p)

    # ---------------------------------------------------------------- yield
    per_paper = Counter(p["paper_id"] for p in pairs)
    counts = np.array(sorted(per_paper.get(d, 0) for d in papers))
    put("pairs_per_paper_median", float(np.median(counts)), src_p)
    put("pairs_per_paper_mean", round(float(counts.mean()), 1), src_p)
    trimmed = counts[int(0.1 * len(counts)): int(0.9 * len(counts))]
    put("pairs_per_paper_trimmed_mean", round(float(trimmed.mean()), 1), src_p,
        "10% trimmed at each tail")
    put("pairs_per_paper_q1", float(np.percentile(counts, 25)), src_p)
    put("pairs_per_paper_q3", float(np.percentile(counts, 75)), src_p)
    put("pairs_per_paper_max", int(counts.max()), src_p)
    put("n_zero_pair_papers", int((counts == 0).sum()), src_p)
    ep_sizes = np.array(sorted(Counter(p["episode_id"] for p in pairs).values()))
    put("episode_size_median", float(np.median(ep_sizes)), src_p)
    put("episode_size_mean", round(float(ep_sizes.mean()), 1), src_p)
    put("episode_size_max", int(ep_sizes.max()), src_p)
    put("pct_pairs_top10_episodes", round(100 * ep_sizes[::-1][:10].sum() / len(pairs), 1), src_p)
    put("pct_pairs_top10_papers",
        round(100 * np.array(sorted(per_paper.values()))[::-1][:10].sum() / len(pairs), 1), src_p)

    # ------------------------------------------------------- reasoning levels
    for lv in LEVELS:
        k = sum(1 for e in eps if nonempty(e[lv + "_text"]))
        put("episodes_with_" + lv, k, src_e)
        put("pct_episodes_with_" + lv, round(100 * k / len(eps), 1), src_e)
        kp = sum(1 for p in pairs if nonempty(p[lv + "_text"]))
        put("pairs_with_" + lv, kp, src_p)
        put("pct_pairs_with_" + lv, round(100 * kp / len(pairs), 1), src_p)
    put("episodes_no_level",
        sum(1 for e in eps if not any(nonempty(e[l + "_text"]) for l in LEVELS)), src_e)
    put("n_levels_populated_distribution",
        dict(Counter(e["n_levels_populated"] for e in eps).most_common()), src_e)
    rb = sum(1 for p in pairs if any(nonempty(p[l + "_text"]) for l in REASONING))
    put("pairs_reasoning_bearing", rb, src_p)
    put("pct_pairs_reasoning_bearing", round(100 * rb / len(pairs), 1), src_p)
    put("distinct_objective_texts",
        len({e["objective_text"] for e in eps if nonempty(e["objective_text"])}), src_e)
    put("distinct_hypothesis_texts",
        len({e["hypothesis_text"] for e in eps if nonempty(e["hypothesis_text"])}), src_e)
    put("episodes_flagged_contestable", sum(1 for e in eps if e["ambiguous"] == "True"), src_e)
    put("episodes_contestable_denominator",
        sum(1 for e in eps if e["ambiguous"] in ("True", "False")), src_e)
    put("pairs_flagged_contestable", sum(1 for p in pairs if p["pair_ambiguous"] == "True"), src_p)
    put("pairs_contestable_denominator",
        sum(1 for p in pairs if p["pair_ambiguous"] in ("True", "False")), src_p)

    # ------------------------------------------------- categorical vocabularies
    for f in ("pair_basis", "enumeration_class", "intent_pair_link", "pair_evidence",
              "pair_source", "source_remove", "intent_class", "decision_type",
              "relationship_type", "hypothesis_role", "parent_basis", "direction_basis",
              "basis"):
        put("dist_" + f, dict(Counter(p[f] for p in pairs).most_common()), src_p)
    put("dist_episode_source_remove", dict(Counter(e["source_remove"] for e in eps).most_common()), src_e)

    put("pairs_before_inferred", sum(1 for p in pairs if p["before_inferred"] == "True"), src_p)
    put("pairs_assignment_by_order", sum(1 for p in pairs if p["assignment_by_order"] == "True"), src_p)
    put("pairs_with_table_ref", sum(1 for p in pairs if nonempty(p["table_ref"])), src_p)
    put("pairs_with_link_quote", sum(1 for p in pairs if nonempty(p["intent_pair_link_quote"])), src_p)
    put("pairs_with_mechanism_quote", sum(1 for p in pairs if nonempty(p["mechanism_quote"])), src_p)
    put("pairs_with_figure_scope", sum(1 for p in pairs if nonempty(p["figure_scope"])), src_p)

    # ------------------------------------------------------------- outcomes
    nout = [int(p["n_outcomes"] or 0) for p in pairs]
    put("pairs_with_outcome", sum(1 for n in nout if n > 0), src_p)
    put("n_outcome_records", int(sum(nout)), src_p)
    obs = [x for p in pairs for x in multi(p["observed_direction"]) if x]
    put("dist_observed_direction_outcome_level", dict(Counter(obs).most_common()), src_p)
    met = [x for p in pairs for x in multi(p["objective_met"]) if x]
    put("dist_objective_met_outcome_level", dict(Counter(met).most_common()), src_p)
    bas = [x for p in pairs for x in multi(p["objective_met_basis"]) if x]
    put("dist_objective_met_basis_outcome_level", dict(Counter(bas).most_common()), src_p)
    put("pairs_any_objective_met_false",
        sum(1 for p in pairs if "False" in multi(p["objective_met"])), src_p)
    put("pairs_any_objective_met_true",
        sum(1 for p in pairs if "True" in multi(p["objective_met"])), src_p)
    put("pairs_with_judged_objective_met",
        sum(1 for p in pairs if any(x in ("True", "False") for x in multi(p["objective_met"]))), src_p)

    # -------------------------------------------------------------- corpus
    pj = {e["paper_id"]: (e["journal"], e["year"]) for e in eps}
    put("dist_journal", dict(Counter(v[0] for v in pj.values()).most_common()), src_e)
    years = sorted(int(v[1]) for v in pj.values() if v[1])
    put("paper_year_min", years[0], src_e)
    put("paper_year_median", float(st.median(years)), src_e)
    put("paper_year_max", years[-1], src_e)
    put("dist_paper_decade", dict(sorted(Counter(10 * (y // 10) for y in years).items())), src_e)

    # ------------------------------------------------------------ chemistry
    smis = {s for p in pairs for s in (p["parent_smiles"], p["product_smiles"]) if nonempty(s)}
    mols = {}
    unparsed = 0
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is None:
            unparsed += 1
        else:
            mols[s] = m
    put("n_unique_structures", len(smis), src_p)
    put("n_unparseable_structures", unparsed, src_p)
    put("n_unique_parent_structures",
        len({p["parent_smiles"] for p in pairs if nonempty(p["parent_smiles"])}), src_p)
    scaf = Counter()
    mw = []
    for s, m in mols.items():
        try:
            scaf[MurckoScaffold.MurckoScaffoldSmiles(mol=m)] += 1
        except Exception:
            pass
        mw.append(Descriptors.MolWt(m))
    put("n_murcko_scaffolds", len(scaf), src_p)
    put("n_singleton_scaffolds", sum(1 for v in scaf.values() if v == 1), src_p)
    mw = np.array(mw)
    put("mw_median", round(float(np.median(mw))), src_p)
    put("mw_q1", round(float(np.percentile(mw, 25))), src_p)
    put("mw_q3", round(float(np.percentile(mw, 75))), src_p)

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    delta, tani = [], []
    for p in pairs:
        a, b = mols.get(p["parent_smiles"]), mols.get(p["product_smiles"])
        if a is None or b is None:
            continue
        delta.append(b.GetNumHeavyAtoms() - a.GetNumHeavyAtoms())
        tani.append(DataStructs.TanimotoSimilarity(gen.GetFingerprint(a), gen.GetFingerprint(b)))
    delta, tani = np.array(delta), np.array(tani)
    put("heavy_atom_delta_median", float(np.median(delta)), src_p)
    put("abs_heavy_atom_delta_median", float(np.median(np.abs(delta))), src_p)
    put("pct_abs_delta_le_3", round(100 * float((np.abs(delta) <= 3).mean()), 1), src_p)
    put("pct_abs_delta_le_6", round(100 * float((np.abs(delta) <= 6).mean()), 1), src_p)
    put("tanimoto_median", round(float(np.median(tani)), 2), src_p)
    put("tanimoto_q1", round(float(np.percentile(tani, 25)), 2), src_p)
    put("tanimoto_q3", round(float(np.percentile(tani, 75)), 2), src_p)
    put("pct_tanimoto_ge_05", round(100 * float((tani >= 0.5).mean()), 1), src_p)
    put("n_identical_endpoint_smiles",
        sum(1 for p in pairs if nonempty(p["parent_smiles"])
            and p["parent_smiles"] == p["product_smiles"]), src_p)
    put("n_identical_fingerprint_pairs", int((tani >= 0.9999).sum()), src_p,
        "stereochemical and tautomeric edits are invisible to a connectivity fingerprint")

    # ----------------------------------------------------------- waterfall
    cur, steps = pairs, []
    steps.append(("All extracted modification records", len(cur)))
    seen, uniq = set(), []
    for p in cur:
        k = (p["paper_id"], p["parent_label"], p["product_label"])
        if k not in seen:
            seen.add(k)
            uniq.append(p)
    cur = uniq
    steps.append(("Distinct parent-product label pairs", len(cur)))
    cur = [p for p in cur if nonempty(p["parent_smiles"]) and nonempty(p["product_smiles"])]
    steps.append(("Both endpoint structures resolved", len(cur)))
    cur = [p for p in cur if any(nonempty(p[l + "_text"]) for l in REASONING)]
    steps.append(("Carries at least one reasoning component", len(cur)))
    cur = [p for p in cur if p["direction_basis"] in STRONG_DIRECTION]
    steps.append(("Design direction rests on a stated basis", len(cur)))
    cur = [p for p in cur if p["intent_pair_link"] in TIED]
    steps.append(("Reasoning tied to the pair by the text", len(cur)))
    cur = [p for p in cur if int(p["n_outcomes"] or 0) > 0]
    steps.append(("At least one recorded outcome", len(cur)))
    hyp = [p for p in cur if nonempty(p["hypothesis_text"])]
    steps.append(("Carries a mechanistic hypothesis", len(hyp)))
    put("waterfall", steps, src_p)

    # cohort split: papers also extracted under the precursor inclusion rule
    import glob
    matched = {os.path.basename(f).split("__")[0]
               for f in glob.glob(os.path.join(ROOT, "data", "v9_repr100",
                                               "workspaces", "*", "out", "*__a.json"))}
    mp = [d for d in papers if d in matched]
    fp = [d for d in papers if d not in matched]
    put("n_papers_matched_arm", len(mp), "data/v9_repr100/workspaces/*/out/*__a.json")
    put("n_papers_fresh_arm", len(fp), "data/v9_repr100/workspaces/*/out/*__a.json")
    put("pairs_matched_arm", sum(per_paper.get(d, 0) for d in mp), src_p)
    put("pairs_fresh_arm", sum(per_paper.get(d, 0) for d in fp), src_p)
    put("pairs_per_paper_median_matched", float(np.median([per_paper.get(d, 0) for d in mp])), src_p)
    put("pairs_per_paper_median_fresh", float(np.median([per_paper.get(d, 0) for d in fp])), src_p)

    json.dump(N, open(OUT, "w"), indent=1, sort_keys=True)
    print("wrote %s (%d keys)" % (OUT, len(N)))


if __name__ == "__main__":
    main()
