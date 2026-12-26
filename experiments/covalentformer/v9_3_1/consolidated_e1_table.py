#!/usr/bin/env python
"""Consolidated E1 scoring: every arm, every column, populations and policies stated.

CPU only. Two artifact schemas are supported and they are NOT interchangeable:

* **PANEL** (`PANEL_*.json`, `infer_*.json`) -- ``rows[].attempts[]`` each carrying ``status``,
  ``product_canonical``/``product_raw`` and ``raw_text``.
* **TWO-FILE** (`predictions.jsonl` + `raw_log.jsonl`) -- the LM/rule baselines. These share NO
  identifier: predictions carries ``query_id``/``attempt_index``/``status``, raw_log carries
  ``attempt_uid``/``raw_text`` and NO query_id at all. Join on the PARSED attempt_uid
  (``method|checkpoint|condition|seed|query_id|index``). Measured on the real files: identical key
  sets, DIFFERENT row order, 2,200 of 2,300 rows mispaired by a positional join, which returns
  2,300 rows and raises nothing. Never zip these two files.

Rules this table enforces, each of which was a wrong number first:

* Silence is NOT charged as maximal dissimilarity. Paired tests go through ``paired_measured``
  and every p-value prints ``n_paired`` and the ``excluded_*`` counts.
* Significance is marked ONLY against a family-wise threshold computed from the tests actually
  performed, with expected-hits printed beside the count. A bare p<0.05 over a K-grid marks
  chance by construction.
* A level that cannot be scored reports ``unavailable`` WITH the missing field and the file it is
  missing from. Never 0. The series level is the standing case: the authoritative panel carries
  no series field, so a series column would be manufactured.
* Every number names its parse policy.
* Within-trajectory max-to-min variation is NOT used as an uncertainty estimate anywhere here; it
  mixes learning dynamics with measurement noise. Paper-level paired differences and a clustered
  bootstrap are reported as SEPARATE quantities.
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import random
import statistics
import sys

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))

from sarsmith_eval.baselines.lm.parsing import parse_generation            # noqa: E402
from sarsmith_eval.scoring.maxtan import (max_tan_at_k, paired_measured,   # noqa: E402
                                          parent_baseline_maxtan)
from sarsmith_eval.scoring.metrics import AttemptStream, unique_non_parent  # noqa: E402

KS = (1, 5, 10, 25, 50)
SERIES_UNAVAILABLE = ("the reference table carries no series identity: matched_core_dev_v1.jsonl "
                      "has no series field (keys: engine, episode_uid, hypothesis, objective, "
                      "pair_uid, paper_id, parent_smiles, partition, plan_id, product, strategy)")


def canon(s):
    if not s:
        return None
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m else None


def scaffold(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception:
        return None


def fp(s):
    m = Chem.MolFromSmiles(s)
    return Chem.RDKFingerprint(m) if m else None


def internal_diversity(mols):
    fps = [f for f in (fp(m) for m in mols) if f is not None]
    if len(fps) < 2:
        return None
    sims = [DataStructs.TanimotoSimilarity(x, y) for x, y in itertools.combinations(fps, 2)]
    return 1.0 - sum(sims) / len(sims)


# ---------------------------------------------------------------------------------------------
# loaders
# ---------------------------------------------------------------------------------------------
def load_panel(path):
    rows = json.load(open(path))["rows"]
    return {r["query_id"]: list(r["attempts"]) for r in rows}


def _parse_uid(uid):
    """method|checkpoint|condition|seed|query_id|index -> (query_id, index)."""
    parts = str(uid).split("|")
    if len(parts) < 2:
        return None
    try:
        return parts[-2], int(parts[-1])
    except ValueError:
        return None


def load_two_file(d):
    """predictions.jsonl + raw_log.jsonl, joined on the PARSED attempt_uid. Never positional."""
    preds, raws = {}, {}
    with open(os.path.join(d, "predictions.jsonl")) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            preds[(r["query_id"], int(r["attempt_index"]))] = r
    rl = os.path.join(d, "raw_log.jsonl")
    if os.path.isfile(rl):
        with open(rl) as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                k = _parse_uid(r.get("attempt_uid", ""))
                if k:
                    raws[k] = r
    # the join is stated, not assumed
    inter = set(preds) & set(raws)
    print("   [join] predictions %d  raw_log %d  common keys %d%s" % (
        len(preds), len(raws), len(inter),
        "   (raw_log absent)" if not raws else ""))
    if raws and len(inter) != len(preds):
        print("   [join] WARNING: %d prediction rows have no raw_log match" %
              (len(preds) - len(inter)))
    out = {}
    for (q, i), p in sorted(preds.items()):
        a = {"status": p.get("status"),
             "product_raw": p.get("product_smiles_raw") or p.get("product_smiles"),
             "product_canonical": p.get("product_smiles_canonical"),
             "raw_text": (raws.get((q, i)) or {}).get("raw_text", "")}
        out.setdefault(q, []).append(a)
    return out


def load_arm(spec):
    label, _, path = spec.partition("=")
    if os.path.isdir(path):
        print("   loading TWO-FILE arm %s from %s" % (label, path))
        return label, load_two_file(path)
    hits = sorted(glob.glob(path))
    if not hits:
        raise SystemExit("REFUSED: no artifact at %s" % path)
    merged = {}
    for h in hits:
        merged.update(load_panel(h))
    return label, merged


def extract(a, policy):
    if policy == "contract":
        if a.get("status") != "ok":
            return ""
        return canon(a.get("product_canonical") or a.get("product_raw") or "") or ""
    txt = str(a.get("raw_text") or "")
    if txt:
        return canon(parse_generation(txt, allow_tier3=True).smiles or "") or ""
    # No raw text stored (some baselines ship predictions only): fall back to the product field
    # and SAY SO, rather than reporting a permissive zero that is really an absent field.
    return canon(a.get("product_raw") or a.get("product_canonical") or "") or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--scoring-only", required=True)
    ap.add_argument("--dev-panel", default="data/covf_v93_panels/matched_core_dev_v1.jsonl")
    ap.add_argument("--arm", action="append", required=True, metavar="LABEL=PATH")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()

    panel = json.load(open(a.panel))
    inputs = {r["join_keys"]["query_id"]: r["inputs"]["parent_smiles"] for r in panel}
    so = json.load(open(a.scoring_only))

    # ---- reference levels, each with its availability stated -------------------------------
    direct = {q: sorted({s for s in v["direct"]}) for q, v in so.items()}
    paper_of = {q: v.get("paper_id") for q, v in so.items()}
    episode, paper = {}, {}
    dev_present = os.path.isfile(a.dev_panel)
    if dev_present:
        recs = [json.loads(l) for l in open(a.dev_panel) if l.strip()]
        by_uid = {r["pair_uid"]: r for r in recs}
        by_ep, by_paper = {}, {}
        for r in recs:
            if r.get("episode_uid"):
                by_ep.setdefault(r["episode_uid"], set()).add(r["product"])
            if r.get("paper_id"):
                by_paper.setdefault(r["paper_id"], set()).add(r["product"])
        for q, v in so.items():
            eps = {by_uid[u]["episode_uid"] for u in (v.get("pair_uids") or [])
                   if u in by_uid and by_uid[u].get("episode_uid")}
            s = set()
            for e in eps:
                s |= by_ep.get(e, set())
            episode[q] = sorted(s) if s else sorted(direct[q])
            paper[q] = sorted(by_paper.get(paper_of.get(q), set())) or sorted(direct[q])
    levels = {"direct": direct}
    if dev_present:
        levels["episode"] = episode
        levels["paper"] = paper

    arms = {}
    print("=== arms ===")
    for spec in a.arm:
        label, data = load_arm(spec)
        arms[label] = data
        print("   %-14s queries=%-4d attempts=%d" % (
            label, len(data), sum(len(v) for v in data.values())))
    print()

    sets = {k: set(v) for k, v in arms.items()}
    common = sorted(set.intersection(*sets.values()))
    print("=== scope (a comparison's scope is part of its result) ===")
    for k, s in sets.items():
        print("   %-14s %d queries" % (k, len(s)))
    print("   COMMON         %d" % len(common))
    print()
    print("=== reference levels ===")
    for lv in ("direct", "episode", "paper"):
        if lv in levels:
            tot = sum(len(levels[lv][q]) for q in common if q in levels[lv])
            print("   %-9s available   refs over common queries: %d" % (lv, tot))
        else:
            print("   %-9s UNAVAILABLE (%s absent)" % (lv, a.dev_panel))
    print("   series    UNAVAILABLE -- %s" % SERIES_UNAVAILABLE)
    print()

    out = {"common_queries": common, "n_common": len(common),
           "series": {"status": "unavailable", "reason": SERIES_UNAVAILABLE},
           "arms": {}, "paired": [], "ks": list(KS)}
    if not dev_present:
        out["episode"] = {"status": "unavailable",
                          "reason": "dev panel absent at %s" % a.dev_panel}

    # ---- per-arm metrics --------------------------------------------------------------
    streams = {}
    for policy in ("contract", "permissive"):
        hdr = ("arm", "policy", "lvl", "H@1", "H@5", "H@10", "H@25", "H@50",
               "recall", "valid", "parcopy", "divers", "scafret", "U_K", "MaxTan", "null")
        print("=== per-arm, K-grid, policy=%s ===" % policy)
        print("%-14s %-10s %-7s %5s %5s %5s %5s %5s %7s %6s %7s %6s %7s %4s %7s %6s" % hdr)
        print("-" * 132)
        for label, data in arms.items():
            for q in common:
                st = AttemptStream(query_id=q, parent_smiles=inputs[q],
                                   attempts=[extract(x, policy) for x in data[q]])
                streams[(label, policy, q)] = st
            for lv, refmap in levels.items():
                hits = {K: 0 for K in KS}
                rec = []
                nval = npar = ntot = 0
                divs, uks, scafs = [], [], []
                mt = []
                for q in common:
                    st = streams[(label, policy, q)]
                    R = {canon(x) for x in refmap.get(q, [])} - {None}
                    for K in KS:
                        u, _, _, _ = unique_non_parent(st, K)
                        if R & set(u):
                            hits[K] += 1
                    u50, v50, p50, i50 = unique_non_parent(st, 50)
                    rec.append(len(R & set(u50)) / len(R) if R else None)
                    nval += v50
                    npar += p50
                    ntot += len(st.attempts)
                    uks.append(len(u50))
                    d = internal_diversity(u50)
                    if d is not None:
                        divs.append(d)
                    ps = scaffold(canon(inputs[q]) or "")
                    if ps:
                        scafs += [1 if scaffold(g) == ps else 0 for g in u50]
                    mt.append(max_tan_at_k(st, refmap.get(q, []), 50))
                vals = [r.value for r in mt if r.measured]
                nulls = [parent_baseline_maxtan(streams[(label, policy, q)], refmap.get(q, []))
                         for q in common]
                nulls = [x for x in nulls if x is not None]
                rr = [x for x in rec if x is not None]
                print("%-14s %-10s %-7s %5s %5s %5s %5s %5s %7s %6s %7s %6s %7s %4d %7s %6s" % (
                    label, policy, lv,
                    *["%d" % hits[K] for K in KS],
                    "%.4f" % statistics.mean(rr) if rr else "n/a",
                    "%.3f" % (nval / ntot) if ntot else "n/a",
                    "%.3f" % (npar / ntot) if ntot else "n/a",
                    "%.3f" % statistics.mean(divs) if divs else "n/a",
                    "%.3f" % statistics.mean(scafs) if scafs else "n/a",
                    statistics.median(uks) if uks else 0,
                    "%.4f" % statistics.median(vals) if vals else "SILENT",
                    "%.4f" % statistics.median(nulls) if nulls else "n/a"))
                out["arms"]["%s|%s|%s" % (label, policy, lv)] = {
                    "hit": {str(K): hits[K] for K in KS}, "n_queries": len(common),
                    "recall_at_50": statistics.mean(rr) if rr else None,
                    "validity": (nval / ntot) if ntot else None,
                    "parent_copy_rate": (npar / ntot) if ntot else None,
                    "internal_diversity": statistics.mean(divs) if divs else None,
                    "scaffold_retention": statistics.mean(scafs) if scafs else None,
                    "u_k_median": statistics.median(uks) if uks else 0,
                    "maxtan_median": statistics.median(vals) if vals else None,
                    "n_measured": len(vals),
                    "n_produced_nothing": sum(1 for r in mt if r.failure),
                    "parent_null_median": statistics.median(nulls) if nulls else None,
                }
        print()

    # ---- paired, direct level, vs the parent null and between arms ------------------------
    labels = list(arms)
    tests = []
    print("=== paired, DIRECT level, population in every row ===")
    print("%-10s %-30s %3s %7s %7s %11s %9s %9s" % (
        "policy", "contrast", "K", "n_pair", "excl_a", "excl_b", "med diff", "p"))
    print("-" * 96)
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None
    res = {}
    for policy in ("contract", "permissive"):
        for label in labels:
            for K in KS:
                res[(label, policy, K)] = [
                    max_tan_at_k(streams[(label, policy, q)], direct[q], K) for q in common]
    for policy in ("contract", "permissive"):
        for x, y in itertools.combinations(labels, 2):
            for K in KS:
                pm = paired_measured(res[(x, policy, K)], res[(y, policy, K)])
                row = {"policy": policy, "contrast": "%s vs %s" % (x, y), "k": K,
                       "level": "direct", "n_paired": pm["n_paired"],
                       "n_common_queries": pm["n_common_queries"],
                       "excluded_a_produced_nothing": pm["excluded_a_produced_nothing"],
                       "excluded_b_produced_nothing": pm["excluded_b_produced_nothing"],
                       "excluded_na": pm["excluded_na"]}
                if pm["n_paired"] == 0:
                    row.update(median_diff=None, p=None, verdict="NO POPULATION")
                else:
                    d = [u - v for u, v in zip(pm["a_values"], pm["b_values"])]
                    p = (wilcoxon(pm["a_values"], pm["b_values"]).pvalue
                         if wilcoxon and any(v != 0 for v in d) else None)
                    row.update(median_diff=statistics.median(d), p=p,
                               wins=sum(1 for v in d if v > 0),
                               losses=sum(1 for v in d if v < 0),
                               ties=sum(1 for v in d if v == 0))
                    if p is not None:
                        tests.append(p)
                out["paired"].append(row)
                print("%-10s %-30s %3d %7d %7d %11d %9s %9s" % (
                    policy, row["contrast"], K, row["n_paired"],
                    row["excluded_a_produced_nothing"], row["excluded_b_produced_nothing"],
                    ("%+.4f" % row["median_diff"]) if row.get("median_diff") is not None else "--",
                    ("%.4f" % row["p"]) if row.get("p") is not None
                    else ("NO POP" if row["n_paired"] == 0 else "n/a")))
    print()

    # ---- multiplicity ----------------------------------------------------------------
    n_tests = len(tests)
    alpha = 0.05 / n_tests if n_tests else None
    print("=== multiple comparisons ===")
    print("   tests actually performed      %d" % n_tests)
    print("   Bonferroni alpha              %.5f" % alpha)
    print("   expected nominal hits at .05  %.2f" % (0.05 * n_tests))
    surv = [r for r in out["paired"] if r.get("p") is not None and r["p"] < alpha]
    print("   rows surviving the threshold  %d" % len(surv))
    for r in surv:
        print("      %-10s %-30s K=%-3d p=%.2e n=%d" % (
            r["policy"], r["contrast"], r["k"], r["p"], r["n_paired"]))
    out["multiple_comparisons"] = {
        "n_tests_performed": n_tests, "alpha_bonferroni": alpha,
        "expected_nominal_hits_at_0.05": 0.05 * n_tests,
        "n_surviving": len(surv),
        "note": "A bare p<0.05 over this grid marks chance by construction.",
    }
    for r in out["paired"]:
        if r.get("p") is not None:
            r["survives_bonferroni"] = bool(r["p"] < alpha)
    print()

    # ---- clustered bootstrap by PAPER, reported as its own quantity -----------------------
    print("=== paper-clustered bootstrap of MaxTan@50, direct, permissive ===")
    print("   (a SEPARATE quantity from any trajectory wobble, which is not used here)")
    rng = random.Random(20261226)
    papers = {}
    for q in common:
        papers.setdefault(paper_of.get(q) or q, []).append(q)
    pk = list(papers)
    out["bootstrap"] = {}
    for label in labels:
        per_q = {r.query_id: r.value for r in res[(label, "permissive", 50)] if r.measured}
        if not per_q:
            print("   %-14s SILENT under this policy -- no interval" % label)
            out["bootstrap"][label] = {"status": "no_measured_queries"}
            continue
        base = statistics.mean([statistics.mean([per_q[q] for q in papers[p] if q in per_q])
                                for p in pk if any(q in per_q for q in papers[p])])
        boots = []
        for _ in range(a.bootstrap):
            samp = [pk[rng.randrange(len(pk))] for _ in range(len(pk))]
            vs = [statistics.mean([per_q[q] for q in papers[p] if q in per_q])
                  for p in samp if any(q in per_q for q in papers[p])]
            if vs:
                boots.append(statistics.mean(vs))
        boots.sort()
        lo, hi = boots[int(.025 * len(boots))], boots[int(.975 * len(boots))]
        print("   %-14s %.4f  [%.4f, %.4f]  (%d papers, %d measured queries)" % (
            label, base, lo, hi, len(pk), len(per_q)))
        out["bootstrap"][label] = {"point": base, "ci95_low": lo, "ci95_high": hi,
                                   "n_papers": len(pk), "n_measured_queries": len(per_q),
                                   "policy": "permissive", "level": "direct", "k": 50}
    print()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2, sort_keys=True)
    print("wrote %s" % a.out)


if __name__ == "__main__":
    main()
