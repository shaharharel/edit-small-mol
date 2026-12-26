#!/usr/bin/env python
"""Score one generation artifact on the E1Dev panel, under BOTH parse policies.

The generation artifacts are `rows`/`attempts`; sarsmith_eval wants per-attempt records and a
manifest carrying the parse condition. One converter lives here, and it RECORDS the policy it
applied, because the same M0-HSY stream reads 1, 145 or 2,159 accepted attempts depending on
policy -- a 2,159x range -- and a count quoted without its policy cannot be placed.

Both policies are reported for every arm. A permissive number that is generous to a frozen
control and strict with a trained arm is a flattering comparison, not a fair one.

Reference levels:
  direct   this query's own reference products
  episode  products sharing the query's episode_uid, from the manifest's pair_rows
  paper    products sharing the query's paper_id
Episode and paper are BROADER sets, so a hit there is weaker evidence than a direct hit, and
they are reported separately rather than pooled.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "..", "src"))

from rdkit import Chem, RDLogger                                    # noqa: E402

RDLogger.DisableLog("rdApp.*")

from sarsmith_eval.baselines.lm.parsing import parse_generation      # noqa: E402
from sarsmith_eval.scoring.attribution import hits_by_attribution    # noqa: E402
from sarsmith_eval.scoring.metrics import (AttemptStream, score_query,  # noqa: E402
                                           parent_distance_summary)
from sarsmith_eval.scoring.maxtan import (max_tan_at_k, parent_baseline_maxtan,  # noqa: E402
                                          paired_gain_over_parent)

# THREE conditions, not two, because "strict" is ambiguous between two different parsers:
#
#   contract_as_generated  the INFERENCE parser, which understands the <product> tag and
#                          requires it CLOSED. This is the arms' actual output contract and the
#                          only one of the three that measures contract compliance.
#   eval_strict            parse_generation(allow_tier3=False). Its tier-1 marker is a TEXT
#                          marker ("PRODUCT:"-style) used by the LM baselines. It does NOT read
#                          the <product> tag, so it returns ~0 for ANY tag-contract arm whether
#                          or not the tag is closed. Reporting it as "the contract" would be
#                          wrong: M1 satisfies its contract on 2,300 of 2,300 attempts and
#                          scores 0 here.
#   eval_permissive        parse_generation(allow_tier3=True), the sole-candidate recovery that
#                          lets frozen arms and LM baselines be read by ONE parser.
POLICIES = {"eval_strict": False, "eval_permissive": True}     # -> allow_tier3


def _canon(s):
    if not s:
        return None
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m else None


def _references_from_dev_panel(scoring_only, dev_path, inputs):
    """D / E / P reference levels from the AUTHORITATIVE dev panel, keyed by pair_uid.

    e1dev.py's pair_rows() constructs matched-subset direct references and does not preserve
    episode membership: `episode_uid` arrives present-and-None on all 295 rows, so an episode
    level built from it is empty and reads as "no episode identity exists". The identity is
    dropped in CONSTRUCTION, not missing from the data -- matched_core_dev_v1.jsonl carries 584
    non-null episode ids over 64 episodes and 57 papers, and all 295 E1Dev pair_uids resolve
    there.

    S (series) is NOT built. The authoritative panel carries no series field, so a series level
    here would be manufactured, and an invented reference set is worse than an absent one.
    """
    dev = {x["pair_uid"]: x for x in map(json.loads, open(dev_path))}
    by_ep, by_pa = collections.defaultdict(set), collections.defaultdict(set)
    for x in dev.values():
        p = _canon(x.get("product"))
        if p:
            by_ep[x["episode_uid"]].add(p)
            by_pa[x["paper_id"]].add(p)
    out, unresolved = {}, []
    for q, meta in scoring_only.items():
        parent = _canon(inputs.get(q, ""))
        uids = meta.get("pair_uids") or []
        missing = [u for u in uids if u not in dev]
        if missing:
            unresolved.append((q, len(missing)))
        eps = {dev[u]["episode_uid"] for u in uids if u in dev}
        pas = {dev[u]["paper_id"] for u in uids if u in dev}
        d = {c for s in meta.get("direct", []) if (c := _canon(s))}
        e = set().union(*[by_ep[x] for x in eps]) if eps else set()
        pp = set().union(*[by_pa[x] for x in pas]) if pas else set()
        for ss in (d, e, pp):
            ss.discard(parent)
        out[q] = {"D": d, "E": e, "P": pp}
    if unresolved:
        raise SystemExit("REFUSED: %d queries have pair_uids absent from the dev panel (%s). "
                         "Building episode sets from a partial resolution would silently score "
                         "a narrower level than the name claims." % (len(unresolved),
                                                                     unresolved[:3]))
    return out


def _references(scoring_only, pair_rows, inputs):
    """direct / episode / paper reference sets per query, parent removed."""
    by_ep = collections.defaultdict(set)
    by_paper = collections.defaultdict(set)
    q_ep, q_paper = {}, {}
    for r in pair_rows:
        q = r.get("query_id")
        ep, pa = r.get("episode_uid"), r.get("paper_id")
        pk = _canon(r.get("product_key") or "")
        if pk:
            if ep:
                by_ep[ep].add(pk)
            if pa:
                by_paper[pa].add(pk)
        if q:
            q_ep[q], q_paper[q] = ep, pa
    out = {}
    for q, meta in scoring_only.items():
        parent = _canon(inputs.get(q, ""))
        d = {c for s in meta.get("direct", []) if (c := _canon(s))}
        e = set(by_ep.get(q_ep.get(q), set()))
        p = set(by_paper.get(q_paper.get(q) or meta.get("paper_id"), set()))
        for s in (d, e, p):
            s.discard(parent)
        out[q] = {"D": d, "E": e, "P": p}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artifact", help="generation artifact (rows/attempts)")
    ap.add_argument("--panel", required=True, help="E1Dev_inputs.json")
    ap.add_argument("--scoring-only", required=True)
    ap.add_argument("--pair-rows-from", required=True,
                    help="an existing E1Dev manifest; pair_rows are REUSED, never synthesised, "
                         "so this arm resolves references exactly as the arms it is compared to")
    ap.add_argument("--label", required=True)
    ap.add_argument("--k", type=int, nargs="+", default=[1, 10, 50])
    ap.add_argument("--restrict-to-queries",
                    help="JSON list of query_ids. For an interim comparison against a PARTIAL "
                         "arm: both arms are scored on exactly this set, so the denominator is "
                         "the common completed set and never the fuller arm's 46.")
    ap.add_argument("--shard-glob", help="score several shard artifacts as one arm")
    ap.add_argument("--dev-panel", help="matched_core_dev_v1.jsonl; rebuilds D/E/P from the "
                                        "authoritative panel instead of the episode-less pair_rows")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    if a.shard_glob:
        import glob as _glob
        parts = sorted(_glob.glob(a.shard_glob))
        if not parts:
            raise SystemExit("REFUSED: --shard-glob matched no files. An empty glob would score "
                             "zero rows and report it as an arm that produced nothing.")
        art = json.load(open(parts[0]))
        rows = []
        for f in parts:
            rows.extend(json.load(open(f))["rows"])
        art["rows"] = rows
        art["_assembled_from"] = parts
    else:
        art = json.load(open(a.artifact))
    panel = json.load(open(a.panel))
    inputs = {r["join_keys"]["query_id"]: r["inputs"]["parent_smiles"] for r in panel}
    scoring_only = json.load(open(a.scoring_only))
    man_src = json.load(open(a.pair_rows_from))
    pair_rows = man_src["pair_rows"]
    if a.dev_panel:
        refs = _references_from_dev_panel(scoring_only, a.dev_panel, inputs)
        # CONTROL: the rebuild must not move the direct baseline.
        old_refs = _references(scoring_only, pair_rows, inputs)
        moved = [q for q in refs if refs[q]["D"] != old_refs[q]["D"]]
        if moved:
            raise SystemExit("REFUSED: the rebuild changed the DIRECT references on %d queries "
                             "(%s). Direct is the baseline every earlier number was scored "
                             "against; a repair that moves it invalidates the comparison it was "
                             "meant to extend." % (len(moved), moved[:3]))
        print("[control] direct references UNCHANGED on all %d queries (%d refs)"
              % (len(refs), sum(len(v["D"]) for v in refs.values())), flush=True)
    else:
        refs = _references(scoring_only, pair_rows, inputs)

    budget = art.get("budget_k")
    if not budget:
        raise SystemExit("REFUSED: artifact has no budget_k. Denominators are the SCHEDULED "
                         "budget; inferring it from what came back rewards a short run.")

    raw = {r["query_id"]: [x.get("raw_text") or "" for x in r["attempts"]] for r in art["rows"]}
    if a.restrict_to_queries:
        keep = set(json.load(open(a.restrict_to_queries)))
        missing = sorted(keep - set(raw))
        if missing:
            raise SystemExit("REFUSED: %d of the requested query_ids are absent from this arm "
                             "(%s...). Scoring the intersection silently would report a figure "
                             "over a set neither caller chose." % (len(missing), missing[:3]))
        raw = {q: v for q, v in raw.items() if q in keep}
        art["rows"] = [r for r in art["rows"] if r["query_id"] in keep]
    for q, texts in raw.items():
        if len(texts) != budget:
            raise SystemExit("REFUSED: %s has %d attempts against a declared budget of %d."
                             % (q, len(texts), budget))

    # The arms' OWN contract, from the generation artifact's status field. This is the figure
    # that answers "did the arm meet its output contract", and neither eval policy does.
    gen = collections.Counter(x.get("status") for r in art["rows"] for x in r["attempts"])
    gen_reason = collections.Counter(x.get("parse_reason") for r in art["rows"]
                                     for x in r["attempts"])
    n_sched = len(raw) * budget
    tagged = sum(1 for r in art["rows"] for x in r["attempts"]
                 if "<product" in str(x.get("raw_text") or "").lower())

    report = {"label": a.label, "artifact": os.path.abspath(a.artifact) if a.artifact else art.get("_assembled_from"),
              "n_queries": len(raw), "budget_k": budget,
              "pair_rows_source": os.path.abspath(a.pair_rows_from),
              "n_pair_rows": len(pair_rows),
              "contract_as_generated": {
                  "parser": "the INFERENCE parser: understands <product> and requires it CLOSED",
                  "accepted_attempts": gen.get("ok", 0),
                  "accepted_pct_of_scheduled": round(100 * gen.get("ok", 0) / n_sched, 2),
                  "status_counts": dict(gen),
                  "parse_reason_counts": {str(k): v for k, v in gen_reason.items()},
                  "attempts_containing_a_product_tag": tagged,
                  "pct_containing_a_product_tag": round(100 * tagged / n_sched, 2),
                  "note": ("This is the only one of the three conditions that measures whether "
                           "the arm met its output contract. eval_strict reads for a different "
                           "marker entirely and returns ~0 for any tag-contract arm."),
              },
              "policies": {}}

    for pname, allow3 in POLICIES.items():
        parsed = {q: [parse_generation(t, allow_tier3=allow3) for t in ts]
                  for q, ts in raw.items()}
        tiers = collections.Counter(p.tier or "none" for ps in parsed.values() for p in ps)
        nok = sum(1 for ps in parsed.values() for p in ps if p.ok)

        per_k = {}
        for k in a.k:
            qs = []
            for q, ps in parsed.items():
                stream = AttemptStream(query_id=q, parent_smiles=inputs[q],
                                       attempts=[(p.smiles or "") for p in ps])
                qs.append(score_query(stream, refs[q], k))
            def _hits(level):
                vals = [s.hit.get(level) for s in qs]
                known = [v for v in vals if v is not None]
                return {"hit_queries": sum(1 for v in known if v),
                        "of": len(known),
                        "unavailable": len(vals) - len(known)}
            def _recall(level):
                v = [s.recall.get(level) for s in qs if s.recall.get(level) is not None]
                return round(statistics.mean(v), 4) if v else None
            uk = sorted(len(s.u_k) for s in qs)
            per_k["K=%d" % k] = {
                "hit_direct": _hits("D"), "hit_episode": _hits("E"), "hit_paper": _hits("P"),
                "recall_direct": _recall("D"), "recall_episode": _recall("E"),
                "validity_mean": round(statistics.mean(s.validity for s in qs), 4),
                "non_parent_yield_mean": round(statistics.mean(s.non_parent_yield for s in qs), 4),
                "parent_copy_rate_mean": round(
                    statistics.mean(s.n_parent_copies / k for s in qs), 4),
                "u_k_median": uk[len(uk) // 2], "u_k_min": uk[0], "u_k_max": uk[-1],
                "u_k_note": "unique non-parent molecules per query, out of a scheduled %d" % k,
            }

        # MaxTan at full budget, always printed with the do-nothing null beside it
        kmax = max(a.k)
        mt, pb = [], []
        for q, ps in parsed.items():
            stream = AttemptStream(query_id=q, parent_smiles=inputs[q],
                                   attempts=[(p.smiles or "") for p in ps])
            r = max_tan_at_k(stream, sorted(refs[q]["D"]), kmax)
            if r.value is not None:
                mt.append(r.value)
            b = parent_baseline_maxtan(stream, sorted(refs[q]["D"]))
            if b is not None:
                pb.append(b)
        # parent_values is keyed BY QUERY: a positional list would pair each arm value with
        # another query's null and still return a plausible mean gain.
        mt_results, parent_by_q = [], {}
        for q, ps in parsed.items():
            stream = AttemptStream(query_id=q, parent_smiles=inputs[q],
                                   attempts=[(p.smiles or "") for p in ps])
            mt_results.append(max_tan_at_k(stream, sorted(refs[q]["D"]), kmax))
            parent_by_q[q] = parent_baseline_maxtan(stream, sorted(refs[q]["D"]))
        gain = paired_gain_over_parent(mt_results, parent_by_q)

        recs = [{"query_id": q, "raw_text": raw[q][i], "smiles_raw": p.smiles_raw or ""}
                for q, ps in parsed.items() for i, p in enumerate(ps) if p.ok]
        attrib = hits_by_attribution(recs, {q: refs[q]["D"] for q in refs})

        report["policies"][pname] = {
            "allow_tier3": allow3,
            "accepted_attempts": nok,
            "accepted_pct_of_scheduled": round(100 * nok / (len(raw) * budget), 2),
            "tiers": dict(tiers),
            "by_k": per_k,
            "maxtan_median": round(statistics.median(mt), 4) if mt else None,
            "parent_null_median": round(statistics.median(pb), 4) if pb else None,
            "maxtan_reporting_rule": ("Never quote the MaxTan median without the parent null in "
                                      "the same cell: an MMP parent is by construction similar to "
                                      "its product, so the null is what an arm earns for "
                                      "returning its input and the column cannot rank arms."),
            "paired_gain_over_parent": gain,
            "attribution": attrib,
        }

    with open(a.out, "w") as fh:
        json.dump(report, fh, indent=1, sort_keys=True, default=str)
    print(json.dumps(report, indent=1, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
