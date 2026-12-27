#!/usr/bin/env python3
"""Duplicate and repetition audit on the PRESENTED STREAM, not the panel.

The panel bounds what COULD repeat; the sampler decides what DOES. Two interventions in this campaign
have already been killed by that distinction -- the repetition cap (which fires on 0.6-11.2% of rows
before the plateau forms) and panel deduplication (optimizer duplication is 1.00x through step 120) --
so a duplication claim measured on the panel is not a claim about training.

Reported per arm against ITS OWN panel, named in the row. An arm's panel is identified by pair_uid
resolution rather than by its run directory's name.

NEAR-DUPLICATES use token Jaccard over DISTINCT TEXTS, never over rows: a row-level sweep additionally
weights each text by how many rows carry it, which is the same amplification that made a per-attempt
reasoning distribution a function of products per plan.
"""
import argparse
import collections
import json
import os
import re

PANELS = {
    "fit_only_v3": "data/covf_v93_panels/fit_only_v3.jsonl",
    "core_safe_v2": "data/covf_v93_panels_historical_safe/"
                    "matched_core_train_v2_scoped__HISTORICAL_SAFE.jsonl",
    "core_v2_scoped_UNSAFE": "data/covf_v93_panels_uncapped/pair_level/"
                             "matched_core_train_v2_scoped.jsonl",
    "m5h_safe": "data/covf_v93_panels_historical_safe/m5h_train_v1__HISTORICAL_SAFE.jsonl",
}
TOK = re.compile(r"[a-z]{3,}")


def norm(s):
    return " ".join(str(s or "").casefold().split())


def nz(r, k):
    return str(r.get(k) or "").strip() not in ("", "None", "nan")


def stream(log, before=None):
    out = []
    for line in open(log):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("step") is None or (before is not None and r["step"] >= before):
            continue
        for e in (r.get("example_ids") or []):
            p = str(e).split("|")
            if len(p) >= 3:
                out.append(p[2])
    return out


def identify(log):
    u = set(stream(log))
    if not u:
        return None, {}
    sc = {}
    for n, p in PANELS.items():
        if os.path.exists(p):
            s = {json.loads(l)["pair_uid"] for l in open(p) if l.strip()}
            sc[n] = len(u & s) / len(u)
    b = max(sc, key=sc.get) if sc else None
    return (b if b and sc[b] >= 0.999 else None), sc


def jaccard_pairs(texts, thresholds=(0.5, 0.7, 0.9)):
    """Pairwise token Jaccard over DISTINCT texts. Returns counts at each threshold."""
    toks = [set(TOK.findall(t)) for t in texts]
    n = len(toks)
    hits = {t: 0 for t in thresholds}
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            a, b = toks[i], toks[j]
            if not a or not b:
                continue
            total += 1
            inter = len(a & b)
            if not inter:
                continue
            jac = inter / len(a | b)
            for t in thresholds:
                if jac >= t:
                    hits[t] += 1
    return hits, total


ARMS = [
    ("historical M3-R", "review_packages/training_review_v5.1/runs/m3r/train_log.jsonl",
     ("hypothesis", "strategy")),
    ("historical M2", "review_packages/training_review_v5.1/runs/m2/train_log.jsonl",
     ("hypothesis", "strategy", "product")),
    ("historical M1", "review_packages/training_review_v5.1/runs/m1/train_log.jsonl",
     ("product",)),
    ("expanded M3-R", "data/covf_v93_runs/expanded_m3r/train_log.jsonl",
     ("hypothesis", "strategy")),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/baselines/PRESENTED_STREAM_AUDIT.json")
    ap.add_argument("--near-dup-max-texts", type=int, default=1400,
                    help="pairwise sweep is O(n^2); above this the sweep is REPORTED AS SKIPPED "
                         "rather than silently sampled")
    a = ap.parse_args()
    doc = {"unit": "PRESENTED stream, from logged example_ids joined on pair_uid",
           "near_duplicates": "token Jaccard over DISTINCT texts, never over rows", "arms": {}}
    print("=" * 116)
    print("PRESENTED-STREAM AUDIT   the panel bounds what could repeat; the sampler decides what does")
    print("=" * 116)
    for name, log, fields in ARMS:
        if not os.path.exists(log):
            print("\n   %-18s LOG ABSENT -- reported, not skipped" % name)
            doc["arms"][name] = {"status": "log_absent"}
            continue
        pname, sc = identify(log)
        if pname is None:
            print("\n   %-18s PANEL NOT IDENTIFIABLE -- refusing" % name)
            doc["arms"][name] = {"status": "panel_unidentifiable", "resolution": sc}
            continue
        panel = {}
        for line in open(PANELS[pname]):
            if line.strip():
                r = json.loads(line)
                panel[r["pair_uid"]] = r
        pres = [u for u in stream(log) if u in panel]
        rows = [panel[u] for u in pres]
        print("\n   %s   panel %s (%.1f%% resolution) · supervised fields %s"
              % (name, pname, 100 * sc[pname], "+".join(fields)))
        print("        presentations %d · distinct rows %d · repeat factor %.2fx"
              % (len(pres), len(set(pres)), len(pres) / max(len(set(pres)), 1)))
        ent = {"panel": pname, "presentations": len(pres), "distinct_rows": len(set(pres)),
               "fields": list(fields)}
        # exact input-target duplicates, on the stream
        key = lambda r: (r.get("parent_smiles"), r.get("objective"),
                         tuple(norm(r.get(f)) for f in fields))
        ks = [key(r) for r in rows]
        ent["exact_input_target_distinct"] = len(set(ks))
        ent["exact_input_target_duplicate_presentations"] = len(ks) - len(set(ks))
        print("        exact (input,target) distinct %d · duplicate presentations %d (%.1f%%)"
              % (len(set(ks)), len(ks) - len(set(ks)),
                 100.0 * (len(ks) - len(set(ks))) / max(len(ks), 1)))
        # repeated hypothesis TEXTS and repeated publications
        for fld in ("hypothesis", "paper_id"):
            vals = [norm(r.get(fld)) for r in rows if nz(r, fld)]
            if not vals:
                print("        %-11s NOT PRESENT on this arm's rows" % fld)
                continue
            c = collections.Counter(vals)
            once = sum(1 for v in c.values() if v == 1)
            print("        %-11s distinct %5d · mean %.2f · median %d · max %4d · seen once %.1f%%"
                  % (fld, len(c), len(vals) / len(c),
                     sorted(c.values())[len(c) // 2], max(c.values()), 100.0 * once / len(c)))
            ent["%s_distinct" % fld] = len(c)
            ent["%s_mean_presentations" % fld] = len(vals) / len(c)
            ent["%s_max_presentations" % fld] = max(c.values())
            ent["%s_seen_once_pct" % fld] = 100.0 * once / len(c)
        # near-duplicates over DISTINCT hypothesis texts
        texts = sorted({norm(r.get("hypothesis")) for r in rows if nz(r, "hypothesis")})
        if not texts:
            ent["near_duplicates"] = {"status": "no_hypothesis_field"}
        elif len(texts) > a.near_dup_max_texts:
            print("        near-duplicate sweep SKIPPED: %d distinct texts above the %d cap "
                  "(O(n^2)); reported as skipped, not sampled"
                  % (len(texts), a.near_dup_max_texts))
            ent["near_duplicates"] = {"status": "skipped_above_cap", "distinct_texts": len(texts)}
        else:
            hits, total = jaccard_pairs(texts)
            print("        near-duplicate hypothesis pairs over %d distinct texts (%d pairs): "
                  "%s" % (len(texts), total,
                          " · ".join(">=%.1f: %d" % (t, h) for t, h in sorted(hits.items()))))
            ent["near_duplicates"] = {"distinct_texts": len(texts), "pairs": total,
                                      "at_threshold": {str(k): v for k, v in hits.items()}}
        doc["arms"][name] = ent
    json.dump(doc, open(a.out, "w"), indent=1)
    print("\n   wrote %s" % a.out)


if __name__ == "__main__":
    main()
