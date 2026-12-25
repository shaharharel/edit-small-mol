#!/usr/bin/env python3
"""W4: draw the 240 cases. Frozen design: data/v93_d5k/W4_AUDIT_DESIGN.md. Seed 20261224.

Writes data/v93_d5k/w4_sample.json -- the UNBLINDED index (engine, stratum, focus). It is a
DO_NOT_SHIP file: readers never see it. Read-only over both cohorts.
"""
from __future__ import annotations
import json, os, random, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
V931 = os.path.dirname(HERE); S300 = os.path.join(V931, "shared300")
sys.path.insert(0, HERE); sys.path.insert(0, V931); sys.path.insert(0, S300)
REPO = os.path.abspath(os.path.join(V931, "..", "..", ".."))
OUT = os.path.join(REPO, "data", "v93_d5k")
SEED = 20261224

import common as C          # noqa: E402
import caserecords as R     # noqa: E402

PRESENT = {"EXACT", "NORMALISED_WHITESPACE", "NORMALISED_LINEBREAK_HYPHENATION",
           "NORMALISED_UNICODE", "NORMALISED_UNICODE_AND_HYPHENATION",
           "ELIDED_QUOTE_ALL_SEGMENTS_PRESENT", "PRESENT_ONCE_PAGE_FURNITURE_REMOVED"}


def take(rng, pool, n, key=None):
    pool = sorted(pool, key=key) if key else sorted(pool)
    if len(pool) <= n:
        return list(pool), len(pool)
    return rng.sample(pool, n), len(pool)


def main():
    rng = random.Random(SEED)
    roster = C.shared300_roster()
    shared = set(roster)
    diag = json.load(open(os.path.join(OUT, "w4_diag_frames.json")))["frames"]
    spans = json.load(open(os.path.join(OUT, "w4_quote_spans.json")))["spans"]

    claude_all = set(C.claude_submission_paths())
    claude_fresh = claude_all - shared

    print("loading records ...", flush=True)
    g_rec = R.gpt_records(set(json.load(open(os.path.join(OUT, "w4_frames_raw.json")))
                              and []) or None) if False else None
    import pandas as pd
    T = os.path.join(REPO, "data", "v93_production_reference", "tables")
    gp_all = pd.read_parquet(os.path.join(T, "pairs.parquet"))
    gp_prim = gp_all[gp_all.reading_role.astype(str) == "primary"]
    gpt_frame = sorted(gp_prim.pair_uid.tolist())

    # Claude fresh primary pair keys (no structure resolution needed to enumerate)
    subs = C.claude_submission_paths()
    claude_frame = []
    for doc in sorted(claude_fresh):
        p = C.claude_primary_path(subs[doc]); j = C.load_claude_submission(p)
        if j is None:
            continue
        ws = p.split(os.sep)[-3]
        for ei, ep in enumerate(j.get("episodes") or []):
            eid = ep.get("episode_id") or ei
            for pi in range(len(ep.get("pair_changes") or [])):
                claude_frame.append(f"{ws}|{eid}|{pi}")

    cases = []

    def add(stratum, sub, engine, pair_key, paper_id, focus=None, frame_size=None, note=None):
        cases.append({"case_id": None, "stratum": stratum, "sub_stratum": sub,
                      "engine": engine, "pair_key": pair_key, "paper_id": paper_id,
                      "focus": focus or {}, "frame_size": frame_size, "sampling_note": note})

    # ---------------- S1 representative, per engine, equal probability ----------------
    s, n = take(rng, gpt_frame, 40)
    pid = dict(zip(gp_prim.pair_uid, gp_prim.paper_id))
    for k in s:
        add("S1_representative", "gpt_primary", "gpt", k, pid[k], frame_size=n,
            note="equal-probability SRS of GPT primary pairs; self-weighting")
    s, n = take(rng, claude_frame, 40)
    for k in s:
        add("S1_representative", "claude_fresh_primary", "claude", k, k.split("|")[0],
            frame_size=n, note="equal-probability SRS of Claude fresh primary pairs; self-weighting")
    # paper_id for claude keys is the workspace; fix below from submissions index
    ws2doc = {}
    for doc in sorted(claude_all):
        for p in subs[doc]:
            ws2doc.setdefault((p.split(os.sep)[-3], doc), True)
    key2doc = {}
    for doc in sorted(claude_all):
        p = C.claude_primary_path(subs[doc]); j = C.load_claude_submission(p)
        if j is None:
            continue
        ws = p.split(os.sep)[-3]
        for ei, ep in enumerate(j.get("episodes") or []):
            eid = ep.get("episode_id") or ei
            for pi in range(len(ep.get("pair_changes") or [])):
                key2doc[f"{ws}|{eid}|{pi}"] = doc
    for c in cases:
        if c["engine"] == "claude" and c["pair_key"] in key2doc:
            c["paper_id"] = key2doc[c["pair_key"]]

    # ---------------- S2a unlocatable change_quote ----------------
    absent = {e: [s for s in spans if s["engine"] == e and s["field"] == "change_quote"
                  and s["verdict"] == "ABSENT"] for e in ("gpt", "claude")}
    s2a = {}
    for e in ("gpt", "claude"):
        picks, n = take(rng, [s["pair_key"] for s in absent[e]], 12)
        byk = {s["pair_key"]: s for s in absent[e]}
        s2a[e] = picks
        for k in picks:
            add("S2_reasoning_disagreement", "unlocatable_change_quote", e, k,
                byk[k]["paper_id"], focus={"field": "change_quote", "matcher_verdict": "ABSENT"},
                frame_size=n, note="drawn from change_quote spans the validated matcher calls ABSENT")

    # ---------------- S2b matched located controls ----------------
    by_pp = defaultdict(list)
    for s_ in spans:
        if s_["present"]:
            by_pp[(s_["engine"], s_["paper_id"])].append(s_)
    for e in ("gpt", "claude"):
        paper_of = {s_["pair_key"]: s_["paper_id"] for s_ in absent[e]}
        done = 0
        for k in s2a[e]:
            if done >= 5:
                break
            cand = [x for x in by_pp[(e, paper_of[k])] if x["pair_key"] != k]
            if not cand:
                continue
            pick = rng.choice(sorted(cand, key=lambda z: (z["pair_key"], z["field"])))
            add("S2_reasoning_disagreement", "located_quote_control", e, pick["pair_key"],
                pick["paper_id"], focus={"field": pick["field"], "matcher_verdict": pick["verdict"],
                                         "matched_to_absent_case": k},
                frame_size=None,
                note="CONTROL: a span the matcher located, same paper and engine as a paired S2a case")
            done += 1

    # ---------------- S2c reasoning-availability disagreements ----------------
    for comp in ("objective", "hypothesis", "strategy"):
        for cell, e in (("gpt_only", "gpt"), ("claude_only", "claude")):
            fr = diag[f"{comp}__{cell}"]
            picks, n = take(rng, list(range(len(fr))), 1)
            for i in picks:
                rec = fr[i]
                keys = rec["gpt_pair_keys"] if e == "gpt" else rec["claude_pair_keys"]
                if not keys:
                    continue
                add("S2_reasoning_disagreement", f"{comp}_{cell}", e, sorted(keys)[0],
                    rec["paper_id"], focus={"component": comp, "cell": cell}, frame_size=n,
                    note=f"shared structural pair where only this engine recorded a {comp}")

    # ---------------- S2d paired-hypothesis SEMANTIC agreement ----------------
    # The BOTH cell is the only population where "do the two engines say the same thing?" is
    # defined. W3's 0.517 is a PRESENCE Jaccard (COMPONENTS["hypothesis"] = bool(hypothesis_text));
    # the texts were never compared. This is an unenriched random draw from that cell, so it
    # carries a sampling weight (n/1611) rather than being an enriched diagnostic.
    fr = diag["hypothesis__both"]
    picks, n = take(rng, list(range(len(fr))), 20)
    for i in picks:
        rec = fr[i]
        if not (rec["gpt_pair_keys"] and rec["claude_pair_keys"]):
            continue
        cases.append({"case_id": None, "stratum": "S2_reasoning_disagreement",
                      "sub_stratum": "paired_hypothesis_semantic", "engine": "both",
                      "pair_key": None,
                      "gpt_pair_key": sorted(rec["gpt_pair_keys"])[0],
                      "claude_pair_key": sorted(rec["claude_pair_keys"])[0],
                      "paper_id": rec["paper_id"],
                      "focus": {"identity": rec["identity"], "component": "hypothesis"},
                      "frame_size": n,
                      "sampling_note": ("equal-probability draw from the 1,611 shared directed pairs "
                                        "on which BOTH engines recorded a hypothesis; weight = frame/n")})

    # ---------------- S3 engine-exclusive + parent disagreements ----------------
    for cell, e in (("engine_exclusive_gpt", "gpt"), ("engine_exclusive_claude", "claude")):
        fr = diag[cell]
        picks, n = take(rng, list(range(len(fr))), 10)
        for i in picks:
            rec = fr[i]
            keys = rec.get("gpt_pair_keys") or rec.get("claude_pair_keys")
            add("S3_exclusive_and_parent", cell, e, sorted(keys)[0], rec["paper_id"],
                focus={"identity": rec["identity"]}, frame_size=n,
                note="structural pair identity recorded by this engine only, on a shared paper")
    fr = diag["parent_disjoint"]
    picks, n = take(rng, list(range(len(fr))), 10)
    for i in picks:
        rec = fr[i]
        for e, keys in (("gpt", rec["gpt_pair_keys"]), ("claude", rec["claude_pair_keys"])):
            if keys:
                add("S3_exclusive_and_parent", "parent_disjoint", e, sorted(keys)[0],
                    rec["paper_id"],
                    focus={"product": rec["product"], "this_engine_parents":
                           rec["gpt_parents"] if e == "gpt" else rec["claude_parents"]},
                    frame_size=n,
                    note=("same product, disjoint parent sets; BOTH engines' records are drawn as "
                          "separate independently-read cases so the head-to-head is paired"))

    # ---------------- S4 mechanism + author_stated ----------------
    prior = set()
    try:
        ms = json.load(open(os.path.join(OUT, "shared300_mechanism_sample.json")))
        for r in (ms if isinstance(ms, list) else ms.get("sample") or ms.get("cases") or []):
            if isinstance(r, dict):
                prior.add(str(r.get("pair_key") or r.get("pair_uid")))
    except Exception:
        pass
    for comp, alloc in (("mechanism", {"claude_only": 11, "gpt_only": 4}),
                        ("author_stated", {"claude_only": 10, "gpt_only": 5})):
        for cell, k_n in alloc.items():
            e = "claude" if cell == "claude_only" else "gpt"
            fr = [r for r in diag[f"{comp}__{cell}"]
                  if not (set(r["gpt_pair_keys"] + r["claude_pair_keys"]) & prior)]
            picks, n = take(rng, list(range(len(fr))), k_n)
            for i in picks:
                rec = fr[i]
                keys = rec["gpt_pair_keys"] if e == "gpt" else rec["claude_pair_keys"]
                if not keys:
                    continue
                add("S4_mechanism_and_attribution", f"{comp}_{cell}", e, sorted(keys)[0],
                    rec["paper_id"], focus={"component": comp, "cell": cell},
                    frame_size=len(diag[f"{comp}__{cell}"]),
                    note=("shared structural pair annotated by this engine only; the 19 cases "
                          "hand-read in shared300_mechanism_sample.json are excluded"))

    # ---------------- S5 protein / measurement discrepancies (GPT corpus only) ----------------
    mv = pd.read_parquet(os.path.join(OUT, "measurement_validation.parquet"))
    ta = pd.read_parquet(os.path.join(OUT, "target_attribution.parquet"))
    s5 = [("substantive_disagreement", mv[mv.agreement_class == "substantive_disagreement"], 10, mv),
          ("unit_scale_discrepancy", mv[mv.agreement_class == "unit_scale_discrepancy"], 8, mv),
          ("conflicting_attribution", ta[ta.attribution_class == "conflicting"], 6, ta),
          ("conflicts_with_cofold_input", ta[ta.conflicts_with_cofold_input.astype(str).isin(["True", "1", "true"])], 6, ta)]
    for name, df, k_n, _src in s5:
        rows = df.to_dict("records")
        picks, n = take(rng, list(range(len(rows))), k_n)
        for i in picks:
            r = rows[i]
            add("S5_protein_measurement", name, "gpt", r["pair_uid"], r["paper_id"],
                focus={"outcome_uid": r.get("outcome_uid"), "class": name,
                       "our_endpoint": r.get("our_endpoint"), "our_units": r.get("our_units"),
                       "chembl": {k: r.get(k) for k in
                                  ("chembl_standard_type", "chembl_standard_value",
                                   "chembl_standard_units", "chembl_target", "assigned_target",
                                   "attribution_class", "cofold_targets") if k in r}},
                frame_size=n,
                note="W2 flag; the GPT corpus is the only one W2 resolved, so S5 yields no Claude estimate")

    # ---------------- finalise ----------------
    rng2 = random.Random(SEED + 1)
    rng2.shuffle(cases)
    for i, c in enumerate(cases, 1):
        c["case_id"] = f"W4-{i:04d}"
    by_s = defaultdict(int)
    for c in cases:
        by_s[(c["stratum"], c["sub_stratum"], c["engine"])] += 1
    json.dump({"seed": SEED, "n_cases": len(cases),
               "by_stratum": {f"{a}|{b}|{c}": v for (a, b, c), v in sorted(by_s.items())},
               "DO_NOT_SHIP": "carries engine identity and stratum; never goes into a reader packet",
               "cases": cases}, open(os.path.join(OUT, "w4_sample.json"), "w"), indent=1)
    print(json.dumps({"n": len(cases),
                      "per_stratum": {k: sum(v for (a, b, e), v in by_s.items() if a == k)
                                      for k in sorted({a for a, _, _ in by_s})},
                      "per_engine": {e: sum(v for (_, _, ee), v in by_s.items() if ee == e)
                                     for e in ("gpt", "claude")}}, indent=1))
    for k, v in sorted(by_s.items()):
        print(" ", "|".join(k), v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
