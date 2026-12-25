#!/usr/bin/env python3
"""W4: where does the reasoning actually live, when the typed field is null?

Reader A01 reported four cases that quote a supported design rationale inside
pair.intent_pair_link_quote or episode.objective.quote while the matching TYPED field is null.
If that is general, a consumer selecting on `hypothesis IS NOT NULL` under-counts episodes --
which means W3's presence metric does not merely fail to check content, it mismeasures presence.

This verifies the four named cases from the records themselves rather than from the reader's
prose, and then measures how often the pattern occurs across the whole drawn sample, so the
data dictionary can state a rate and not an anecdote.

A hypothesis-bearing sentence is detected by the authors' own framing verbs. That screen needs a
CONTROL, because "paper richness" will fire on anything: the control here is that the same screen
is run on episodes where `hypothesis` IS populated. If it fires at a similar rate there, it is
detecting prose style; if it fires far more often on null-hypothesis episodes, it is detecting
misfiling.
"""
from __future__ import annotations
import json, os, re, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
V931 = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, V931)
sys.path.insert(0, os.path.join(V931, "shared300"))
REPO = "/Users/shaharharel/Documents/github/edit-small-mol"
OUT = os.path.join(REPO, "data", "v93_d5k")
import caserecords as R  # noqa: E402

NAMED = ["W4-0145", "W4-0127", "W4-0161", "W4-0088"]
# The authors' own framing of a hypothesis. Deliberately narrow: these are verbs of INTENT or
# EXPECTATION, not of result.
HYP = re.compile(r"\b(it was (?:hypothesi[sz]ed|postulated|reasoned|envisaged|anticipated|"
                 r"expected|speculated)|we (?:hypothesi[sz]ed|reasoned|postulated|envisaged|"
                 r"anticipated|expected|speculated)|was expected to|were expected to|"
                 r"with the (?:aim|expectation|hope) of|in the expectation that|"
                 r"was predicted to|were predicted to|might (?:improve|enhance|increase|reduce))",
                 re.I)


def texts(rec):
    """Every free-text field that could be carrying the rationale, with its path."""
    out = {}
    ep = rec.get("episode") or {}
    for f in ("objective", "hypothesis", "strategy"):
        v = ep.get(f)
        if isinstance(v, dict):
            for k in ("text", "quote"):
                if isinstance(v.get(k), str) and v[k].strip():
                    out[f"episode.{f}.{k}"] = v[k]
    if isinstance(ep.get("episode_note"), str) and ep["episode_note"].strip():
        out["episode.episode_note"] = ep["episode_note"]
    pr = rec.get("pair") or {}
    for f in ("intent_pair_link_quote", "change_quote", "record_note", "pair_evidence"):
        if isinstance(pr.get(f), str) and pr[f].strip():
            out[f"pair.{f}"] = pr[f]
    return out


def typed_null(rec, field):
    v = (rec.get("episode") or {}).get(field)
    if not isinstance(v, dict):
        return True
    return not ((v.get("text") or "").strip() or (v.get("quote") or "").strip())


def main():
    core = json.load(open(os.path.join(OUT, "w4_sample.json")))["cases"]
    sup = json.load(open(os.path.join(OUT, "w4_sample_supplement.json")))["cases"]
    cases = core + sup
    byid = {c["case_id"]: c for c in cases}
    papers = {c["paper_id"] for c in cases}
    print(f"loading records for {len(papers)} papers ...", flush=True)
    recs = {}
    recs.update(R.gpt_records(papers))
    recs.update(R.claude_records(papers))

    def rec_for(c):
        for k in ("pair_key", "gpt_pair_key", "claude_pair_key"):
            if c.get(k) and c[k] in recs:
                return recs[c[k]]
        return None

    print("\n--- the four cases reader A01 named, verified from the records ---")
    named_rows = []
    for cid in NAMED:
        c = byid.get(cid)
        rec = rec_for(c) if c else None
        if rec is None:
            print(f"{cid}: record not resolvable"); continue
        tx = texts(rec)
        hits = {p: t for p, t in tx.items() if HYP.search(t)}
        nullf = [f for f in ("hypothesis", "strategy", "objective") if typed_null(rec, f)]
        print(f"\n{cid}  (paper {c['paper_id']}, engine {c['engine']})")
        print(f"   typed fields NULL      : {nullf}")
        for p, t in hits.items():
            m = HYP.search(t)
            print(f"   rationale found in     : {p}")
            print(f"      framing verb        : {m.group(0)!r}")
            print(f"      text                : {t[:150].strip()}...")
        if hits and nullf:
            named_rows.append({"case_id": cid, "paper_id": c["paper_id"],
                               "engine": c["engine"], "typed_fields_null": nullf,
                               "rationale_carried_in": sorted(hits),
                               "framing_verbs": [HYP.search(t).group(0) for t in hits.values()]})

    # ---- rate across the whole sample, with the control ----
    null_hyp = pop_hyp = null_hit = pop_hit = 0
    where = Counter()
    for c in cases:
        rec = rec_for(c)
        if rec is None:
            continue
        tx = texts(rec)
        other = {p: t for p, t in tx.items() if not p.startswith("episode.hypothesis")}
        hit = {p: t for p, t in other.items() if HYP.search(t)}
        if typed_null(rec, "hypothesis"):
            null_hyp += 1
            if hit:
                null_hit += 1
                for p in hit:
                    where[p] += 1
        else:
            pop_hyp += 1
            if hit:
                pop_hit += 1
    print("\n--- rate across the drawn sample, with the control ---")
    print(f"episodes with hypothesis NULL      : {null_hyp}, of which a hypothesis-framing "
          f"sentence sits in another field: {null_hit}"
          f" ({null_hit/null_hyp:.1%})" if null_hyp else "")
    print(f"episodes with hypothesis POPULATED : {pop_hyp}, of which another field ALSO carries "
          f"one: {pop_hit}" + (f" ({pop_hit/pop_hyp:.1%})" if pop_hyp else ""))
    print("CONTROL: if these two rates are similar the screen is detecting prose style, not "
          "misfiling.")
    print("\nwhere the misfiled rationale sits:")
    for p, n in where.most_common():
        print(f"   {n:4}  {p}")
    json.dump({"named_cases_verified": named_rows,
               "rate": {"hypothesis_null": null_hyp, "null_with_rationale_elsewhere": null_hit,
                        "hypothesis_populated": pop_hyp,
                        "populated_with_rationale_elsewhere": pop_hit},
               "fields_carrying_misfiled_rationale": dict(where)},
              open(os.path.join(OUT, "w4_field_assignment_defect.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
