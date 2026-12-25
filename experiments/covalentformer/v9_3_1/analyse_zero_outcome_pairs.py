#!/usr/bin/env python3
"""Characterise v9.3 zero-outcome pair rows and hypothesis_role gaps (read-only).

Q1: the 240 v9.3 pair rows that carry no outcomes -- distribution over papers,
    episodes, and overlap with the 682 v9.3-exclusive directed pairs; plus a
    reproducible random sample of 30 for manual paper reading.
Q2: the v9.3 hypothesis-bearing episodes that lack `hypothesis_role`.

Never modifies extraction outputs.
"""
import json, glob, os, random, collections, argparse, sys

ARM_B = "/private/tmp/claude-501/s/859600023788/scratchpad/armB/*/answers/doc_*.json"
R50 = "/private/tmp/claude-501/s/859600023788/scratchpad/results50/*/answers/doc_*.json"


def load_first_reading(pattern):
    """One file per paper: the first reading (lowest extractor dir)."""
    by_paper = {}
    for f in sorted(glob.glob(pattern)):
        if ".meta." in f:
            continue
        pid = os.path.basename(f)[:-5]
        if pid not in by_paper:
            by_paper[pid] = f
    return {p: json.load(open(f)) for p, f in by_paper.items()}, by_paper


def pair_rows(docs):
    rows = []
    for pid, d in docs.items():
        for ei, ep in enumerate(d.get("episodes") or []):
            for pi, pc in enumerate(ep.get("pair_changes") or []):
                rows.append({
                    "paper": pid,
                    "episode_id": ep.get("episode_id") or f"{pid}__ep{ei}",
                    "ep_index": ei,
                    "pair_index": pi,
                    "before": (pc.get("before") or "").strip(),
                    "after": (pc.get("after") or "").strip(),
                    "n_outcomes": len(pc.get("outcomes") or []),
                    "pc": pc,
                    "ep": ep,
                })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--n-sample", type=int, default=30)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    b_docs, b_files = load_first_reading(ARM_B)
    r_docs, _ = load_first_reading(R50)
    b_rows, r_rows = pair_rows(b_docs), pair_rows(r_docs)

    b_keys = {(x["paper"], x["before"], x["after"]) for x in b_rows}
    r_keys = {(x["paper"], x["before"], x["after"]) for x in r_rows}
    shared = b_keys & r_keys
    b_excl = b_keys - r_keys
    r_excl = r_keys - b_keys

    print(f"papers: v9.3={len(b_docs)} v9.3.1={len(r_docs)}")
    print(f"pair ROWS: v9.3={len(b_rows)} v9.3.1={len(r_rows)}")
    print(f"unique directed pairs: v9.3={len(b_keys)} v9.3.1={len(r_keys)} "
          f"shared={len(shared)} v9.3-only={len(b_excl)} v9.3.1-only={len(r_excl)}")

    zb = [x for x in b_rows if x["n_outcomes"] == 0]
    zr = [x for x in r_rows if x["n_outcomes"] == 0]
    print(f"zero-outcome pair rows: v9.3={len(zb)} v9.3.1={len(zr)}")

    # --- distribution over papers / episodes
    per_paper = collections.Counter(x["paper"] for x in zb)
    per_ep = collections.Counter(x["episode_id"] for x in zb)
    tot_per_paper = collections.Counter(x["paper"] for x in b_rows)
    print(f"\n240 spread: {len(per_paper)}/{len(b_docs)} papers, {len(per_ep)} episodes")
    print("top papers (zero / total pair rows in that paper):")
    for p, c in per_paper.most_common(15):
        print(f"  {p:14s} {c:4d} / {tot_per_paper[p]:4d}")
    cum, tot = 0, len(zb)
    for i, (p, c) in enumerate(per_paper.most_common(), 1):
        cum += c
        if i in (1, 3, 5, 10):
            print(f"  top {i:2d} papers = {cum}/{tot} = {100*cum/tot:.1f}%")
    print("episodes with >=5 zero-outcome rows:",
          sum(1 for e, c in per_ep.items() if c >= 5),
          "| max per episode:", max(per_ep.values()))

    # --- do they cluster in the v9.3-exclusive pairs?
    in_excl = sum(1 for x in zb if (x["paper"], x["before"], x["after"]) in b_excl)
    print(f"\nzero-outcome rows whose directed pair is v9.3-EXCLUSIVE: {in_excl}/{len(zb)}"
          f" = {100*in_excl/len(zb):.1f}%")
    base = len(b_excl) / len(b_keys)
    print(f"  baseline (v9.3-exclusive share of all unique v9.3 pairs): {100*base:.1f}%")
    # outcome-bearing rows for contrast
    nz = [x for x in b_rows if x["n_outcomes"] > 0]
    nz_excl = sum(1 for x in nz if (x["paper"], x["before"], x["after"]) in b_excl)
    print(f"  outcome-BEARING rows that are v9.3-exclusive: {nz_excl}/{len(nz)} = {100*nz_excl/len(nz):.1f}%")

    # --- field profile of the zero-outcome rows
    for field in ["pair_evidence", "pair_source", "pair_basis", "intent_pair_link",
                  "relationship_type", "parent_basis", "direction_basis"]:
        c = collections.Counter((x["pc"].get(field) or "<none>") for x in zb)
        print(f"\n{field}: " + ", ".join(f"{k}={v}" for k, v in c.most_common()))
    print("\nambiguous=True:", sum(1 for x in zb if x["pc"].get("ambiguous")))
    print("has note:", sum(1 for x in zb if x["pc"].get("note")))
    dt = collections.Counter((x["ep"].get("decision_type") or "<none>") for x in zb)
    print("episode decision_type:", dict(dt.most_common()))

    # --- reproducible sample of 30
    rng = random.Random(a.seed)
    idx = sorted(range(len(zb)))
    sample = rng.sample(idx, min(a.n_sample, len(zb)))
    sample_rows = [zb[i] for i in sorted(sample)]
    print(f"\n=== SAMPLE of {len(sample_rows)} (seed {a.seed}) ===")
    for x in sample_rows:
        print(f"{x['paper']} | {x['episode_id']} | p{x['pair_index']} | "
              f"{x['before']} -> {x['after']} | ev={x['pc'].get('pair_evidence')} | "
              f"rel={x['pc'].get('relationship_type')} | "
              f"excl={(x['paper'],x['before'],x['after']) in b_excl}")

    if a.out:
        json.dump({
            "sample": [{k: v for k, v in x.items() if k != "ep"} for x in sample_rows],
            "all_zero": [{k: v for k, v in x.items() if k not in ("ep", "pc")} for x in zb],
            "b_exclusive": sorted(["|".join(k) for k in b_excl]),
        }, open(a.out, "w"), indent=1)
        print("wrote", a.out)

    # --- Q2 hypothesis_role
    print("\n=== Q2: hypothesis_role ===")
    hyp, missing = [], []
    for pid, d in b_docs.items():
        for ei, ep in enumerate(d.get("episodes") or []):
            h = ep.get("hypothesis") or {}
            if h.get("text"):
                hyp.append((pid, ep))
                if not ep.get("hypothesis_role") and not h.get("role"):
                    missing.append((pid, ep))
    print(f"v9.3 hypothesis-bearing episodes: {len(hyp)}; lacking hypothesis_role: {len(missing)}")
    present = collections.Counter(
        (ep.get("hypothesis_role") or (ep.get("hypothesis") or {}).get("role") or "<none>")
        for _, ep in hyp)
    print("role values present:", dict(present))
    r_hyp = sum(1 for d in r_docs.values() for ep in (d.get("episodes") or [])
                if ((ep.get("hypothesis") or {}).get("text")))
    r_miss = sum(1 for d in r_docs.values() for ep in (d.get("episodes") or [])
                 if ((ep.get("hypothesis") or {}).get("text"))
                 and not ep.get("hypothesis_role")
                 and not (ep.get("hypothesis") or {}).get("role"))
    print(f"v9.3.1 for contrast: hypothesis-bearing={r_hyp}, lacking role={r_miss}")
    if a.out:
        p2 = a.out.replace(".json", "_hyp.json")
        json.dump([{
            "paper": pid, "episode_id": ep.get("episode_id"),
            "objective": (ep.get("objective") or {}).get("text"),
            "hypothesis": (ep.get("hypothesis") or {}).get("text"),
            "hypothesis_quote": (ep.get("hypothesis") or {}).get("quote"),
            "strategy": (ep.get("strategy") or {}).get("text"),
            "intent_class": ep.get("intent_class"),
            "decision_type": ep.get("decision_type"),
            "basis": ep.get("basis"),
            "n_pairs": len(ep.get("pair_changes") or []),
        } for pid, ep in missing], open(p2, "w"), indent=1)
        print("wrote", p2)


if __name__ == "__main__":
    main()
