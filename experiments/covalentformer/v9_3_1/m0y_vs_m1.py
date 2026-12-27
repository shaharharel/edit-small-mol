#!/usr/bin/env python3
"""M1 (trained) against M0-Y (frozen matched control) on their exact query intersection.

Schema facts established by ENUMERATION before any classification, because this stream has
three files that each produce a different, well-formed answer:

    predictions.jsonl                     1,600 rows, `smiles` empty on ALL -- a clean zero
    biu-...-shardNN.predictions.jsonl     the named scoreable file; `smiles` ALSO empty,
                                          because M0-Y emitted no tagged product at all
    traces.jsonl                          product_canonical 0/1600, untagged_canonical 1382/1600
    raw_log.jsonl                         per-attempt prompt text + attempt_uid

So the molecules exist ONLY in traces.untagged_canonical, and the two parse policies are not two
strictnesses of one reading -- they are two different FIELDS:

    contract    product_canonical     requires a closed <product> tag
    permissive  untagged_canonical    sole-candidate recovery from an untagged completion

BOTH are applied symmetrically to BOTH arms. An arm that closes its tags scores identically
under the two; an arm that does not, does not -- and that difference is the measurement.

Budget: M0-Y ran K=50, M1 ran K=10, so every comparison uses the K=10 PREFIX of M0-Y.
Truncation in that direction is free; the reverse needs RNG state nobody checkpoints.
"""
import argparse
import collections
import glob
import re
import hashlib
import json
import os
import random

from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

K_PREFIX = 10


def canon(s):
    if not s:
        return None
    m = Chem.MolFromSmiles(str(s))
    return Chem.MolToSmiles(m) if m else None


def load_m0y(root):
    """Returns per-policy streams, the formatting 2x2 counts, prompts, and ceiling saturation."""
    # Enumerate by shard INDEX, never by path. BIU shards arrive in two layouts -- a directory
    # holding traces.jsonl, and a flat <shard>__traces.jsonl -- and for the shards that have both
    # they are BYTE-IDENTICAL DUPLICATES, so globbing paths and reading each one double-counts.
    #
    # The previous version globbed "..._shard*", joined "traces.jsonl" to every match, and
    # `continue`d when that path was absent. Flat-only shards therefore vanished IN SILENCE: with
    # shards 00-04 as directories and 05-06 flat-only, it consumed 5 of 7 and reported n=160 as
    # though it were a complete panel. A missing nested path is indistinguishable from a shard that
    # does not exist, which is why the skip has to be an error rather than a `continue`.
    idx = sorted({m.group(1) for m in
                  (re.search(r"_shard(\d{2})", os.path.basename(x))
                   for x in glob.glob(os.path.join(root, "e2dev_k50_M0-Y_shard*")))
                  if m})
    if not idx:
        raise SystemExit("REFUSED: no M0-Y shards under %s" % root)
    tr, used = [], []
    for i in idx:
        flat = os.path.join(root, "e2dev_k50_M0-Y_shard%s__traces.jsonl" % i)
        nested = os.path.join(root, "e2dev_k50_M0-Y_shard%s" % i, "traces.jsonl")
        f = flat if os.path.exists(flat) else (nested if os.path.exists(nested) else None)
        if f is None:
            raise SystemExit(
                "REFUSED: shard%s is present as a path but carries traces.jsonl in NEITHER layout "
                "(%s, %s). A shard that cannot be read must not be skipped silently." % (i, flat, nested))
        rows = [json.loads(l) for l in open(f) if l.strip()]
        tr += rows
        used.append((i, len(rows), "flat" if f == flat else "nested"))
    print("   M0-Y shards consumed: %d (%s)"
          % (len(used), ", ".join("shard%s:%d/%s" % u for u in used)))
    print("   total trace rows %d over %d shard indices -- counted by INDEX, so the duplicate "
          "directory/flat copies cannot double-count" % (len(tr), len(used)))

    contract = collections.defaultdict(list)
    permissive = collections.defaultdict(list)
    prompts = {}
    cell = collections.Counter()          # (closed_tag, valid_molecule)
    ceiling = collections.defaultdict(lambda: [0, 0])
    for r in sorted(tr, key=lambda x: (x["query_id"], x["attempt_index"])):
        q = r["query_id"]
        pc = canon(r.get("product_canonical"))
        uc = canon(r.get("untagged_canonical"))
        contract[q].append(pc)
        permissive[q].append(uc)
        closed = bool(r.get("product_canonical")) or \
            (r.get("parse_reason") or "").startswith("closed")
        cell[(closed, bool(pc or uc))] += 1
        ceiling[q][1] += 1
        if r.get("hit_token_limit"):
            ceiling[q][0] += 1
        if r.get("prompt") and q not in prompts:
            prompts[q] = r["prompt"]
    # a query is STRUCTURALLY UNSCOREABLE when every attempt hit the ceiling
    saturated = {q for q, (h, n) in ceiling.items() if n and h == n}
    return contract, permissive, prompts, cell, saturated


def load_m1(path):
    contract = collections.defaultdict(list)
    permissive = collections.defaultdict(list)
    prompts = {}
    cell = collections.Counter()
    for r in json.load(open(path))["rows"]:
        q = r["query_id"]
        if r.get("prompt"):
            prompts[q] = r["prompt"]
        for a in r.get("attempts", []):
            pc = canon(a.get("product_canonical") or a.get("product_raw"))
            contract[q].append(pc)
            permissive[q].append(pc)     # M1 closes its tags: the two readings coincide
            closed = (a.get("status") == "ok") or bool(a.get("product_canonical"))
            cell[(closed, bool(pc))] += 1
    return contract, permissive, prompts, cell


def hit(stream, refs, parents, qs, K):
    n = 0
    for q in qs:
        got = {x for x in stream.get(q, [])[:K] if x and x != parents.get(q)}
        if got & refs[q]:
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m0y-root", required=True)
    ap.add_argument("--m1", required=True)
    ap.add_argument("--panel", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()

    panel = json.load(open(a.panel))
    parents = {q: canon(v["parent_smiles"]) for q, v in panel.items()}
    refs = {q: {c for c in (canon(x) for x in v["direct"]) if c} for q, v in panel.items()}
    papers = {q: v["paper_id"] for q, v in panel.items()}

    c0, p0, pr0, cell0, sat = load_m0y(a.m0y_root)
    c1, p1, pr1, cell1 = load_m1(a.m1)

    common = sorted(set(c0) & set(c1) & set(panel))
    if not common:
        raise SystemExit("REFUSED: empty intersection")

    # ---- molecule census FIRST: a zero from an empty stream is not a chemistry result
    mol0c = sum(1 for q in common for x in c0[q][:K_PREFIX] if x)
    mol0p = sum(1 for q in common for x in p0[q][:K_PREFIX] if x)
    mol1c = sum(1 for q in common for x in c1[q][:K_PREFIX] if x)
    print("=" * 96)
    print("M1 (trained) vs M0-Y (frozen matched control) -- intersection n=%d queries" % len(common))
    print("   M0-Y ran K=50; M1 ran K=10. Every cell uses the K=10 PREFIX of M0-Y.")
    print("   RAGGED GRID: K=25/50 for M1 are UNAVAILABLE, a budget never generated.")
    print("=" * 96)
    print("   MOLECULE CENSUS over the K=10 prefix (a zero over no molecules is not chemistry):")
    print("      M0-Y contract    %5d molecules" % mol0c)
    print("      M0-Y permissive  %5d molecules" % mol0p)
    print("      M1   contract    %5d molecules  (M1 closes tags; permissive is identical)" % mol1c)

    # ---- prompt equality, VERIFIED not assumed
    print()
    print("   PROMPT CONTRACT EQUALITY (verified against stored text, not assumed):")
    both = [q for q in common if q in pr0 and q in pr1]
    ident = sum(1 for q in both if pr0[q] == pr1[q])
    print("      queries with BOTH prompts stored   %d of %d" % (len(both), len(common)))
    print("      byte-identical                     %d of %d" % (ident, len(both)))
    if both and ident < len(both):
        q = next(q for q in both if pr0[q] != pr1[q])
        print("      M0-Y len %d sha %s" % (len(pr0[q]), hashlib.sha256(pr0[q].encode()).hexdigest()[:16]))
        print("      M1   len %d sha %s" % (len(pr1[q]), hashlib.sha256(pr1[q].encode()).hexdigest()[:16]))
        print("      -> the prompt axis is NOT held fixed; a difference here is a CONFOUND,")
        print("         and it is the axis that was historically not controlled.")

    # ---- formatting is a 2x2, never two rates
    print()
    print("   FORMATTING 2x2 (a closed tag does NOT imply a valid molecule):")
    print("      %-8s %-14s %-14s" % ("arm", "closed+valid", "closed+NOvalid"))
    for lab, c in (("M0-Y", cell0), ("M1", cell1)):
        print("      %-8s %-14d %-14d   unclosed+valid %d  unclosed+none %d"
              % (lab, c[(True, True)], c[(True, False)], c[(False, True)], c[(False, False)]))

    # ---- structurally unscoreable queries
    sat_c = sorted(set(sat) & set(common))
    print()
    print("   TOKEN-CEILING SATURATION: %d of %d queries hit the limit on 100%% of attempts"
          % (len(sat_c), len(common)))
    print("      Those are structurally unscoreable at this budget, NOT evidence about the model.")

    doc = {"n_common": len(common), "molecules": {"m0y_contract": mol0c,
           "m0y_permissive": mol0p, "m1_contract": mol1c},
           "prompt_identical": ident, "prompt_both_stored": len(both),
           "saturated": len(sat_c), "k": {}}

    for denom_label, qs in (("FULL intersection", common),
                            ("REDUCED (ceiling-saturated removed)",
                             [q for q in common if q not in sat])):
        print()
        print("   %s -- n=%d" % (denom_label, len(qs)))
        print("      %-6s %-16s %-16s %-16s" % ("K", "M1 contract", "M0-Y contract", "M0-Y permissive"))
        for K in (1, 5, 10):
            h1 = hit(c1, refs, parents, qs, K)
            h0c = hit(c0, refs, parents, qs, K)
            h0p = hit(p0, refs, parents, qs, K)
            print("      K=%-4d %-16s %-16s %-16s"
                  % (K, "%d/%d (%.1f%%)" % (h1, len(qs), 100 * h1 / len(qs)),
                     "%d/%d (%.1f%%)" % (h0c, len(qs), 100 * h0c / len(qs)),
                     "%d/%d (%.1f%%)" % (h0p, len(qs), 100 * h0p / len(qs))))
            doc["k"].setdefault(denom_label, {})[K] = {
                "n": len(qs), "m1_contract": h1, "m0y_contract": h0c, "m0y_permissive": h0p}

    # ---- paired, clustered on publication
    print()
    print("   PAIRED, paper-clustered bootstrap (10,000 resamples, unit = publication):")
    random.seed(20261227)
    for pol, s0 in (("contract", c0), ("permissive", p0)):
        for K in (1, 5, 10):
            per = {}
            for q in common:
                g1 = {x for x in c1[q][:K] if x and x != parents.get(q)}
                g0 = {x for x in s0.get(q, [])[:K] if x and x != parents.get(q)}
                per[q] = int(bool(g1 & refs[q])) - int(bool(g0 & refs[q]))
            byp = collections.defaultdict(list)
            for q in common:
                byp[papers[q]].append(q)
            keys = list(byp)
            obs = sum(per.values()) / len(common)
            w = sum(1 for v in per.values() if v > 0)
            l = sum(1 for v in per.values() if v < 0)
            boot = []
            for _ in range(10000):
                s = [q for k in random.choices(keys, k=len(keys)) for q in byp[k]]
                boot.append(sum(per[q] for q in s) / len(s))
            boot.sort()
            lo, hi = boot[250], boot[9750]
            print("      M1 - M0Y %-11s K=%-3d %+.4f [%+.4f, %+.4f]  W/L/T %d/%d/%d  %s"
                  % (pol, K, obs, lo, hi, w, l, len(common) - w - l,
                     "EXCLUDES 0" if (lo > 0 or hi < 0) else "spans 0"))
            doc["k"].setdefault("paired", {})["%s_K%d" % (pol, K)] = {
                "diff": obs, "lo": lo, "hi": hi, "W": w, "L": l}
    if a.out:
        json.dump(doc, open(a.out, "w"), indent=1)
        print("\n   wrote %s" % a.out)


if __name__ == "__main__":
    main()
