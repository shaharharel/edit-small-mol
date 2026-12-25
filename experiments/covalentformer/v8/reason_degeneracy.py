#!/usr/bin/env python3
"""How much of a v8 SFT corpus is the SAME rationale written again -- and how much of it asks for
DIFFERENT answers to the SAME question?

READ MODE 4 FIRST. The duplicate-rationale question is the one that gets asked, and on v8 it comes
back clean (10.7% of rows repeat a sentence, 0.84% are true (prompt, reason) duplicates). That
answer is also nearly irrelevant to why a run plateaus, because the damaging degeneracy on this
corpus runs the other way: 84.5% of rows share their PROMPT with another row, and a shared prompt
carries ~5.6 DIFFERENT rationales and ~5.6 different analogues. Capping duplicates cannot touch
that, and an earlier reading of this corpus ("v8 needs no cap, degenerate rows are 0.8%") was
measuring only mode 1 and therefore understated the problem by two orders of magnitude.

WHY THIS IS NOT ONE NUMBER. "Duplicate reasons" hides four different failure modes and only the
first is visible to the trainer as repetition:

  1. SAME SENTENCE, SAME INPUT LIGAND -- a (prompt, reason) duplicate. The network sees an
     identical (x, y) twice. This is what --max-per-prompt-reason caps.
  2. SAME SENTENCE, DIFFERENT INPUTS -- one rationale spread over a series. The target is
     repeated but the conditioning differs, so it teaches "this sentence fits k molecules".
     This is what cap_inputs_per_rationale.py caps, and it is the axis that mattered in v6,
     where the best R arm was the capped one.
  3. SAME SENTENCE, DIFFERENT PAPERS -- a template. The labeller (or the brief) produced prose
     generic enough to fit unrelated chemistry; nothing legitimate reuses a prospective design
     reason across documents, so this count is a contract-quality reading, not a training knob.
  4. SAME PROMPT, DIFFERENT ANSWERS -- fan-out, the one that sets the loss floor. A congeneric
     series gives one parent ligand many analogues, so identical conditioning (target, input
     ligand, pocket table) appears with k different targets. Cross-entropy cannot fall below the
     conditional entropy of those k answers, and once it is reached the only way left to lower
     TRAIN loss is to memorise which answer belongs to which row, which cannot transfer to a
     held-out paper. The reported `entropy_floor_nats` is the mean of log(k) over rows: an upper
     bound on what fan-out alone can cost, reached only if the k answers were equiprobable and
     mutually exclusive, which for paraphrases of one series intent they are not.

It also reports near-duplicates after normalisation (case, whitespace, digits, punctuation),
because v8's reasons localise edits by ring position -- "the 4-position" vs "the 6-position" are
two sentences by exact match and one template by content, and the exact count alone would call
such a corpus clean.

Usage:  python3 reason_degeneracy.py CORPUS_DIR [CORPUS_DIR ...] [--json OUT]
        (CORPUS_DIR holds sft_pocket.jsonl, as build_pocketpair_literature.py writes it)
"""
import argparse
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

PUNCT = re.compile(r"[^a-z0-9 ]+")
DIGIT = re.compile(r"\d+")
SPACE = re.compile(r"\s+")


def norm(s):
    """Fold case, punctuation, runs of whitespace and every integer to one token.

    Digits go because v8's whole gain over v6 is positional localisation, so the digits are the
    part most likely to differ between two otherwise identical sentences; keeping them would
    report a templated corpus as a diverse one.
    """
    return SPACE.sub(" ", DIGIT.sub("#", PUNCT.sub(" ", s.lower()))).strip()


def pct(n, d):
    return 0.0 if not d else round(100.0 * n / d, 2)


def groups_stat(counts):
    """counts: Counter of group -> rows. Returns rows-in-a-shared-group and the size spread."""
    sizes = sorted(counts.values())
    shared = sum(v for v in sizes if v > 1)
    return {
        "groups": len(sizes),
        "rows_in_shared_group": shared,
        "max_group": sizes[-1] if sizes else 0,
        "p99_group": sizes[int(0.99 * (len(sizes) - 1))] if sizes else 0,
        "median_group": sizes[len(sizes) // 2] if sizes else 0,
        "mean_group": round(sum(sizes) / len(sizes), 3) if sizes else 0,
    }


def fanout(rows):
    """Mode 4: one prompt, k answers. Reported per split, because a floor the TRAIN side cannot
    cross is a different statement from one the VAL side cannot cross, and only the second limits
    how low the number we actually watch can go."""
    pr = Counter(r.get("prompt", "") for r in rows)
    by = defaultdict(list)
    for r in rows:
        by[r.get("prompt", "")].append(r)
    sizes = sorted(pr.values())
    multi = [v for v in by.values() if len(v) > 1]
    n = len(rows) or 1
    return {
        "rows": len(rows),
        "distinct_prompts": len(pr),
        "pct_rows_with_fanout": pct(sum(v for v in sizes if v > 1), n),
        "mean_fanout": round(sum(sizes) / len(pr), 3) if pr else 0,
        "max_fanout": sizes[-1] if sizes else 0,
        "p90_fanout": sizes[int(0.90 * (len(sizes) - 1))] if sizes else 0,
        "p99_fanout": sizes[int(0.99 * (len(sizes) - 1))] if sizes else 0,
        "mean_distinct_reasons_per_shared_prompt":
            round(sum(len({x.get("sentence") for x in v}) for v in multi) / len(multi), 3)
            if multi else 0,
        "mean_distinct_analogues_per_shared_prompt":
            round(sum(len({x.get("analogue_smiles") for x in v}) for v in multi) / len(multi), 3)
            if multi else 0,
        # mean log k: the upper bound fan-out alone can put under the loss, in nats per ROW.
        # Divide by the label-token count to compare it against a per-token eval loss.
        "entropy_floor_nats": round(sum(v * math.log(v) for v in sizes) / n, 4),
        "prompts_spanning_multiple_papers":
            sum(1 for v in by.values() if len({x.get("doc_id") for x in v}) > 1),
    }


def analyse(path, val_docs=frozenset()):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    n = len(rows)

    exact = Counter()          # sentence -> rows
    normed = Counter()         # normalised sentence -> rows
    prompt_reason = Counter()  # (prompt, sentence) -> rows   [mode 1]
    inputs_per = defaultdict(set)   # sentence -> distinct input ligands   [mode 2]
    docs_per = defaultdict(set)     # sentence -> distinct papers          [mode 3]
    docs_per_norm = defaultdict(set)
    analogues_per = defaultdict(set)

    for r in rows:
        s = r.get("sentence") or ""
        ns = norm(s)
        exact[s] += 1
        normed[ns] += 1
        prompt_reason[(r.get("prompt", ""), s)] += 1
        inputs_per[s].add(r.get("input_smiles"))
        analogues_per[s].add(r.get("analogue_smiles"))
        docs_per[s].add(r.get("doc_id"))
        docs_per_norm[ns].add(r.get("doc_id"))

    cross_doc_rows = sum(c for s, c in exact.items() if len(docs_per[s]) > 1)
    cross_doc_norm_rows = sum(c for s, c in normed.items() if len(docs_per_norm[s]) > 1)
    # A rationale on several inputs INSIDE one paper is the legitimate series case; the same
    # sentence on several inputs is only degenerate to the trainer when the prompt repeats too.
    multi_input = {s: len(v) for s, v in inputs_per.items() if len(v) > 1}

    out = {
        "corpus": path,
        "rows": n,
        "docs": len({r.get("doc_id") for r in rows}),
        "distinct_reason_exact": len(exact),
        "distinct_reason_normalised": len(normed),
        "rows_whose_reason_repeats_exact": sum(c for c in exact.values() if c > 1),
        "rows_whose_reason_repeats_normalised": sum(c for c in normed.values() if c > 1),
        "pct_rows_reason_repeats_exact": pct(sum(c for c in exact.values() if c > 1), n),
        "pct_rows_reason_repeats_normalised": pct(sum(c for c in normed.values() if c > 1), n),
        "mode1_prompt_reason_duplicate": groups_stat(prompt_reason),
        "mode2_reason_exact": groups_stat(exact),
        "mode2_reason_normalised": groups_stat(normed),
        "mode2_rationales_on_multiple_inputs": len(multi_input),
        "mode2_max_inputs_per_rationale": max(multi_input.values()) if multi_input else 1,
        "mode3_rows_whose_reason_crosses_papers_exact": cross_doc_rows,
        "mode3_pct_rows_cross_paper_exact": pct(cross_doc_rows, n),
        "mode3_rows_whose_reason_crosses_papers_normalised": cross_doc_norm_rows,
        "mode3_pct_rows_cross_paper_normalised": pct(cross_doc_norm_rows, n),
        "mode4_fanout_all": fanout(rows),
        "mode4_fanout_train": fanout([r for r in rows if r.get("doc_id") not in val_docs]),
        "mode4_fanout_val": fanout([r for r in rows if r.get("doc_id") in val_docs]),
        "top_repeated": [
            {"rows": c, "inputs": len(inputs_per[s]), "docs": len(docs_per[s]),
             "sentence": s[:220]}
            for s, c in exact.most_common(8)
        ],
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--json", default="")
    ap.add_argument("--val-docs", default="",
                    help="file of held-out doc_ids, one per line, as train_sft.py splits on. "
                         "Given, the fan-out is also reported per split: the VAL figure is the "
                         "one that bounds the number the run is watched on.")
    a = ap.parse_args()
    vd = frozenset(x.strip() for x in open(a.val_docs) if x.strip()) if a.val_docs else frozenset()
    res = []
    for d in a.dirs:
        p = d if d.endswith(".jsonl") else os.path.join(d, "sft_pocket.jsonl")
        if not os.path.exists(p):
            print("missing: %s" % p, file=sys.stderr)
            continue
        r = analyse(p, vd)
        res.append(r)
        print("=== %s ===" % p)
        print("rows %d over %d papers | distinct reasons %d exact, %d normalised"
              % (r["rows"], r["docs"], r["distinct_reason_exact"],
                 r["distinct_reason_normalised"]))
        print("rows whose reason repeats: %.2f%% exact, %.2f%% normalised"
              % (r["pct_rows_reason_repeats_exact"],
                 r["pct_rows_reason_repeats_normalised"]))
        m1 = r["mode1_prompt_reason_duplicate"]
        print("mode 1 (prompt,reason) duplicates: %d rows (%.2f%%), largest group %d"
              % (m1["rows_in_shared_group"], pct(m1["rows_in_shared_group"], r["rows"]),
                 m1["max_group"]))
        print("mode 2 one rationale over many inputs: %d rationales, max %d inputs"
              % (r["mode2_rationales_on_multiple_inputs"],
                 r["mode2_max_inputs_per_rationale"]))
        print("mode 3 reason reused across PAPERS: %.2f%% exact, %.2f%% normalised"
              % (r["mode3_pct_rows_cross_paper_exact"],
                 r["mode3_pct_rows_cross_paper_normalised"]))
        for lbl in ("all", "train", "val"):
            f = r["mode4_fanout_%s" % lbl]
            if not f["rows"]:
                continue
            print("mode 4 FAN-OUT %-5s rows=%5d prompts=%5d | %.1f%% of rows share a prompt | "
                  "mean k %.2f (p90 %d, max %d) | %.2f reasons and %.2f analogues per shared "
                  "prompt | entropy floor %.3f nats/row"
                  % (lbl, f["rows"], f["distinct_prompts"], f["pct_rows_with_fanout"],
                     f["mean_fanout"], f["p90_fanout"], f["max_fanout"],
                     f["mean_distinct_reasons_per_shared_prompt"],
                     f["mean_distinct_analogues_per_shared_prompt"], f["entropy_floor_nats"]))
        print("top repeats:")
        for t in r["top_repeated"]:
            print("  %3d rows / %2d inputs / %2d docs | %s"
                  % (t["rows"], t["inputs"], t["docs"], t["sentence"]))
        print()
    if a.json:
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        json.dump(res, open(a.json, "w"), indent=2)
        print("wrote %s" % a.json)


if __name__ == "__main__":
    main()
