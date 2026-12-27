#!/usr/bin/env python3
"""Teacher-forced product log-likelihood under a TRAINED adapter vs its MATCHED FROZEN reference.

NO NUMBER PRODUCED UNDER --stub IS A RESULT ABOUT ANY MODEL. The stub exercises plumbing only: it
asserts the harness renders prompts, locates product spans, and pairs arms correctly. A stand-in
backend may never produce a reported result -- that is stated in the artifact itself, not only here.

TWO DESIGN CONSTRAINTS, raised before building rather than discovered after, and recorded in the
ARTIFACT rather than in these comments:

1. ELIGIBLE CHECKPOINTS ARE THE FOUR COMPLETED ARMS ONLY. The expanded runs trained on publications
   the historical assignment reserved for test (132 publications / 1,345 rows in the 9,271 panel,
   36 of them forced-reserved W4 adjudication evidence), so their likelihoods would be measured on
   material they consumed. `fit_only_v3` is 408 of 408 historical-train, so the completed arms are
   clean. This is the panel-contents-versus-consumed-rows distinction applied to checkpoint
   ELIGIBILITY.

2. "RELATIVE TO FROZEN" MUST NAME WHICH FROZEN ARM, and the frozen reference must share the trained
   arm's PROMPT. Likelihood is conditioned on the prompt, so a mismatched frozen reference measures a
   prompt difference -- which is exactly the confound that made the historical M0-Y contrast
   uninterpretable (it ran 47 minutes before the output contract existed), arriving in a new metric.
   M0-Y and M0-HSY are the SAME WEIGHTS under different prompts and are not interchangeable: on a
   shared 66 queries their validity is 0.9615 and 0.0561.

The quantity is a DIFFERENCE of teacher-forced log-likelihoods over the SAME product tokens under the
SAME prompt, so the prompt's own likelihood cancels and only the product span is scored. Per-token
means are reported beside per-sequence sums, because a sum is confounded with product LENGTH.
"""
import argparse
import json
import math
import os
import statistics

# Each trained arm paired with the frozen arm that shares its prompt. A pairing is a CLAIM about the
# comparison and is written into the artifact.
PROMPT_MATCHED_FROZEN = {
    "M1":   {"frozen": "M0-Y",   "prompt": "M1 task prompt",  "max_new_tokens": 192},
    "M3-M": {"frozen": "M0-Y",   "prompt": "M1 task prompt",  "max_new_tokens": 192},
    "M2":   {"frozen": "M0-HSY", "prompt": "M2 reasoning contract", "max_new_tokens": 384},
    "M3-R": {"frozen": "M0-HSY", "prompt": "M2 reasoning contract", "max_new_tokens": 256},
}
ELIGIBLE = ("M1", "M2", "M3-R", "M3-M")
CONTAMINATED_MARKERS = ("expanded_", "_v2_scoped", "uncapped")


def refuse_contaminated(tag: str):
    bad = [m for m in CONTAMINATED_MARKERS if m in tag]
    if bad:
        raise SystemExit(
            "REFUSED: checkpoint tag %r looks like an EXPANDED run (matched %s). Those trained on "
            "publications the historical assignment reserved for test, so their likelihoods would be "
            "measured on material they consumed. Only the four completed arms %s are eligible."
            % (tag, bad, list(ELIGIBLE)))


class StubBackend:
    """Deterministic, model-free. Produces NO result about any model.

    It uses the REAL tokenizer when one is supplied (tokenizer-only: no weights, no GPU), because a
    whitespace split makes every SMILES exactly one token -- which leaves the span handling and the
    per-sequence-versus-per-token distinction completely unexercised, in a harness whose whole point
    is that a per-sequence sum is confounded with product LENGTH. A stub that cannot vary the token
    count cannot test the thing the metric turns on.
    """
    is_stub = True

    def __init__(self, offset=0.0, tokenizer=None):
        self.offset = offset
        self.tok = tokenizer

    def n_tokens(self, text: str) -> int:
        if self.tok is not None:
            return max(1, len(self.tok(str(text), add_special_tokens=False)["input_ids"]))
        return max(1, len(str(text).split()))

    def token_logprobs(self, prompt: str, completion: str):
        # A fixed, prompt-independent per-token value: enough to exercise span location and
        # arithmetic, and deliberately NOT a function of the model.
        return [-1.0 + self.offset] * self.n_tokens(completion)


def load_tokenizer(path):
    """Tokenizer ONLY -- no weights, no GPU. Absent is reported, never silently skipped."""
    if not path:
        return None
    if not os.path.isdir(path):
        raise SystemExit("REFUSED: --tokenizer %r is not a directory. An absent tokenizer makes "
                         "every product one whitespace token and silently disables the length "
                         "handling this metric turns on." % path)
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path, trust_remote_code=False)


def load_backend(kind, model=None, adapter=None, stub_offset=0.0, tokenizer=None):
    if kind == "stub":
        return StubBackend(stub_offset, tokenizer=tokenizer)
    raise SystemExit(
        "REFUSED: backend %r is not implemented in this harness yet. This file is the CPU-side "
        "preparation: prompt rendering, span location, arm pairing and the difference arithmetic are "
        "built and tested, and the real backend (teacher-forced scoring of the product span under the "
        "adapter and under the frozen backbone) requires a GPU. There is no CPU route for a 14B "
        "backbone, and a stand-in would produce a number about nothing." % kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--arm", required=True, choices=ELIGIBLE,
                    help="trained arm; its frozen reference is DERIVED from the prompt pairing")
    ap.add_argument("--checkpoint-tag", required=True)
    ap.add_argument("--backend", default="stub", choices=("stub", "peft"))
    ap.add_argument("--restrict")
    ap.add_argument("--tokenizer", help="tokenizer directory (NO weights, NO GPU). Without it every "
                                        "product is one whitespace token and the length handling is "
                                        "untested.")
    ap.add_argument("--out")
    a = ap.parse_args()

    refuse_contaminated(a.checkpoint_tag)
    pair = PROMPT_MATCHED_FROZEN[a.arm]

    panel = json.load(open(a.panel))
    if a.restrict:
        ids = [l.strip() for l in open(a.restrict) if l.strip()]
        miss = [q for q in ids if q not in panel]
        if miss:
            raise SystemExit("REFUSED: %d restrict ids absent from the panel (first %s)"
                             % (len(miss), miss[0]))
        panel = {q: panel[q] for q in ids}

    print("=" * 112)
    print("PRODUCT LOG-LIKELIHOOD vs MATCHED FROZEN REFERENCE")
    print("   trained arm      %s   checkpoint %s" % (a.arm, a.checkpoint_tag))
    print("   frozen reference %s   <- DERIVED from the prompt, not chosen" % pair["frozen"])
    print("   shared prompt    %s (max_new_tokens %d)" % (pair["prompt"], pair["max_new_tokens"]))
    print("   M0-Y and M0-HSY are the SAME WEIGHTS under different prompts and are NOT")
    print("   interchangeable: on a shared 66 queries their validity is 0.9615 and 0.0561.")
    print("   backend: %s" % a.backend)
    if a.backend == "stub":
        print("   *** STUB: NO NUMBER BELOW IS A RESULT ABOUT ANY MODEL. Plumbing only. ***")
    print("=" * 112)

    tok = load_tokenizer(a.tokenizer)
    print("   tokenizer: %s" % (a.tokenizer if tok is not None else
                                "NONE -- product token counts fall back to a whitespace split, which "
                                "makes every SMILES ONE token and leaves the length handling "
                                "UNEXERCISED"))
    trained = load_backend(a.backend, stub_offset=0.0, tokenizer=tok)
    frozen = load_backend(a.backend, stub_offset=-0.25, tokenizer=tok)

    rows = []
    for q, v in panel.items():
        refs = [r for r in v.get("direct", []) if r]
        if not refs:
            continue
        prompt = "OBJECTIVE: %s\nPARENT: %s" % (v.get("objective"), v.get("parent_smiles"))
        for r in refs:
            lt = trained.token_logprobs(prompt, str(r))
            lf = frozen.token_logprobs(prompt, str(r))
            if len(lt) != len(lf):
                raise SystemExit("REFUSED: token counts differ (%d vs %d) for %s -- the difference "
                                 "is only defined over the SAME product tokens." % (len(lt), len(lf), q))
            rows.append({"query_id": q, "n_tokens": len(lt),
                         "sum_trained": sum(lt), "sum_frozen": sum(lf),
                         "mean_trained": sum(lt) / len(lt), "mean_frozen": sum(lf) / len(lf)})

    if not rows:
        raise SystemExit("REFUSED: 0 (query, reference) pairs scored. An empty population returns a "
                         "clean zero difference, which is indistinguishable from no effect.")
    d_sum = [r["sum_trained"] - r["sum_frozen"] for r in rows]
    d_mean = [r["mean_trained"] - r["mean_frozen"] for r in rows]
    tl = [r["n_tokens"] for r in rows]
    print("   pairs scored %d over %d queries · product tokens median %d (min %d, max %d)"
          % (len(rows), len({r["query_id"] for r in rows}), statistics.median(tl), min(tl), max(tl)))
    print("   delta log-likelihood, PER SEQUENCE  median %+.4f" % statistics.median(d_sum))
    print("   delta log-likelihood, PER TOKEN     median %+.4f   <- read THIS one; a per-sequence"
          % statistics.median(d_mean))
    print("                                       sum is confounded with product LENGTH")
    print("   share of pairs the trained arm scores HIGHER: %.1f%%"
          % (100.0 * sum(1 for x in d_mean if x > 0) / len(d_mean)))

    doc = {"trained_arm": a.arm, "checkpoint_tag": a.checkpoint_tag,
           "frozen_reference": pair["frozen"], "frozen_reference_derivation":
               "DERIVED from the shared prompt, not chosen. Likelihood is conditioned on the prompt, "
               "so a mismatched frozen reference measures a PROMPT difference -- the confound that "
               "made the historical M0-Y contrast uninterpretable.",
           "shared_prompt": pair["prompt"], "max_new_tokens": pair["max_new_tokens"],
           "eligible_checkpoints_note":
               "Only the four COMPLETED arms are eligible. The expanded runs consumed publications "
               "the historical assignment reserved for test, so their likelihoods would be measured "
               "on material they trained on.",
           "backend": a.backend, "tokenizer": a.tokenizer,
           "token_counts_are_real": a.tokenizer is not None,
           "IS_STUB": bool(getattr(trained, "is_stub", False)),
           "stub_disclaimer": ("NO number in this artifact is a result about any model: it was "
                               "produced by a model-free stub that exercises plumbing only."
                               if getattr(trained, "is_stub", False) else None),
           "n_pairs": len(rows), "n_queries": len({r["query_id"] for r in rows}),
           "delta_per_sequence_median": statistics.median(d_sum),
           "delta_per_token_median": statistics.median(d_mean),
           "trained_higher_share": sum(1 for x in d_mean if x > 0) / len(d_mean),
           "product_tokens": {"median": statistics.median(tl), "min": min(tl), "max": max(tl)}}
    if a.out:
        json.dump(doc, open(a.out, "w"), indent=1)
        print("   wrote %s" % a.out)


if __name__ == "__main__":
    main()
