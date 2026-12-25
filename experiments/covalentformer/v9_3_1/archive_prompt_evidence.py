"""Archive the EVIDENCE for the prompt configuration: rendered prompts and token ids.

WHY THIS IS AN ARTIFACT AND NOT AN ASSERTION. `QWEN3_DECODING` carried `enable_thinking=False`,
the method notes said non-thinking, the readiness matrix said non-thinking -- and nothing in the
codebase read the flag. The prompt renderer emitted the THINKING-mode string. Every record agreed
with every other record and all of them were wrong, because they were assertions about a
configuration rather than observations of one.

So this script does not assert. It renders what the harness will actually send, tokenizes it with
the model's OWN tokenizer AT THE PINNED REVISION, and writes both the text and the integer token
ids to a file somebody else can diff. A reviewer who does not trust this repository can re-run
the four lines of transformers at the bottom of the output and compare.

WHAT IS ARCHIVED, per model and per arm:
  * the exact prompt string the adapter builds
  * that string's token ids under the pinned tokenizer
  * the tokenizer's own apply_chat_template rendering and ITS token ids
  * whether the two agree, as a computed boolean

Tokenizers are small and download without weights, so this runs on CPU with no GPU and no
checkpoint. It requires the tokenizer files; with HF_HUB_OFFLINE=1 it uses the local cache.

Usage:
    python experiments/covalentformer/v9_3_1/archive_prompt_evidence.py \
        --out data/baselines/prompt_evidence
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))

#: Pinned revisions. These are the revisions recorded in baselines/lm/checkpoints.py; a tokenizer
#: fetched from `main` is a different artifact and would make this evidence about nothing.
PINNED = {
    "qwen3": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "chemdfm_base": ("OpenDFM/ChemDFM-v2.0-14B", "b3b1d2143bb3e307e6b6dae794f6e9b0a83a45ef"),
}

PARENT = "Cc1ccc(C(=O)Nc2ccccc2)cc1"


def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/baselines/prompt_evidence")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    import transformers
    from transformers import AutoTokenizer
    from covalentformer_eval.baselines.lm import adapters as ad
    from covalentformer_eval.baselines.lm import prompts as pr
    from covalentformer_eval.generation.interface import Mode, build_query

    q = build_query(query_id="evidence", parent_smiles=PARENT, mode=Mode.B,
                    goal_text="improve metabolic stability", goal_class="adme")
    model_input = q.as_model_input()

    record = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_rev": _git_rev(),
        "transformers_version": transformers.__version__,
        "python": sys.version.split()[0],
        "query": {"parent_smiles": PARENT, "mode": "B",
                  "goal_text": "improve metabolic stability", "goal_class": "adme"},
        "note": (
            "Rendered prompts and token ids for every (method, prompt arm) the harness can run. "
            "`agrees_with_tokenizer` is COMPUTED by comparing our rendering with the model's own "
            "apply_chat_template at the pinned revision, not declared."
        ),
        "methods": {},
    }

    exit_code = 0
    for key, (repo, rev) in PINNED.items():
        spec = ad.get(key)
        spec.assert_consistent()
        entry = {
            "repo": repo,
            "pinned_revision": rev,
            "method_id": spec.method_id,
            "checkpoint_id": spec.checkpoint.checkpoint_id,
            "prompt_style": spec.prompt.style,
            "prompt_system": spec.prompt.system,
            "prompt_enable_thinking": spec.prompt.enable_thinking,
            "decoding_enable_thinking": spec.decoding.enable_thinking,
            "decoding_fingerprint": spec.decoding.fingerprint(),
            "arms": {},
        }
        try:
            tok = AutoTokenizer.from_pretrained(repo, revision=rev)
        except Exception as exc:                                        # noqa: BLE001
            entry["tokenizer_error"] = f"{type(exc).__name__}: {exc}"
            entry["note"] = ("TOKENIZER UNAVAILABLE: the prompts below are this harness's "
                             "rendering and have NOT been checked against the model's own "
                             "template. That is a gap, recorded rather than papered over.")
            exit_code = 1

        for arm in ad.ARMS:
            armed = ad.arm_spec(spec, arm)
            ours = pr.build_prompt(model_input, armed.prompt)
            rec = {
                "condition_id": arm,
                "ask_for_strategy": armed.prompt.ask_for_strategy,
                "prompt_fingerprint": armed.prompt.fingerprint(),
                "run_fingerprint": armed.run_fingerprint(),
                "our_rendering": ours,
                "our_rendering_repr": repr(ours),
            }
            if "tokenizer_error" not in entry:
                msgs = pr.build_messages(model_input, armed.prompt)
                theirs = tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True,
                    **({"enable_thinking": armed.prompt.enable_thinking}
                       if armed.prompt.enable_thinking is not None else {}))
                ours_ids = tok(ours)["input_ids"]
                theirs_ids = tok(theirs)["input_ids"]
                rec.update({
                    "tokenizer_rendering": theirs,
                    "tokenizer_rendering_repr": repr(theirs),
                    "agrees_with_tokenizer": bool(ours == theirs),
                    "our_token_ids": ours_ids,
                    "tokenizer_token_ids": theirs_ids,
                    "token_ids_agree": bool(ours_ids == theirs_ids),
                    "n_tokens": len(ours_ids),
                })
                if not rec["agrees_with_tokenizer"] or not rec["token_ids_agree"]:
                    exit_code = 1
            entry["arms"][arm] = rec

        # The specific thing that was wrong, re-measured each run rather than remembered.
        if "tokenizer_error" not in entry and spec.prompt.enable_thinking is not None:
            msgs = pr.build_messages(model_input, spec.prompt)
            entry["thinking_mode_contrast"] = {
                "with_thinking_enabled": repr(tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)[-60:]),
                "with_thinking_disabled": repr(tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)[-60:]),
                "empty_think_block": repr(pr.EMPTY_THINK_BLOCK),
                "harness_renders": repr(pr.build_prompt(model_input, spec.prompt)[-60:]),
            }
        record["methods"][key] = entry

    path = os.path.join(a.out, "PROMPT_EVIDENCE.json")
    with open(path, "w") as fh:
        json.dump(record, fh, indent=2)

    for key, e in record["methods"].items():
        if "tokenizer_error" in e:
            print(f"{key:14s} TOKENIZER UNAVAILABLE: {e['tokenizer_error'][:70]}")
            continue
        for arm, r in e["arms"].items():
            print(f"{key:14s} {arm:16s} text={r['agrees_with_tokenizer']!s:5s} "
                  f"ids={r['token_ids_agree']!s:5s} n_tokens={r['n_tokens']:4d} "
                  f"think={e['prompt_enable_thinking']}")
    print(f"\narchived -> {path}  (exit {exit_code})")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
