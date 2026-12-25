"""End-to-end smoke test for a language-model baseline adapter, on CPU.

    conda run -n quris python experiments/covalentformer/run_lm_baseline_smoke.py \
        --method STAND_IN_tiny_random_gpt2 --k 5 --out results/covalentformer_eval/lm_smoke

Runs a real adapter over real queries through a real backend, writes the normalized prediction
JSONL and the manifest, scores them with the evaluation CLI, and prints the accounting. It is the
evidence behind the "end-to-end evaluation smoke test" column of
``src/covalentformer_eval/baselines/READINESS.md``.

WHAT IT PROVES AND WHAT IT DOES NOT. With ``--method STAND_IN_tiny_random_gpt2`` it proves the
chain works: prompt -> generation -> parse -> attempt accounting -> contract -> scoring -> report.
It proves NOTHING about chemistry, because the stand-in is 112k randomly initialised parameters
and its manifest is stamped ``fixture`` for exactly that reason. Pointing it at a real method with
``--method chemdfm_base`` requires that checkpoint to be present and will fail loudly if it is
not; that run has never happened and the matrix says so.

The queries are two synthetic parents written here, NOT corpus rows. A smoke test must not read
the reference corpus: it would put an answer key one import away from a generation path, and the
whole design of this benchmark is that those two things never meet in one process.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from src.covalentformer_eval.baselines import writers as W                     # noqa: E402
from src.covalentformer_eval.baselines.lm import adapters as ad                # noqa: E402
from src.covalentformer_eval.baselines.lm.backends import HFCausalBackend      # noqa: E402
from src.covalentformer_eval.cli import run as cli_run                         # noqa: E402
from src.covalentformer_eval.generation.interface import Mode, build_query     # noqa: E402
from src.covalentformer_eval.molkey import mol_key                             # noqa: E402

#: Synthetic, written here, deliberately not from the corpus. The "reference" product is simply
#: a fluorinated analogue of each parent, so the scoring path has something to hit.
SMOKE_QUERIES = [
    ("smoke_q1", "c1ccc(CC(=O)N)cc1", "c1cc(F)c(CC(=O)N)cc1", "improve metabolic stability"),
    ("smoke_q2", "CC(=O)Nc1ccccc1O", "CC(=O)Nc1ccc(F)cc1O", "improve potency at the primary target"),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default="STAND_IN_tiny_random_gpt2",
                    choices=sorted(ad.REGISTRY))
    ap.add_argument("--k", type=int, default=5, help="scheduled attempts per query")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--condition", default="control")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results/covalentformer_eval/lm_smoke")
    a = ap.parse_args(argv)

    spec = ad.get(a.method)
    ckpt = spec.checkpoint

    # A real checkpoint is loaded with local_files_only, so this script CANNOT start a multi-GB
    # download. Weight acquisition is a separate, approved task; a smoke runner that quietly
    # pulled 29.5 GB because somebody passed the wrong --method is a different kind of accident
    # from a failed test, and it is the kind that fills a disk at 3am.
    source_path = ckpt.local_path or ckpt.staging_path
    if not ckpt.is_stand_in:
        if not source_path or not os.path.exists(source_path):
            print(f"*** {a.method} needs a REAL checkpoint ({ckpt.checkpoint_id}, "
                  f"{ckpt.total_weight_gb} GB) which is NOT present at {source_path}.\n"
                  f"    Fetch it deliberately, as its own task:\n      {ckpt.fetch_command}\n"
                  "    This script will not download weights.", file=sys.stderr)
            return 2
        print(f"*** {a.method} runs a REAL checkpoint from {source_path}. If this succeeds, "
              "update LMMethodSpec.verified_against and READINESS.md in the same commit.",
              file=sys.stderr)

    backend = HFCausalBackend(
        source_path if (not ckpt.is_stand_in) else ckpt.repo_id,
        revision=None if (not ckpt.is_stand_in) else ckpt.revision,
        checkpoint_id=ckpt.checkpoint_id, device=a.device,
        is_stand_in=ckpt.is_stand_in,
        local_files_only=not ckpt.is_stand_in,
    )
    adapter = ad.LanguageModelAdapter(spec, backend)

    queries, qmeta, pair_rows = [], {}, []
    for qid, parent, ref, goal in SMOKE_QUERIES:
        queries.append(build_query(qid, parent, Mode.B, goal_text=goal, goal_class="smoke"))
        qmeta[qid] = {"parent_smiles": parent, "paper_id": f"smoke_{qid}", "mode": "B",
                      "split": "smoke"}
        pair_rows.append({"paper_id": f"smoke_{qid}", "episode_uid": f"e_{qid}",
                          "parent_key": mol_key(parent).key,
                          "product_key": mol_key(ref).key})

    attempts = adapter.run_queries(queries, k=a.k, seed=a.seed, condition_id=a.condition)
    stream = W.PredictionStream(spec.method_id, ckpt.checkpoint_id, a.condition, a.seed, a.k,
                                is_stand_in=ckpt.is_stand_in)
    stream.extend(attempts)

    os.makedirs(a.out, exist_ok=True)
    pred = os.path.join(a.out, "predictions.jsonl")
    raw = os.path.join(a.out, "raw_generations.jsonl")
    acct = stream.write(pred, raw)

    man = W.build_manifest([stream], qmeta, budget=a.k, source="real", pair_rows=pair_rows,
                           primary_condition=a.condition,
                           method_specs={spec.method_id: spec.as_dict()})
    manp = W.write_manifest(os.path.join(a.out, "manifest.json"), man)
    res = cli_run(pred, manp, os.path.join(a.out, "report"))

    summary = {
        "method": spec.method_id,
        "checkpoint": ckpt.checkpoint_id,
        "checkpoint_is_stand_in": ckpt.is_stand_in,
        "run_fingerprint": spec.run_fingerprint(),
        "decoding_fingerprint": spec.decoding.fingerprint(),
        "prompt_fingerprint": spec.prompt.fingerprint(),
        "stream_accounting": acct,
        "attempt_summary": ad.attempt_summary(attempts),
        "cli": res,
    }
    with open(os.path.join(a.out, "smoke_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True, default=str)
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    if res["source"] == "fixture":
        print("\n*** FIXTURE INPUTS - the chain ran, nothing was measured ***")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
