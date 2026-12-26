"""CPU baselines on the E2Dev panel: mol2mol (goal-blind) and the rule controls.

Why mol2mol first: on E1Dev it beat every trained arm (12/46 against M3's 9/46), so it is the
figure the trained arms have to be read against, and it runs on CPU from the real 80 MB
REINVENT4 prior. Baselines before GPU time means the panel has a floor and a null whatever
happens to the trained arms.

GOAL BLINDNESS IS DECLARED, NOT HIDDEN. mol2mol is a 2D sequence model with no goal channel,
so E2Dev's `objective` is discarded on the way in. These queries are therefore built in Mode A
and the discarded field is recorded on every row. Running it in Mode B would score it on a goal
it provably ignores.

QUERY IDS COME FROM THE PANEL. They are not re-derived here. A positional or re-derived name
is how the E1Dev mol2mol and rules streams ended up with different names for identical queries,
making a join on query_id return zero rows -- recorded in run_end_to_end_mol2mol.py.

THE SCHEDULE IS THE DENOMINATOR. Every scheduled attempt is emitted, refusals and unparseable
draws included. A query answered badly is a real zero, never a missing row.
"""
from __future__ import annotations
import argparse, json, os, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))


def _run_rules(a) -> None:
    """Rule controls, against a vocabulary VERIFIED train-only from its own paper support.

    The partition name in a vocabulary file is a CLAIM. This checks the MECHANISM: every paper
    that contributed a transform is looked up in SPLIT_ASSIGNMENT and the run refuses if any is
    validation or test. `vocab_train_only_v3.json` passes -- 146 contributing papers, all 146
    train, 0 validation, 0 test -- so it is clean against the E2Dev validation panel.
    """
    import json as _json
    from sarsmith_eval.baselines.vocabulary import TransformVocabulary
    from sarsmith_eval.baselines import rules as rl

    vocab_raw = _json.load(open(a.vocab))
    papers = set()
    for t in vocab_raw.get("transforms", []):
        v = t.get("papers")
        if isinstance(v, (list, tuple, set)):
            papers.update(str(x) for x in v)
        elif isinstance(v, dict):
            papers.update(str(x) for x in v)
    split_path = os.environ.get("SPLIT_ASSIGNMENT_JSON", "")
    if split_path and os.path.exists(split_path):
        asn = _json.load(open(split_path))["assignment"]
        bad = sorted(p for p in papers if asn.get(p) in ("validation", "test"))
        if bad:
            raise SystemExit("vocabulary %s is NOT train-only: %d validation/test papers "
                             "contributed transforms, e.g. %s. Refusing: scoring a validation "
                             "panel against it is leakage through the baseline."
                             % (a.vocab, len(bad), bad[:5]))
        print("[vocab] VERIFIED train-only from paper support: %d papers, 0 validation, 0 test"
              % len(papers), flush=True)
    else:
        print("[vocab] WARNING: SPLIT_ASSIGNMENT_JSON unset -- partition is an UNVERIFIED CLAIM",
              flush=True)

    vocab = TransformVocabulary.from_json(a.vocab)
    recs = json.load(open(a.panel))[a.start:]
    if a.limit:
        recs = recs[: a.limit]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    t0 = time.time(); n_att = 0
    with open(a.out, "w") as fh:
        for i, r in enumerate(recs):
            qid = r["join_keys"]["query_id"]
            atts = rl.generate(vocab, r["inputs"]["parent_smiles"], query_id=qid,
                               method=a.method, seed=a.seed, k=a.attempts)
            for att in atts:
                d = att.as_dict() if hasattr(att, "as_dict") else dict(att.__dict__)
                d["mode"] = "A"; d["goal_blind"] = True
                d["discarded_input_fields"] = ["objective"]
                d["vocabulary"] = os.path.basename(a.vocab)
                d["vocabulary_partition"] = vocab_raw.get("provenance", {}).get("partition")
                fh.write(json.dumps(d, default=str) + "\n"); n_att += 1
            if (i + 1) % 25 == 0:
                el = time.time() - t0
                print("[%d/%d] attempts=%d elapsed=%.0fs eta=%.0fs"
                      % (i + 1, len(recs), n_att, el, el / (i + 1) * (len(recs) - i - 1)),
                      flush=True)
    print("[done] method=%s queries=%d attempts=%d elapsed=%.0fs -> %s"
          % (a.method, len(recs), n_att, time.time() - t0, a.out), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/e2dev_panel/E2Dev_inputs.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--attempts", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--limit", type=int, default=0, help="0 = all queries")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--method", default="mol2mol",
                    choices=["mol2mol", "random_edit", "frequent_edit"])
    ap.add_argument("--vocab", default="data/baselines/vocab_train_only_v3.json",
                    help="rules only. MUST be built from TRAIN only: E2Dev is a validation "
                         "panel, so a dev-built vocabulary is leakage through the baseline.")
    a = ap.parse_args()

    if a.method != "mol2mol":
        return _run_rules(a)

    from sarsmith_eval.adapters.sequence_based import Mol2MolAdapter
    from sarsmith_eval.generation.interface import Mode, build_query

    recs = json.load(open(a.panel))
    recs = recs[a.start:]
    if a.limit:
        recs = recs[: a.limit]
    adapter = Mol2MolAdapter()
    v = adapter.verify_prior()
    print("[prior] %s" % json.dumps(v, default=str)[:220], flush=True)
    # PREFLIGHT, because the failure mode is silent. With REINVENT4_ROOT unset the adapter is
    # merely "not applicable", so the run COMPLETES: it emitted 2 queries x 4 attempts in 0
    # seconds, every row status="refused", and wrote a well-formed JSONL that a scorer would
    # read as a legitimate 0.0. A stream of refusals is not a baseline. Refuse up front
    # instead, and say which check failed.
    if not (v.get("present") and v.get("matches")):
        raise SystemExit(
            "mol2mol prior not verified (present=%r matches=%r reason=%r). Refusing: a run "
            "without the checkpoint produces a complete stream of refusals that scores as a "
            "real zero. Set REINVENT4_ROOT to the REINVENT4 checkout."
            % (v.get("present"), v.get("matches"), v.get("reason")))

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    t0 = time.time()
    n_att = 0
    with open(a.out, "w") as fh:
        for i, r in enumerate(recs):
            qid = r["join_keys"]["query_id"]
            q = build_query(query_id=qid, parent_smiles=r["inputs"]["parent_smiles"], mode=Mode.A)
            for att in adapter.run(q, k=a.attempts, seed=a.seed, condition_id="direct"):
                d = att.as_dict() if hasattr(att, "as_dict") else dict(att.__dict__)
                # The discarded goal travels with the row, so a reader cannot mistake a
                # goal-blind stream for a goal-conditioned one.
                d["mode"] = "A"
                d["goal_blind"] = True
                d["discarded_input_fields"] = ["objective"]
                fh.write(json.dumps(d, default=str) + "\n")
                n_att += 1
            if (i + 1) % 10 == 0:
                el = time.time() - t0
                print("[%d/%d] attempts=%d elapsed=%.0fs eta=%.0fs"
                      % (i + 1, len(recs), n_att, el, el / (i + 1) * (len(recs) - i - 1)),
                      flush=True)
    print("[done] queries=%d attempts=%d elapsed=%.0fs -> %s"
          % (len(recs), n_att, time.time() - t0, a.out), flush=True)


if __name__ == "__main__":
    main()
