"""CPU baselines on the E2Dev panel: mol2mol (goal-blind).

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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/e2dev_panel/E2Dev_inputs.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--attempts", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--limit", type=int, default=0, help="0 = all queries")
    ap.add_argument("--start", type=int, default=0)
    a = ap.parse_args()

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
