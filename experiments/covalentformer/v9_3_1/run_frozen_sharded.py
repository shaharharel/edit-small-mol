"""Run a frozen arm in QUERY SHARDS so an interruption costs attempts, not the run.

WHY THIS EXISTS. `infer` writes its output file once, at the end. A 287-minute run that is
preempted at minute 280 therefore produces nothing at all. A100-A yields to training on demand,
so preemption is expected rather than hypothetical, and a run that cannot survive it is a run
that will have to be paid for twice.

WHAT IT DOES NOT CHANGE. Each shard is the same invocation with a subset of queries: same model,
same decoding, same seed, same budget per query. Sharding changes WHEN output is durable, not
what is generated. The merged file is checked against the invariant (n_queries x budget) before
it is accepted, and the shard boundaries are recorded in the merged manifest so the partition is
auditable rather than invisible.

THE FAILURE MODE THIS GUARDS. A merge that silently drops a shard yields a clean, well-formed
file with too few rows -- which reads as a completed run with a small panel rather than as an
error. Every count is checked and a short merge REFUSES.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True)
    ap.add_argument("--scoring-only", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--n-shards", type=int, default=6)
    ap.add_argument("--work", required=True, help="directory for shard inputs and outputs")
    ap.add_argument("--out", required=True, help="merged infer_<task>.json")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device-map", default="cuda")
    a = ap.parse_args()

    queries = json.load(open(a.queries))
    assert isinstance(queries, list), "expected a list of query records"
    n = len(queries)
    os.makedirs(a.work, exist_ok=True)

    # Contiguous shards; the partition is recorded so it can be checked later.
    size = (n + a.n_shards - 1) // a.n_shards
    shards = [queries[i:i + size] for i in range(0, n, size)]
    print("[shard] %d queries -> %d shards of <=%d" % (n, len(shards), size), flush=True)

    done = []
    for i, sh in enumerate(shards):
        out_dir = os.path.join(a.work, "shard_%02d" % i)
        out_file = os.path.join(out_dir, "infer_%s.json" % a.task)
        if os.path.isfile(out_file):
            print("[shard %02d] already complete, SKIPPING (%d queries)" % (i, len(sh)),
                  flush=True)
            done.append(out_file)
            continue
        qf = os.path.join(a.work, "queries_%02d.json" % i)
        with open(qf, "w") as fh:
            json.dump(sh, fh)
        t0 = time.time()
        cmd = [sys.executable, "-m", "sarsmith_model.cli", "infer", "--frozen",
               "--method", a.method, "--tasks", a.task, "--queries", qf,
               "--scoring-only", a.scoring_only, "--model", a.model,
               "--run-dir", out_dir, "--k", str(a.k), "--dtype", a.dtype,
               "--device-map", a.device_map]
        r = subprocess.run(cmd, env=dict(os.environ, PYTHONPATH="src"))
        if r.returncode != 0 or not os.path.isfile(out_file):
            print("[shard %02d] FAILED rc=%s -- stopping. Completed shards are durable and this "
                  "shard will be retried on the next invocation." % (i, r.returncode), flush=True)
            return 2
        print("[shard %02d] done, %d queries, %.1f min" % (i, len(sh), (time.time() - t0) / 60),
              flush=True)
        done.append(out_file)

    # MERGE, with every count checked.
    rows, meta = [], None
    for f in done:
        d = json.load(open(f))
        rows.extend(d["rows"])
        meta = meta or d
    merged = dict(meta)
    merged["rows"] = rows
    merged["sharded"] = {"n_shards": len(shards), "sizes": [len(s) for s in shards],
                         "note": "Generated in query shards so preemption costs attempts, not "
                                 "the run. Same model, decoding, seed and per-query budget in "
                                 "every shard; sharding changes when output became durable, not "
                                 "what was generated."}
    n_q = len(rows)
    n_att = sum(len(r.get("attempts") or []) for r in rows)
    if n_q != n:
        raise SystemExit("MERGE REFUSED: %d queries in merged output, expected %d. A short merge "
                         "is a well-formed file with a smaller panel, which reads as a completed "
                         "run rather than an error." % (n_q, n))
    if n_att != n * a.k:
        raise SystemExit("MERGE REFUSED: %d attempts, expected %d x %d = %d."
                         % (n_att, n, a.k, n * a.k))
    ids = [r.get("query_id") for r in rows]
    if len(set(ids)) != n_q:
        raise SystemExit("MERGE REFUSED: duplicate query_id across shards (%d unique of %d)."
                         % (len(set(ids)), n_q))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(merged, fh)
    print("[merge] OK: %d queries x %d = %d attempts -> %s" % (n_q, a.k, n_att, a.out), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
