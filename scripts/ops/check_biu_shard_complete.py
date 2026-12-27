"""Is a BIU generation shard COMPLETE? Read the stream, not a marker.

The BIU run layout has no completion marker. A finished shard holds:

    accounting.json
    <run_id>.predictions.jsonl    <- the scoreable stream
    predictions.jsonl             <- real, complete, and carrying NO molecules
    manifest_skeleton.json  plans.jsonl  raw_log.jsonl  traces.jsonl

The GCP runners write ``infer_<TASK>.json`` LAST and key completeness on it. A checker
written from that pattern reads every finished BIU shard as incomplete and can
re-dispatch work that is already done.

Directory existence fails in the OPPOSITE direction: measured on this cluster, a RUNNING
shard has no directory at all -- three were running with nothing on disk -- because the
directory is created at write time. So a check keyed on the directory reads a running
shard as not started. Neither convention alone is a completeness test.

And the obvious fix carries the original defect for the ragged tail. The 381-query panel
shards as 9x32 + 3x31, so shards 09-11 hold 31 queries and 1,550 rows at K=50. A checker
hardcoding ``32 * K`` reads those three as permanently incomplete, forever. The expected
count must come from THE SHARD'S OWN PANEL, never from a constant.

Exit codes
    0  COMPLETE
    1  INCOMPLETE (absent, or short) -- safe to (re)run
    4  CANNOT DECIDE -- panel unreadable, so no expectation can be formed
"""
import argparse
import glob
import json
import os
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir")
    ap.add_argument("panel", help="the shard's OWN inputs panel -- never a constant")
    ap.add_argument("--k", type=int, required=True, help="attempt budget, declared not defaulted")
    a = ap.parse_args()

    try:
        with open(a.panel) as fh:
            n_q = len(json.load(fh))
    except Exception as exc:                                  # noqa: BLE001
        print("CANNOT DECIDE: cannot read panel %r: %s" % (a.panel, exc))
        return 4
    if n_q <= 0:
        print("CANNOT DECIDE: panel %r holds 0 queries" % a.panel)
        return 4

    expected = n_q * a.k
    print("  panel %s -> %d queries x K=%d = %d expected rows"
          % (os.path.basename(a.panel), n_q, a.k, expected))

    if not os.path.isdir(a.run_dir):
        print("INCOMPLETE: no run directory -- note a RUNNING shard also looks like this, "
              "because the directory is created at write time")
        return 1

    streams = [p for p in glob.glob(os.path.join(a.run_dir, "*.predictions.jsonl"))
               if os.path.basename(p) != "predictions.jsonl"]
    if not streams:
        print("INCOMPLETE: run directory exists but holds no <run_id>.predictions.jsonl")
        print("  (predictions.jsonl alone is NOT the scoreable stream: its `smiles` is empty)")
        return 1

    total = 0
    for p in streams:
        with open(p) as fh:
            n = sum(1 for line in fh if line.strip())
        total += n
        print("  %-52s %6d rows" % (os.path.basename(p), n))

    if total != expected:
        print("INCOMPLETE: %d rows against %d expected" % (total, expected))
        return 1
    print("COMPLETE: %d rows == %d expected" % (total, expected))
    return 0


if __name__ == "__main__":
    sys.exit(main())
