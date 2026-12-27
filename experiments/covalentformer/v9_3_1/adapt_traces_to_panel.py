#!/usr/bin/env python3
"""Group per-attempt `traces.jsonl` shards into the panel shape the reasoning scorers read.

ONE ADAPTER, NOT A SECOND FORMAT IN EVERY SCORER. The five-class table, the specificity sweep and
the structural check all read `{"rows": [{query_id, attempts: [...]}]}`. Teaching each of them to
also read flat per-attempt JSONL would be three implementations of one mapping, and this project
has a standing finding that a table which recomputes becomes a second implementation that can
drift from the first.

IT READS `traces.jsonl`, NOT `predictions.jsonl`. On these runs `predictions.jsonl` carries
`smiles: ''` or None on every row -- a real, complete, well-formed file that is the WRONG STREAM,
and two people have now reached it from different directions. `traces.jsonl` carries raw_text,
product_canonical, untagged_canonical, status, parse_reason, prompt and attempt_uid.

NO POSITIONAL JOIN ANYWHERE. Attempts are grouped by `query_id` out of a single stream, so there is
nothing to pair across files. Where this campaign did pair two streams positionally it mispaired
95.7% of rows at exit 0, so the shape is avoided rather than implemented carefully.

SHARD DISJOINTNESS IS ASSERTED, NOT ASSUMED. Each shard covers a distinct query slice; if two
shards shared a query the attempts would silently concatenate and that query would carry 2K
attempts while reading as one. The adapter REFUSES on any overlap and names the ids.
"""
import argparse
import collections
import glob
import json
import os
import sys


class AdaptError(Exception):
    pass


def adapt(paths):
    """-> (rows, report). Rows are panel-shaped; the report carries every denominator."""
    per_shard, by_query = {}, collections.OrderedDict()
    for p in paths:
        seen = set()
        n = 0
        with open(p) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                q = r.get("query_id")
                if not q:
                    raise AdaptError("a row in %s carries no query_id; keys present: %s"
                                     % (p, sorted(r.keys())))
                seen.add(q)
                n += 1
                by_query.setdefault(q, {"query_id": q, "attempts": []})
                by_query[q]["attempts"].append(r)
        per_shard[os.path.basename(p)] = {"rows": n, "queries": len(seen), "ids": seen}
    # Disjointness, asserted.
    names = list(per_shard)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = per_shard[a]["ids"] & per_shard[b]["ids"]
            if both:
                raise AdaptError(
                    "shards %s and %s SHARE %d query id(s), e.g. %s -- their attempts would "
                    "silently concatenate and that query would carry twice the budget while "
                    "reading as one" % (a, b, len(both), sorted(both)[:3]))
    rows = list(by_query.values())
    per_q = collections.Counter(len(r["attempts"]) for r in rows)
    return rows, {
        "n_shards": len(paths),
        "shards": {k: {"rows": v["rows"], "queries": v["queries"]} for k, v in per_shard.items()},
        "n_queries": len(rows),
        "n_attempts": sum(len(r["attempts"]) for r in rows),
        "attempts_per_query": dict(sorted(per_q.items())),
        "attempts_per_query_uniform": len(per_q) == 1,
        "source_stream": "traces.jsonl (NOT predictions.jsonl, which carries empty smiles here)",
        "join": "grouped by query_id from one stream -- no positional join anywhere",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glob", required=True, help="e.g. 'data/baselines/e2dev_m0hsy/*traces.jsonl'")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-attempts-per-query", type=int,
                    help="refuse unless every query carries exactly this many attempts")
    a = ap.parse_args()
    paths = sorted(glob.glob(a.glob))
    if not paths:
        print("REFUSED: %r matched no file. An empty glob yields a clean zero that is "
              "indistinguishable from a stream with no rows." % a.glob, file=sys.stderr)
        return 3
    try:
        rows, rep = adapt(paths)
    except AdaptError as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 4
    if not rows:
        print("REFUSED: %d file(s) matched and produced 0 rows" % len(paths), file=sys.stderr)
        return 5
    if a.expect_attempts_per_query is not None:
        bad = {k: v for k, v in rep["attempts_per_query"].items()
               if k != a.expect_attempts_per_query}
        if bad:
            print("REFUSED: expected %d attempts per query; found %s"
                  % (a.expect_attempts_per_query, bad), file=sys.stderr)
            return 6
    out = {"rows": rows, "adapter_report": rep}
    with open(a.out, "w") as fh:
        json.dump(out, fh)
    print("ADAPTED %d shard(s) -> %d queries, %d attempts"
          % (rep["n_shards"], rep["n_queries"], rep["n_attempts"]))
    print("  attempts per query: %s%s" % (rep["attempts_per_query"],
                                          "" if rep["attempts_per_query_uniform"]
                                          else "  <- NOT uniform"))
    print("  shards disjoint: asserted, no overlapping query ids")
    print("  wrote %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
