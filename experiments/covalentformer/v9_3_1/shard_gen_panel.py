#!/usr/bin/env python3
"""Shard a generation panel so a long `cli.py infer` run has restart points.

WHY THIS EXISTS. `cli.py infer` accumulates every row in memory and writes once at the end.
A 46-query panel at --k 50 is 2,300 generations behind a single terminal write: if it dies at
attempt 2,100 the run is lost entirely, and that is not something to discover at attempt 2,100.
`run_frozen_sharded.py` has work-splitting but CANNOT carry an adapter (it accepts no adapter
argument at all), so a trained arm cannot be sharded through it. Splitting the panel is the only
route that gives restartability without a second loading policy.

THE RESUME GATE KEYS ON COMPLETE, NOT ON PRESENT. A shard killed mid-write leaves a file on disk.
A resume that skips any existing output silently drops that shard's queries, and the concatenated
artifact then has fewer queries than the panel while parsing perfectly -- 46 in, 43 out, nothing
said. `check` answers "is this shard finished", and `concat` independently re-derives the union of
query_ids against the panel. Either alone is insufficient: `check` can pass a shard whose file was
never written, and `concat` cannot tell a missing shard from a short one.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

JOIN_KEY = "query_id"


class PanelError(RuntimeError):
    """Refusal. Never downgraded to a warning: a short panel parses."""


# ---- reading the panel, in either of the two shapes it ships in -------------------------

def _looks_nested(path: str) -> bool:
    """Sniffed from the first non-blank byte, not from the extension -- neither name is a
    contract, and the E1Dev panel ships as .json while the dev panel ships as .jsonl."""
    # A MISSING INPUT PANEL IS A REFUSAL, NOT A CRASH, and the distinction is the whole point of
    # the exit codes. Previously this fell through to FileNotFoundError, which main() did not
    # catch, so a typo'd --shard-in exited 1 with a traceback -- indistinguishable, to an
    # unattended loop, from the ordinary "not yet run, go generate" that is also 1. The
    # coordinator measured both at 1 and asked for the refusal to be 4 as documented.
    if not os.path.exists(path):
        raise PanelError(
            f"the input panel {path!r} does not exist. This is the panel being SHARDED, not a "
            "shard's output: an absent output means not-yet-run, an absent input means the "
            "invocation is wrong and generating would be pointless")
    with open(path) as fh:
        for line in fh:
            s = line.strip()
            if s:
                return s.startswith("[")
    raise PanelError(f"{path} is empty, so there is no panel to shard")


def load_panel(path: str) -> Tuple[List[dict], bool]:
    nested = _looks_nested(path)
    if nested:
        recs = json.load(open(path))
        if not isinstance(recs, list):
            raise PanelError(f"{path} parsed as {type(recs).__name__}, expected a list")
    else:
        recs = [json.loads(l) for l in open(path) if l.strip()]
    if not recs:
        raise PanelError(f"{path} holds zero records")
    return recs, nested


def query_id_of(rec: dict) -> str:
    """The id may sit at the top level or inside join_keys, depending on the panel shape."""
    if JOIN_KEY in rec:
        return str(rec[JOIN_KEY])
    jk = rec.get("join_keys") or {}
    if JOIN_KEY in jk:
        return str(jk[JOIN_KEY])
    raise PanelError(
        f"a panel record carries no {JOIN_KEY} at the top level or in join_keys, so its rows "
        f"could never be matched back to it; keys present: {sorted(rec)}")


def panel_ids(recs: List[dict]) -> List[str]:
    ids = [query_id_of(r) for r in recs]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise PanelError(
            f"the panel repeats {len(dupes)} {JOIN_KEY}(s): {dupes[:5]}. Sharding would put one "
            "id in two shards and the union check could not distinguish a duplicate from a loss")
    return ids


# ---- split -----------------------------------------------------------------------------

def write_shard(path: str, recs: List[dict], nested: bool) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as fh:
        if nested:
            json.dump(recs, fh, indent=1, sort_keys=True)
        else:
            for r in recs:
                fh.write(json.dumps(r, sort_keys=True) + "\n")


def split(panel: str, out_dir: str, n_shards: int) -> List[str]:
    recs, nested = load_panel(panel)
    ids = panel_ids(recs)
    if n_shards < 1:
        raise PanelError(f"--n-shards must be >= 1, got {n_shards}")
    if n_shards > len(recs):
        raise PanelError(
            f"--n-shards {n_shards} exceeds the panel's {len(recs)} queries; an empty shard would "
            "produce an output file with zero rows, which `check` cannot distinguish from a shard "
            "whose queries all failed")
    ext = ".json" if nested else ".jsonl"
    paths = []
    for s in range(n_shards):
        part = recs[s::n_shards]          # strided, so every shard spans the panel's whole range
        p = os.path.join(out_dir, f"shard{s:02d}_of{n_shards:02d}{ext}")
        write_shard(p, part, nested)
        paths.append(p)
        print(f"[split] {p}  {len(part)} queries", flush=True)
    assert sum(len(recs[s::n_shards]) for s in range(n_shards)) == len(ids)
    return paths


# ---- check: is a shard's OUTPUT complete -------------------------------------------------

def check(shard_in: str, shard_out: str, k: int) -> Tuple[bool, str]:
    """COMPLETE means: parses, every input query present, and every row carries k attempts.

    Returns (ok, reason). A missing file is not complete and not an error -- that is the ordinary
    not-yet-run state, and the caller distinguishes it from a short file by the reason string.
    """
    recs, _ = load_panel(shard_in)
    want = set(panel_ids(recs))
    if not os.path.exists(shard_out):
        return False, f"absent: not yet run ({len(want)} queries pending)"
    try:
        with open(shard_out) as fh:
            doc = json.load(fh)
    except json.JSONDecodeError as e:
        # The single terminal write means a killed process leaves TRUNCATED JSON, which is the
        # signature of exactly the failure this module exists for.
        return False, f"INCOMPLETE: output does not parse ({e.args[0][:60]}) -- killed mid-write"
    rows = doc.get("rows")
    if rows is None:
        return False, "INCOMPLETE: no 'rows' key; this is not an infer artifact"
    got = {str(r.get(JOIN_KEY)) for r in rows}
    missing = sorted(want - got)
    if missing:
        return False, (f"INCOMPLETE: {len(missing)} of {len(want)} queries absent from rows "
                       f"(first: {missing[:3]})")
    short = [str(r.get(JOIN_KEY)) for r in rows if len(r.get("attempts") or []) != k]
    if short:
        return False, (f"INCOMPLETE: {len(short)} row(s) do not carry exactly k={k} attempts "
                       f"(first: {short[:3]})")
    return True, f"complete: {len(got)} queries x {k} attempts"


# ---- concat ------------------------------------------------------------------------------

def concat(panel: str, shard_outs: List[str], out_path: str, k: int) -> dict:
    """Merge, then RE-DERIVE the union of query_ids against the panel and refuse on any gap."""
    recs, _ = load_panel(panel)
    want = panel_ids(recs)
    merged: List[dict] = []
    per_shard: Dict[str, int] = {}
    base: Optional[dict] = None
    for p in shard_outs:
        if not os.path.exists(p):
            raise PanelError(f"shard output {p} is absent; concatenating without it would ship a "
                             "short artifact that parses")
        doc = json.load(open(p))
        rows = doc.get("rows")
        if rows is None:
            raise PanelError(f"{p} has no 'rows' key; not an infer artifact")
        per_shard[p] = len(rows)
        merged.extend(rows)
        if base is None:
            base = {kk: vv for kk, vv in doc.items() if kk != "rows"}
        else:
            for kk in ("method_id", "mode", "resolved_max_new_tokens", "adapter_checkpoint_ids"):
                if doc.get(kk) != base.get(kk):
                    raise PanelError(
                        f"{p} disagrees with the first shard on {kk!r}: {doc.get(kk)!r} vs "
                        f"{base.get(kk)!r}. Shards that ran under different settings must never be "
                        "concatenated under one method id")

    got = [str(r.get(JOIN_KEY)) for r in merged]
    dupes = sorted({i for i in got if got.count(i) > 1})
    missing = sorted(set(want) - set(got))
    extra = sorted(set(got) - set(want))
    # STATED, always, whether or not it is bad news -- a count nobody printed is a count nobody
    # checked, and "46 in, 43 out" is the failure this whole module is built around.
    print(f"[concat] panel={len(want)} queries   merged={len(got)} rows   "
          f"missing={len(missing)} extra={len(extra)} duplicated={len(dupes)}", flush=True)
    for p, n in per_shard.items():
        print(f"[concat]   {os.path.basename(p)}: {n} rows", flush=True)
    if missing or extra or dupes:
        raise PanelError(
            f"the union of {JOIN_KEY}s does not equal the panel: {len(missing)} missing "
            f"{missing[:5]}, {len(extra)} unexpected {extra[:5]}, {len(dupes)} duplicated "
            f"{dupes[:5]}. Refusing to write a short or padded artifact")
    short = [r.get(JOIN_KEY) for r in merged if len(r.get("attempts") or []) != k]
    if short:
        raise PanelError(f"{len(short)} merged row(s) do not carry exactly k={k} attempts: "
                         f"{short[:5]}")

    doc = dict(base or {})
    doc["rows"] = merged
    doc["n_queries"] = len(got)
    doc["sharded_from"] = {"panel": panel, "shards": list(per_shard), "k": k,
                           "rows_per_shard": per_shard}
    with open(out_path, "w") as fh:
        json.dump(doc, fh, sort_keys=True)
    print(f"[concat] wrote {out_path}: {len(merged)} rows over {len(got)} queries", flush=True)
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="op", required=True)

    sp = sub.add_parser("split"); sp.add_argument("--panel", required=True)
    sp.add_argument("--out-dir", required=True); sp.add_argument("--n-shards", type=int, required=True)

    ck = sub.add_parser("check"); ck.add_argument("--shard-in", required=True)
    ck.add_argument("--shard-out", required=True); ck.add_argument("--k", type=int, required=True)

    cc = sub.add_parser("concat"); cc.add_argument("--panel", required=True)
    cc.add_argument("--shard-out", nargs="+", required=True)
    cc.add_argument("--out", required=True); cc.add_argument("--k", type=int, required=True)

    a = ap.parse_args(argv)
    try:
        if a.op == "split":
            split(a.panel, a.out_dir, a.n_shards)
        elif a.op == "check":
            ok, reason = check(a.shard_in, a.shard_out, a.k)
            print(f"[check] {'COMPLETE' if ok else 'NOT COMPLETE'}: {reason}", flush=True)
            # exit 0 ONLY for complete. The queue runner's skip must key on this, and a checker
            # that returns 0 when it could not decide would reproduce the bug one level up.
            return 0 if ok else 1
        else:
            concat(a.panel, a.shard_out, a.out, a.k)
    except PanelError as e:
        print(f"[REFUSED] {e}", file=sys.stderr, flush=True)
        return 4
    except OSError as e:
        # A FILE IT CANNOT READ IS 4, NEVER 0 and never the pending code either. The coordinator's
        # rule from verify_gen_artifact.py, applied here: a checker that cannot run must not
        # return a verdict, and "could not read" is not "not yet run".
        print(f"[REFUSED] cannot read a path this run depends on: {e}", file=sys.stderr,
              flush=True)
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
