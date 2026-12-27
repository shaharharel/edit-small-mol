"""Standing preflight: audit a built population against the HISTORICAL split assignment.

Why this is a MECHANISM in the builder and not a checklist item. Twice in one day a
verified-clean property turned out to be a SIDE EFFECT of the 512-episode cap rather than of any
guard -- the monitor's disjointness from training, and `fit_only_v3` being 408 of 408 historical-train
-- and both stopped holding the moment the cap was lifted. A clean property with no mechanism keeping
it clean is a property nobody is maintaining.

What it checks, and the distinction that decides the answer: a publication ABSENT from the assignment
is a THIRD STATE. It is reported as `absent`, never defaulted into train and never counted as clean.
`.get(pid, 'train')` would silently launder every unknown publication into the safe bucket.

The historical artifact is identified BY HASH, not by path, because a file at the expected path is not
the right file: a half-corpus "production reference" nearly shipped as a reference level on this
campaign, and the current in-tree SPLIT_ASSIGNMENT differs from the historical one in 35.7% of
publications while carrying the same seed and the same marginals.
"""
from __future__ import annotations

import collections
import hashlib
import json
from typing import Dict, Iterable, Optional

HISTORICAL_SHA256 = "fad535588f312a56f2c08c9db29cc1ccb2affae06be5a5a8aea41d5b08f0cbd6"


class SplitAuditError(RuntimeError):
    pass


def load_historical(path: str, *, require_hash: bool = True) -> dict:
    """Load the assignment and verify it is the historical artifact BY HASH."""
    raw = open(path, "rb").read()
    got = hashlib.sha256(raw).hexdigest()
    if require_hash and got != HISTORICAL_SHA256:
        raise SplitAuditError(
            "REFUSED: %s has sha256 %s, not the historical %s. A file at the expected path is not "
            "the right file; the current in-tree assignment differs from the historical one in 35.7%% "
            "of publications while carrying the SAME seed and the SAME marginals, so the two are "
            "indistinguishable by shape." % (path, got[:16], HISTORICAL_SHA256[:16]))
    d = json.loads(raw)
    if "assignment" not in d:
        raise SplitAuditError("REFUSED: no 'assignment' key in %s" % path)
    return d


def audit(publication_ids: Iterable[str],
          historical: dict,
          *,
          row_counts: Optional[Dict[str, int]] = None) -> dict:
    """Audit publication ids against the historical assignment. Metadata only: no example is read."""
    A = historical["assignment"]
    reserved = historical.get("forced_reservations", {}) or {}
    pubs = list(publication_ids)
    uniq = set(pubs)

    # POSITIVE CONTROL. An unmatched namespace returns "0 test publications", which is
    # indistinguishable from a clean population. Zero matches is a REFUSAL, never a pass.
    matched = len(uniq & set(A))
    if uniq and matched == 0:
        raise SplitAuditError(
            "REFUSED: 0 of %d publication ids match the assignment's namespace. An unmatched join "
            "reports zero exposure for ANY population, so this is not a clean result -- it is no "
            "result. Check the id field (paper_id / doc_id) before reading the counts."
            % len(uniq))

    buckets = collections.defaultdict(set)
    for p in uniq:
        buckets[A.get(p, "absent")].add(p)          # 'absent' is a THIRD STATE, never 'train'
    rc = row_counts or {}
    rows = {k: sum(rc.get(p, 0) for p in v) for k, v in buckets.items()}
    res_pubs = sorted(uniq & set(reserved))

    return {
        "namespace_matched": matched,
        "namespace_total": len(uniq),
        "publications": {k: len(v) for k, v in buckets.items()},
        "rows": rows or None,
        "test_publication_ids": sorted(buckets.get("test", ())),
        "validation_publication_ids": sorted(buckets.get("validation", ())),
        "absent_publication_ids": sorted(buckets.get("absent", ())),
        "forced_reservation_publication_ids": res_pubs,
        "forced_reservation_reasons": {p: reserved[p] for p in res_pubs},
        "forced_reservation_rows": sum(rc.get(p, 0) for p in res_pubs) if rc else None,
        "clean": not (buckets.get("test") or buckets.get("validation") or buckets.get("absent")),
        "note": ("A count without its IDs is not a joinable fact: reserved consumption could not be "
                 "computed from counts alone, so every bucket ships its ID list."),
    }


def assert_clean(publication_ids: Iterable[str], historical: dict, *, label: str = "population",
                 row_counts: Optional[Dict[str, int]] = None) -> dict:
    """Audit and RAISE if the population touches historical test, validation, or absent."""
    r = audit(publication_ids, historical, row_counts=row_counts)
    if not r["clean"]:
        p = r["publications"]
        raise SplitAuditError(
            "REFUSED: %s is not publication-safe under the historical assignment -- "
            "test %d · validation %d · absent-from-assignment %d publications"
            "%s. 'absent' is a third state and is NOT treated as train. Build against the "
            "__HISTORICAL_SAFE panel, or state the exposure explicitly."
            % (label, p.get("test", 0), p.get("validation", 0), p.get("absent", 0),
               (" · of which forced-reserved %d (%s)"
                % (len(r["forced_reservation_publication_ids"]),
                   ", ".join(sorted(set(r["forced_reservation_reasons"].values()))))) 
               if r["forced_reservation_publication_ids"] else ""))
    return r
