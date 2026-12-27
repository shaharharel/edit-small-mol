"""Guards for the historical-assignment preflight.

Every refusal ships with its NON-VACUITY PAIR: a guard tested only where it refuses cannot be told
from one that refuses everything, and this project has shipped an unreachable accept path before.
"""
import json

import pytest

from sarsmith_eval.splits.historical_assignment import (
    HISTORICAL_SHA256, SplitAuditError, assert_clean, audit, load_historical)

HIST = {"seed": 20261222,
        "forced_reservations": {"doc_R1": "W4 calibration / adjudication evidence"},
        "assignment": {"doc_T1": "train", "doc_T2": "train", "doc_V1": "validation",
                       "doc_X1": "test", "doc_R1": "test"}}


def test_a_clean_population_passes():
    """NON-VACUITY: the accept path must be reachable, or every other test below is empty."""
    r = assert_clean(["doc_T1", "doc_T2"], HIST)
    assert r["clean"] is True
    assert r["publications"] == {"train": 2}


def test_test_publications_are_refused_and_named():
    with pytest.raises(SplitAuditError) as e:
        assert_clean(["doc_T1", "doc_X1"], HIST, label="panel")
    assert "test 1" in str(e.value)


def test_a_publication_absent_from_the_assignment_is_a_THIRD_STATE_not_train():
    """The defect this exists to prevent: .get(pid, 'train') launders unknowns into the safe bucket."""
    r = audit(["doc_T1", "doc_NOT_IN_ASSIGNMENT"], HIST)
    assert r["publications"]["absent"] == 1
    assert r["publications"].get("train") == 1
    assert "doc_NOT_IN_ASSIGNMENT" in r["absent_publication_ids"]
    assert r["clean"] is False, "an absent publication must not read as clean"
    with pytest.raises(SplitAuditError):
        assert_clean(["doc_NOT_IN_ASSIGNMENT"], HIST)


def test_an_unmatched_namespace_REFUSES_rather_than_reporting_zero_exposure():
    """A wrong id field reports zero test publications for ANY population -- no result, not a pass."""
    with pytest.raises(SplitAuditError) as e:
        audit(["PMID_1", "PMID_2"], HIST)
    assert "0 of 2" in str(e.value)


def test_reserved_publications_ship_their_IDS_and_REASONS_not_only_counts():
    """A count answers 'how many'; only the IDs answer 'which', and every question here is a which."""
    r = audit(["doc_T1", "doc_R1"], HIST, row_counts={"doc_R1": 7, "doc_T1": 3})
    assert r["forced_reservation_publication_ids"] == ["doc_R1"]
    assert r["forced_reservation_reasons"]["doc_R1"].startswith("W4 calibration")
    assert r["forced_reservation_rows"] == 7


def test_the_historical_artifact_is_identified_by_HASH_not_by_path(tmp_path):
    p = tmp_path / "SPLIT_ASSIGNMENT.json"
    p.write_text(json.dumps(HIST))
    with pytest.raises(SplitAuditError) as e:
        load_historical(str(p))
    assert HISTORICAL_SHA256[:16] in str(e.value)
    # NON-VACUITY: the same file loads when the hash check is waived, so the refusal is about the
    # HASH and not about the file being unreadable.
    assert load_historical(str(p), require_hash=False)["seed"] == 20261222


# ---------------------------------------------------------------------------
# The ACCEPT direction, against the artifact committed to the repository.
#
# Without the real artifact in the tree these cannot exist: load_historical verifies by hash, so a
# synthetic fixture is refused BY CONSTRUCTION and the gate would be proven only where it refuses --
# indistinguishable from a gate that refuses everything. This is also why the file is committed rather
# than copied by hand: a reference that lives only on one machine makes the guard skip or refuse on
# every fresh clone.
# ---------------------------------------------------------------------------
HISTORICAL_PATH = "data/covf_v93_panels_historical/SPLIT_ASSIGNMENT.json"


@pytest.mark.skipif(not __import__("os").path.exists(HISTORICAL_PATH),
                    reason="committed historical assignment absent: %s" % HISTORICAL_PATH)
def test_the_committed_historical_artifact_PASSES_the_hash_check():
    h = load_historical(HISTORICAL_PATH)          # no require_hash=False: the real check must pass
    a = h["assignment"]
    assert len(a) == 4705
    counts = {}
    for v in a.values():
        counts[v] = counts.get(v, 0) + 1
    assert counts == {"train": 3529, "validation": 470, "test": 706}
    assert h["seed"] == 20261222


@pytest.mark.skipif(not __import__("os").path.exists(HISTORICAL_PATH),
                    reason="committed historical assignment absent: %s" % HISTORICAL_PATH)
def test_all_188_forced_reservations_are_TEST_verified_per_ID_not_from_the_label():
    """The reason-split is only trustworthy if the label matches the assignment for every one."""
    h = load_historical(HISTORICAL_PATH)
    res = h["forced_reservations"]
    assert len(res) == 188
    assert {h["assignment"][p] for p in res} == {"test"}
    reasons = {}
    for v in res.values():
        reasons[v] = reasons.get(v, 0) + 1
    assert reasons == {"W4 calibration / adjudication evidence": 175,
                       "v9.3.1 external production-readiness cohort (FRESH_50)": 13}


@pytest.mark.skipif(not __import__("os").path.exists(HISTORICAL_PATH),
                    reason="committed historical assignment absent: %s" % HISTORICAL_PATH)
def test_the_IN_TREE_assignment_is_REFUSED_by_the_same_loader():
    """The pair that makes the accept case mean something: the two files are indistinguishable by
    seed, by marginals and by size, so only the hash separates them."""
    import os
    other = "data/covf_v93_panels_uncapped/pair_level/SPLIT_ASSIGNMENT.json"
    if not os.path.exists(other):
        pytest.skip("in-tree assignment absent: %s" % other)
    with pytest.raises(SplitAuditError):
        load_historical(other)
    a = load_historical(other, require_hash=False)["assignment"]
    b = load_historical(HISTORICAL_PATH)["assignment"]
    counts = lambda d: {k: sum(1 for v in d.values() if v == k)
                        for k in ("train", "validation", "test")}
    assert counts(a) == counts(b), "same marginals -- shape cannot tell them apart"
    moved = sum(1 for k in b if k in a and a[k] != b[k])
    assert moved == 1681, "35.7%% of publications differ while the marginals agree"
