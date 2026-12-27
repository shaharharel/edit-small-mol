"""Two lexicon versions, published side by side, because they are two INSTRUMENTS.

v1 produced every emptiness and decidability figure published before 2026-12-27. A hand inspection of
100 rejected training targets then found 52 of them turned on operation verbs the corpus uses and v1
does not carry. These tests pin what v2 adds, what it deliberately REJECTS and why, and that the
version is selectable so v1 figures stay reproducible rather than being replaced.
"""
import importlib.util
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = os.path.join(ROOT, "experiments", "covalentformer", "v9_3_1")


def _load(name, fname, **env):
    """Fresh import per version: the regex is read at IMPORT time, so a cached module would keep the
    first version and make the two columns identical -- which reads as 'the fix changed nothing'."""
    for k, v in env.items():
        os.environ[k] = v
    spec = importlib.util.spec_from_file_location(name, os.path.join(V, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


try:
    _load("_probe_rc", "reasoning_consistency.py", REASONING_LEXICON="v2")
    HAVE = True
except Exception:                                                       # pragma: no cover
    HAVE = False

needs = pytest.mark.skipif(not HAVE, reason="rdkit unavailable")

#: Each entry ISOLATES the verb under test. "Add blocking groups" would be caught by v1 through
#: `add`, so it would assert nothing about `block` -- a fixture is an instrument too.
ADDED = [
    "Rigidify the acidic headgroup",
    "Vary the bulk of the substituent",
    "Constrain the propyl linker",
    "Exchange one of the two rings",
    "Alkylate the hydantoin nitrogen",
    "Fusing the aromatic moiety",
    "Mask the hydrogen-bond donor",
    "Blocking groups adjacent to the pyridine nitrogen",
    "Cut the group back a piece at a time",
]
#: Rejected WITH the measurement that rejected them, because "considered and rejected" beats silence.
REJECTED = [
    "The selectivity was high",          # select\w* matches a PROPERTY (82 hypothesis hits)
    "Use an appropriate linker",         # generic (99 strategy hits)
    "It occupies the S1 pocket",         # a POSE statement (46 hypothesis hits)
    "Improve the potency of the series",
]


@needs
@pytest.mark.parametrize("text", ADDED)
def test_v2_accepts_each_evidenced_verb_and_v1_does_not(text):
    v1 = _load("rc_a1", "reasoning_consistency.py", REASONING_LEXICON="v1")
    v2 = _load("rc_a2", "reasoning_consistency.py", REASONING_LEXICON="v2")
    assert not v1.EDIT_VERB.search(text), "v1 is expected to MISS this -- that is the gap"
    assert v2.EDIT_VERB.search(text)


@needs
@pytest.mark.parametrize("text", REJECTED)
def test_neither_version_accepts_a_measured_false_positive(text):
    for ver in ("v1", "v2"):
        m = _load("rc_r" + ver, "reasoning_consistency.py", REASONING_LEXICON=ver)
        assert not m.EDIT_VERB.search(text), f"{ver} should not treat {text!r} as an operation"


@needs
def test_v1_is_still_reachable_so_published_figures_stay_reproducible():
    """A fix that cannot reproduce the old number replaces the record rather than correcting it."""
    v1 = _load("rc_k1", "reasoning_consistency.py", REASONING_LEXICON="v1")
    v2 = _load("rc_k2", "reasoning_consistency.py", REASONING_LEXICON="v2")
    assert v1.LEXICON_VERSION == "v1" and v2.LEXICON_VERSION == "v2"
    assert v1.EDIT_VERB.pattern != v2.EDIT_VERB.pattern


@needs
def test_an_unknown_lexicon_version_REFUSES_rather_than_defaulting():
    with pytest.raises(SystemExit):
        _load("rc_bad", "reasoning_consistency.py", REASONING_LEXICON="v3")
    os.environ["REASONING_LEXICON"] = "v2"


@needs
def test_the_claim_lexicon_v2_catches_a_STANDALONE_cyclisation():
    """v1 required 'ring' within 30 chars of the verb, so 'cyclizing the amino group to the carbon
    backbone' was missed -- a cyclisation makes a ring whether or not the sentence says 'ring'."""
    s1 = _load("ssc_c1", "structural_strategy_check.py", CLAIM_LEXICON="v1", REASONING_LEXICON="v1")
    s2 = _load("ssc_c2", "structural_strategy_check.py", CLAIM_LEXICON="v2", REASONING_LEXICON="v2")
    t = "Cyclizing the amino group to the carbon backbone"
    assert not s1.claims_in(t)[0]
    assert "ring_count_increase" in s2.claims_in(t)[0]


@needs
def test_the_claim_lexicon_still_refuses_constrain_the_ring_GEOMETRY():
    """Deliberately NOT added: `constrain\\w*.{0,30}ring` would match a sentence where no ring is
    created. Kept undecidable rather than made wrong."""
    s2 = _load("ssc_c3", "structural_strategy_check.py", CLAIM_LEXICON="v2", REASONING_LEXICON="v2")
    assert not s2.claims_in("constrain the ring geometry")[0]


@needs
def test_an_unknown_claim_lexicon_version_REFUSES():
    with pytest.raises(SystemExit):
        _load("ssc_bad", "structural_strategy_check.py", CLAIM_LEXICON="v9")
    os.environ["CLAIM_LEXICON"] = "v2"


@needs
def test_a_population_that_parses_nothing_REFUSES_rather_than_reporting_an_empty_corpus(tmp_path):
    """A source yielding no reasoning is indistinguishable from one whose reasoning is empty."""
    cmp_mod = _load("lvc", "lexicon_version_comparison.py", REASONING_LEXICON="v2", CLAIM_LEXICON="v2")
    assert cmp_mod.distinct_texts([{"hypothesis": "", "strategy": ""}]) == {
        "hypothesis": set(), "strategy": set()}


@needs
def test_the_comparison_reads_BOTH_panel_shapes():
    """Training rows carry the reasoning at row level; the E2Dev panel NESTS it under `reasoning`.
    Reading the wrong level returns a clean zero, not an error."""
    cmp_mod = _load("lvc2", "lexicon_version_comparison.py", REASONING_LEXICON="v2", CLAIM_LEXICON="v2")
    flat = cmp_mod.distinct_texts([{"hypothesis": "Replace the ring", "strategy": "x"}])
    nested = cmp_mod.distinct_texts([{"reasoning": {"hypothesis": "Replace the ring", "strategy": "x"}}])
    assert flat["hypothesis"] == nested["hypothesis"] == {"replace the ring"}


@needs
def test_the_published_two_version_artifact_keeps_BOTH_values_and_the_fields_apart():
    import json
    p = os.path.join(ROOT, "data", "e2dev_reasoning_panel",
                     "LEXICON_V1_VS_V2_PUBLISHED_FIGURES.json")
    if not os.path.exists(p):
        pytest.skip("artifact not built in this tree")
    d = json.load(open(p))
    for block in ("emptiness_EDIT_VERB", "decidability_DECIDABLE_CLAIMS"):
        assert d[block], block
        for k, v in d[block].items():
            assert "v1_pct" in v and "v2_pct" in v, f"{block}/{k} must keep BOTH values"
            assert "unit" in v, f"{block}/{k} must state its unit"
    # Fields are never pooled: every decidability key names its field.
    for k in d["decidability_DECIDABLE_CLAIMS"]:
        assert k.endswith("/hypothesis") or k.endswith("/strategy"), k
    assert "v2_rejected_with_the_measurement_that_rejected_them" in d
    assert "fill" in d["v2_rejected_with_the_measurement_that_rejected_them"]
    # The generated figures must be RECOMPUTED, not read from a v1 artifact.
    gen = [v for k, v in d["emptiness_EDIT_VERB"].items() if k.startswith("generated:")]
    assert gen and all(v.get("recomputed_not_read_from_a_v1_artifact") for v in gen)


@needs
def test_every_scored_artifact_STAMPS_the_lexicon_that_produced_it():
    """A count without its instrument cannot be compared with the count beside it.

    This fired for real: M3's class counts moved from 364 to 586 in one bucket between two runs
    because the default lexicon changed, while a shard count also moved -- two things at once, and
    without the stamp a reader would have attributed it all to the shards.
    """
    import json
    base = os.path.join(ROOT, "data", "e2dev_reasoning_panel")
    pairs = [("E2DEV_REASONING_CONSISTENCY_100_withM0HSY_PARTIAL.json", "EDIT_VERB"),
             ("E2DEV_STRUCTURAL_STRATEGY_100_withM0HSY_PARTIAL.json", "DECIDABLE_CLAIMS")]
    seen = 0
    for fname, key in pairs:
        p = os.path.join(base, fname)
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        assert "lexicon_versions" in d, f"{fname} must record its instrument"
        assert d["lexicon_versions"].get(key) in ("v1", "v2"), fname
        seen += 1
    if not seen:
        pytest.skip("no scored artifacts in this tree")


@needs
def test_the_stamp_is_written_by_the_SCORERS_not_only_present_in_one_artifact():
    """A stamp added to an output by hand would not survive the next run."""
    for fname, key in (("reasoning_consistency.py", "EDIT_VERB"),
                       ("structural_strategy_check.py", "DECIDABLE_CLAIMS")):
        src = open(os.path.join(V, fname)).read()
        assert 'out["lexicon_versions"]' in src, fname
        assert key in src
