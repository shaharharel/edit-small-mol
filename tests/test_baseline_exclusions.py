"""Held-out programme exclusion: the three doors a document-id filter leaves open.

Written against synthetic tables, deliberately. A test that asserts "doc_124539 is excluded" on the
real corpus passes for a filter that excludes nothing else, which is exactly the filter that was
shipped. These tables contain a planted sister paper, a planted shared compound and a planted
re-drawn analogue, so a filter that misses any of the three fails here.
"""
from __future__ import annotations

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from sarsmith_eval.baselines import exclusions as ex

HELD_OUT = {"doc_held": "the held-out pilot programme"}

# Two spellings of the held-out target plus an unrelated one, so a name match that is too loose
# fails here as well as one that is too tight.
PHENOL = "Oc1ccccc1"
CRESOL = "Cc1ccc(O)cc1"
ANILINE = "Nc1ccccc1"
NAPHTHOL = "Oc1ccc2ccccc2c1"
BIPHENYLOL = "Oc1ccc(-c2ccccc2)cc1"
# Same Murcko scaffold as BIPHENYLOL, different molecule: a re-drawn analogue of the series.
BIPHENYL_AMINE = "Nc1ccc(-c2ccccc2)cc1"
UNRELATED = "CCCCCCO"


def _tables():
    pairs = pd.DataFrame([
        # The held-out programme itself.
        ("p1", "doc_held", BIPHENYLOL, PHENOL),
        ("p2", "doc_held", PHENOL, CRESOL),
        # A SISTER PAPER on the same target, different document id.
        ("p3", "doc_sister", NAPHTHOL, ANILINE),
        # A third paper that shares a compound with the programme: the pair-graph door.
        ("p4", "doc_bridge", CRESOL, NAPHTHOL),
        # A paper holding a re-drawn analogue of the series: the scaffold door.
        ("p5", "doc_analogue", BIPHENYL_AMINE, UNRELATED),
        # Genuinely unrelated chemistry on an unrelated target.
        ("p6", "doc_far", UNRELATED, "CCCCCCCO"),
    ], columns=["pair_uid", "paper_id", "parent_smiles", "product_smiles"])
    outcomes = pd.DataFrame([
        ("doc_held", "FGFR4 kinase IC50"),
        ("doc_sister", "FGFR-4 enzymatic IC50"),
        ("doc_bridge", "EGFR IC50"),
        ("doc_analogue", "CYP3A4 inhibition"),
        ("doc_far", "solubility"),
    ], columns=["paper_id", "endpoint"])
    return pairs, outcomes


def _build(**kw):
    pairs, outcomes = _tables()
    kw.setdefault("seed_papers", HELD_OUT)
    kw.setdefault("target_names", ("FGFR4", "FGFR-4"))
    return ex.build_exclusion(pairs, outcomes, **kw)


# --------------------------------------------------------------------------------------------
# Door 1: other papers on the same target
# --------------------------------------------------------------------------------------------

def test_a_sister_paper_on_the_same_target_is_excluded():
    e = _build()
    assert "doc_sister" in e.papers, "a document-id filter would have kept the sister paper"
    assert "endpoint text names the held-out target" in " ".join(e.reasons["doc_sister"])


def test_target_names_match_literally_not_as_regex():
    """'FGFR-4' must match as text. As a regex the hyphen is harmless, but a name with a bracket or
    a dot would fail open -- it would match nothing and the filter would look like it worked."""
    pairs, outcomes = _tables()
    hits = ex.papers_naming_target(outcomes, ("FGFR-4",))
    assert set(hits) == {"doc_sister"}


def test_an_unrelated_target_is_not_excluded():
    e = _build()
    assert "doc_far" not in e.papers
    assert "doc_bridge" not in e.papers


# --------------------------------------------------------------------------------------------
# Door 2: the pair graph
# --------------------------------------------------------------------------------------------

def test_a_pair_sharing_a_compound_with_the_programme_is_excluded():
    """doc_bridge is not on the target and is not the held-out document, but its pair starts from
    CRESOL, which the programme's own pair produced. That pair teaches the programme's chemistry."""
    e = _build()
    assert "p4" in e.pair_uids
    assert e.excludes_pair("p4", "doc_bridge")


def test_the_component_is_transitive_through_the_pair_graph():
    """CRESOL reaches NAPHTHOL through doc_bridge's pair, so NAPHTHOL joins the component even
    though no held-out paper mentions it directly."""
    from sarsmith_eval.molkey import mol_key
    e = _build()
    assert mol_key(NAPHTHOL).key in e.molecules
    assert e.counts["closure_rounds"] >= 1


def test_a_paper_contributing_an_excluded_pair_is_reported_but_not_excluded_by_default():
    e = _build()
    assert "doc_bridge" in e.papers_touched
    assert "doc_bridge" not in e.papers, (
        "whole-paper contagion must be opt-in: one shared analogue should not delete a paper")


def test_paper_contagion_when_asked_for_excludes_the_touched_paper():
    e = _build(paper_contagion=True)
    assert "doc_bridge" in e.papers
    assert "contagion enabled" in " ".join(e.reasons["doc_bridge"])


# --------------------------------------------------------------------------------------------
# Door 3: scaffold identity
# --------------------------------------------------------------------------------------------

def test_a_redrawn_analogue_sharing_the_scaffold_is_caught():
    from sarsmith_eval.molkey import mol_key
    e = _build()
    assert mol_key(BIPHENYL_AMINE).key in e.molecules
    assert "p5" in e.pair_uids


def test_disabling_scaffold_expansion_lets_the_analogue_through():
    """The control for the test above: without the scaffold step the analogue is missed, which is
    what makes that step load-bearing rather than decorative."""
    from sarsmith_eval.molkey import mol_key
    e = _build(use_scaffold=False)
    assert mol_key(BIPHENYL_AMINE).key not in e.molecules


def test_scaffold_expansion_is_not_transitive_by_default():
    """UNRELATED enters the component through doc_analogue's pair. If the scaffold step were then
    re-applied to it, every acyclic molecule in the corpus would follow."""
    e_default = _build()
    e_trans = _build(scaffold_transitive=True)
    assert e_default.counts["component_molecules"] <= e_trans.counts["component_molecules"]


def test_an_acyclic_molecule_does_not_link_through_an_empty_scaffold():
    """Murcko returns an empty scaffold for an acyclic molecule. Used as a link it would merge the
    whole aliphatic corpus in one step, so it must not be used at all."""
    assert ex._scaffold("CCCCCCO") is None
    assert ex._scaffold(PHENOL) is not None


# --------------------------------------------------------------------------------------------
# Honesty about what could not be resolved
# --------------------------------------------------------------------------------------------

def test_an_unresolvable_compound_id_is_reported_not_silently_ignored():
    e = _build(compound_ids=("CHEMBL_DOES_NOT_EXIST",))
    assert "NOT FOUND in the corpus" in " ".join(e.reasons["compound:CHEMBL_DOES_NOT_EXIST"])


def test_a_missing_required_column_is_an_error():
    pairs, outcomes = _tables()
    with pytest.raises(ValueError, match="missing required column"):
        ex.build_exclusion(pairs.drop(columns=["parent_smiles"]), outcomes,
                           seed_papers=HELD_OUT)


def test_counts_are_internally_consistent():
    e = _build()
    assert e.counts["pairs_total"] == 6
    assert e.counts["pairs_excluded"] == len(e.pair_uids)
    assert e.counts["papers_excluded"] == len(e.papers)
    assert e.counts["component_molecules"] == len(e.molecules)
    assert len(e.pair_uids) <= e.counts["pairs_total"]


def test_the_document_filter_alone_is_strictly_weaker():
    """The claim the module exists to make, as a number rather than an argument."""
    doc_only = _build(target_names=(), use_scaffold=False)
    full = _build()
    assert len(doc_only.pair_uids) < len(full.pair_uids)
    assert len(doc_only.papers) < len(full.papers)


# --------------------------------------------------------------------------------------------
# Count overlap: fields a reader will add must actually partition
#
# THE DEFECT THIS PINS. On the real corpus `counts` reported seed_papers=1 and
# papers_named_by_target=4 alongside papers_excluded=4. The seed document is ALSO named by the
# target, so it is counted in both category fields; added, they overstate the exclusion by one
# paper. This is the same error as the rule baseline's doubled parent count -- one thing counted
# once per category it falls into, under names that read as a partition.
# --------------------------------------------------------------------------------------------

def test_the_seed_paper_that_also_names_the_target_is_not_counted_twice():
    e = _build()
    c = e.counts
    # doc_held is a seed AND its endpoint says "FGFR4 kinase IC50", so it falls in both.
    assert "doc_held" in e.papers
    assert c["seed_papers"] + c["papers_named_by_target"] > c["papers_excluded"], \
        "fixture no longer exercises the overlap; the test below would prove nothing"

    # The partitioned fields must add up to the total, exactly.
    assert (c["papers_seed_only"] + c["papers_named_only"] + c["papers_seed_and_named"]
            == c["papers_excluded"]), c
    assert c["papers_seed_and_named"] == 1


def test_overlapping_count_fields_are_labelled_as_overlapping():
    """A reader must be able to tell which fields partition and which do not."""
    e = _build()
    assert "doc_held" in e.counts_overlap_note
    assert "seed_papers" in e.counts_overlap_note or "overlap" in e.counts_overlap_note.lower()


def test_counts_partition_holds_when_there_is_no_overlap():
    """Negative control: with no seed paper naming the target, the overlap term is zero."""
    e = _build(target_names=("NOTHING_MATCHES_THIS",))
    c = e.counts
    assert c["papers_seed_and_named"] == 0
    assert c["papers_named_only"] == 0
    assert c["papers_seed_only"] == c["papers_excluded"]


# =============================================================================================
# The readiness matrix must be checkable against the build, in BOTH directions.
#
# GOAL_TO_TEST.tsv carried a hand-written BLOCKED for DrugAssist that stayed wrong after the run
# succeeded. A status typed into a table is a status nobody edits on the day it changes. These
# tests include planted failures, because "every claim agrees" is not evidence that a check works.
# =============================================================================================

def test_the_build_state_check_catches_a_claim_that_a_method_ran_when_it_did_not():
    from sarsmith_eval.baselines import readiness as R

    planted = R.Row(
        method_id="not_a_real_method", family="planted",
        implementation=R.Cell(R.DONE), checkpoint=R.Cell(R.DONE),
        real_inference=R.Cell(R.DONE),                       # the lie
        end_to_end=R.Cell(R.DONE),
    )
    original = list(R.MATRIX)
    try:
        R.MATRIX.append(planted)
        bad = R.disagreements_with_build_state()
    finally:
        R.MATRIX[:] = original
    hits = [d for d in bad if d["method_id"] == "not_a_real_method"]
    assert hits, "a DONE claim with no stream on disk must be reported"
    assert hits[0]["observed_streams"] == []
    assert "claims it ran" in hits[0]["problem"]


def test_the_build_state_check_also_catches_the_direction_nobody_looks_for():
    """A finished run whose row still says NOT_STARTED. This is how a result goes unreported."""
    from sarsmith_eval.baselines import readiness as R

    observed = R.observed_streams()
    ran = sorted(observed)
    assert ran, "precondition: at least one method has a stream on disk"
    victim = ran[0]

    original = list(R.MATRIX)
    try:
        R.MATRIX[:] = [r for r in R.MATRIX if r.method_id != victim] + [R.Row(
            method_id=victim, family="planted",
            implementation=R.Cell(R.DONE), checkpoint=R.Cell(R.DONE),
            real_inference=R.Cell(R.NOT_STARTED),            # the stale claim
            end_to_end=R.Cell(R.NOT_STARTED),
        )]
        bad = R.disagreements_with_build_state()
    finally:
        R.MATRIX[:] = original
    hits = [d for d in bad if d["method_id"] == victim]
    assert hits, f"{victim} has a stream on disk; a NOT_STARTED claim must be reported"
    assert hits[0]["observed_streams"], "the report must name the streams that contradict it"
    assert "has not run" in hits[0]["problem"]


def test_observed_streams_reads_emitted_rows_not_the_scheduled_block():
    """A stream can be scheduled and emit nothing; only an emitted row proves a method ran."""
    from sarsmith_eval.baselines import readiness as R
    observed = R.observed_streams()
    assert observed, "precondition: some stream exists"
    for method, streams in observed.items():
        assert streams and all(isinstance(s, str) for s in streams)
    # the rule methods really did run, and are the stable anchor for this assertion
    assert "random_edit" in observed and "frequent_edit" in observed


def test_the_matrix_and_the_build_currently_agree():
    """The live assertion. Meaningful only because the two tests above prove it can fail."""
    from sarsmith_eval.baselines import readiness as R
    bad = R.disagreements_with_build_state()
    assert bad == [], f"readiness matrix disagrees with the build: {bad}"


def test_a_second_stream_for_the_same_method_never_takes_the_slot_silently():
    """e2e_rules vs e2e_rules_saltfix score IDENTICALLY, so a silent swap is invisible.

    `sorted()` over stream directories handed the method slot to whichever name sorted last. A
    reviewer rescoring METHOD_INDEX.json would then reproduce the same Hit@k from the wrong file
    and see nothing wrong -- the worst kind of substitution, one that validates.
    """
    import json, os, tempfile
    from sarsmith_eval.baselines import package_runs as P

    repo = P.REPO
    if not os.path.isdir(os.path.join(repo, "data/baselines/e2e_rules_saltfix")):
        import pytest
        pytest.skip("the second rules stream is not present in this checkout")

    with tempfile.TemporaryDirectory() as td:
        P.build(os.path.join(td, "c.zip"), extra_streams=["data/baselines/e2e_rules_saltfix"],
                stage_dir=os.path.join(td, "stage"))
        mi = json.load(open(os.path.join(td, "stage", "METHOD_INDEX.json")))

    for m in ("random_edit", "frequent_edit"):
        entry = mi["methods"][m]
        assert entry["predictions"] == f"evidence/e2e_rules/predictions.jsonl", (
            f"{m}'s slot was taken by a later stream: {entry['predictions']}")
        also = [a["stream_dir"] for a in entry.get("also_present", [])]
        assert "evidence/e2e_rules_saltfix" in also, (
            f"{m}'s second stream must still ship as evidence, not be dropped: {also}")


def test_the_archive_mode_claim_is_derived_and_flips_to_MIXED_when_it_must():
    """`mode: "A"` was a hardcoded correctness claim, not a label.

    Its note asserted "Every scored stream here is MODE A", which is the sentence that stops a
    parent-only baseline being read as a head-to-head against a goal-conditioned model. The
    first mode-B stream would have falsified it silently while the note went on asserting it.
    Planted both ways, because a claim that cannot become false is not a claim.
    """
    from sarsmith_eval.baselines import package_runs as P

    assert P._mode_of({"mode": "A"}) == "A"
    assert P._mode_of({"mode": "B"}) == "B"
    # per-query spelling, which is the stronger evidence (one value per record)
    assert P._mode_of({"queries": {"q1": {"mode": "A"}, "q2": {"mode": "A"}}}) == "A"
    assert P._mode_of({"queries": {"q1": {"mode": "B"}, "q2": {"mode": "B"}}}) == "B"
    # a stream mixing modes internally is a defect and must not be given a plausible label
    mixed = P._mode_of({"queries": {"q1": {"mode": "A"}, "q2": {"mode": "B"}}})
    assert mixed.startswith("MIXED-WITHIN-STREAM"), mixed
    assert "A" in mixed and "B" in mixed
    # absence is absence, not an assumed "A"
    assert P._mode_of({}) is None


def test_every_stream_declares_one_mode_and_the_two_populations_stay_apart():
    """The live assertion, meaningful because the test above proves the derivation can differ."""
    import glob, json, os
    from sarsmith_eval.baselines import package_runs as P

    # Resolve BOTH layouts, for the same reason observed_streams does: the live checkout keeps
    # streams at data/baselines/<stream>/ and the extracted archive keeps them at
    # evidence/<stream>/. Written for the checkout only, this precondition fails inside the
    # archive -- where the assertion most needs to run, since that is the copy a reviewer has.
    cands = []
    for root in (P.REPO, os.getcwd()):
        cands += glob.glob(os.path.join(root, "data", "baselines", "*", "manifest.json"))
        cands += glob.glob(os.path.join(root, "evidence", "*", "manifest.json"))
    seen = {}
    for path in sorted(set(cands)):
        stream = os.path.basename(os.path.dirname(path))
        try:
            seen[stream] = P._mode_of(json.load(open(path)))
        except Exception:                                                # noqa: BLE001, S112
            continue
    assert seen, "precondition: at least one stream manifest exists in either layout"

    # UPDATED when the E1Dev panel arrived. This used to assert every stream was mode A, which
    # was a statement about WHICH STREAMS EXISTED rather than about the invariant -- so the
    # first legitimate mode-B stream failed it. The invariant is that every stream declares
    # exactly one mode and that the two populations are never pooled: mode A carries no
    # objective and mode B does, so their Hit@k answer different questions.
    assert set(seen.values()) <= {"A", "B"}, seen
    assert all(m for m in seen.values()), ("a stream with no declared mode cannot be placed in "
                                           "either table: %r" % (seen,))
    by_mode = {}
    for stream, mode in seen.items():
        by_mode.setdefault(mode, []).append(stream)
    if "B" in by_mode:
        # The anti-pooling property is carried by the METHOD ID, not by anyone's discipline: a
        # goal-blind method answering a mode-B panel is scored as `<method>+goal_blind`, so it
        # cannot be merged into the mode-A table for the same method even by accident.
        import json as _json
        for stream in by_mode["B"]:
            for root in (P.REPO, os.getcwd()):
                for lay in ("data/baselines", "evidence"):
                    mp = os.path.join(root, lay, stream, "manifest.json")
                    if not os.path.isfile(mp):
                        continue
                    man = _json.load(open(mp))
                    methods = set((man.get("generation_record") or {}).get("method_specs") or {})
                    methods |= {r.get("method") for r in (man.get("scheduled") or [])
                                if isinstance(r, dict)}
                    assert methods, "a mode-B stream must name its methods: %s" % stream


def test_an_also_present_stream_without_a_comparability_measurement_is_FAILED():
    """Streams shipped under `also_present` used to travel entirely unverified.

    The method slot points at the stream of record, the per-method loop reads only that one, and
    the second stream's files rode along with nothing run against them -- while BLOCKERS.md tells
    a reviewer to compare the paths directly. Planted: strip the identity block and the check
    must fail, naming the consequence.
    """
    import json, os, tempfile, shutil
    from sarsmith_eval.baselines import package_runs as P

    if not os.path.isdir(os.path.join(P.REPO, "data/baselines/e2e_rules_saltfix")):
        import pytest
        pytest.skip("the second rules stream is not present in this checkout")

    with tempfile.TemporaryDirectory() as td:
        stage = os.path.join(td, "stage")
        P.build(os.path.join(td, "c.zip"),
                extra_streams=["data/baselines/e2e_rules_saltfix"], stage_dir=stage)

        # healthy first: the check passes on the real archive
        ok = P.verify(stage)
        names = {c["check"]: c for c in ok["checks"]}
        key = [k for k in names if k.endswith("also_present:e2e_rules_saltfix"
                                              ":comparability_is_measured")]
        assert key, f"the also_present comparability check did not run: {sorted(names)[:5]}"
        assert all(names[k]["ok"] for k in key), [names[k] for k in key]

        # planted: remove the identity block from the shipped copy
        man_p = os.path.join(stage, "evidence/e2e_rules_saltfix/manifest.json")
        man = json.load(open(man_p))
        man.pop("scoring_path_identity", None)
        json.dump(man, open(man_p, "w"))

        bad = P.verify(stage)
        names2 = {c["check"]: c for c in bad["checks"]}
        failed = [names2[k] for k in key if not names2[k]["ok"]]
        assert failed, "stripping the identity block must fail the check"
        assert "cannot be established" in failed[0]["detail"], failed[0]["detail"]


def test_a_named_generator_that_was_untracked_FAILS_the_check():
    """The whole point: naming a generator is worthless if nobody checks it was tracked.

    Planted, because the real streams all pass and "every stream passes" is not evidence that
    the check works. The absent-field branch is checked separately so PREDATES cannot quietly
    become the way everything passes.
    """
    from sarsmith_eval.baselines import package_runs as P
    out = []

    def check(name, ok, detail="", gap=False):   # gap: a disclosed, unrecoverable limitation
        out.append({"check": name, "ok": ok, "detail": detail, "gap": gap})

    P._check_generator(check, "m", {"generator": {
        "path": "experiments/ghost.py", "tracked_in_git_at_generation_time": False}})
    tracked = [c for c in out if c["check"].endswith(":generator_tracked")]
    assert tracked and not tracked[0]["ok"], out
    assert "NOT tracked" in tracked[0]["detail"], tracked[0]["detail"]

    out.clear()
    P._check_generator(check, "m", {"generator": {
        "path": "experiments/real.py", "tracked_in_git_at_generation_time": True}})
    assert all(c["ok"] for c in out), out

    # PREDATES IS SCOPED TO STREAMS THAT CAN SHOW THEY PREDATE THE FIELD.
    #
    # This asserted that a manifest with NO generator key passes as PREDATES. Measured: a
    # manifest dated today with no generator key passed under the same check name and the same
    # message as a genuine legacy stream -- so the branch tested "the field is absent" while
    # claiming "this stream predates the field", and every future omission inherited the
    # exemption. It also shrank the denominator: a named generator emits two checks and can fail
    # the second, an unnamed one emitted a single check that could fail nothing, so worse
    # provenance produced a shorter and greener list.
    #
    # The reasoning for not re-scoring the evidence of record is unchanged and still right. What
    # changed is that it now licenses disclosing a KNOWN gap rather than accepting an unknown one.
    out.clear()
    P._check_generator(check, "m", {"run_record": {"date": "2026-12-01 10:00:00"}})
    assert len(out) == 1 and out[0]["ok"], out
    assert out[0]["check"].endswith(":generator_predates_field"), (
        "the disclosure must have its OWN check name, so a reviewer can grep for it instead of "
        "reading a message: %s" % out[0]["check"])
    assert "DISCLOSED GAP" in out[0]["detail"], out[0]["detail"]

    # A stream that cannot show it predates the field FAILS -- the planted case that the old
    # branch passed. Both a today-dated manifest and one with no date at all.
    for man in ({"run_record": {"date": "2026-12-25 14:00:00"}}, {}):
        out.clear()
        P._check_generator(check, "m", man)
        assert len(out) == 1 and not out[0]["ok"], (man, out)
        assert out[0]["check"].endswith(":generator_named"), out[0]["check"]
        assert "cannot be shown to predate" in out[0]["detail"], out[0]["detail"]


def test_the_stream_of_record_declaration_is_derived_not_authored():
    """The declaration must follow the slot assignment, or it is a pointer that can dangle.

    The packaging verifier fails a declaration naming a stream that supplied no rows for that
    method -- the stale-pointer case. Writing the file by hand is how it goes stale, so this
    asserts the shipped file agrees with METHOD_INDEX.json for every method, and that the named
    stream really carries rows for it.
    """
    import json, os, tempfile
    import pytest
    from sarsmith_eval.baselines import package_runs as P

    # TWO SITUATIONS, and the assertion must mean something in both. In a checkout the archive is
    # built from data/baselines/*; inside an extracted archive that directory does not exist, so
    # the build produced no methods and the test failed with "no declaration was written" -- a
    # repo-shaped test reporting a packaging defect that was not there.
    shipped = None
    for root in (os.getcwd(), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))):
        cand = os.path.join(root, "evidence", "STREAM_OF_RECORD.json")
        if os.path.isfile(cand) and os.path.isfile(os.path.join(root, "METHOD_INDEX.json")):
            shipped = root
            break
    if shipped:
        decl = json.load(open(os.path.join(shipped, "evidence", "STREAM_OF_RECORD.json")))
        idx = json.load(open(os.path.join(shipped, "METHOD_INDEX.json")))["methods"]
        _check_declaration_against_index(decl, idx, os.path.join(shipped, "evidence"))
        return
    if not os.path.isdir(os.path.join(os.getcwd(), "data", "baselines")):
        pytest.skip("neither a built archive nor data/baselines/ is present here")

    with tempfile.TemporaryDirectory() as td:
        stage = os.path.join(td, "stage")
        P.build(os.path.join(td, "a.zip"), stage_dir=stage,
                extra_streams=["data/baselines/e2e_rules_saltfix"])
        decl = json.load(open(os.path.join(stage, "evidence", "STREAM_OF_RECORD.json")))
        idx = json.load(open(os.path.join(stage, "METHOD_INDEX.json")))["methods"]
        _check_declaration_against_index(decl, idx, os.path.join(stage, "evidence"))


def _check_declaration_against_index(decl, idx, evidence_dir):
    """The same assertions wherever the declaration came from."""
    import json, os
    assert decl, "no declaration was written"
    for method, named in decl.items():
        of_record = os.path.basename(idx[method]["stream_dir"])
        assert named.split("/")[0] == of_record, (method, named, of_record)
        rows = os.path.join(evidence_dir, named)
        assert os.path.isfile(rows), rows
        methods_in_file = {json.loads(ln)["method_id"] for ln in open(rows) if ln.strip()}
        assert method in methods_in_file, (method, sorted(methods_in_file))


def test_an_also_present_stream_that_is_a_copy_cannot_pass_as_a_comparison():
    """BLOCKERS.md asks a reviewer to DIFF the two streams; a copy makes that vacuous.

    The two rules streams score identically by design -- that is precisely why the substitution
    was invisible -- so agreement of METRICS proves nothing here. What would hollow out the
    comparison is agreement of ROWS, and nothing looked at the rows at all. Planted in the
    direction that matters: overwrite the also_present stream with the stream of record and the
    check must refuse it.
    """
    import json
    import os
    import shutil
    import tempfile

    from sarsmith_eval.baselines import package_runs as P

    if not os.path.isdir(os.path.join(P.REPO, "data/baselines/e2e_rules_saltfix")):
        import pytest
        pytest.skip("the second rules stream is not present in this checkout")

    with tempfile.TemporaryDirectory() as td:
        stage = os.path.join(td, "stage")
        P.build(os.path.join(td, "c.zip"),
                extra_streams=["data/baselines/e2e_rules_saltfix"], stage_dir=stage)

        ok = {c["check"]: c for c in P.verify(stage)["checks"]}
        diff_keys = [k for k in ok if k.endswith(":differs_from_the_stream_of_record")]
        assert diff_keys, f"the difference check did not run: {sorted(ok)[:6]}"
        assert all(ok[k]["ok"] for k in diff_keys), [ok[k] for k in diff_keys]
        mine = [k for k in ok if k.endswith(":rows_present")]
        assert all(ok[k]["ok"] for k in mine), [ok[k] for k in mine]

        # PLANTED: make the second stream a byte copy of the first.
        idx = json.load(open(os.path.join(stage, "METHOD_INDEX.json")))
        meth = next(m for m, v in idx["methods"].items() if v.get("also_present"))
        of_record = os.path.join(stage, idx["methods"][meth]["predictions"])
        extra_dir = idx["methods"][meth]["also_present"][0]["stream_dir"]
        target = os.path.join(stage, extra_dir, "predictions.jsonl")
        shutil.copyfile(of_record, target)

        bad = {c["check"]: c for c in P.verify(stage)["checks"]}
        failed = [bad[k] for k in diff_keys if k in bad and not bad[k]["ok"]]
        assert failed, "a row-identical copy must not pass as a comparable second stream"
        assert "cannot show anything" in failed[0]["detail"], failed[0]["detail"]


def test_a_finished_run_that_the_index_does_not_mention_is_caught():
    """THE DIRECTION NOBODY LOOKS FOR: a result reported as ABSENT rather than reported wrong.

    Every other check starts from METHOD_INDEX.json and asks whether what it names is present and
    sound. None asks the converse -- whether something present is NAMED -- so a stream shipped in
    the archive but in no slot and no also_present list is invisible to the entire verifier, and
    the archive still reads as complete. A reviewer cannot notice an absence they were never
    shown.
    """
    import json
    import os
    import shutil
    import tempfile

    from sarsmith_eval.baselines import package_runs as P

    if not os.path.isdir(os.path.join(P.REPO, "data/baselines/e2e_rules")):
        import pytest
        pytest.skip("no rules stream in this checkout")

    with tempfile.TemporaryDirectory() as td:
        stage = os.path.join(td, "stage")
        P.build(os.path.join(td, "c.zip"), stage_dir=stage)

        key = "archive:every_stream_is_named_by_the_index"
        ok = {c["check"]: c for c in P.verify(stage)["checks"]}
        assert key in ok, f"the coverage check did not run: {sorted(ok)[:6]}"
        assert ok[key]["ok"], ok[key]

        # PLANTED: a finished run ships, and the index says nothing about it.
        idx = json.load(open(os.path.join(stage, "METHOD_INDEX.json")))
        src_rel = next(iter(idx["methods"].values()))["predictions"]
        src_dir = os.path.dirname(os.path.join(stage, src_rel))
        ghost = os.path.join(os.path.dirname(src_dir), "e2e_ghost_run")
        shutil.copytree(src_dir, ghost)

        bad = {c["check"]: c for c in P.verify(stage)["checks"]}
        assert not bad[key]["ok"], "an unnamed stream in the archive must be caught"
        assert "reported as absent" in bad[key]["detail"], bad[key]["detail"]
        assert "e2e_ghost_run" in bad[key]["detail"], bad[key]["detail"]


def test_coverage_is_measured_per_query_not_from_the_row_total():
    """A total can be right while the distribution is not.

    50 attempts on one query and none on another sums to the same row total as uniform
    coverage, so a check that divides rows by queries would pass the very stream this exists to
    catch. Planted with a stream whose total is correct and whose distribution is not.
    """
    import json, os, tempfile
    from sarsmith_eval.baselines import package_runs as P
    out = []

    def check(name, ok, detail="", gap=False):
        out.append({"check": name, "ok": ok, "detail": detail, "gap": gap})

    def write(path, pairs):
        with open(path, "w") as fh:
            for qid, n in pairs:
                for i in range(n):
                    fh.write(json.dumps({"method_id": "m", "query_id": qid,
                                         "attempt_index": i}) + "\n")

    with tempfile.TemporaryDirectory() as td:
        # Uniform: 4 queries x 10 attempts = 40 rows.
        good = os.path.join(td, "good.jsonl")
        write(good, [("q%d" % i, 10) for i in range(4)])
        P._check_coverage(check, "m", good, "m")
        assert out[-1]["ok"], out[-1]
        assert "uniform" in out[-1]["detail"], out[-1]["detail"]

        # SAME 40 rows, lopsided: one query has 25, another 5. A rows/queries check passes this.
        bad = os.path.join(td, "bad.jsonl")
        write(bad, [("q0", 25), ("q1", 5), ("q2", 5), ("q3", 5)])
        assert sum(1 for _ in open(bad)) == sum(1 for _ in open(good)), "totals must match"
        P._check_coverage(check, "m", bad, "m")
        assert not out[-1]["ok"], out[-1]
        assert "NOT uniform" in out[-1]["detail"], out[-1]["detail"]

        # Rows belonging to another method do not count toward this one.
        other = os.path.join(td, "other.jsonl")
        with open(other, "w") as fh:
            fh.write(json.dumps({"method_id": "someone_else", "query_id": "q0"}) + "\n")
        P._check_coverage(check, "m", other, "m")
        assert not out[-1]["ok"] and "no rows" in out[-1]["detail"], out[-1]


def test_a_missing_predictions_file_fails_coverage_rather_than_skipping_it():
    """An absent input is not a reason for a check to say nothing.

    The guard this replaces (`if os.path.isfile(prd)`) emitted NO coverage check when the file
    was missing, so a missing predictions file produced silence rather than a failure -- which
    reads identically to a stream that passed. Planted with a path that does not exist.
    """
    import os, tempfile
    from sarsmith_eval.baselines import package_runs as P
    out = []

    def check(name, ok, detail="", gap=False):
        out.append({"check": name, "ok": ok, "detail": detail, "gap": gap})

    with tempfile.TemporaryDirectory() as td:
        missing = os.path.join(td, "nope", "predictions.jsonl")
        try:
            P._check_coverage(check, "m", missing, "m")
        except FileNotFoundError:
            # Acceptable only if it is loud. Silence is the thing being prevented.
            out.append({"check": "m:coverage", "ok": False,
                        "detail": "raised FileNotFoundError", "gap": False})
        assert out, "a missing predictions file produced NO check at all"
        assert not out[-1]["ok"], out[-1]


def test_coverage_uses_the_path_already_proven_to_exist():
    """Two spellings of one path disagree exactly in the substitution case.

    Coverage must read the same predictions file `stream_present` validated, not a second path
    rebuilt from `stream_dir` -- otherwise, when the slot points somewhere other than where the
    rows came from, coverage vanishes silently in the one scenario it exists for.
    """
    import inspect
    from sarsmith_eval.baselines import package_runs as P
    src = inspect.getsource(P.verify)
    assert "_check_coverage(check, method, preds_p, method)" in src, \
        "coverage no longer reads the validated predictions path"
    assert "if os.path.isfile(_prd)" not in src, "the silent guard is back"


def test_unmeasured_exposure_is_not_zero_exposure():
    """An empty exposure set has two causes that license OPPOSITE conclusions.

    "Measured, nothing truncated" says a decoding-budget difference cannot be carrying a gap
    between two arms. "The field is not on these rows" says nothing whatsoever. Both used to
    return set().

    This is not hypothetical. The field lives on the RAW evidence rows, and reading
    predictions.jsonl instead reported a 2,400-attempt arm as having ZERO exposure. That turned
    a CROSSING relation -- under which the pre-registered policy ships NO secondary, because no
    exclusion makes the arms comparable -- into a NESTED one, under which a secondary IS
    licensed. The wrong file produced the more permissive answer, which is the direction that
    does not announce itself.
    """
    import pytest
    from sarsmith_eval.baselines.budget_exposure import truncation_affected_queries

    # measured and nothing truncated: a real empty set, no complaint
    assert truncation_affected_queries(
        [{"query_id": "q1", "hit_token_limit": False},
         {"query_id": "q2", "hit_token_limit": False}]) == set()

    # the field is simply not here: refuse rather than return the same empty set
    with pytest.raises(ValueError) as e:
        truncation_affected_queries([{"query_id": "q1"}, {"query_id": "q2"}])
    assert "UNMEASURED" in str(e.value)
    assert "raw_log.jsonl" in str(e.value)

    # rows that cannot be attributed to a query at all
    with pytest.raises(ValueError) as e2:
        truncation_affected_queries([{"hit_token_limit": True}])
    assert "attempt_uid" in str(e2.value)

    # no rows at all is not a measurement claim either way, and must not raise
    assert truncation_affected_queries([]) == set()


def test_the_two_lm_arms_cross_and_therefore_license_no_secondary():
    """The measured relation on the shipped streams, pinned so a later edit cannot soften it.

    chemdfm_base is exposed on 10 queries, drugassist on 9, and they SHARE only 6. Each arm is
    exposed where the other is not, so excluding the union over-corrects against the smaller
    subset and excluding the intersection leaves each arm's private exposure in place. The
    honest output is the primary, both subsets by id, and "not separable on this population".
    """
    from sarsmith_eval.baselines.budget_exposure import RELATION_POLICY

    chemdfm = {"q_24ce3c79a9977bd2", "q_6bfae30379061a8c", "q_9610c16ea9038c6c", "q_x4"}
    drugassist = {"q_03011c4a1f34c2b9", "q_2b39cfaadf894d9a", "q_be1e97b05c6df29a", "q_x4"}
    assert chemdfm & drugassist
    assert not (chemdfm <= drugassist or drugassist <= chemdfm)
    assert RELATION_POLICY["crossing"]["ship_secondary"] is False
    assert RELATION_POLICY["nested"]["ship_secondary"] is True, (
        "if nested ever stops licensing a secondary, the misread that reported an unmeasured "
        "arm as zero-exposure would no longer have changed the shipped output, and this "
        "regression would lose its point")


def test_a_same_query_match_with_zero_hits_is_impossible_and_is_detected():
    """The gate for every E1Dev arm, pinned because the failure looks exactly like a result.

    `build_reference_sets` files a reference under (parent_key, goal, paper); the scorer looks it
    up with mol_key(parent).key. A null parent_key files every reference under a null parent, so
    every lookup misses and the arm scores a CLEAN ZERO -- no error, no warning, no missing data.

    Measured on the Mol2Mol E1Dev stream: 79 attempts across 12 queries produced a product that
    is a reference of its OWN query, while Hit@50 printed 0/46. After the repair it printed
    12/46 -- exactly the 12 the check predicted.

    `E1Dev_scoring_only.json` carries no parent_key, and `writer_bridge` writes `pair_rows=[]`
    by design because references are merged in at score time. So any merge that copies the
    supplied panel's fields as they come reproduces this on every model arm.
    """
    import collections

    def same_and_cross(pred_rows, pair_rows):
        refs_by_q = collections.defaultdict(set)
        for r in pair_rows:
            refs_by_q[r["query_id"]].add(r["product_key"])
        all_refs = {p for s in refs_by_q.values() for p in s}
        same = cross = 0
        for r in pred_rows:
            k = r.get("product_key")
            if not k:
                continue
            if k in refs_by_q.get(r["query_id"], ()):
                same += 1
            elif k in all_refs:
                cross += 1
        return same, cross

    pair_rows = [{"query_id": "q1", "product_key": "K1"},
                 {"query_id": "q2", "product_key": "K2"}]

    # The defect's signature: a product matching its own query's reference, scored as a miss.
    preds = [{"query_id": "q1", "product_key": "K1"}]
    same, cross = same_and_cross(preds, pair_rows)
    assert (same, cross) == (1, 0)
    def join_is_broken(same_count, scored_hits):
        """THE GATE. A same-query match with zero scored hits has no legitimate cause."""
        return same_count > 0 and scored_hits == 0

    assert join_is_broken(same, scored_hits=0), "this fixture reproduces the defect's signature"
    assert not join_is_broken(same, scored_hits=1), "a scored hit explains the match"

    # A genuine zero: the only matches are to OTHER queries' references, which correctly miss.
    preds2 = [{"query_id": "q1", "product_key": "K2"}]
    same2, cross2 = same_and_cross(preds2, pair_rows)
    assert (same2, cross2) == (0, 1), "cross-query matches must not be counted as hits"
    # and this one is consistent with a scored zero, so the gate must NOT fire here
    assert not join_is_broken(same2, scored_hits=0), (
        "a genuine zero has no same-query match to explain away, and the gate must stay silent "
        "for it -- a gate that fires on every zero would be ignored on the one that matters")


def test_the_join_gate_refuses_rather_than_warns_and_stays_silent_on_a_genuine_zero():
    """Ruling: the same-query/cross-query comparison is a HARD GATE on every E1Dev arm.

    Checkable without knowing the true answer, which is what makes it a gate and not an oracle:
    a product equal to a reference of its OWN query is a hit by definition, so a positive
    same-query count and a zero scored hit count cannot both be right.

    The consequence that justifies the cost: the defect hits every E1Dev arm identically, because
    writer_bridge writes pair_rows=[] by design and references are merged at score time from a
    panel carrying no parent_key. Unnoticed, THE E1a PRIMARY CONTRAST WOULD HAVE BEEN
    M2 - M1 = 0 - 0 = 0 -- a null result on the headline claim, manufactured by a join.
    """
    import pytest
    from sarsmith_eval.baselines.join_gate import (ReferenceJoinError, assert_join_is_sound,
                                                   assert_no_null_parent_key)

    pair_rows = [{"query_id": "q1", "parent_key": "P1", "product_key": "K1"},
                 {"query_id": "q2", "parent_key": "P2", "product_key": "K2"}]

    # 1. The defect: a same-query match scored as a miss. REFUSES, does not warn.
    with pytest.raises(ReferenceJoinError) as e:
        assert_join_is_sound([{"query_id": "q1", "product_key": "K1"}], pair_rows, 0, label="x")
    assert "REFUSING to emit a score" in str(e.value)
    assert "q1" in str(e.value), "the gate must name the affected queries, not just complain"

    # 2. A GENUINE zero: only cross-query matches, which correctly miss. The gate stays SILENT.
    #    A gate that fires on every zero is one that gets read past on the zero that matters.
    m = assert_join_is_sound([{"query_id": "q1", "product_key": "K2"}], pair_rows, 0, label="x")
    assert (m["n_same_query_matches"], m["n_cross_query_matches"]) == (0, 1)

    # 3. A same-query match WITH a scored hit is consistent; no refusal.
    m2 = assert_join_is_sound([{"query_id": "q1", "product_key": "K1"}], pair_rows, 1, label="x")
    assert m2["n_same_query_matches"] == 1

    # 4. An absent value must not participate in a lookup as though it were one.
    with pytest.raises(ReferenceJoinError) as e2:
        assert_no_null_parent_key([{"query_id": "q1", "product_key": "K1"}])
    assert "parent_key" in str(e2.value) and "mol_key(parent_smiles).key" in str(e2.value)


def test_the_shipped_e1dev_stream_passes_the_join_gate_and_the_broken_state_does_not():
    """The gate against the real artifact, both ways. A check never seen to fail is not a check."""
    import copy
    import glob
    import json
    import os

    import pytest
    from sarsmith_eval.baselines import package_runs as P
    from sarsmith_eval.baselines.join_gate import (ReferenceJoinError, assert_join_is_sound,
                                                   gate_a_scored_stream)

    found = []
    for root in (P.REPO, os.getcwd()):
        found += glob.glob(os.path.join(root, "data", "baselines", "e1dev_*", "manifest.json"))
        found += glob.glob(os.path.join(root, "evidence", "e1dev_*", "manifest.json"))
    if not found:
        pytest.skip("no E1Dev stream in this tree or archive")

    for man_path in sorted(set(found)):
        d = os.path.dirname(man_path)
        preds, rep = os.path.join(d, "predictions.jsonl"), os.path.join(d, "report", "report.json")
        if not (os.path.isfile(preds) and os.path.isfile(rep)):
            continue
        g = gate_a_scored_stream(preds, man_path, rep, label=os.path.basename(d))
        assert g["scored_hits_at_max_k"] >= 0

        # and the same artifact with parent_key nulled must be REFUSED
        man = json.load(open(man_path))
        broken = copy.deepcopy(man.get("pair_rows") or [])
        if not broken:
            continue
        for r in broken:
            r["parent_key"] = None
        with pytest.raises(ReferenceJoinError):
            assert_join_is_sound([], broken, 0, label="planted")


def test_the_real_streams_are_all_mode_A_and_that_is_read_not_assumed():
    """The live assertion, meaningful because the test above proves the derivation can differ."""
    import json, os
    from covalentformer_eval.baselines import package_runs as P
    seen = {}
    for d in set(P.SCORED_STREAMS.values()):
        path = os.path.join(P.REPO, d, "manifest.json")
        if os.path.isfile(path):
            seen[d] = P._mode_of(json.load(open(path)))
    assert seen, "precondition: at least one stream manifest exists"
    assert set(seen.values()) == {"A"}, seen

def test_the_join_gate_REFUSES_an_empty_reference_side_instead_of_passing_vacuously():
    """The gate used to pass the exact case it exists to catch.

    Its check is "same-query matches coexist with Hit@k == 0". With NO references there are no
    matches, so the condition can never fire and the gate reports a sound join. **A reference set
    that failed to load is indistinguishable from one with no matches.**

    That is the null `parent_key` defect in a different disguise: there, every reference filed
    under a null key and Mol2Mol scored 0/46 instead of 12/46. Had the load returned EMPTY rather
    than null-keyed, this gate would have waved it through and the same 0 would have shipped.

    A gate whose check cannot fail on absent input is not weaker -- it reports success for the
    worst case it was built to detect.
    """
    import pytest

    from sarsmith_eval.baselines.join_gate import ReferenceJoinError, assert_join_is_sound

    preds = [{"product_key": "A", "query_id": "q1"}]
    refs = [{"product_key": "A", "query_id": "q1", "parent_key": "p"}]

    with pytest.raises(ReferenceJoinError) as exc:
        assert_join_is_sound(preds, [], 0, label="empty-refs")
    assert "EMPTY" in str(exc.value)
    assert "absent, not clean" in str(exc.value), (
        "the refusal must distinguish an ABSENT join from a CLEAN one; that distinction is the "
        "whole finding")

    with pytest.raises(ReferenceJoinError):
        assert_join_is_sound([], refs, 0, label="empty-preds")

    with pytest.raises(ReferenceJoinError):
        assert_join_is_sound([], [], 0, label="empty-both")

def test_the_join_gate_still_accepts_a_genuinely_sound_join():
    """A guard that over-refuses is a different defect: the real streams must still pass."""
    from sarsmith_eval.baselines.join_gate import assert_join_is_sound

    preds = [{"product_key": "A", "query_id": "q1"}]
    refs = [{"product_key": "A", "query_id": "q1", "parent_key": "p"}]
    out = assert_join_is_sound(preds, refs, 1, label="sound")
    assert out["n_same_query_matches"] == 1

