"""M0-HSY complete: PARTIAL is withdrawn, SELECTED stands, and the two are not the same defect.

PARTIAL said the denominator was still growing. SELECTED says the scored attempts are a subset chosen
by the arm's OWN output-format success. Completing the panel discharges the first and cannot touch the
second -- which is the whole reason they were carried as two annotations rather than one.
"""
import json
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PANEL = os.path.join(ROOT, "data", "e2dev_reasoning_panel")
TABLE = os.path.join(PANEL, "REASONING_EVAL_TABLE_E2DEV.txt")


@pytest.mark.skipif(not os.path.exists(TABLE), reason="table not rendered in this tree")
def test_the_completed_table_carries_SELECTED_and_no_longer_carries_PARTIAL():
    t = open(TABLE).read()
    assert "SELECTED DENOMINATOR" in t, "the format-selection caveat must survive completion"
    assert "PARTIAL --" not in t, "the growing-denominator caveat must be gone once the panel is full"
    # The dagger must still be attached to the frozen arm's cells.
    row = [l for l in t.splitlines() if l.strip().startswith("M0-HSY")]
    assert row, "the frozen arm must still appear"
    assert "†" in row[0], "SELECTED's marker must still mark its cells"
    assert "*" not in row[0], "PARTIAL's marker must be gone from its cells"


@pytest.mark.skipif(not os.path.exists(TABLE), reason="table not rendered in this tree")
def test_SELECTED_is_QUANTIFIED_rather_than_merely_asserted():
    """A word is not a measurement. The note must carry the parse rates that make it concrete."""
    t = open(TABLE).read()
    assert "5.4%" in t and "93.9%" in t, (
        "the selection must be stated as a number: the frozen arm is scored on 272 of 5,000 generated "
        "attempts against the trained arm's 93.9%")


@pytest.mark.skipif(not os.path.exists(os.path.join(PANEL, "E2DEV_REASONING_CONSISTENCY_100_withM0HSY_COMPLETE.json")),
                    reason="complete artifact not in this tree")
def test_the_complete_artifact_covers_the_WHOLE_frozen_panel_and_stamps_its_lexicon():
    d = json.load(open(os.path.join(PANEL, "E2DEV_REASONING_CONSISTENCY_100_withM0HSY_COMPLETE.json")))
    assert d["lexicon_versions"]["EDIT_VERB"] in ("v1", "v2")
    ra = d["row_accounting"]["M0-HSY"]
    assert ra["rows_scored"] == 100, (
        "at 12 of 12 shards the frozen arm must cover the entire frozen 100; a smaller number means a "
        "shard is missing and the figure is still a partial")
    assert ra["parseable_attempts"] > 0


@pytest.mark.skipif(not os.path.exists(os.path.join(PANEL, "GENERATION_PUBLICATION_VOCABULARY.json")),
                    reason="artifact not in this tree")
def test_the_vocabulary_artifact_records_the_completion_and_keeps_SELECTED():
    d = json.load(open(os.path.join(PANEL, "GENERATION_PUBLICATION_VOCABULARY.json")))
    note = d["THE_FROZEN_CONTROL_DECIDES_THIS"]["frozen_arm_annotations"]
    assert "PARTIAL is withdrawn" in note
    assert "SELECTED STANDS" in note
    # And the frozen arm must still be the one that decides the question.
    assert "NOT evidence of learned publication identity" in \
        d["THE_FROZEN_CONTROL_DECIDES_THIS"]["what_it_costs_the_measurement"]
