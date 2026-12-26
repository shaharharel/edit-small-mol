# The 621-row audit file is NOT the builder's PROPOSED_CORRECTIONS.jsonl

I staged `archives/CovalentFormer_D5K_review_v1.zip :: audit/PROPOSED_CORRECTIONS.jsonl`
here because the NAME matched. The builder's own guard refused it:

    LoadError: expected 31 proposed corrections, found 621

It is a different artifact, not a superset to be filtered:

    rows        621  =  v9.3-Claude-2K 321 + v9.3-GPT-3K 300   (a review comparison set)
    schema      after_label, before_label, cohort, correction_provenance, derived,
                discrepancy, endpoint, original, outcome_index, pair_key, paper_id,
                proposed_corrections, units
    MISSING     `applied` and `case_id`, which panels.py:164 and the w4_sample join require

I did NOT filter it to 31. A filter chosen because it yields the expected count is fitting
a number, not recovering a file, and the guard that refused the substitution is the only
reason this was caught rather than shipped.

STILL NEEDED for the quarantine stage, absent from all 16 nested archives and both hosts:
    v93_d5k/PROPOSED_CORRECTIONS.jsonl   31 records, each with applied=false
    v93_d5k/w4_readings.csv
    v93_d5k/w4_sample.json               (optional; skipped when absent)
