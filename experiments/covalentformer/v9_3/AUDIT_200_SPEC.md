# 200-pair joint audit — specification (frozen before launch)

Scope: the independent audit that accompanies the 50+50+20 validation run. Nothing here is a new
preflight; it fixes what the audit must RECORD so the results are not circular.

## 1. Why the identity measurement had to change

The automated quarantine is **built from the identity verdicts**: `build_quarantine()` consumes the
adjudicated verdicts and quarantines on `contradicted` or `source_conflict`. Therefore:

- quarantined identity accuracy (40.9%, 9/22) is the quarantine restating its own input, and
- retained identity accuracy of **exactly 100%** (147/147) is a TAUTOLOGY, not a measurement: every
  known contradiction was removed by definition.

Neither may be cited as evidence that the quarantine works. The independent channels -- faithfulness,
consistency, leakage, written by separate validators with no access to quarantine status -- are the
only non-circular evidence currently available, and they agree directionally (quarantined records
leak 37.5% vs 12.2% at the deepest rung, on 8 records).

## 2. The fix: freeze predictions, blind the auditors, then measure precision and recall

`data/v9_3_applicability/QUARANTINE_PREDICTIONS.frozen.json` holds the automated quarantine
PREDICTIONS -- 244 records, 194 removing -- frozen **before any independent adjudication of the fresh
50 papers exists**. SHA256 `c641d256c117a88c`.

**Blinding rule (binding).** No auditor packet may carry pair_uid-keyed quarantine status, scope,
reason strings, sweep tier or `flagged_labels`. Adjudication is recorded independently and joined to
the frozen predictions **only at scoring time**. An auditor who can see the prediction cannot produce
an independent one.

## 3. Required reporting strata — identity

Reported separately, never merged:

| # | stratum | what it answers |
|---|---|---|
| 1 | **before quarantine** | accuracy and coverage over all retained pairs, no exclusions |
| 2 | **after automated quarantine, before manual corrections** | what the automated layer alone delivers |
| 3 | **precision and recall of the automated quarantine vs independent adjudication** | does the automated layer catch real faults, and at what false-positive cost |
| 4 | **final usable yield after adjudicated corrections** | the number the production decision rests on |

Stratum 3 is the point of the whole exercise and is **only meaningful because the predictions were
frozen first.** Precision = adjudicated-faulty among predicted-faulty. Recall = predicted-faulty
among adjudicated-faulty. Both with paper-clustered intervals and raw counts; neither as a bare rate.

## 4. Endpoint level AND pair level, both reported

**Coverage and accuracy are reported at BOTH levels.** A **fully verified pair requires BOTH
endpoints verified** -- that is the pair-level definition and it is strictly harder than the endpoint
average. v9.2 reference, for the same records:

- endpoint level: coverage 84.5% (169/200), accuracy of covered 92.3% (156/169)
- pair level, both endpoints verified: **72/100**

The gap between 92.3% and 72% is why both levels must appear. An endpoint-level figure alone
overstates how many pairs are actually usable for training.

## 5. Other axes on the same 200 records

Applicability, faithfulness, attribution, informativeness, leakage (deepest populated rung, reported
over reasoning-bearing records with the denominator named), and **structural edit-versus-rationale
consistency scored by hand** -- standing in for the deferred automated detector (Amendment 6; no
report may claim automated structural detection exists).

**Numerical outcome verification against the source PDFs** is included: the recovered value columns
have never been checked for numerical CORRECTNESS beyond one spot-check, and
`value_column_recall = 1.00` is conditional on the table being recovered at all (13-14 of 100).

**40 records are double-scored** by independent auditors for reader agreement.

## 6. Reporting discipline carried from the amendments

- Yield as median, mean and trimmed mean; **raw, eligible and independently validated yield
  separately**; first-attempt checker failures separately from final submission validity.
- Targets get one of **MET / MISSED / UNCERTAIN** (Amendment 5). `UNCERTAIN` is never a pass.
- Any rate improvement states whether it came from the numerator or the denominator (Amendment 5,
  after the correction layer's +6.27pp proved to be denominator-only with usable pairs 37 -> 37).
- The primary unit is **independently audited, reasoning-bearing, usable examples PER PAPER**
  (Amendment 6); matched-pair analysis is supplementary.
