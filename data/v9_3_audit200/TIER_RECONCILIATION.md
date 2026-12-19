# Tier reconciliation — closing 40.88% / 27.97% (workstream A, 2026-12-20)

Two usability tiers in the independent analysis did not reproduce. Both of my readings were
HIGHER, so the gate was missing a condition. It was missing two.

## The predicate, in words

**Tier 1 — "directly applicable, supported and structurally consistent" = 40.88% weighted
(raw 91/200; weighted 1235.1 / 3021.0).**

A pair passes when ALL of:

1. `applicability == implements_or_tests` — strict. The 35 `series_context_only` records do
   NOT pass; they are reported as their own tier and never averaged in.
2. `faithfulness == supported` — strict. **`retrospective` FAILS.** This is the first of the
   two missing conditions.
3. `attribution == correct`.
4. `identity_pair_verified == verified` — positive confirmation of both endpoints.
5. `structural_consistency == consistent`.
6. no numeric sub-field is `bad` (`unknown`/not-checkable still passes).

Denominator: **all 200 sampled pairs**, not the 198 adjudicable. The 2 pairs with no
`identity_product` verdict count as FAILING, not as dropped: a strict tier asks for positive
confirmation, and an unverifiable endpoint is not confirmation. This is the second missing
condition.

**Tier 2 — "+ informative and open-ended" = 27.97% weighted (raw 67/200; weighted
845.1 / 3021.0)** = Tier 1 AND `leakage == informative_open`.

Equivalently in table terms: `joint_usable_strict_retro == 'yes' AND applicability ==
'implements_or_tests'` (+ `leakage == 'informative_open'` for Tier 2), over 200 rows. The
spelled-out six-condition form is asserted equal to this in `metrics_from_table.py`.

## The two-step walk from the earlier reading

| gate | weighted | raw |
|---|---|---|
| broad joint gate AND strict applicability, over 198 adjudicable | 45.51% | 96/198 |
| + faithfulness strictly `supported` (retrospective fails), over 198 | 41.54% | 91/198 |
| + denominator = all 200 sampled pairs | **40.88%** | 91/200 |

## Which conditions bind, and which this sample cannot settle

Rows that fail ONLY that condition (everything else in Tier 1 passing):

| condition | rows | weighted pairs |
|---|---|---|
| applicability == implements_or_tests | 27 | 390 |
| no numeric sub-field is bad | 13 | 285 |
| structural_consistency == consistent | 11 | 213 |
| faithfulness == supported | 10 | 240 |
| attribution == correct | 5 | 54 |
| identity_pair_verified == verified | 1 | 2 |

Two conditions are **non-binding** and cannot be distinguished from their looser forms:
allowing `consistent_under_alternative`, or requiring only `adjudicated_identity_fault == no`,
each still gives 91/200 and 40.88% (the 3 `consistent_under_alternative` rows each fail
another axis). The gate is **identified** by strict faithfulness + the 200 denominator; the
identity and structural wordings are a stated choice this sample cannot adjudicate.

Requiring every numeric field strictly `ok` (not `unknown`) is NOT the condition: it gives
32.18% (61/200).

## Broad vs strict applicability, kept separate

- `series_context_only` and otherwise passing Tier 1: raw 15/200, weighted **6.2%** (186.8/3021).
- Tier 1 with applicability read broadly (`implements_or_tests` OR `series_context_only`):
  raw 106/200, weighted **47.1%** (1421.9/3021).

These are two numbers, reported side by side. Their sum is not a pass rate.

## Fresh 50-paper cohort — yield per paper and per episode

Cohort shape, counted from `data/v9_3_run_export/` and `data/v9_3_run/tasks_fresh/`
(the export's fresh pair count, 1394, is asserted equal to the sampling-design population):

- 50 papers dispatched — **the denominator, zero-yield papers included**
- 48 papers yielded ≥1 pair (2 zero-yield)
- 327 episodes, of which **310 reasoning-bearing** (≥1 of objective/hypothesis/strategy/constraint has text)
- 1394 pairs in the population (68 predicted-faulty + 1326 predicted-clean)

Weighted **within the fresh population only** (fresh sample n = 100):

| tier | raw | weighted rate | est. usable pairs | per dispatched paper | per reasoning-bearing episode |
|---|---|---|---|---|---|
| broad joint usable | 62/100 | 50.0% (697.0/1394.0) | 697.0 | 13.94 | 2.248 |
| Tier 1 | 47/100 | 37.9% (528.7/1394.0) | 528.7 | 10.57 | 1.705 |
| Tier 2 | 31/100 | 21.3% (297.5/1394.0) | 297.5 | **5.95** | 0.960 |

**Tier 2 reproduces the independent analysis exactly: 5.95 open-ended directly-supported
pairs per paper.**

Paper-clustered sensitivity (resample the 30 sampled fresh papers with replacement, 20 000
draws; the paper is the cluster because pairs within a paper share an extractor, a packet and
a reasoning style):

- Tier 1: point 10.57, 95% 6.93–14.42, 90% 7.53–13.84
- Tier 2: point 5.95, **95% 3.01–9.17**, 90% 3.44–8.61 — reproduces the stated ≈2.9–9.0

Neither interval is a precision claim about the extractor: only 30 of the 50 fresh papers
carry a sampled pair, so 20 papers enter solely through the design weights.

## Caveat that applies to every rate above

Predicted-faulty was oversampled 8.2x against a 4.9% base rate. No raw rate is a corpus rate;
the weighted column is the estimate and the raw counts beside it are the evidence.

All numbers regenerate with:
`python experiments/covalentformer/v9_3/metrics_from_table.py`
