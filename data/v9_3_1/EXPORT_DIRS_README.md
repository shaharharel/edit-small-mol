# Which export directory is which (workstream E, 2026-12-20)

`enumeration_class` was re-derived from the text in violation of CONTRACT.md rule 9e and
contradicted the contract on 914/3,021 pairs (30.3%) of the v9.3 run. Fix 4 deletes the
re-derivation. Both the before and the after are kept, because the before is the regression
baseline that proves nothing ELSE changed.

| directory | exporter | `enumeration_class` | use |
|---|---|---|---|
| `export_v93_run/` | pre-Fix 4 | re-derived from the text (**contradicts the contract on 914 rows**) | REFERENCE ONLY -- the byte-for-byte baseline in `tests/test_v9_3_1_export_values.py::test_the_export_is_otherwise_byte_for_byte_what_it_was`. Do not consume. |
| `export_v92_repr100/` | pre-Fix 4 | re-derived from the text | REFERENCE ONLY. |
| `export_v93_run_fix45/` | Fix 4 + Fix 5 | from `pair_basis` (contract) | **the v9.3 run export to consume** (100 papers, 3,021 pairs) |
| `export_v93_run_dup_fix45/` | Fix 4 + Fix 5 | from `pair_basis` (contract) | the 20 duplicate readings (440 pairs) |
| `export_v92_repr100_fix45/` | Fix 4 + Fix 5 | `unavailable_pre_v9_3_no_pair_basis` on all 2,534 rows | the v9.2 pilot export. The v9.2 cohort records no `pair_basis`, so the class does not exist for it and is NOT back-filled from a proxy. |

Every `*_fix45` directory also carries:

* `_value_agreement.json` -- every exported cell rebuilt from the source record by a declared
  transformation and compared against what is on disk. 545,545 cells over the three cohorts,
  **0 disagreements**.
* `_enumeration_restratification.json` -- old derived class vs contract class, per cohort.
* `_join_and_cosmetic_audit.json` -- ' || ' join reversibility and index alignment (asserted),
  plus repeated-token / footnote-letter / non-numeric-value counts (reported, never repaired).

The only diff between `export_v93_run/` and `export_v93_run_fix45/` is `enumeration_class` on
exactly 914 rows. Same header, same 3,021 pair_uids, every other cell identical.

---

## Measured findings (workstream E, export integrity)

### Fix 4 -- the re-derived enumeration class

| | v9.3 run (100 papers) | duplicate readings (20) | v9.2 pilot (100) |
|---|---|---|---|
| pairs | 3,021 | 440 | 2,534 |
| `pair_basis` populated | 3,021 (100%) | 440 (100%) | **0** |
| contradicting the contract | **914 (30.3%), 86 papers** | 150 (34.1%), 15 papers | not computable |
| `explicit` -> exported `systematically_enumerated` | 638 | 119 | -- |
| `stated_series` -> exported `explicitly_discussed` | 193 | 11 | -- |
| `systematic` -> exported `explicitly_discussed` | 83 | 20 | -- |
| compliant `stated_series` -> `systematically_enumerated` (**NOT violations**) | 690 | 123 | -- |

Class distribution on the v9.3 run: old derived `{systematically_enumerated: 2186,
explicitly_discussed: 835}` -> contract `{systematically_enumerated: 1824, explicitly_discussed:
1197}`. `manuscript/tables/sup_numbers.json :: dist_enumeration_class` currently holds the old
pair and is wrong by 362 pairs in each band. Not edited here (manuscript is out of scope).

### Restratified: applicability by enumeration band, v9.3 run 200-pair audit

Secondary analysis -- the 200 pairs were stratified on the identity-fault prediction, not on
enumeration class, so the design weights estimate a different population and an enumeration band
cuts across the design. Reported raw and design-weighted, with per-band n.

| band | old derived field | contract field |
|---|---|---|
| `explicitly_discussed` | 44/53 = 83.0% (81.4% wtd) | 52/69 = **75.4%** (76.8% wtd) |
| `systematically_enumerated` | 106/147 = 72.1% (73.2% wtd) | 98/131 = **74.8%** (75.0% wtd) |
| gap between bands | **10.9 points** | **0.6 points** |

**The band difference in applicability was largely an artifact of the mis-derived field.** On the
contract's own classes the two bands are indistinguishable on this sample.

### Marked UNAVAILABLE, not corrected

* **E47-bis's 98%-applicable / 79%-firm `systematically_enumerated` band** (and its 88%/85%
  `explicitly_discussed` counterpart). All 125 audited items are v9.2 pilot pairs; the v9.2
  cohort records no `pair_basis`, so the contract class does not exist for any of them. Neither
  the published figures nor any correction of them can be stated. Recovering the estimand means
  re-running the audit on the v9.3 run cohort; back-filling `pair_basis` from the text would
  reinstate exactly the re-derivation rule 9e forbids.
* **A "FIRM" (confidence 4-5) analogue on the v9.3 run.** `AUDIT_CONSOLIDATED_200.csv` records no
  per-verdict confidence.

### Fix 5 -- value agreement over every field

545,545 cells (5,995 pair rows x 91 declared columns) rebuilt from the source records by a
declared transformation and compared against the CSV on disk: **0 disagreements**. All 120
structured records of `data/v9_3_run/workspaces/*/out/*.json` are covered and proven
byte-identical to the two cohort copies. Every one of the 91 columns is declared in `VALUE_SPEC`
with its source field and transform; an undeclared column fails the export.

### Join integrity (asserted) and cosmetics (reported, never repaired)

* source values containing the ' || ' delimiter: **0** (the join is reversible)
* outcome-join cells whose token count != `n_outcomes`: **0**
* `constraints_text` / `constraints_quote` token-count mismatches: **0**
* repeated identical tokens inside one join: common and **legitimate** -- the token is per
  outcome, so five nanomolar endpoints export `nM || nM || nM || nM || nM` (1,061 such `units`
  cells). Not a duplication bug.
* value tokens carrying a trailing footnote letter (`0i`, `1900b`, `33b`): **32** (30 in
  `values_after`, 2 in `values_before`)
* value tokens that are not plain numbers: **3,068** -- `140.0 (98.9-198)`, `6.9 +/- 0.3`, `NSb`.
  `values_before` / `values_after` are FREE TEXT as transcribed. A consumer that casts them to
  float will fail. **Counted, not repaired**: repairing a transcribed value at export is the
  silent transformation this workstream exists to prevent.

### Latent defect, now guarded

`lvl_text` drops a reasoning-level list item whose text is empty (`if x`) while `lvl_quote` keeps
it as an empty token (`x or ''`), so a `constraints` item with a quote but no text would shift
every later quote by one and break the alignment the export's own docstring promises. Measured:
246 constraint items across all three cohorts, **0** with empty text, so it has never fired. The
alignment assertion makes it impossible for it to fire silently; the behaviour is unchanged.

### Deferred / handed off

* **Contract gap for workstream D**: no `pair_basis` value covers "the change is stated at SERIES
  level in prose, with the row-to-row mapping taken from a table". Such pairs are filed as
  `systematic`. Upper bound on the v9.3 run: **218 pairs over 24 papers** carry
  `pair_basis=systematic` with `pair_source=prose`. Contract not edited here.
* **Incoming dependency**: workstream D is adding a required pair field `change_quote_kind`. The
  exporter's `PAIR_FIELD_SOURCES` guard will FAIL the export the moment extractors populate it --
  intentionally. It needs a `PAIR_COLS` column and a `VALUE_SPEC` entry at that point.
