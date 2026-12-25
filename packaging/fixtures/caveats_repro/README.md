# caveats-check reproduction (built by infer-owner, 2026-12-25)

Five evidence roots for `packaging/verify_package.py`'s `caveats` check. Each is a real
`report.json` + prediction stream produced by `covalentformer_model.writer_bridge.score`,
differing only in where the run-level statements live.

Run each (the report must be written OUTSIDE the evidence root -- the verifier refuses
to write inside what it verifies, correctly):

    python3 -I packaging/verify_package.py --code . --evidence <dir> --report _out/<dir>.json

| dir              | what it is                                            | required |
|------------------|-------------------------------------------------------|----------|
| good             | sidecar present, the shipped shape                     | OK       |
| defect           | sidecar DELETED, report untouched -- THE BUG'S SHAPE   | FAIL     |
| empty_sidecar    | sidecar exists, carries none of the required keys      | FAIL     |
| only_in_report   | a genuine run-level key, but only inside report.json    | FAIL     |
| mock_stream      | mock_predictions.jsonl only: a dry run, not a scored run| OK, 0 runs |

`defect` is the one that matters: three successive versions of the check reported OK on it.
A recursive strip of a whole manifest is a WEAKER control, because it removes the colliding
key along with the artifact under test.

`mock_stream` must report OK *with the scored-run count visible*. A silent OK there is
indistinguishable from a detector that missed the run, which is exactly how cause 1 hid.
