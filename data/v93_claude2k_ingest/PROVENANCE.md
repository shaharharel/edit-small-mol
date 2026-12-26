# CF-v93-Claude-2K reference tables — recovered 2026-12-26

Reported unrecoverable after the 2026-12-25 repository loss, with 16 nested archives and
both GPU hosts swept. They were present the whole time under a different name.

    search term used      claude2k / papers.csv        -> 0 hits
    actual path           tables/CF-v93-Claude-2K/     -> 7 parquet tables
    archive               ~/Downloads/SARsmith_recovery_20261225.zip
                            -> archives/CovalentFormer_D5K_review_v1.zip  (89,327,925 B)
                              -> tables/CF-v93-Claude-2K/*.parquet

A grep for the cohort's INGEST name cannot find the cohort's EXPORT name. The directory is
`CF-v93-Claude-2K`; the loader's path is `v93_claude2k_ingest`. Nothing links the two strings.

## Converted to the CSV layout `loader.py` expects, row counts verified both ways

    table              parquet     csv
    papers               2,297   2,297
    readings             2,372   2,372
    episodes            14,041  14,041
    hypotheses           6,533   6,533
    pair_hypotheses     29,981  29,981
    pairs               66,395  66,395   <- the only count EXPECTED_ROWS asserts, matches
    outcomes           155,394 155,394

## Verified through the production entry point, not by inspecting the files

    [join] claude pairs -> episodes      66395/66395 = 1.0000  right_dups=0
    [join] claude pairs -> readings      66395/66395 = 1.0000  right_dups=0
    [join] claude pairs -> papers        66395/66395 = 1.0000  right_dups=0
    [join] claude pair_hypotheses -> hypotheses  29981/29981 = 1.0000  right_dups=0
    cohort: gpt 2991 | claude 2297 | shared 300 | claude fresh 1997 | union 4988

The CSVs are gitignored and are NOT committed: this file records how to regenerate them.
