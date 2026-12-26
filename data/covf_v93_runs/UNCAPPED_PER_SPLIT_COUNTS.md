# Uncapped panel counts, BOTH quarantine fallback modes (2026-12-26)

Built through the PRODUCTION entry point (`python -m sarsmith_model.data.cli`), not a
synthetic panel, with `--max-train-episodes 0`:

    max_train_episodes_requested 0 | uncapped True | cap_bound False

## THE TABLES BELOW CANNOT PRICE publication_level. READ THIS FIRST.

    of the 14 implicated publications, present in the BUILT TRAIN panel   0
    of the 14, present in the BUILT DEV panel                             1
    where the other 13 are:  11 TEST (sealed), 1 ABSENT from the assignment,
                             2 assigned train but not surviving into the built train panel

**This entry point builds TRAIN and DEV only. 11 of the 14 publications are in the sealed
TEST split, so the entire measurable difference between the modes here is ONE publication and
19 dev records.** A reader comparing the two tables would conclude the modes barely differ.
That is a SCOPE artifact: the cost of publication_level falls almost entirely on the split
these tables do not contain. A comparison tool's scope is part of its result.

**The decision figure is NOT in this file.** It is 11 of 706 sealed test publications (1.56%)
and 797 raw pair rows against 23 confirmed defective pairs.

## Per-split counts

    mode=pair_level           (benchmark composition UNCHANGED)
    split     pubs episodes  records prompts    hyps   strats   prods    XGHSY
    train      913     1261     9659    2417    1239     1256    9035     9626
    dev         54       64      447     116      64       64     415      443

    mode=publication_level    (benchmark composition CHANGED)
    split     pubs episodes  records prompts    hyps   strats   prods    XGHSY
    train      913     1261     9659    2417    1239     1256    9035     9626
    dev         54       64      428     117      64       64     396      424

TRAIN IS BYTE-FOR-BYTE IDENTICAL under both modes. Only dev moves: −19 records, −19 products.

XGY (distinct parent+objective+product) = 9,626 for train, equal to XGHSY, so on this panel
the hypothesis and strategy add no further distinction beyond the product.

## Population-level difference

    pair_level          identity_defect_quarantine  any=13   first=10   BROAD=116,750
    publication_level   identity_defect_quarantine  any=428  first=339  BROAD=116,421

BROAD falls by 329 rows under publication_level.

## Scale against the capped panel actually trained on

    capped (what the production arms saw)   3,647 records | 849 prompts | 3,467 products
    UNCAPPED train                          9,659 records | 2,417 prompts | 9,035 products
                                            2.65x records | 2.85x prompts | 2.6x products

This is the full-coverage sizing. A fixed budget of 324 steps x 16 = 5,184 example-slots
cannot cover 9,659 records, which is why fixed-budget and full-coverage are separate
experiments with separate denominators.

## The three recorded shortfalls, resolved

    n_headline_rows                                   139,360
    held_out_programme_rows_removed_after_build           456
    139,360 - 456                                     138,904  = the recorded manifest count
    BROAD.n                                           116,750  EXACT (was 364 short)

**The 456 was never missing data.** It is held-out-programme rows removed AFTER the
population build, so the manifest was counted at a later stage than the published headline --
two stages, not two amounts. The 364 genuinely was the degraded Claude cohort and is now
exact. Corpus-side reconciliation being EXACT did not prove this; the stage accounting did.

## An absence reported as an absence

    AUDITED: {available: False, n: 0, reason: 'w4_readings.csv absent'}

The production code marks the population unavailable and names its missing file, rather than
reporting n=0 as a measurement. Any consumer must test `available`, not truthiness of `n`.
