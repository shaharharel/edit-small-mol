# HAND-WRITTEN one-to-many panel, v1 — NOT corpus data

20 rows written by hand by the training owner on 2026-12-25 to exercise the
one-to-many stress gate before the data owner's panel landed. Every row carries
`"engine": "handwritten"`; `HWM-*` are multi-reference groups, `HWS-*` the matched
single-answer controls.

Structure, by design:
- 3 multi-reference groups with 4, 3 and 2 distinct valid products. X/G AND H/S are
  identical inside a group, so the group is ONE prompt for M1 (X/G) and ONE prompt for
  M3-M (X/G/H/S) alike.
- 1 synthetic repeated-label imbalance group (HWM-04): one product appears on 6 rows
  against two singletons, so row-uniform sampling gives it 6x the weight while grouped
  sampling gives the three distinct references equal rotation.
- 4 matched single-answer controls, same shape, exactly one reference each.

A result on this panel is a SOFTWARE result about samplers and collapse, not evidence
about the corpus. Rerun on the real panel when it lands.
