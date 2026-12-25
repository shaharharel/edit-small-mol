# HAND-WRITTEN overfit panel, v1 — NOT corpus data

16 records written by hand by the training owner on 2026-12-25, purely to unblock the
real-weight overfit gate before the data owner's panel landed. Every row carries
`"engine": "handwritten"` and a `HW-*` paper_id so it can never be mistaken for a
D5K row.

What it is for: proving the model can learn, resume and generate at all. A result on
this panel is a SOFTWARE result. It is not evidence about the corpus, about
generalization, or about any scientific claim, and the overfit gate must be rerun on
the real panel in `data/covf_v93_panels/` when it is available.

Design: short, unambiguous, one completion each; each product is a single clearly
described edit of its parent; no two records share a prompt, so the panel contains no
one-to-many structure (that is tested separately by the one-to-many panel).
All SMILES verified parseable by RDKit and parent != product.
