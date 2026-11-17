# example_output — the file format, on three real pairs

Three files, the shape of one batch:

```
batch_0000_labA.json    labeller A's file   -> goes in label_out/raw/
batch_0000_labB.json    labeller B's file   -> goes in label_out/raw/
batch_0000.json         the chair's file    -> goes in label_out/
```

**Batch 0000 does not exist.** Batches are numbered from 0001, so nothing here can be mistaken for
real output and nothing here can overwrite real work. The filenames are otherwise exactly the
convention your own files must follow.

## The key is the id from the `PAIR` header

`GI02714`, `GI00050`, `GI00250` — exactly as the packet's header prints it, and nothing else. It is
neutral on purpose: a crystal pair's natural id is visibly two CCD codes (`7ENS 5BX->JE3`) and a
literature pair's is visibly two compound labels and a PMID (`9N3O 14->16 [40035511]`), so an id
built from source material tells a labeller which stream the packet came from — and a labeller who
can see that is one who treats the two streams as two jobs. Since batches deliberately mix them,
the `GI` id is what stops that.

So **do not key a record on anything else.** A natural pair id is the `source_key`; `P00001` and
`L00001` are build-crystal's and build-sarlit's own numberings. None is on your page, and
`verify_output.py` names each as a separate error. `pair_join.json` maps the `GI` id to all three,
for whoever joins the finished labels back to the corpus — which is done by `source_key` or
`builder_pair_id`, because a `GI` id is assigned over the whole pool and moves if the pool is ever
rebuilt.

## These are real pairs and the citations really join

**The ids are real and so are the pairs.** All three are in the shipped pool, at the `GI` ids above
(`source_key`s `7Q5H 92I->8ZL`, `8ARW NQ9->O6L`, `7Y7B II3->IHT`), so you can open their packets and
check every citation in these files against the table it was copied from. Only the *batch number* is
fictional. That is deliberate: a format example with invented
numbers teaches the format and nothing else, and it cannot be checked. These can be, and are —
all three files pass `tools/verify_output.py` and score 100% on every column of
`tools/check_label_rules.py`, including the `ALL` column.

These files pass `tools/verify_output.py` and score 100% on every column of
`tools/check_label_rules.py` when checked against the shipped `packets.jsonl` — which is how they
were verified, not asserted.

## What each one is demonstrating

| pair | what it is in here for |
|---|---|
| `GI02714` (`7Q5H 92I->8ZL`) | **a two-site edit** (rule 1d): a cap is grown *and* a sulfoxide is reduced, and both are named. The anchor is the contact the edit spends; the grown arm gets an **aim** and nothing else, because new atoms have no row in A's table (rule 1c) |
| `GI00050` (`8ARW NQ9->O6L`) | **`fate: retained` as the only honest anchor** (rule 1e). Both changed atoms have rows reading `no contact within 4.0 A`, so there is no spent contact in the table to cite. This is what the brief means by `retained` being legitimate and sometimes the only option — and why a batch where *most* citations are retained is a different thing entirely |
| `GI00250` (`7Y7B II3->IHT`) | **`intent_source: none`, and a REJECT that still carries a reasoning.** A carotenoid in a light-harvesting complex is not a medicinal-chemistry analogue pair. The chair rejects the *pair* and writes the reasoning anyway, because the verdict is a column and an empty reasoning cannot be revisited |

## What labB is demonstrating, which matters more than the format

labB is not a worse copy of labA. It is an **independent** reading, and on `GI02714` it makes the
mistake this round is most exposed to: it attaches `ASN387.ND2`'s packing row to the **new** chain,
when that row belongs to `C21`, the attachment point, which is kept in B.

Note what happens to that citation. `C21` is in `site_of_change`, so `fate: spent` joins; the
residue is real and the row is real. **Every machine check passes.** It is wrong anyway, it is the
29% wrong-atom failure, and the only thing in this pipeline that catches it is the chair reading
the pair against the evidence. `check_label_rules.py` cannot, `check_my_submission.py` cannot, and
neither claims to.

That is also why the two labellers must not see each other's files. labB's reading is wrong and
labB's *disagreement* with labA is the signal that told the chair where to look.

## On the `intent_target` and `intent_kind` fields

Some records here leave them empty, and the chair's file does too. That is correct where
`intent_source` is `none` — there is no aim to point anywhere. `verify_output.py` reports an empty
one as a column, not a failure, because the brief's prose asks for both fields while its own JSON
block omits them; see `tools/_intent_schema.py`.
