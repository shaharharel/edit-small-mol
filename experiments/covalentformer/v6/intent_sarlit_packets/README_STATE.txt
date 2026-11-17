STATE OF THIS DIRECTORY

records.jsonl            THE POOL DELIVERABLE. 1,373 records in the intent_packet_schema shape,
                         pair_id null: the shipping serial (GI##### in the live task) is assigned
                         by whoever assembles the combined pool, because a serial depends on the
                         whole pool and moves when the other stream's count changes.
                         source_key / mined_key are the join keys and never move.

manifest_heldout.jsonl   author_reason, evidence_quote, outcome, reason_type, transformation, pmid.
                         NEVER rendered. The held-out validation set.

batches_provisional/     1,373 readable pages, rendered through intent_packet_schema with serials
                         assigned over THIS STREAM ALONE. Verified clean: 7 sections in order, no
                         author prose, no outcome, no reason_type, no B-side measurement.
                         READABLE, NOT SHIPPABLE -- the serials are not the pool's.
                         The live labelling task is experiments/covalentformer/v6/
                         labelling_task_g_labeled_intent/, where all 1,373 are shipped on GI#####
                         ids and were independently re-verified clean of prose and B-side data.

records_nobench.jsonl    SUPERSEDED, and not written by this script. It is the 1,373-pair set
                         someone produced by filtering an earlier copy of records.jsonl for
                         benchmark overlap. The filter was right -- this script now applies the
                         same three guards itself and reproduces the identical 1,373 source_keys --
                         but that copy predates the shared schema, so it carries neither
                         `mined_key` (the join field added to stop mis-joins) nor `_evidence` (the
                         B-side payload an adjudicator needs). Use records.jsonl.

heldout_join_literature_REBUILT.json
                         A CORRECTION. The live task's heldout_join.json was built against the
                         earlier 3,682-pair pool; the pool was then rebuilt at 3,135 and every
                         serial moved, so that file mis-joins all 3,135 pairs and disagrees with
                         pair_join.json about the SOURCE of 1,567 of them. This file is the
                         literature half rebuilt the stable way -- GI id -> source_key (from
                         pair_join.json, which matches the shipped pages) -> manifest_heldout --
                         and resolves 1,373 of 1,373. The crystal half needs the same treatment.

census.txt               the resolution/yield census, incl. why the 581 unresolved did not resolve
site_of_change_validation.{txt,json}
                         paper's compound B vs the DEPOSITED compound B: 397/397 on shipping pairs
ligand_crosscheck.json   this resolution vs resolve_ligand_for_literature_pairs.py
dropped.jsonl            all 624 dropped pairs with reasons
