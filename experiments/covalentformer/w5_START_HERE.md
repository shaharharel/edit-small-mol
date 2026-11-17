# START HERE

You are writing, for real hit-to-lead steps, **the design reason a medicinal chemist would have had
for making the analogue from the input, in that input's binding site**. One short argument per step
— follow each task's own `word_budget` — plus two short fields.

Each step is two compounds measured in the same assay. The analogue is the more potent one. You are
told that, and by how much, **so that you can find the reason — and your reasoning must never say
it.** `CONTRACT.md` explains why.

If you worked on the previous round, the job is the same and the evidence is larger: the packet now
carries two blocks beside the contact table. Read the contract again anyway — rule 1 has two new
sub-rules and `cited_residues` has a new required field.

Work through these in order.

---

## Step 1 — Read the contract, once, all the way through

`CONTRACT.md`. It is three pages: what you are given, what to write, and the rules. Each rule exists
because somebody wrote something false without it.

## Step 2 — Look at the worked example, and copy its shape

`EXAMPLE_submission.json`, with its packet at `EXAMPLE_packet.json` so you can see which row each
cited number came from. That packet is not assigned to anyone.

**Do not skip this step.** Six trial labellers wrote their first submission without an example and
all six got the shape of `cited_residues` wrong in the same way: `atom` is the **protein** atom —
the part after the dot in a row's `faces` — not your molecule's atom code. One of them produced 63
checker complaints from that single mistake.

## Step 3 — Find your packets

`ASSIGNMENTS.tsv`, one row per packet: `packet_id`, target, how many tasks it holds, how big its
pocket is, the median potency gain. Your coordinator will tell you which `packet_id`s are yours.

Each packet is at `packets/<packet_id>.json`. **Work only from that file.** One packet is one input
molecule and one pocket, carrying several analogues as `tasks` — read the pocket once, then rule on
each edit in it. You need no database, no structure viewer and no journal access.

## Step 4 — Read these four task fields before you reason

They are the ones trial labellers most often missed, each with measured consequences:

| field | why |
|---|---|
| `site_of_change` | which input atoms this edit touches, and the contact row each sits on. If `unresolved` is `true`, the automatic match failed on this pair — work out the edit from the two SMILES yourself and say what you find. |
| `stereo_change` | configuration changes, which the atom-level match cannot see. 13 of 33 trial tasks changed a stereocentre and nobody was told; five labels missed a genuine (R)→(S) inversion as a result. |
| `delta_rotatable_bonds` and `analogue_formula` | so you never count by hand. Two trial labels did and both were wrong — "one rotatable bond is removed" for a net zero, "three" for a net two. |
| `growth_rows_at_edit_site` | which growth rows, if any, belong to **this** edit. If it is empty, no growth row is the reason for this task; see rule 1c. |

## Step 5 — Write

One JSON file per packet. A JSON **array** with one object per task, per `CONTRACT.md`.

Save it as: `submissions/<packet_id>__<your_id>.json`
Example: `submissions/CHEMBL123456__CHEMBL279__mk3.json`

Use the same `your_id` on every packet you do. Lowercase letters, digits, hyphens, underscores only.

## Step 6 — Run the checker. Every time.

```
python check_my_submission.py submissions/<packet_id>__mk3.json
```

It verifies that every residue you name is in **that packet's** tables with the atom and distance
you quoted, that each citation's `role` is supported by the right block, that a `grown_toward` claim
is physically possible from an anchor the edit kept, that an `available_not_taken` actually says the
shelf was declined, that your numbers are ones you can point at, that you do not state the potency
outcome, and that you do not promote a packing contact into a bond. Length is a note, not a gate.

A file that fails is returned to you, not rejected — fix it and run it again.

`OK` means we will accept the file. It does **not** mean the chemistry is right; the checker cannot
judge that. In the trial, three independent reviewing chemists found 14 of 33 checker-passing labels
materially wrong or incomplete, and almost every one was a change the label failed to mention rather
than a rule it broke. **Name every change before you reason about any of it.**
