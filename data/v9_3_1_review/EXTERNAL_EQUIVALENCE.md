# External task equivalence to the internal release candidate

The external confirmation must differ from the internal task in **who performs the extraction and
nothing else**. Any other difference is an uncontrolled variable that makes a quality difference
uninterpretable. This records every component, what each side receives, and the justification for
every difference.

Package: `~/Downloads/covalentformer_labelling_task/v931_confirmation_SEND/`

---

## Equivalence table

| Component | Internal task | External task | Difference and justification |
|---|---|---|---|
| **Scientific instructions** | `EXTRACTION_INSTRUCTIONS.md`, `VOCABULARY_REFERENCE.md` | The same two files, byte-for-byte, plus `README.md`, `THE_SCIENTIFIC_TASK.md`, `COMMON_MISTAKES.md`, `CHECKLIST.md`, `SUBMITTING.md` | **Added navigation and explanation only.** The added documents introduce no rule, threshold or obligation absent from the contract; they explain existing requirements for a reader with no project context. Audited against the contract — see "Audit of added documents" below, which found and removed one invented rule. |
| **Contract** | `CONTRACT.md`, frozen | The same contract, as `RULES.md`, with internal appendices removed and 24 internal paper ids replaced by DOI | Identical rule text. Enum block digest `fe6685c98bbab42c`, 19 fields, verified byte-identical between the internal contract and the shipped edition. Appendices B and B2 are internal audit history, carry no rule, and name internal papers. |
| **Input evidence** | Repaired packet (text, tables, compound labels), source PDF, rendered pages for lost tables | The same packet, the same PDF, the same rendered pages | **No difference.** Packets built by one run of one builder over all 50 papers; 60 packets, 60 PDFs, 51 page images shipped. Render paths rewritten to package-relative so they resolve outside the repo. |
| **Checker behaviour** | `check_my_submission.py` + `outcome_semantics.py` | The same two files with internal identifiers removed from comments and three message strings | **Proven equivalent, not assumed.** Identical finding codes, severities and locations on **59/59** available submissions, and identical results on the regression fixtures: **293 passed / 9 xfailed / 29 xpassed** under both. All 13 shipped copies byte-identical to each other. |
| **Output schema** | 18 episode / 19 pair / 11 outcome fields | The same fields | **No difference.** `SCHEMA.md` and `template_empty.json` are *generated from an accepted submission*, so they cannot drift from the schema. |
| **Extraction workflow** | Read packet → consult PDF and rendered pages → record → run checker → correct → submit | Identical | **No difference in the work.** The only change is path and execution: each extractor works in its own folder and runs `python3 tools/check_my_submission.py answers/X.json tasks/X.json` from there. |
| **Quality requirements** | 0 errors to be accepted; warnings advisory; eligibility and ambiguity rules per contract | Identical | **No difference.** Acceptance is 0 errors from the shipped checker. No additional gate, no scoring, no second stricter pass. `SUBMITTING.md` states this explicitly so no extractor over-corrects against an imagined standard. |

---

## Differences that do exist, in full

1. **Internal identifiers removed.** 21 confirmation-cohort paper ids, reader ids, record
   coordinates and internal defect codes were present in the shipped tools' comments. One cohort
   paper id sat inside a warning the checker **prints**, so an extractor assigned that paper could
   have been told by our own tool which of its episodes was wrong. All removed; teaching content
   kept in every case.

2. **The byte-identity guarantee was replaced with a stronger one.** Because a printed message had
   to change, the shipped checker is no longer byte-identical to ours. Byte-identity was only ever a
   proxy for "the extractor runs the checker we ran", and that claim is now established directly, by
   agreement of verdicts over 59 submissions and the full fixture suite.

3. **Packaging for standalone execution.** Shared instructions in one folder; twelve isolated
   assignment folders; a coordinator page. No scientific content is carried by this structure.

4. **A coordinator role exists that has no internal counterpart.** `START_HERE.md` instructs the
   coordinating agent not to answer scientific questions, adjudicate, edit submissions or disclose
   duplicates. These prohibitions exist to *preserve* equivalence, not to alter the task.

---

## Audit of added documents against the contract

The added documents were checked claim by claim against the frozen contract. Findings:

- **One invented rule found and removed.** `COMMON_MISTAKES.md`, `THE_SCIENTIFIC_TASK.md` and
  `CHECKLIST.md` all asserted that a rationale shared across a series must be written *identically*
  for each pair. **The contract contains no such requirement.** It was also pointed the wrong way:
  it risked extractors dropping series members, where the contract's own instruction for that row is
  to *extract all qualifying analogues*. Rewritten to state the contract's requirement.
- **One omission found and restored.** The units guidance said "do not convert, do not compute"
  (contract, correct) but omitted the requirement to supply `value_before_normalised` /
  `value_after_normalised` beside the verbatim values when the two are not on the same scale.
- **Verified as genuine contract requirements, not additions:** values recorded as printed; "do not
  convert, do not compute"; `unverifiable` where the paper cannot settle a question;
  `intent_pair_link: unsupported` for a real pair with no stated reason; quotes never repaired.
- **One framing corrected.** "A design decision has three parts and all three must be in the paper"
  was rephrased, because as written it could be read as barring a pair that has no stated reason —
  which the contract explicitly permits and records as `unsupported`.

---

## Reuse for the 3,000-paper extraction

The intent is that production uses **this same distribution package, changing only the assigned
papers**. One change is needed before that holds: `build_labelling_task.py` currently reads its
assignment from the staged confirmation workspaces, so the paper set and the split are not yet
parameters. Everything else — instructions, contract, tools, schema, example, coordinator page and
the contamination checks — is already paper-independent.

---

## Interpreting the result

This confirmation varies **two** things against the internal v9.3 run at once: the methodology
(v9.3.1's intentional improvements) and the performer (external rather than internal). A quality
difference cannot be attributed to either alone. The affected-25 arm is what separates them: those
papers have known internal faults, so recovery there is evidence about the methodology, while the
fresh-25 arm measures external execution on unseen material. Report the arms separately and do not
pool them.

---

## Instructional-example overlap with the evaluation cohort (2026-12-20)

**Decision: the frozen contract ships unmodified.** The overlap below is handled analytically, not by
editing the instructions, so that external extractors read exactly what internal extractors read.
Methodological consistency between the two runs is the primary requirement; a contract edited for the
external run would have made the two arms incomparable in a way no analysis could repair.

### What the overlap is

The contract cites real audited papers as worked examples. **Eleven of the fifty assigned papers are
among them**, and the citation carries the answer: the correct field value, the affected pairs, the
auditor's verdict, and in three cases a verbatim sentence from the paper, which is a search key for
whoever holds the PDF.

| | count |
|---|---|
| Assigned papers cited in the shipped instructions | **11 of 50** |
| Of those, papers assigned to **two** readers (both affected) | 2 — `doc_16893`, `doc_98319` |
| Assigned papers **not** cited anywhere in the instructions | **39 of 50** |
| Duplicate pairs with **neither** reader affected | **8 of 10** |

The eleven: `doc_13344`, `doc_16893`, `doc_17443`, `doc_57816`, `doc_72701`, `doc_76255`,
`doc_76467`, `doc_97455`, `doc_98319`, `doc_121876`, `doc_124288`.

### Why this is not an external-packaging defect

**The internal run has the same property** — 12 of its 100 papers were cited in the contract its
extractors read. The exposure is a property of the methodology, which documents its rules by naming
the cases that produced them. Removing it from the external edition only would have introduced the
asymmetry it was meant to prevent.

### How to use it

- **Primary confirmation metrics: the 39 uncited papers.** This is the independent-execution
  denominator. Report it as 39, not 50.
- **Inter-reader agreement: the 8 clean duplicate pairs.** The 2 affected pairs are reported
  separately; agreement there is inflated, because both readers were given the same answer.
- **The 11 cited papers are evaluated separately** and read as a *ceiling*, not as independent
  execution: they measure whether an extractor can apply an answer it was handed.
- A gap between the 39 and the 11 is expected and is not evidence about external extractors.

### Standing limitation

v9.3.1 also contains intentional methodology changes relative to v9.3. This confirmation therefore
varies two things at once — the methodology and who executes it — and a quality difference cannot be
attributed to either alone. Stated here so it is not rediscovered as a finding.
