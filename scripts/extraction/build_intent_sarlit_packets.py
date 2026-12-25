#!/usr/bin/env python3
"""Labelling packets for the literature-mined pairs that carry a DESIGN DIRECTION and a reason.

    python build_intent_sarlit_packets.py --limit 30 --out-dir /tmp/dry      # dry run
    python build_intent_sarlit_packets.py                                    # the full build

WHAT THIS IS. `labelling_task_g_labeled_intent/briefs/REVIEWER.md` asks for one thing the two
previous corpora do not have: the DESIGN INTENT, named against the measured pocket. The pairs that
can carry it are the literature-mined ones, because the paper states what the chemists were reaching
for -- 74% of mined author sentences state an intent against 1% of crystal-derived ones. This script
turns those rows into the packet a labeller reads.

WHAT IS REUSED, AND WHY NOTHING HERE RECOMPUTES IT

  * `evidence_v4.build()` manufactures compound A's per-atom contact table from A's own crystal.
    It is called with `analogue_pdb=None, analogue_code=None` and `with_label_side=True`. That
    combination is not a trick and it is load-bearing: the label-side loop iterates
    `[r['analogue_pdb']] if r['analogue_pdb'] else sorted(LIG2PDB.get(r['analogue_code'],()))[:1]`,
    so with both None the loop body never runs and no B-side crystal is ever read -- while
    everything in that block which is derived from A's crystal and the two SMILES still is:
    `site_of_change`, `edit_size_note`, `room_contradicts_edit`/`room_caveat`, `stereo_note`,
    `multi_edit_warning`, `multi_chain_note`, `terminus_note`. Passing a compound LABEL as
    `analogue_code` instead ("16", "14") would be the dangerous version: a two-character paper
    label can collide with a real CCD code in LIG2PDB, and the packet would then carry an
    unrelated protein's contacts as compound B's. Hence None, which cannot collide.
  * `build_sarlita_arm` solves the CCD-code problem and its three routes are reused verbatim
    (sweep_exact / cif_exact / cif_skeleton). `resolve_code` is a closure inside its `main()`, so
    it is lifted here rather than imported; `canon`, `props`, `tanimoto`, `cif_facts`, `cif_path`
    and `fetch_cif` are imported from it.
  * `build_envelope_g5.envelope_for()` computes the 8 A pocket envelope. Rules 1 and 1c are
    defined against it, so a pair without one is dropped.
  * `render_v7.render()` renders the packet, in the same lean format as `batches_g5`, with its
    `_ENVELOPE` global pointed at this corpus's own sidecar.

SITE OF CHANGE IS MANDATORY. Rules 1c, 1d and 1e are all defined against it, so a packet without
one makes three rules unenforceable and is worse than no packet. Compound B here is a SMILES with
no deposited structure (1,689 of 2,243 pairs have no `pdb_id_b` at all), so there is no analogue
crystal to diff -- but `site_of_change` never needed one. `evidence_v4` derives it from the RASCAL
maximum-common-edge-subgraph of the two SMILES, projected onto A's CCD atom names, and the B side
of that is a SMILES in the structural corpus too. What a missing B crystal costs is the
`analogue_contacts` and `conserved_interactions` tables, not the site of change.

WHAT THE LABELLER SEES, AND WHY IT IS SO LITTLE

The rendered page carries ONLY: compound A's SMILES, A's per-atom contact table, the pocket
envelope, `site_of_change`, compound B's SMILES, the `direction` block and A-side caveats. No author
prose, no reported outcome, no `reason_type`, no `transformation`, and nothing measured on compound
B. Three things are deliberately withheld, each for the same reason.

  * AUTHOR PROSE IS B-SIDE INFORMATION. Authors write at manuscript time already holding compound B
    and B's potency, so a stated rationale is contaminated by the answer -- the argument
    `score_pair_structure_order.py` makes in its own docstring ("the leak moved from the labeller to
    the author"). At inference the model has A's pocket and nothing else, so a label written with
    the author's hint in hand is a label the model cannot learn to produce. Same failure class as
    citing a B-crystal distance.
  * THE OUTCOME is a B-side fact for the same reason, and this stream is the only one that has any,
    which makes it the single easiest leak in the corpus.
  * B'S CRYSTAL, on the ~530 pairs that have one. Rendering it would make those packets a different
    task from the other 1,100, and the whole point of the combined pool is that the two halves are
    indistinguishable. The useful side effect: brief rule 1b -- the most-broken rule we have, at 92%
    of the first 2,000 labels -- becomes unbreakable by construction.

All four fields travel in `manifest_heldout.jsonl` keyed by `pair_id`. They are the held-out
validation set: on these pairs we can later ask whether a chemist given only the model's information
recovers the aim the authors actually stated, which only has an answer because the labeller never
saw it. `assert_no_heldout` proves per packet that none of it reached the page -- by token runs, not
just substrings, so a truncated clause fails too -- and `assert_no_b_side` does the same for B-side
numbers by absence test rather than whitelist.

Note what the withholding costs, since the first draft of this script had it the other way: 661 of
the 2,243 selected pairs (29%) carry an outcome sentence inside `evidence_quote`, 278 inside
`author_reason`, 829 (37%) in at least one field counting the per-labeller `conflicts` variants. The
earlier design rendered the prose verbatim and tried to fence the outcome off under a loud heading.
That could not work: on most of those pairs the outcome sentence IS the whole quote, so there was
nothing to fence. Withholding the prose removes the problem rather than policing it.

ONE POOL, ONE SCHEMA, ONE RENDERER

These records go into a single pool with `build_intent_crystal_packets.py`, through
`scripts/extraction/intent_packet_schema.py` -- which build-crystal owns and which is the ONLY
renderer and the only gate either stream calls. This script contributes `to_record` arguments and
nothing else to the page's shape. `post_hoc_explanation` pairs are NOT held separately;
`reason_type` is recorded in the held-out manifest instead of fragmenting the dataset.

`pair_id` IS NOT THIS SCRIPT'S TO ASSIGN, and the records say so by carrying null. The shipping id
is a neutral serial assigned after the COMBINED pool is shuffled, so it depends on records this
stream cannot see; the shipped pool's ids are `GI#####`, handed out by the lead's batcher. What
never moves is `source_key`, and that is the join key for an adjudicated label. The cost of getting
this wrong has already been paid once: the shipped task's `heldout_join.json` was built against an
earlier 3,682-pair pool, the pool was rebuilt at 3,135, and every serial moved -- so that file
mis-joins all 3,135 pairs and disagrees with `pair_join.json` about the SOURCE of 1,567 of them.
Rebuilding it as `GI id -> source_key -> manifest` resolves 1,373 of 1,373 on this stream's half.

TWO GATES, AND WHY THE PRE-FLIGHT STAYS

`write_batches` renders and gates EVERY packet before opening a single file, so a leak fails with
nothing on disk rather than with a half-written batch file that looks complete; `dry_run=True` asks
for the gate with no output at all, which is what this build does, because here the records are the
deliverable and the pages are optional. The build also writes `records.jsonl` before gating --
records are data nobody is shown, so a leaking renderer must cost the pages and not the build.

That ordering earned itself. `intent_packet_schema.paper_block` used to branch on whether `paper`
was populated and print `pmid`, `reason_type`, `transformation`, `author_reason` and
`evidence_quote` when it was -- never on the crystal stream, always on this one. So a clean run
over 2,063 crystal packets could coexist with a renderer ready to print the authors' stated aim on
all 1,619 literature packets and a fold-change on 369 of them. The pre-flight stopped it at
1,619/1,619 with nothing written. Both blocks are constants now.

SITE OF CHANGE, AND THE ONE MEASUREMENT THAT MATTERS

`site_of_change` is mandatory (rules 1c, 1d, 1e are defined against it) and, now that B's crystal is
withheld, it is the labeller's ONLY signal about what the edit touches. It is not re-implemented
here: `evidence_v4` derives it from the RASCAL maximum-common-edge-subgraph of the two SMILES and
projects it onto A's CCD atom names, all before the `with_label_side` block reads any B structure.
So "the two-crystal derivation" and "the SMILES-only derivation" are the SAME code, and comparing
them returns 100% by construction and proves nothing.

What differs in this stream is which molecule compound B is: a SMILES transcribed out of paper prose
rather than a deposited component. `--validate-soc` measures exactly that, on the pairs that carry a
`pdb_id_b`, by building each one with the paper's B and with the deposited B and diffing the site
atom by atom. Measured over all 409 comparable pairs:

    397 of 397 that would ship      identical atom set AND identical roles  (100.0%)
    405 of 405 comparable           identical, incl. 8 empty-both-ways that the builder drops
    405 of 405                      label-side invariance: passing B's crystal changes nothing
      0 pairs                       paper B and deposited B differ in SKELETON (connectivity)

That last line is the real result: across every pair where the claim is checkable, the mined paper
SMILES never disagrees with the deposition about B's connectivity. 42% of them differ in canonical
SMILES, but only in stereo or protonation, which a CCD graph does not carry at all -- a rate quoted
over those would overstate the finding, so the report stratifies them out.

The validation also found the one real defect, which nothing else would have: ISOTOPE LABELS. All 4
of its original 407 disagreements were deuterium, and 3 of the 4 produced a NON-EMPTY site of change
where the deposited analogue has none. `12QH KK-1->KK-7` reported four piperazine carbons as
SUBSTITUTION BOUNDARY when the entire edit is d8 labelling -- a change no crystal can see, handed to
a labeller as something to write pocket consequences for. 8 pairs carry a label; the 5 whose ONLY
difference is isotopic are dropped, and the 3 with a real edit elsewhere are recovered by stripping
the labels before the atom map (see `normalise`). After the fix: 0 failures.

WHAT THE CROSS-CHECK FOUND, AND WHY IT DECIDES THE SIZE OF THE CORPUS

`scripts/extraction/resolve_ligand_for_literature_pairs.py` resolves the same question
independently and writes a tier per row. Its output is compared here on every pair both cover, and
the comparison is written to `ligand_crosscheck.json`. Measured on all 2,243 selected pairs:

    AGREE            1,660   the two resolutions name the SAME CCD code -- 1,660 of 1,660, across
                             all four routes here and all three of its tiers. ZERO disagreements.
    only there         559   it names a code; compound A does not map onto that component here
    only here            1   8AVR: its junk/solvent filter removed the component (DTR, tryptophan)
    neither resolved    22
    no mmCIF             1

The 559 are the finding. 551 of them are cases where compound A is not a substructure of the
component it named, and 519 of those came from its two FORMULA tiers -- same heavy-atom formula,
different connectivity, i.e. a constitutional isomer. 5ZHN is the clean example: the entry holds one
non-solvent ligand, 9D0, whose formula equals compound 15's, and a formula match therefore names it
with no structural check. The remaining 8 are fragment relations (compound A is a sub-fragment of
the deposited ligand, 33 heavy atoms against 34). Had those 551 shipped, each would carry a contact
table computed from a molecule that is not compound A -- the 29% wrong-atom attribution failure, one
level upstream of any labeller, and invisible to every check downstream of it.

Its two formula tiers also fired on 100% of its rows (`exact` 0, `skeleton` 0), which is a symptom:
`build_ccd_smiles` splits the CCD descriptor loop on whitespace, and the preferred
`SMILES_CANONICAL` rows carry a QUOTED program name with a space in it ("OpenEye OEToolkits"), so
every column shifts and the SMILES comes back as `1.7.0 "COC(=O)O`. Those never parse, so its two
structural tiers could not fire at all and every row fell through to formula.

EXPECTED YIELD. `--census` resolves and checks every pair without building anything:

    2,243 selected -> 1,644 reach evidence_v4.build()
      540 A's chemical component not identifiable (the 551 above, less duplicates)
       40 no candidate component has a CCD definition even after the refresh
       15 the resolved component cannot name A's atoms (no full substructure match)
        4 same molecule on both sides / no mmCIF / no candidate component

build() can still drop a pair on the geometry, so 1,644 is a ceiling; a random 40-pair dry run
shipped 31 (78%).

OUTPUTS (all under --out-dir)

    records.jsonl                 THE DELIVERABLE: the pool's records, pair_id null
    manifest_heldout.jsonl        the never-rendered half, keyed on source_key
    envelope.json                 the 8 A envelope sidecar, keyed on source_key
    dropped.jsonl                 every pair not shipped, with its reason
    ligand_crosscheck.json        this resolution against resolve_ligand_for_literature_pairs.py
    site_of_change_validation.json  --validate-soc output, per pair
    ccd_atoms_ext_intent.json     the CCD refresh this run needed (never the shared cache)
    batches_provisional/          --provisional-batches only: readable pages on serials assigned
                                  over THIS stream alone. Never the shipping pages

    --records-from records.jsonl [--pair-id-map map.json] re-renders in seconds, no rebuild.

Workers are `multiprocessing.Pool` (spawn, the default here), one re-import of `evidence_v4` each
at ~290 MB resident -- 16 workers is ~4.7 GB.
"""
import argparse
import collections

import json
import multiprocessing as mp
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
V6 = os.path.join(ROOT, 'experiments', 'covalentformer', 'v6')
sys.path.insert(0, V6)

from rdkit import Chem, RDLogger                                          # noqa: E402

RDLogger.DisableLog('rdApp.*')

import build_sarlita_arm as BSA                                           # noqa: E402
import build_envelope_g5 as ENV                                           # noqa: E402
import evidence_v4 as E                                                   # noqa: E402
import extend_ccd_cache as XCCD                                           # noqa: E402
sys.path.insert(0, HERE)
import intent_packet_schema as S                                          # noqa: E402
# render_v7 doubles as an audit-sample CLI and reads `int(sys.argv[1])` at MODULE level, so
# importing it with our own flags on the command line dies in int('--limit'). Shield it.
_ARGV, sys.argv = sys.argv, sys.argv[:1]
import render_v7 as R                                                     # noqa: E402
sys.argv = _ARGV

PAPERS = os.path.join(ROOT, 'data', 'source_papers')
PAIRS = os.path.join(PAPERS, 'sarlitAB', 'sarlitA_pairs.json')
EXPECTED = os.path.join(PAPERS, 'expected_pairs.json')
ENTRY_META = os.path.join(PAPERS, 'v2_entry_meta.json')
LIGMAP = ('/private/tmp/claude-501/-Users-shaharharel-Documents-github-edit-small-mol/'
          'a64ce54a-c2cc-42bc-bc54-bfe1ad41d081/scratchpad/ligmap_full.json')
OUT_DEFAULT = os.path.join(V6, 'intent_sarlit_packets')

DIRECTION_BASIS = ('explicit', 'scheme_order', 'potency')

COMPONENTS = os.path.join(ROOT, 'data', 'pdb_mirror', 'components.cif.gz')
CCD_EXT_ENV = 'INTENT_CCD_EXT'


def merge_ccd_ext(path):
    """Add CCD definitions to `evidence_v4.CCD` IN PROCESS. -> how many were added.

    THIS IS WHAT DECIDES THE SIZE OF THE CORPUS. `data/pdb_mirror/ccd_atoms.json` holds the 8,354
    ligands the structural corpus already used; the literature pairs are mostly 2024-2026
    depositions, and 1,315 of the components they need are absent from it. With no atom/bond table
    `evidence_v4.ccd_mol()` returns (None, None), no atom NAMES can be assigned, every row is
    dropped and `build()` returns None while saying nothing about why -- so those pairs would be
    lost to a stale cache rather than to anything about the data. All 1,315 are present in the full
    local `components.cif.gz`, which is why this is a cache refresh and not a download.

    Merged in memory, into a file under --out-dir, never into the shared cache: the pattern
    `build_programme_prompts.py` already uses, for the same reason -- nothing the rest of the
    corpus depends on is mutated by a run of this script.
    """
    if not path or not any(os.path.exists(x) for x in path.split(os.pathsep)):
        return 0
    before = len(E.CCD)
    ext = {}
    for one in path.split(os.pathsep):
        if one and os.path.exists(one):
            ext.update(json.load(open(one)))
    E.CCD.update({k: v for k, v in ext.items() if k not in E.CCD})
    _CCD_SMI.clear()
    _CCD_SKEL.clear()
    return len(E.CCD) - before


SOURCE = 'literature'


def load_pair_id_map(path):
    """{source_key: pair_id} from the pool assembler, or {}.

    THE FINAL ID IS NOT THIS SCRIPT'S TO INVENT. It is a neutral serial `P00001`-`P0NNNN` assigned
    after the COMBINED 4,320-pair pool is shuffled, so it depends on records neither stream can see
    on its own. Until that map exists, records get a provisional `L#####` assigned over this
    stream's own source keys in sorted order -- deterministic, so a rebuild reproduces it, and
    prefixed differently so a provisional id can never be mistaken for a shipped one.

    Re-rendering with the real map costs seconds, not another build: `--records-from` reads
    `records.jsonl` back and only re-renders. No evidence is recomputed.
    """
    if not path:
        return {}
    if not os.path.exists(path):
        raise SystemExit('--pair-id-map %s does not exist' % path)
    m = json.load(open(path))
    if not isinstance(m, dict):
        raise SystemExit('--pair-id-map must be a {source_key: pair_id} object')
    return m

# `render_v7.render` always appends the two B-side tables. This corpus has no B crystal, so an
# empty `analogue_contacts` with its "an ABSENCE HERE IS NOT A LOSS" legend would be read as a
# measurement that came back empty. The rendered text is cut at this marker and replaced with a
# statement of why both tables are absent. If the renderer stops emitting it the build FAILS rather
# than quietly shipping the empty tables -- check_packet_fresh.py exists because a fix landing in
# the source and never reaching the labeller's file has happened seven times.
# render_v7 emits sections 1, 3 and 4 of the agreed layout plus a LABEL_ONLY block this corpus
# must not show. Its output is split on these two literals: everything before the first is its own
# header (replaced, because it prints "analogue crystal <x>", which is B-side provenance and
# differs between the two streams), the slice between them is the A-side atom table and the pocket
# envelope kept byte-identical to batches_g5, and everything from the second onward is discarded
# and rebuilt as section 5. If either marker stops appearing the build FAILS rather than shipping a
# packet of unknown shape -- check_packet_fresh.py exists because a fix landing in the source and
# never reaching the labeller's file has happened seven times.
MI_MARKER = '\n--- MODEL_INPUT:'
LO_MARKER = '\n--- LABEL_ONLY:'

# Sections 6 and 7 are CONSTANT on all 4,320 pairs, and that is the whole point of them. They say
# "is not shown", never "is not available": the second is true of the crystal stream and false of
# this one, and a labeller who learns that some pairs have a hidden rationale starts reasoning
# about which pair they are holding. Author prose is B-side information -- authors write at
# manuscript time already holding compound B and its potency -- so a label written with the
# author's hint in hand is a label the model cannot learn to produce from A's pocket alone.
PAPER_SECTION = ('--- THE PAPER (LABEL_ONLY; the model never sees any of it) ---\n'
                 '  No author rationale is shown for any pair in this corpus; the intent is to be '
                 'inferred from\n  the structures and the pocket.')
AUDIT_SECTION = ('AUDIT ONLY -- NOT EVIDENCE. NOT FOR THE REASONING. RULE 6.\n'
                 '  outcome: not shown for any pair in this corpus. At inference the model has '
                 "A's pocket and\n  nothing else -- no assay, no fold-change -- so a potency claim "
                 'in a reasoning is a token the\n  model could only invent.')
AUDIT_RULE = '=' * 100

# The caveats that survive the B-side strip: every one is measured on A's crystal or derived from
# the two SMILES. The dropped ones (COVALENCY MISMATCH, HETERO PARTNER RENUMBERED, NO SHARED
# RESIDUE NUMBERING, CHAINS RELABELLED CONSISTENTLY, NO ATOM-LEVEL JOIN, PAIR FLAGGED UNLABELLABLE,
# numbering_consistent) are all cross-crystal joins and several print an analogue distance outright.
# None is ever created on this stream -- build() is called with no B accession, so the label-side
# loop body never runs -- but the allow-list is applied anyway: if anyone later passes a B
# accession through this path, those keys appear and the allow-list is the only thing still holding.
A_SIDE_CAVEATS = (
    ('multi_edit_warning', 'TWO TRANSFORMATIONS'),
    ('stereo_note', 'STEREO'),
    ('symmetry_note', 'SYMMETRY'),
    ('no_attachment_point_warning', 'NO ATTACHMENT POINT FOUND despite NEW atoms'),
    ('multi_chain_note', 'MULTI-CHAIN POCKET'),
    ('terminus_note', 'CHAIN TERMINUS CONTACT'),
    ('room_caveat', 'ROOM PROBE CONTRADICTS THE EDIT'),
)
_TERSE_CAVEATS = ('ROOM PROBE CONTRADICTS THE EDIT', 'NO ATTACHMENT POINT FOUND despite NEW atoms')

# An outcome is a MEASURED RESULT: an assay constant, a number with a concentration unit, a
# fold-change, or an explicit result verb. The bare word "potency" is deliberately absent --
# "designed to improve potency" is an AIM (a platitude rule 12 rejects, but an aim), and matching it
# would quarantine the intent sentence this round exists to capture.
#
# The acronyms are matched CASE-SENSITIVELY and with word boundaries, both learned the hard way:
# an unanchored case-insensitive `MIC` matches inside "bioche(mic)al", which flagged
# "getting better biochemical potency" -- an aim -- as a measured outcome on 7O0L.
#
# RECALL IS NOT THE SAFETY MECHANISM. This detector feeds the audit block and the inline marks;
# what actually holds rule 6 is the unconditional reminder printed above the paper block, because a
# regex that misses one phrasing would otherwise be the only thing between a labeller and a
# fold-change in the training target.
_ASSAY = r'\b(?:p?IC\s?50|EC\s?50|GI\s?50|CC\s?50|TC\s?50|MIC|K\s?i(?:nact)?|K\s?[dD]|K\s?m)\b'
_NUMUNIT = r'\d[\d.,]*\s*(?:[npµμm]M\b|nmol\b|%\s*inhib)'
_FOLD = (r'\b\d[\d.]*[-\s]?fold\b|\bfold[-\s](?:more|less|improvement|increase|decrease|drop|loss|'
         r'gain)\b|\border of magnitude\b')
_VERB = (r'\b(?:more|less|equally)\s+potent\b|\bloss of (?:activity|potency)\b'
         r'|\blost (?:all )?activity\b|\b(?:was|were|is|are|remained)\s+inactive\b|\binactive\b'
         r'|\bimproved potency\b|\bincrease in potency\b|\bdecrease in (?:activity|potency)\b'
         r'|\bretained potency\b|\bpotency (?:improved|increased|decreased|dropped|was reduced)\b'
         r'|\breduced potency\b|\bno (?:detectable )?activity\b')
# A measured ADME result is a B-side fact too -- the model has no permeability assay at inference
# either -- but only when the sentence actually reports a number. Without that test, "designed for
# improved solubility" is flagged, and that is a stated intent of kind `physchem` which the brief
# explicitly asks for: discouraging it would cost the round a label it wants.
_ADME = (r'\b(?:permeabilit|solubilit|clearance|microsomal|half[-\s]?life|bioavailab|Cl\s?int|AUC'
         r'|metabolic stabilit|plasma stabilit)')

_RX_ASSAY = re.compile(_ASSAY)
_RX_POT = re.compile('|'.join('(?:%s)' % x for x in (_NUMUNIT, _FOLD, _VERB)), re.I)
_RX_ADME = re.compile(_ADME, re.I)


def outcome_kind(sentence):
    """-> 'potency', 'ADME', or None."""
    if _RX_ASSAY.search(sentence) or _RX_POT.search(sentence):
        return 'potency'
    if _RX_ADME.search(sentence) and re.search(r'\d', sentence):
        return 'ADME'
    return None


def sentences(text):
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+(?=[A-Z(0-9])', (text or '').strip())
            if s.strip()]


def outcome_spans(row):
    """Every sentence of this pair's mined prose that asserts a measured result.

    Read from the canonical fields AND from `conflicts`, which holds the other labellers'
    extractions of the same sentence: those are routinely longer and are where the IC50 actually
    sits. They are audit-only here, so a longer variant costs nothing and a missed number costs
    the only sanity check rule 6 leaves the labeller.
    """
    seen, out = set(), []
    pools = [('transformation', [row.get('transformation')]),
             ('author_reason', [row.get('author_reason')]),
             ('evidence_quote', [row.get('evidence_quote')])]
    for k, v in (row.get('conflicts') or {}).items():
        if isinstance(v, list):
            pools.append(('conflicts.%s' % k, v))
    for field, texts in pools:
        for t in texts:
            for s in sentences(t):
                kind = outcome_kind(s)
                if not kind:
                    continue
                key = re.sub(r'\s+', ' ', s).lower()
                if key in seen:
                    continue
                seen.add(key)
                out.append({'field': field, 'kind': kind,
                            'text': re.sub(r'\s+', ' ', s)})
    return out


def normalise(smi):
    """-> (isotope-free canonical SMILES, how many isotope labels were cleared), or (None, 0).

    WHY ISOTOPES ARE STRIPPED, AND WHY IT IS NOT A CONVENIENCE. An X-ray structure does not see
    deuterium, and A's contact table is keyed on the deposited CCD component, which never carries
    an isotope label. A paper SMILES that does carry one is therefore describing something A's own
    crystal cannot express -- and RDKit reads `[2H]` as an explicit atom, so it enters the A-B atom
    map as a heavy atom and derails it.

    The site_of_change validation is what found this: all 4 of its 407 disagreements were isotope
    labels, and 3 of the 4 produced a NON-EMPTY site of change where the deposited analogue has
    none at all. `12QH KK-1->KK-7` reported four piperazine carbons as SUBSTITUTION BOUNDARY when
    the whole edit is d8 labelling -- a labeller handed that would have written pocket consequences
    for a change no crystal can see. Measured over the selection: 8 pairs carry a label, 5 have NO
    other difference (dropped, see `main`) and 3 have a real edit elsewhere (recovered by this).
    """
    m = Chem.MolFromSmiles(smi or '')
    if m is None:
        return None, 0
    n = 0
    for at in m.GetAtoms():
        if at.GetIsotope():
            at.SetIsotope(0)
            n += 1
    if n:
        # the cleared labels are now plain explicit hydrogens; fold them back into implicit counts
        m = Chem.RemoveHs(m)
    return Chem.MolToSmiles(m), n


def benchmark_keys(path):
    """-> (targets, pdbs, input SMILES) of the frozen val benchmark, or three empty sets.

    THE SAME THREE GUARDS `build_sarlita_arm` APPLIES, and they belong here rather than in a
    downstream filter. The shipped pool's literature half is 1,373, not the 1,619 this script
    built: someone applied this exclusion afterwards, to a copy of `records.jsonl` taken before the
    shared schema landed -- so `records_nobench.jsonl` has no `mined_key` and no `_evidence`, which
    are the join field build-crystal added to stop mis-joins and the B-side payload an adjudicator
    needs. A guard the build does not apply is a guard someone re-applies by hand, against whatever
    copy is nearest.

    Measured on the 246 it removes: 18 of their 20 UniProt targets and 14 of their 54 PDB entries
    are in the frozen 262-pair val set, and 0 of the 1,373 kept pairs collide with it on target, on
    entry, or on input SMILES.
    """
    t, pdb, smi = set(), set(), set()
    if not path or not os.path.exists(path):
        return t, pdb, smi
    for line in open(path):
        row = json.loads(line)
        if row.get('split') != 'val':
            continue
        if row.get('target'):
            t.add(row['target'])
        if row.get('pdb'):
            pdb.add(str(row['pdb']).upper())
        if row.get('input_smiles'):
            smi.add(row['input_smiles'])
    return t, pdb, smi


def select(rows):
    return [r for r in rows
            if r.get('smiles_a') and r.get('smiles_b') and r.get('pdb_id_a')
            and not r.get('pocket_is_surrogate')
            and r.get('direction_basis') in DIRECTION_BASIS]


def pair_key(row):
    """The join key against the independent resolver's output."""
    return (str(row.get('pmid')), str(row['pdb_id_a']).upper()[:4],
            str(row.get('compound_a')), str(row.get('compound_b')))


# --------------------------------------------------------------------------------------------
# CCD code resolution -- build_sarlita_arm's three routes, lifted out of its main() closure.
# --------------------------------------------------------------------------------------------
_CCD_SMI, _CCD_SKEL = {}, {}


def _ccd_smiles(code):
    if code not in _CCD_SMI:
        try:
            m, _n = E.ccd_mol(code)
            _CCD_SMI[code] = BSA.canon(Chem.MolToSmiles(m)) if m else None
        except Exception:
            _CCD_SMI[code] = None
    return _CCD_SMI[code]


def skel(smi):
    """InChIKey's first block: the connectivity skeleton, blind to stereo and protonation."""
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return None
    try:
        return Chem.MolToInchiKey(m).split('-')[0]
    except Exception:
        return None


def _ccd_skel(code):
    if code not in _CCD_SKEL:
        _CCD_SKEL[code] = skel(_ccd_smiles(code))
    return _CCD_SKEL[code]


# Spawned workers re-import this module, so the CCD extension has to be replayed there or the
# parent and the workers disagree about which ligands exist. The path travels in the environment
# rather than in each pickled job.
_N_CCD_EXT = merge_ccd_ext(os.environ.get(CCD_EXT_ENV))


def ccd_name_match(code, A):
    """Can evidence_v4 name A's atoms from this component? -> (match tuple or None, why not).

    `evidence_v4.build()` keys the whole contact table on `cm.GetSubstructMatch(A)` covering EVERY
    atom of A; short of that, `nm_of` is empty, every row is skipped and build() returns None
    without saying why. Testing it here turns that silence into a reason on the dropped row, and
    distinguishes the two cases that need different fixes: a stale CCD cache, and a component that
    is not compound A.
    """
    try:
        m, _n = E.ccd_mol(code)
    except Exception:
        return None, "the CCD definition of %s will not sanitise" % code
    if m is None:
        return None, "no CCD atom/bond table for %s (stale ccd_atoms.json)" % code
    mt = m.GetSubstructMatch(A)
    if not (mt and len(mt) == A.GetNumAtoms()):
        return None, ("compound A is not a substructure of %s -- that component is not compound A"
                      % code)
    return mt, None


def classify_unresolved(pdb, smi_a, facts):
    """Why did no component in A's entry resolve? -> (verdict, detail).

    The resolver tries EVERY candidate in the entry by exact SMILES, by connectivity skeleton and
    by heavy-atom graph isomorphism, so "a different component in the same entry would have
    matched" is already exhausted -- this says what IS there instead, which decides whether the
    pair is recoverable at all or is a limit of the data.

    The fragment verdict is kept separate on purpose: a deposition that models a close fragment of
    the paper compound is a real and arguably usable situation, unlike an isomer coincidence, but
    only if it is labelled as such and never shipped silently.
    """
    A = Chem.MolFromSmiles(smi_a or '')
    if A is None:
        return 'A unparseable', ''
    comps = sorted(facts.get(pdb, (set(), None))[0])
    if not comps:
        return "no het component in A's entry", ''
    best = None
    for code in comps:
        try:
            m, _n = E.ccd_mol(code)
        except Exception:
            m = None
        if m is None:
            continue
        nh = sum(1 for at in m.GetAtoms() if at.GetAtomicNum() > 1)
        mt = m.GetSubstructMatch(A)
        if mt and len(mt) == A.GetNumAtoms():
            # A sits inside the deposited component: the crystal models MORE than the paper drew
            cand = ('A is a FRAGMENT of a deposited component',
                    '%s has %d heavy atoms, A has %d' % (code, nh, A.GetNumHeavyAtoms()))
            if best is None or 'FRAGMENT' not in best[0]:
                best = cand
            continue
        try:
            noh = Chem.RemoveHs(m)
        except Exception:
            continue
        mt2 = A.GetSubstructMatch(noh)
        if mt2 and len(mt2) == noh.GetNumAtoms() and noh.GetNumAtoms() >= 3:
            cand = ('the deposition models a TRUNCATION of A',
                    '%s has %d heavy atoms, A has %d' % (code, nh, A.GetNumHeavyAtoms()))
            if best is None:
                best = cand
    if best:
        return best
    return ('no component in A\'s entry is structurally related to A',
            '%d candidate(s): %s' % (len(comps), ', '.join(comps[:4])))


def resolve_code(pdb, smi_a, sweep, facts):
    """-> (CCD id of the component that IS compound A in this entry, route) or (None, reason).

    Verbatim in behaviour from `build_sarlita_arm.main().resolve_code`. Route 3 is an identity
    claim about the connectivity skeleton, not a similarity threshold: a worker who derived
    compound A from an IUPAC name in prose will not reproduce the deposited ligand's protonation,
    tautomer or stereo annotation even when it is unarguably the same compound. A pair whose
    component does not resolve is DROPPED, never guessed -- a contact table computed from the wrong
    ligand is worse than no pair at all.
    """
    ca = BSA.canon(smi_a)
    if not ca:
        return None, 'unparseable SMILES for A'
    for code, smi in (sweep.get(pdb) or {}).items():
        if BSA.canon(smi) == ca:
            return code, 'sweep_exact'
    comps = sorted(facts.get(pdb, (set(), None))[0])
    for code in comps:
        if _ccd_smiles(code) == ca:
            return code, 'cif_exact'
    sa = skel(ca)
    if sa:
        for code in comps:
            if _ccd_skel(code) == sa:
                return code, 'cif_skeleton'
    # Route 4: GRAPH IDENTITY. Compound A maps atom-for-atom onto exactly one candidate -- full
    # substructure coverage AND the same heavy-atom count, which together are isomorphism of the
    # heavy-atom graph, not a similarity threshold. It is weaker than routes 1-3 only in that
    # bond-order and charge perception are not compared, and it accepts exactly the components
    # `evidence_v4` can actually name A's atoms from. Uniqueness is required: two candidates both
    # isomorphic to A is an ambiguity, and this script does not guess.
    A = Chem.MolFromSmiles(ca)
    if A is not None:
        nha = A.GetNumHeavyAtoms()
        iso = []
        for code in comps:
            mt, _why = ccd_name_match(code, A)
            if mt is None:
                continue
            m, _n = E.ccd_mol(code)
            if sum(1 for at in m.GetAtoms() if at.GetAtomicNum() > 1) == nha:
                iso.append(code)
        if len(iso) == 1:
            return iso[0], 'cif_graph_iso'
    if not comps:
        return None, "no candidate het component in A's mmCIF"
    if not any(_ccd_smiles(c) for c in comps):
        # Every candidate is absent from the local CCD dump, so no structural claim about any of
        # them is even expressible here. Separated from a real mismatch because the fix differs:
        # this one is a stale `ccd_atoms.json`, not a wrong accession.
        return None, "A's component not identifiable (no candidate is in the local CCD)"
    return None, "A's chemical component not identifiable"


# --------------------------------------------------------------------------------------------
# site_of_change validation: the paper's compound B against the DEPOSITED compound B
# --------------------------------------------------------------------------------------------
def _soc(rec):
    """-> {atom: role} for one build, or None."""
    ev = E.build(rec, with_label_side=True)
    if not ev or not ev.get('MODEL_INPUT', {}).get('atoms'):
        return None
    return {x['atom']: x['role'].split(' (')[0]
            for x in (ev['LABEL_ONLY'].get('site_of_change') or [])}


def _rec_for(pdb, code, smi_a, smi_b, target, b_pdb=None, b_code=None):
    qa, qb = BSA.props(smi_a), BSA.props(smi_b)
    if not qa or not qb:
        return None
    return {'pdb': pdb, 'input_code': code, 'input': smi_a, 'analogue': smi_b,
            'target': target, 'analogue_pdb': b_pdb, 'analogue_code': b_code,
            'tanimoto': BSA.tanimoto(smi_a, smi_b) or 0.0,
            'heavy': [qa['heavy'], qb['heavy']], 'clogp': [qa['clogp'], qb['clogp']],
            'tpsa': [qa['tpsa'], qb['tpsa']], 'rotb': [qa['rotb'], qb['rotb']],
            'hbd': [qa['hbd'], qb['hbd']], 'hba': [qa['hba'], qb['hba']]}


def _validate_job(job):
    """One pair, three builds.

    WHAT THIS ACTUALLY TESTS, which is not what it looks like. `site_of_change` is NOT computed
    from two crystals in the structural corpus either: `evidence_v4.build()` derives it from
    `conserved_map(A, B)` over the two SMILES and projects it onto A's CCD atom names, all of it
    before the `with_label_side` block reads any B structure. So "the two-crystal derivation" and
    "the SMILES-only derivation" are the same code, and comparing them would return 100% by
    construction and prove nothing.

    What differs in this stream is WHICH MOLECULE compound B is. The structural corpus takes B
    from a deposition; here B is a SMILES a worker transcribed out of paper prose, and if that
    transcription is wrong -- a misplaced substituent, a missing ring, the wrong analogue of the
    series -- then `site_of_change` is confidently wrong and nothing downstream can see it. That
    is the real failure mode, it is silent, and on the 554 pairs that also carry a `pdb_id_b` it
    is measurable: build the same pair with the PAPER's B and with the DEPOSITED B and compare the
    site of change atom by atom.

      M  paper B SMILES, no B crystal            <- what this script ships
      C  deposited B (its CCD graph), no crystal <- the deposition's own answer
      X  deposited B, WITH its crystal passed in <- asserts M-vs-C is the only difference,
                                                    i.e. that the label side cannot move the site
    """
    key, pdb, code, smi_a, target, smi_b_paper, b_pdb, b_code = job
    out = {'pair': key, 'pdb': pdb, 'input_code': code, 'analogue_pdb': b_pdb,
           'analogue_code': b_code, 'smiles_b_paper': smi_b_paper}
    smi_b_dep = _ccd_smiles(b_code)
    if not smi_b_dep:
        return dict(out, status='no CCD graph for B')
    out['smiles_b_deposited'] = smi_b_dep
    # HOW the two Bs differ, because "canonically different" is mostly uninformative here: a CCD
    # graph carries no stereochemistry and no formal charges, so the deposition's SMILES differs
    # from a chiral paper SMILES on almost every chiral compound while describing the same
    # molecule. Only a different SKELETON (InChIKey's first block, which is connectivity alone) is
    # a real structural disagreement -- and those are the pairs that actually test the method.
    _cp, _cd = BSA.canon(smi_b_paper), smi_b_dep
    _sp, _sd = skel(_cp), skel(_cd)
    out['paper_b_equals_deposited_b'] = (_cp == _cd)
    # Three classes, because only one of them forces a drop. A CCD graph carries no stereo and no
    # formal charges, so stereo and protonation differences are cosmetic for our purposes: the
    # edit described is still the edit that was made. A different SKELETON means the paper SMILES
    # and the deposition disagree about compound B's connectivity, i.e. the pair is describing an
    # edit nobody made -- those are dropped, not noted.
    def _flat(x):
        m = Chem.MolFromSmiles(x or '')
        return Chem.MolToSmiles(m, isomericSmiles=False) if m else None
    if _cp == _cd:
        out['b_difference'] = 'identical'
    elif not (_sp and _sd):
        out['b_difference'] = 'unknown skeleton'
    elif _sp != _sd:
        out['b_difference'] = 'DIFFERENT MOLECULE (skeleton differs) -- DROP'
    elif _flat(_cp) == _flat(_cd):
        out['b_difference'] = 'stereochemistry only'
    else:
        out['b_difference'] = 'protonation / tautomer / salt form only'
    try:
        rm = _rec_for(pdb, code, smi_a, smi_b_paper, target)
        rc = _rec_for(pdb, code, smi_a, smi_b_dep, target)
        rx = _rec_for(pdb, code, smi_a, smi_b_dep, target, b_pdb, b_code)
        if not (rm and rc and rx):
            return dict(out, status='descriptors uncomputable')
        m, c, x = _soc(rm), _soc(rc), _soc(rx)
    except Exception as exc:                                               # noqa: BLE001
        return dict(out, status='raised: %s' % type(exc).__name__)
    if m is None or c is None:
        return dict(out, status='a build produced no atom table')
    out['site_paper'] = m
    out['site_deposited'] = c
    out['label_side_invariant'] = (x == c) if x is not None else None
    out['agree_exact'] = (m == c)
    out['agree_atoms'] = (set(m) == set(c))
    # Two empty sites are perfect agreement, not zero. Scoring 0/0 as 0.0 pulled the reported
    # mean to 0.980 while every pair agreed exactly -- and the pairs it was scoring are ones the
    # builder DROPS, because an empty site of change makes rules 1c/1d/1e unenforceable.
    union = len(set(m) | set(c))
    out['both_empty'] = (not m and not c)
    out['jaccard'] = 1.0 if union == 0 else round(len(set(m) & set(c)) / union, 3)
    out['role_mismatches'] = sorted(a for a in set(m) & set(c) if m[a] != c[a])
    out['only_paper'] = sorted(set(m) - set(c))
    out['only_deposited'] = sorted(set(c) - set(m))
    return dict(out, status='ok')


def validate_soc(sel, sweep, tgt, facts, a):
    """Compare the shipped site_of_change against the deposition's, on pairs that have both."""
    wb = [r for r in sel if r.get('pdb_id_b')]
    print('\n%s\nSITE_OF_CHANGE VALIDATION\n%s' % ('=' * 78, '=' * 78))
    print('selected pairs carrying a pdb_id_b: %d' % len(wb))
    need_b = sorted({str(r['pdb_id_b']).upper()[:4] for r in wb})
    missing = [x for x in need_b if not os.path.exists(BSA.cif_path(x))]
    print('B-side accessions: %d distinct, %d not in the mirror' % (len(need_b), len(missing)))
    if missing and not a.no_fetch:
        print('  downloaded %d/%d' % (sum(1 for x in missing if BSA.fetch_cif(x)), len(missing)),
              flush=True)
    with mp.Pool(a.workers) as pool:
        for pdb, f in pool.imap_unordered(_facts_job, need_b, chunksize=4):
            facts[pdb] = f
    # B's components can be absent from the CCD cache for the same reason A's were
    gapb = [c for pdbx in need_b for c in (facts.get(pdbx) or (set(), None))[0] if c not in E.CCD]
    if gapb and not a.no_ccd_ext:
        pth = os.path.join(a.out_dir, 'ccd_atoms_ext_validate.json')
        if not os.path.exists(pth):
            got = XCCD.parse_ccd(COMPONENTS, set(gapb))
            json.dump({k: v for k, v in got.items() if v['atoms'] and v['bonds']},
                      open(pth, 'w'))
        print('  CCD +%d for the B-side entries' % merge_ccd_ext(pth))
        os.environ[CCD_EXT_ENV] = os.pathsep.join(
            x for x in (os.environ.get(CCD_EXT_ENV), pth) if x)

    jobs, skip = [], collections.Counter()
    for row in wb:
        pdb = str(row['pdb_id_a']).upper()[:4]
        pdb_b = str(row['pdb_id_b']).upper()[:4]
        if not (os.path.exists(BSA.cif_path(pdb)) and os.path.exists(BSA.cif_path(pdb_b))):
            skip['an mmCIF is missing'] += 1
            continue
        code, _why = resolve_code(pdb, normalise(row.get('smiles_a'))[0], sweep, facts)
        if not code:
            skip["A's component does not resolve"] += 1
            continue
        code_b, _whyb = resolve_code(pdb_b, normalise(row.get('smiles_b'))[0], sweep, facts)
        if not code_b:
            skip["B's component does not resolve in B's entry"] += 1
            continue
        smi_a, _ia = normalise(row.get('smiles_a'))
        smi_b, _ib = normalise(row.get('smiles_b'))
        if not smi_a or not smi_b:
            skip['unparseable SMILES'] += 1
            continue
        if smi_a == smi_b:
            skip['isotope-only or duplicate edit (dropped by the builder too)'] += 1
            continue
        _A = Chem.MolFromSmiles(smi_a)
        if ccd_name_match(code, _A)[0] is None:
            skip["A's atoms cannot be named from its component"] += 1
            continue
        key = '%s %s->%s [%s]' % (pdb, row.get('compound_a'), row.get('compound_b'),
                                  row.get('pmid'))
        jobs.append((key, pdb, code, smi_a, tgt.get(pdb) or 'not resolved', smi_b, pdb_b, code_b))
    print('comparable pairs (both components resolve, A nameable): %d' % len(jobs))
    for k, n in skip.most_common():
        print('    skipped: %-52s %d' % (k, n))
    if a.validate_soc > 0:
        jobs = random.Random(a.seed).sample(jobs, min(a.validate_soc, len(jobs)))
        print('validating a random %d of them (seed %d)' % (len(jobs), a.seed))

    res = []
    with mp.Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_validate_job, jobs, chunksize=1), 1):
            res.append(r)
            if i % 25 == 0:
                print('  %d/%d' % (i, len(jobs)), flush=True)
    json.dump(res, open(os.path.join(a.out_dir, 'site_of_change_validation.json'), 'w'), indent=1)

    ok = [r for r in res if r['status'] == 'ok']
    print('\nbuilt both ways on %d of %d pairs' % (len(ok), len(res)))
    for k, n in collections.Counter(r['status'] for r in res if r['status'] != 'ok').most_common():
        print('    not built: %-52s %d' % (k, n))
    if not ok:
        return 0
    inv = [r for r in ok if r['label_side_invariant'] is False]
    print('\nLABEL-SIDE INVARIANCE (does passing B\'s crystal change the site of change?)')
    print('    unchanged on %d of %d; CHANGED on %d'
          % (len(ok) - len(inv), len(ok), len(inv)))
    strat = collections.Counter(r['b_difference'] for r in ok)
    print('\nPAPER B vs DEPOSITED B, as molecules')
    print('    A CCD graph has no stereochemistry and no formal charges, so a canonical-SMILES')
    print('    difference is usually not a structural one. Stratified:')
    for k in ('identical', 'stereochemistry only', 'protonation / tautomer / salt form only',
              'DIFFERENT MOLECULE (skeleton differs) -- DROP', 'unknown skeleton'):
        if strat[k]:
            print('      %-26s %d  (%.1f%%)' % (k, strat[k], 100.0 * strat[k] / len(ok)))
    print('    Only a DIFFERENT MOLECULE forces a drop: the pair would be describing an edit')
    print('    nobody made. Stereo and protonation differences are cosmetic here -- the edit is')
    print('    still the edit -- but a rate quoted over them overstates the result, so the')
    print('    strata are reported apart.')
    must_drop = [r for r in ok if r['b_difference'].endswith('DROP')]
    if must_drop:
        print('\n    PAIRS TO DROP (paper B is a different molecule from the deposited B): %d'
              % len(must_drop))
        for r in must_drop:
            print('      %s' % r['pair'])
    else:
        print('\n    PAIRS TO DROP on this ground: 0')
    empty = [r for r in ok if r['both_empty']]
    ship = [r for r in ok if not r['both_empty']]
    print('\n    %d of the %d have an EMPTY site of change on BOTH sides. Those agree, but they'
          % (len(empty), len(ok)))
    print('    are pairs the builder DROPS (rules 1c/1d/1e need a site), so the rate that matters')
    print('    is the one over the %d that would actually ship.' % len(ship))
    hard = [r for r in ship if r['b_difference'].endswith('DROP')]
    soft = [r for r in ship if r['b_difference'] in ('stereochemistry only',
                                                     'protonation / tautomer / salt form only')]
    for label, pool_ in (('pairs that would SHIP', ship),
                         ('where the two B molecules differ cosmetically', soft),
                         ('where they are DIFFERENT MOLECULES', hard),
                         ('every comparable pair, shipped or dropped', ok)):
        if not pool_:
            continue
        ex = sum(1 for r in pool_ if r['agree_exact'])
        at = sum(1 for r in pool_ if r['agree_atoms'])
        jm = sum(r['jaccard'] for r in pool_) / len(pool_)
        print('\n  %s  (n=%d)' % (label, len(pool_)))
        print('    identical atom set AND identical roles: %d  (%.1f%%)'
              % (ex, 100.0 * ex / len(pool_)))
        print('    identical atom set, roles may differ:   %d  (%.1f%%)'
              % (at, 100.0 * at / len(pool_)))
        print('    mean per-pair atom Jaccard:             %.3f' % jm)
    bad = sorted((r for r in ok if not r['agree_exact']), key=lambda r: r['jaccard'])
    print('\nFAILURE CASES (%d of %d), worst first:' % (len(bad), len(ok)))
    for r in bad:
        print('  %s   jaccard %.2f   paper_b == deposited_b: %s'
              % (r['pair'], r['jaccard'], r['paper_b_equals_deposited_b']))
        print('      paper B     %s' % r['smiles_b_paper'])
        print('      deposited B %s  (%s in %s)'
              % (r['smiles_b_deposited'], r['analogue_code'], r['analogue_pdb']))
        print('      site from paper B     %s'
              % (', '.join('%s=%s' % kv for kv in sorted(r['site_paper'].items())) or '(none)'))
        print('      site from deposited B %s'
              % (', '.join('%s=%s' % kv for kv in sorted(r['site_deposited'].items())) or '(none)'))
        if r['only_paper']:
            print('      only in paper-B site:     %s' % ', '.join(r['only_paper']))
        if r['only_deposited']:
            print('      only in deposited-B site: %s' % ', '.join(r['only_deposited']))
        if r['role_mismatches']:
            print('      role differs on:          %s'
                  % ', '.join('%s (%s vs %s)' % (x, r['site_paper'][x], r['site_deposited'][x])
                              for x in r['role_mismatches']))
    print('\nwrote %s' % os.path.join(a.out_dir, 'site_of_change_validation.json'))
    return 0


def symmetry_note(input_smiles, code, site_of_change):
    """The SYMMETRY caveat, computed from A's graph alone. -> (note, symmetric atoms) or (None, []).

    WHY THIS IS NEEDED AT ALL. `qa-packets` measured it as a provenance oracle: 762 of the 1,762
    crystal pages carry `*** SYMMETRY` and 0 of 1,373 literature pages did, so its presence alone
    told a labeller which stream a packet came from. The fix is to compute it here rather than to
    delete it, because unlike the room probe it carries content a labeller may act on: it says a
    `site_of_change` row reading MOVED on one of these atoms may be a relabelling and not motion.

    WHAT IS AND IS NOT COMPUTABLE WITHOUT COMPOUND B'S CRYSTAL. `evidence_v4` fires this caveat on
    either of two findings:

      `_symsite`    the edit lands on an atom that is graph-indistinguishable from another atom of
                    the same molecule. Canonical ranks of A, plus resonance-equivalent terminal
                    O/S, intersected with the site of change. ALL A-SIDE -- reproduced here.
      `_exchanged`  a whole symmetry class comes back mapped crosswise between the two crystals,
                    detected by comparing which residue each member faces in A against which it
                    faces in B. NOT COMPUTABLE without B's contact table, and never will be.

    `_symsite` was nonetheless empty on this stream, because `evidence_v4` filters it by
    `_counterpart` -- the atoms appearing in `analogue_contacts` or `conserved_interactions`, both
    of which are empty here. That filter's PURPOSE is A-side though, and its docstring says so: a
    symmetric atom the edit DELETED carries no cross-molecule identity claim, because there is
    nothing on the analogue side it could be confused with. That test is "does this atom survive
    into the analogue", which is a question about the atom MAP, not about a crystal -- and the role
    already answers it. `CHANGED` means absent from the analogue; ATTACHMENT POINT, SUBSTITUTION
    BOUNDARY and MOVED are all kept atoms. So the filter is reproduced by role, exactly.

    The rendered result is indistinguishable from the crystal stream's, which is the point:
    render_v7 prints `*** SYMMETRY -- <first sentence>` and the `_exchanged` clause is appended as
    a SECOND sentence, so it reaches no page at all -- 0 occurrences of "PERMUTATION WITHIN ITS
    SYMMETRY CLASS" across the 762 shipped crystal pages that carry the caveat. The oracle
    therefore closes completely rather than narrowing, and the note text below is `evidence_v4`'s
    base wording verbatim so the two streams cannot drift apart.
    """
    A = Chem.MolFromSmiles(input_smiles or '')
    if A is None:
        return None, []
    try:
        m, names = E.ccd_mol(code)
    except Exception:
        return None, []
    if m is None:
        return None, []
    mt = m.GetSubstructMatch(A)
    if not (mt and len(mt) == A.GetNumAtoms()):
        return None, []
    nm_of = {i: names[mt[i]] for i in range(A.GetNumAtoms())}
    try:
        from rdkit.Chem import CanonicalRankAtoms as _cra
        ranks = list(_cra(A, breakTies=False))
    except Exception:
        return None, []
    dup = collections.Counter(ranks)
    sym = {nm_of[i] for i in range(A.GetNumAtoms()) if i in nm_of and dup[ranks[i]] > 1}
    # Resonance-equivalent terminal O/S: a carboxylate, phosphate, sulfonate, sulfonamide or nitro
    # group's oxygens are interchangeable however the SMILES draws them, and canonical ranks do not
    # see that. Same test as evidence_v4's.
    for at in A.GetAtoms():
        if at.GetSymbol() not in ('C', 'P', 'S', 'N'):
            continue
        term = [nb.GetIdx() for nb in at.GetNeighbors()
                if nb.GetSymbol() in ('O', 'S') and nb.GetDegree() == 1]
        if len(term) > 1:
            sym |= {nm_of[i] for i in term if i in nm_of}
    # the counterpart filter, by role: a CHANGED atom is absent from the analogue
    kept = {x['atom'] for x in site_of_change if not (x.get('role') or '').startswith('CHANGED')}
    site = sorted(sym & kept)
    if not site:
        return None, sorted(sym)
    note = ('SYMMETRY-EQUIVALENT ATOMS CARRY AN IDENTITY CLAIM HERE: %s %s '
            'indistinguishable from other atoms of the same molecule by graph, so the '
            'mapping between the two molecules is arbitrary among them. A row saying one '
            'of these moved to a different residue may be a relabelling rather than a '
            'change in pose -- two chemically identical rings can come back mapped '
            'crosswise, which reads as the rings swapping sub-pockets when nothing '
            'moved. Do not build a claim on which individual one of these atoms went '
            'where.' % (', '.join(site), 'is' if len(site) == 1 else 'are'))
    return note, sorted(sym)


# --------------------------------------------------------------------------------------------
# workers
# --------------------------------------------------------------------------------------------
def _facts_job(pdb):
    return pdb, BSA.cif_facts(pdb)


def _build_job(job):
    """One pair: A's contact table, its site of change, and its pocket envelope."""
    pid, pdb, code, rec = job
    try:
        ev = E.build(rec, with_label_side=True)
    except Exception as exc:                                               # noqa: BLE001
        return pid, None, None, 'evidence_v4 raised: %s' % type(exc).__name__
    if not ev or not ev.get('MODEL_INPUT', {}).get('atoms'):
        return pid, None, None, 'no describable complex (ligand/pocket unusable)'
    lo = ev.get('LABEL_ONLY') or {}
    soc = lo.get('site_of_change') or []
    if not soc:
        # Distinguished because the two have different meanings. The commonest cause is not a
        # mapper failure: A's crystal simply does not model the edited atom (a disordered halogen),
        # which `QA.unmodelled_site_atoms` names. A pair with neither is a real mapping failure.
        why = ("site_of_change empty: A's crystal does not model the edited atoms (%s)"
               % ', '.join(ev['QA'].get('unmodelled_site_atoms') or [])
               if ev['QA'].get('unmodelled_site_atoms') else
               'site_of_change empty: the mapper found no changed atom')
        return pid, None, None, why
    # SYMMETRY, computed from A's graph (see symmetry_note). Written onto the evidence packet so
    # the shared renderer picks it up through render_v7 exactly as it does on the crystal stream,
    # rather than through a second code path that could word it differently.
    note, sym_all = symmetry_note(rec.get('input'), code, soc)
    if note:
        lo['symmetry_note'] = note
        lo['symmetry_equivalent_atoms'] = sym_all
    try:
        env = ENV.envelope_for(pdb, code)
    except Exception as exc:                                               # noqa: BLE001
        return pid, None, None, 'envelope raised: %s' % type(exc).__name__
    if not env or env.get('error') or not env.get('residues'):
        return pid, None, None, 'no pocket envelope (rules 1 and 1c are defined against it)'
    # build_envelope_g5's necessary condition, re-measured per pair: a contact-table residue
    # recorded INSIDE the cut must be in the envelope. A miss is a bookkeeping bug here (wrong
    # ligand copy, wrong chain), not a property of the data.
    have = {'%s%s' % (x['res'], x['rn']) for x in env['residues']}
    tbl = ENV.table_residues(ev)
    miss = sorted(k for k, d in tbl.items() if d <= env.get('cut_A', 8.0) + 0.01 and k not in have)
    return pid, ev, env, ('ENVELOPE MISSES A TABLE RESIDUE: %s' % ', '.join(miss[:4])
                          if miss else None)


# --------------------------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------------------------
def to_record(source_key, pdb, ev, env, row, code, route, xcheck, n_iso, spans,
              benchmark_leak=None):
    """Adapt one built pair onto `intent_packet_schema.to_record`, which owns the pool's schema.

    `paper` and `audit_only` are passed POPULATED on purpose. The prose and the outcome are
    withheld from the RENDERED PAGE, not from the data -- they are the held-out validation set, and
    an adjudicator has to be able to go back to them. The strip is the renderer's job, and
    `assert_no_heldout` below is what proves the renderer did it.
    """
    rec = S.to_record(
        source_key=source_key,
        source=SOURCE,
        target=ev['target'],
        pdb_input=pdb,
        ligand_input=code,
        input_smiles=ev['MODEL_INPUT']['input_smiles'],
        analogue_smiles=ev['ANSWER']['analogue_smiles'],
        evidence=ev,
        envelope=env,
        direction={'basis': row.get('direction_basis'), 'input_first': True,
                   'input_date': None, 'analogue_date': None, 'reoriented': False},
        paper={'pmid': row.get('pmid'),
               'transformation': row.get('transformation'),
               'author_reason': row.get('author_reason'),
               'evidence_quote': row.get('evidence_quote'),
               'reason_type': row.get('reason_type'),
               'structural_claim': row.get('structural_claim'),
               'compound_a': row.get('compound_a'),
               'compound_b': row.get('compound_b'),
               'n_labellers': row.get('n_labellers'),
               'tranche': row.get('tranche')},
        outcome=(' | '.join('[%s] %s' % (x['kind'], x['text']) for x in spans) or None),
        tanimoto=ev.get('tanimoto'),
        # This stream's ids never reverse -- the paper fixes the direction, so the packet id IS the
        # upstream row's id and the default is correct. Passed explicitly anyway, because relying
        # on a default for a join key is how build-crystal's 1,012 re-oriented rows joined to
        # nothing.
        mined_key=source_key,
        # Only under --benchmark-invert. Manifest-only by intent_packet_schema: the renderer never
        # reads it, so a labeller cannot see that their pair overlaps the benchmark.
        benchmark_leak=benchmark_leak,
    )
    rec['audit_only']['outcome_spans'] = spans
    rec['provenance'] = {'ligand_route': route, 'ligand_crosscheck': xcheck,
                         'isotope_labels_cleared': list(n_iso)}
    return rec


def rerender(a):
    """Re-render batches from an existing records.jsonl, applying the pool's real serials.

    Rendering is pure string work over records that already hold the atom table, the envelope and
    the site of change, so re-stamping ids and rebuilding every page costs seconds. That is why the
    build never had to wait on the serial decision, and why a fix to the shared renderer costs a
    re-render rather than a rebuild.
    """
    id_map = load_pair_id_map(a.pair_id_map)
    pool = [json.loads(l) for l in open(a.records_from)]
    print('re-rendering %d records from %s' % (len(pool), a.records_from))
    if id_map:
        missing = [r for r in pool if r['source_key'] not in id_map]
        for r in pool:
            r['pair_id'] = id_map.get(r['source_key']) or r.get('pair_id')
        pool.sort(key=lambda r: r['pair_id'] or '')
        print('  serials from the map: %d of %d covered, %d left as they were'
              % (len(pool) - len(missing), len(pool), len(missing)))
    else:
        S.assign_serials(pool, seed=a.seed, start=a.serial_start)
        # sorted, because assign_serials hands the pool back in SHUFFLED order -- pool[0] and
        # pool[-1] are two arbitrary serials, not the range.
        _ser = sorted(r['pair_id'] for r in pool)
        print('  no --pair-id-map: PROVISIONAL serials over this stream only (%s..%s)'
              % (_ser[0], _ser[-1]))
    bdir = os.path.join(a.out_dir, 'batches' if id_map else 'batches_provisional')
    # write_batches gates every record before opening a file and clears stale batch_*.txt, so this
    # directory describes exactly this run. It matters here: a 1,619-pair render at --per 100 left
    # 17 batch files and a 1,373-pair one leaves 14, and the three survivors would have held the
    # benchmark-contaminated pairs the guard had just removed.
    batches, _m = S.write_batches(pool, bdir, a.per, seed=a.seed,
                                  title='DESIGN-INTENT CORPUS' if id_map else
                                        'DESIGN-INTENT CORPUS (PROVISIONAL SERIALS)')
    print('  gated and wrote %d batches + %s to %s' % (len(batches), S.MANIFEST_NAME, bdir))
    return 0


# --------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default=PAIRS)
    ap.add_argument('--expected', default=EXPECTED)
    ap.add_argument('--ligmap', default=LIGMAP,
                    help='resolve_ligand_for_literature_pairs.py output, for the cross-check only')
    ap.add_argument('--out-dir', default=OUT_DEFAULT)
    ap.add_argument('--limit', type=int, default=0, help='dry run on the first N selected pairs')
    ap.add_argument('--sample', type=int, default=0,
                    help='dry run on a random N of the selection (--seed). The first N are an '
                         'alphabetical slice of two or three papers and tell you nothing about the '
                         'rest, which is the same reason make_full_batches_g5 shuffles its batches')
    ap.add_argument('--workers', type=int, default=min(16, os.cpu_count() or 4))
    ap.add_argument('--per', type=int, default=100, help='pairs per rendered batch file')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--no-fetch', action='store_true', help='do not download missing mmCIFs')
    ap.add_argument('--ccd-ext', default='',
                    help='a prebuilt CCD extension to reuse; default is one built under --out-dir')
    ap.add_argument('--no-ccd-ext', action='store_true',
                    help='do NOT extend the CCD cache. Costs ~1,315 pairs; see merge_ccd_ext')
    ap.add_argument('--validate-soc', type=int, default=-1, metavar='N',
                    help='compare the shipped site_of_change against the DEPOSITED compound B on '
                         'N randomly chosen pairs that carry a pdb_id_b (0 = all of them), report '
                         'the agreement rate and every failure case, and build nothing else')
    ap.add_argument('--pair-id-map', default='',
                    help='{source_key: pair_id} from the combined-pool assembler. Without it, '
                         'records get provisional L##### ids')
    ap.add_argument('--serial-start', type=int, default=1,
                    help='first serial for assign_serials; the combined-pool assembler owns this')
    ap.add_argument('--provisional-batches', action='store_true',
                    help='also render pages using PROVISIONAL serials over this stream alone. The '
                         'shipping pages come from the combined pool')
    ap.add_argument('--records-from', default='',
                    help='re-render batches from an existing records.jsonl (seconds, no evidence '
                         'rebuild). Use with --pair-id-map once the pool serials are assigned')
    ap.add_argument('--benchmark-from',
                    default=os.path.join(V6, 'sft_out_g2', 'sft_pocket.jsonl'),
                    help='the frozen val benchmark; pairs sharing its target, PDB entry or input '
                         'SMILES are dropped. Pass \'\' to disable')
    ap.add_argument('--benchmark-drop', default='',
                    help='JSON of source_key -> {why: [...]}, the pool-wide drop list. Only read '
                         'under --benchmark-invert, which selects BY it rather than computing the '
                         'three guards again -- the two must agree, and the list is the authority')
    ap.add_argument('--benchmark-invert', action='store_true',
                    help='build ONLY the pairs the benchmark guard would remove, each carrying '
                         'its leak reason in `benchmark_leak`. The supplementary pool; never to '
                         'be merged into the main one')
    ap.add_argument('--census', action='store_true',
                    help='resolve and cross-check every selected pair, report the expected yield, '
                         'and stop before building any evidence')
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    if a.records_from:
        return rerender(a)

    bench_t, bench_p, bench_s = benchmark_keys(a.benchmark_from)
    # THE INVERTED GUARD. The main build recomputes the three guards from the benchmark itself;
    # the inverted build selects by the agreed pool-wide DROP LIST instead. They have to agree,
    # and where they could differ the list wins -- it is the artifact the main pool's exclusions
    # were actually taken against, so selecting by anything else would ship a supplementary pool
    # that is not the complement of the pool it supplements.
    bench_drop = {}
    if a.benchmark_invert:
        if not a.benchmark_drop or not os.path.exists(a.benchmark_drop):
            raise SystemExit(
                '--benchmark-invert needs --benchmark-drop pointing at the pool-wide drop list: '
                'the inverted build is DEFINED as the pairs on it. Got %r.' % a.benchmark_drop)
        bench_drop = {k: v for k, v in json.load(open(a.benchmark_drop)).items()
                      if (v or {}).get('source') in (None, SOURCE)}
        print('benchmark guard INVERTED: selecting the %d literature pair(s) on %s'
              % (len(bench_drop), os.path.basename(a.benchmark_drop)))
    if bench_t or bench_p:
        print('benchmark guard: %d targets, %d entries, %d input SMILES from %s'
              % (len(bench_t), len(bench_p), len(bench_s),
                 os.path.relpath(a.benchmark_from, ROOT)))
    else:
        print('benchmark guard: DISABLED -- pairs may share a target with the frozen val set')

    rows = json.load(open(a.pairs))
    sel = select(rows)
    print('%s rows -> %d selected (both SMILES, an A accession, not a surrogate pocket, '
          'direction_basis in %s)' % (format(len(rows), ','), len(sel), '/'.join(DIRECTION_BASIS)))
    print('   reason_type: %s' % dict(collections.Counter(r['reason_type'] for r in sel)))
    print('   B has a deposited structure: %d of %d'
          % (sum(1 for r in sel if r.get('pdb_id_b')), len(sel)))
    # The LIGAND CROSS-CHECK runs over every selected pair whatever --limit says: it is cheap
    # (mmCIF reads and RDKit, no evidence build) and a disagreement between the two independent
    # resolutions is the only cheap signal we have that a contact table was computed from the wrong
    # ligand. Measuring it on 30 pairs would answer nothing. --limit bounds the BUILD only.
    build_keys = None
    if a.census:
        build_keys = set()
        print('   CENSUS: resolving all %d, building none' % len(sel))
    elif a.sample:
        pick = random.Random(a.seed).sample(sel, min(a.sample, len(sel)))
        build_keys = {pair_key(r) for r in pick}
        print('   DRY RUN: building a random %d of %d (seed %d); the cross-check covers all %d'
              % (len(build_keys), len(sel), a.seed, len(sel)))
    elif a.limit:
        build_keys = {pair_key(r) for r in sel[:a.limit]}
        print('   DRY RUN: building the first %d; the cross-check still covers all %d'
              % (len(build_keys), len(sel)))

    # ---- the PDB sweep's (accession -> ligand code -> SMILES) and its targets ----------------
    sweep, tgt = collections.defaultdict(dict), {}
    for _pm, v in json.load(open(a.expected)).items():
        for p in (v.get('pairs') or []):
            codex = (p.get('pdb') or '').upper()
            if not codex:
                continue
            if p.get('target'):
                tgt.setdefault(codex, p['target'])
            for side in 'ab':
                c, smi = p.get('ligand_%s' % side), p.get('smiles_%s' % side)
                if c and smi:
                    sweep[codex][c.upper()] = smi
    n_sweep = len(tgt)
    if os.path.exists(ENTRY_META):
        for codex, v in json.load(open(ENTRY_META)).items():
            unp = (v.get('uniprot') or [None])[0]
            if unp and codex.upper() not in tgt:
                tgt[codex.upper()] = unp
    print('targets: %d from the PDB sweep, %d more from v2_entry_meta'
          % (n_sweep, len(tgt) - n_sweep))

    # ---- mmCIFs on disk ----------------------------------------------------------------------
    need = sorted({str(r['pdb_id_a']).upper()[:4] for r in sel})
    missing = [p for p in need if not os.path.exists(BSA.cif_path(p))]
    print('A-side accessions: %d distinct, %d not in the mirror' % (len(need), len(missing)))
    if missing and not a.no_fetch:
        print('  downloaded %d/%d' % (sum(1 for p in missing if BSA.fetch_cif(p)), len(missing)))

    # ---- het components + UniProt per accession, in parallel --------------------------------
    print('reading %d mmCIFs on %d workers ...' % (len(need), a.workers), flush=True)
    facts = {}
    with mp.Pool(a.workers) as pool:
        for pdb, f in pool.imap_unordered(_facts_job, need, chunksize=4):
            facts[pdb] = f

    # ---- refresh the CCD cache for the components these entries actually contain -------------
    # --ccd-ext is READ-ONLY and may list several files (os.pathsep); anything this run has to
    # build itself is always written under --out-dir. Conflating the two is how the first version
    # tried to open a pathsep-joined string for writing.
    ccd_paths = [x for x in (a.ccd_ext or '').split(os.pathsep) if x and os.path.exists(x)]
    if ccd_paths:
        print('CCD cache +%d from %d given extension file(s)'
              % (merge_ccd_ext(os.pathsep.join(ccd_paths)), len(ccd_paths)))
    cand = sorted({c for pdb in need for c in (facts.get(pdb) or (set(), None))[0]})
    gap = [c for c in cand if c not in E.CCD]
    print('candidate het components: %d distinct, %d with no definition in the CCD cache'
          % (len(cand), len(gap)))
    if gap and not a.no_ccd_ext:
        own = os.path.join(a.out_dir, 'ccd_atoms_ext_intent.json')
        if not os.path.exists(own):
            print('  parsing %s for them ...' % os.path.basename(COMPONENTS), flush=True)
            got = XCCD.parse_ccd(COMPONENTS, set(gap))
            got = {k: v for k, v in got.items() if v['atoms'] and v['bonds']}
            json.dump(got, open(own, 'w'))
            print('  extracted %d/%d definitions -> %s' % (len(got), len(gap), own))
        n = merge_ccd_ext(own)
        ccd_paths.append(own)
        print('  CCD cache %d -> %d (+%d)' % (len(E.CCD) - n, len(E.CCD), n))
    # the workers re-import this module and replay the same merges
    if ccd_paths:
        os.environ[CCD_EXT_ENV] = os.pathsep.join(ccd_paths)

    if a.validate_soc >= 0:
        return validate_soc(sel, sweep, tgt, facts, a)

    # ---- resolve A's component, and cross-check it against the independent resolver ----------
    ligmap = {}
    if os.path.exists(a.ligmap):
        for r in json.load(open(a.ligmap)):
            ligmap[(str(r.get('pmid')), str(r.get('pdb_id_a')).upper()[:4],
                    str(r.get('compound_a')), str(r.get('compound_b')))] = r
        print('cross-check source: %d rows from %s' % (len(ligmap), a.ligmap))
    else:
        print('cross-check source ABSENT (%s) -- no cross-check will be written' % a.ligmap)

    jobs, dropped, xc = [], [], collections.Counter()
    census_ok, n_iso_by_pair, source_key_of = [], {}, {}
    unresolved_why = collections.Counter()
    unresolved_ex = collections.defaultdict(list)
    xc_rows, byroute = [], collections.Counter()
    for row in sel:
        pdb = str(row['pdb_id_a']).upper()[:4]
        pid_stub = '%s %s->%s [%s]' % (pdb, row.get('compound_a'), row.get('compound_b'),
                                       row.get('pmid'))
        wanted = build_keys is None or pair_key(row) in build_keys
        if not os.path.exists(BSA.cif_path(pdb)):
            if wanted or a.census:
                dropped.append((pid_stub, row, 'no mmCIF for A on disk'))
            xc['dropped before resolution'] += 1
            continue
        _tgt = tgt.get(pdb) or (facts.get(pdb) or (set(), None))[1]
        if a.benchmark_invert:
            # Selection is by the list, not by recomputing the guards: `pid_stub` IS this
            # stream's source_key (a literature pair is never re-oriented, so the packet id and
            # the mined id are the same string -- stated, not assumed, because the crystal
            # stream's are NOT and that distinction has cost this pipeline two joins).
            if pid_stub not in bench_drop:
                continue
        elif pdb in bench_p or (_tgt and _tgt in bench_t):
            if wanted or a.census:
                dropped.append((pid_stub, row,
                                'shares a %s with the frozen val benchmark'
                                % ('PDB entry' if pdb in bench_p else 'UniProt target')))
            continue
        code, route = resolve_code(pdb, normalise(row.get('smiles_a'))[0], sweep, facts)
        other = ligmap.get(pair_key(row))
        ocode = (other or {}).get('ligand_code')
        otier = (other or {}).get('match')
        if other is None:
            verdict = 'not covered by the other resolver'
        elif code and ocode and code.upper() == ocode.upper():
            verdict = 'AGREE (%s / %s)' % (route, otier)
        elif code and ocode:
            verdict = 'DISAGREE (here %s via %s / there %s via %s)' % (code, route, ocode, otier)
        elif code and not ocode:
            verdict = 'only here (%s via %s; there %s)' % (code, route, otier)
        elif ocode and not code:
            verdict = 'only there (%s via %s; here %s)' % (ocode, otier, route)
        else:
            verdict = 'neither resolved'
        xc[verdict.split(' (')[0]] += 1
        if other is not None:
            xc_rows.append({'pair': pid_stub, 'pdb': pdb, 'here': code, 'here_route': route,
                            'there': ocode, 'there_tier': otier, 'verdict': verdict,
                            'n_candidates': other.get('n_candidates'),
                            'smiles_a': row.get('smiles_a')})
        if not code:
            if wanted or a.census:
                dropped.append((pid_stub, row, route))
            if a.census:
                v, detail = classify_unresolved(pdb, normalise(row.get('smiles_a'))[0], facts)
                unresolved_why[v] += 1
                if len(unresolved_ex[v]) < 4:
                    unresolved_ex[v].append('%s  %s' % (pid_stub, detail))
            continue
        byroute[route] += 1
        if not (wanted or a.census):
            continue
        # Fail here, with a reason, rather than inside build() which returns None and says nothing.
        _norm_a = normalise(row.get('smiles_a'))[0]
        _A = Chem.MolFromSmiles(_norm_a or '')
        _mt, _why = ccd_name_match(code, _A) if _A is not None else (None, 'A unparseable')
        if _mt is None:
            dropped.append((pid_stub, row, "A's atoms cannot be named: %s" % _why))
            continue
        smi_a, n_iso_a = normalise(row.get('smiles_a'))
        smi_b, n_iso_b = normalise(row.get('smiles_b'))
        if not smi_a or not smi_b:
            dropped.append((pid_stub, row, 'unparseable SMILES'))
            continue
        if smi_a == smi_b:
            # Separated from a plain duplicate because the cause and the lesson differ: these are
            # real SAR pairs whose edit is isotopic labelling, which no crystal can see and which
            # therefore has no site of change and no pocket consequence to write about.
            dropped.append((pid_stub, row,
                            'the edit is isotopic labelling only (invisible in a crystal)'
                            if (n_iso_a or n_iso_b) else 'A and B are the same molecule'))
            continue
        if smi_a in bench_s and not a.benchmark_invert:
            dropped.append((pid_stub, row, 'shares an input SMILES with the frozen val benchmark'))
            continue
        qa, qb = BSA.props(smi_a), BSA.props(smi_b)
        if not qa or not qb:
            dropped.append((pid_stub, row, 'descriptors uncomputable'))
            continue
        if not wanted:
            census_ok.append(pid_stub)
            continue
        # Everything downstream is keyed on the corpus id. The labeller-facing `pair_id` is
        # stamped on at assembly, once the whole set is known. See load_pair_id_map().
        source_key = pid_stub
        pid = source_key
        rec = {'pdb': pdb, 'input_code': code, 'input': smi_a, 'analogue': smi_b,
               # The header prints this verbatim. 'not resolved' reads as a protein name being
               # withheld, and rule 13 ("name no protein that is not this one") is odd with none
               # named at all, so fall back to the entry code -- which is a fact about the pair and
               # is on the page already in no other form. 6 of 1,619 pairs.
               'target': (tgt.get(pdb) or (facts.get(pdb) or (set(), None))[1]
                          or 'unassigned (PDB %s)' % pdb),
               # BOTH None on purpose -- see the module docstring. A paper compound label here
               # could collide with a real CCD code and pull an unrelated crystal in as B.
               'analogue_pdb': None, 'analogue_code': None,
               'tanimoto': BSA.tanimoto(smi_a, smi_b) or 0.0,
               'heavy': [qa['heavy'], qb['heavy']], 'clogp': [qa['clogp'], qb['clogp']],
               'tpsa': [qa['tpsa'], qb['tpsa']], 'rotb': [qa['rotb'], qb['rotb']],
               'hbd': [qa['hbd'], qb['hbd']], 'hba': [qa['hba'], qb['hba']]}
        n_iso_by_pair[pid] = (n_iso_a, n_iso_b)
        source_key_of[pid] = source_key
        jobs.append((pid, pdb, code, rec, row, route, verdict))

    if ligmap:
        json.dump({'summary': dict(xc), 'rows': xc_rows},
                  open(os.path.join(a.out_dir, 'ligand_crosscheck.json'), 'w'), indent=1)
    print('\nligand resolution (this script, build_sarlita_arm routes): %s' % dict(byroute))
    print('cross-check against resolve_ligand_for_literature_pairs.py: %s' % dict(xc))
    if a.census:
        print('\nCENSUS of all %d selected pairs' % len(sel))
        print('  would reach evidence_v4.build(): %d' % len(census_ok))
        print('  would not, by reason:')
        for k, n in collections.Counter(w for _p, _r, w in dropped).most_common():
            print('    %-66s %d' % (k[:66], n))
        if unresolved_why:
            print('\n  WHY NO COMPONENT RESOLVED, for the pairs above. Every candidate in the')
            print('  entry was already tried by exact SMILES, by skeleton and by graph')
            print('  isomorphism, so this is what the entry actually holds instead:')
            for k, n in unresolved_why.most_common():
                print('    %-56s %d' % (k[:56], n))
                for e in unresolved_ex[k][:2]:
                    print('        %s' % e)
        print('\n(build() can still drop a pair on the geometry: no protein within 15 A of the '
              'ligand,\n pervasive clashes, or an edited atom the crystal does not model. The '
              'number above is the ceiling.)')
        return 0

    # ---- build the evidence ------------------------------------------------------------------
    print('\nbuilding evidence for %d pairs on %d workers ...' % (len(jobs), a.workers), flush=True)
    meta = {j[0]: j for j in jobs}
    built, warn = {}, []
    with mp.Pool(a.workers) as pool:
        for i, (pid, ev, env, why) in enumerate(
                pool.imap_unordered(_build_job, [(j[0], j[1], j[2], j[3]) for j in jobs],
                                    chunksize=4), 1):
            if ev is None:
                dropped.append((pid, meta[pid][4], why))
            else:
                if why:
                    warn.append((pid, why))
                assert pid not in built, 'duplicate pair id %r' % pid
                ev['pair'] = pid              # the paper's compound labels, not a CCD code for B
                ev['LABEL_ONLY']['analogue_pdb'] = 'none (compound B is a SMILES only)'
                # render_v7 prints `numbering_consistent: %s` from this. There are two crystals to
                # compare numbering between in the structural corpus and one here, so None would
                # read as a withheld warning rather than as a question that does not arise.
                ev['LABEL_ONLY']['numbering_consistent'] = 'n/a -- only one crystal in this pair'
                built[pid] = (ev, env)
            if i % 200 == 0:
                print('  %d/%d built, %d dropped' % (i, len(jobs), len(dropped)), flush=True)

    # ---- assemble ONE pool, in the shared schema ---------------------------------------------
    pool = []
    for key in sorted(built):
        ev, env = built[key]
        _pid, pdb, code, _rec, row, route, verdict = meta[key]
        leak = None
        if a.benchmark_invert:
            hit = bench_drop.get(key) or {}
            # TWO fields, deliberately. `why` is what the agreed drop list says, and it is the
            # authority -- it is what the main pool's exclusions were actually taken against.
            # `guards` is recomputed here from the benchmark itself, so a future divergence
            # between the list and the benchmark is visible in the data rather than silently
            # resolved in favour of whichever one this script happened to read.
            guards = []
            if ev['target'] in bench_t:
                guards.append('target')
            if pdb in bench_p:
                guards.append('pdb')
            if ev['MODEL_INPUT']['input_smiles'] in bench_s:
                guards.append('input_smiles')
            leak = {'source_key': key, 'why': sorted(hit.get('why') or ['unspecified']),
                    'guards': guards, 'list': os.path.basename(a.benchmark_drop),
                    'benchmark': 'sft_out_g2 val, 262 pairs'}
        pool.append(to_record(key, pdb, ev, env, row, code, route, verdict,
                              n_iso_by_pair[key], outcome_spans(row), benchmark_leak=leak))

    # PROVISIONAL serials, for the pre-flight and for --provisional-batches only. The shipping
    # serial is assigned by whoever assembles the COMBINED pool: a serial depends on the whole
    # pool, so every one after the first changed row moves when the other stream's count changes.
    # `source_key` is the join key and never moves -- see intent_packet_schema.assign_serials.
    id_map = load_pair_id_map(a.pair_id_map)
    serial_of = {}
    if id_map:
        missing = [r for r in pool if r['source_key'] not in id_map]
        for r in pool:
            r['pair_id'] = id_map.get(r['source_key'])
        pool.sort(key=lambda r: r['pair_id'] or '')
        print('pair_id: taken from --pair-id-map (%d of %d covered, %d left unassigned)'
              % (len(pool) - len(missing), len(pool), len(missing)))
    else:
        S.assign_serials(pool, seed=a.seed, start=a.serial_start)
        # L#####, not P#####. `assign_serials` numbers P because it is written for the COMBINED
        # pool; this stream's own provisional numbering has always been documented as L (see
        # --pair-id-map's help, and make_batches' NATIVE_SHAPES, which expects exactly `P|L`).
        # Leaving it P gives two streams one numbering, so `P00001` means a crystal pair and a
        # literature pair at once -- and the two are then only told apart by which file you
        # happened to read.
        for r in pool:
            r['pair_id'] = 'L' + r['pair_id'][1:]
        _ser = sorted(r['pair_id'] for r in pool)
        print('pair_id: PROVISIONAL serials from assign_serials over THIS stream only '
              '(%s..%s).\n   The shipping ids come from the combined pool; re-render with '
              '--records-from and --pair-id-map,\n   which costs seconds and rebuilds no evidence.'
              % (_ser[0], _ser[-1]))
    serial_of = {r['source_key']: r['pair_id'] for r in pool}

    # ---- the POOL DELIVERABLE goes to disk first ---------------------------------------------
    # Records are data, not a labeller's page: nothing in them is shown to anyone, so a renderer
    # that is leaking must not cost us the build. Pages come after the gate, and only if it passes.
    if not id_map and not a.provisional_batches:
        for r in pool:
            r['pair_id'] = None      # the shipping serial belongs to the combined pool
    elif not id_map:
        # --provisional-batches RENDERS pages carrying these serials, and the assembler joins a
        # record to its page by the record's own id. Nulling the id here while the page shows
        # L00001 leaves records.jsonl and batches_provisional/ describing the same pairs under two
        # different keys, and the assembler then reports all of them as "no rendered packet".
        # They are still provisional -- the shipping id is assigned over the combined pool -- but
        # they must be the SAME provisional id on both sides.
        print('pair_id: PROVISIONAL L-serials kept in records.jsonl, because '
              '--provisional-batches renders pages that carry them')
    with open(os.path.join(a.out_dir, 'records.jsonl'), 'w') as fh:
        for r in pool:
            fh.write(json.dumps(r) + '\n')
    # The never-rendered half, keyed on the join key. This is the held-out validation set: on these
    # pairs we can later ask whether a chemist given only the model's information recovers the aim
    # the authors actually stated -- a question that only has an answer because the labeller never
    # saw it.
    with open(os.path.join(a.out_dir, 'manifest_heldout.jsonl'), 'w') as fh:
        for r in pool:
            fh.write(json.dumps({'source_key': r['source_key'], 'mined_key': r['mined_key'],
                                 'source': r['source'],
                                 'direction_basis': r['direction']['basis'],
                                 'provenance': r['provenance'],
                                 'outcome': r['audit_only']['outcome'],
                                 'outcome_spans': r['audit_only'].get('outcome_spans') or [],
                                 **r['paper']}) + '\n')
    json.dump({r['source_key']: r['envelope'] for r in pool},
              open(os.path.join(a.out_dir, 'envelope.json'), 'w'))
    with open(os.path.join(a.out_dir, 'dropped.jsonl'), 'w') as fh:
        for key, row, why in dropped:
            fh.write(json.dumps({'source_key': key, 'reason': why, 'pmid': row.get('pmid'),
                                 'reason_type': row.get('reason_type'),
                                 'smiles_a': row.get('smiles_a'),
                                 'smiles_b': row.get('smiles_b')}) + '\n')
    # the three guarantees, re-measured on the rows actually written rather than assumed
    if a.benchmark_invert:
        # The guarantee is the OTHER way round here, and it still has to be measured: every row
        # written must trip at least one of the three guards. A row that trips none would be a
        # clean pair sitting in a pool the user intends to FILTER OUT at training time -- i.e.
        # training data silently discarded, which is the quiet failure of an inverted build.
        clean = [r for r in pool
                 if r['target'] not in bench_t and r['pdb_input'] not in bench_p
                 and r['input_smiles'] not in bench_s]
        assert not clean, ('%d row(s) in the inverted pool trip none of the three guards, e.g. %s'
                           % (len(clean), ', '.join(r['source_key'] for r in clean[:3])))
        assert all(r.get('benchmark_leak') for r in pool), 'a row has no benchmark_leak reason'
        print('wrote records.jsonl, manifest_heldout.jsonl, envelope.json, dropped.jsonl')
        print('inverted guard re-measured on the written rows: all %d trip a guard and all carry '
              'a reason' % len(pool))
    else:
        assert not ({r['target'] for r in pool} & bench_t), 'benchmark target leak'
        assert not ({r['pdb_input'] for r in pool} & bench_p), 'benchmark PDB leak'
        assert not ({r['input_smiles'] for r in pool} & bench_s), 'benchmark input SMILES leak'
        print('wrote records.jsonl, manifest_heldout.jsonl, envelope.json, dropped.jsonl')
        print('benchmark leakage re-measured on the written rows: target/entry/SMILES all clean')

    # ---- PRE-FLIGHT: render everything and run BOTH gates before any page is written ---------
    for r in pool:
        r['pair_id'] = r['pair_id'] or serial_of[r['source_key']]
    print('pre-flight: rendering %d records through intent_packet_schema and gating ...'
          % len(pool), flush=True)
    try:
        # dry_run renders every record and runs both gates WITHOUT opening an output file. The
        # ordering used to live in a local wrapper here; it is the module's guarantee now, so this
        # asks only for the gate -- on this stream the records are the deliverable and the pages
        # are optional, so gating without writing is exactly what is wanted.
        S.write_batches(pool, os.path.join(a.out_dir, 'batches_provisional'), a.per,
                        seed=a.seed, dry_run=True)
    except RuntimeError as exc:
        print('\nPRE-FLIGHT FAILED -- no page written. %s' % exc)
        print('The records above are complete and are the pool deliverable; only the RENDER is\n'
              'blocked. intent_packet_schema.paper_block prints author_reason/evidence_quote/\n'
              'reason_type whenever `paper` is populated, which is every pair of this stream and\n'
              'none of the crystal stream -- so their clean run could not exercise it. Once those\n'
              'two blocks are constants, re-render with:\n'
              '    --records-from %s --out-dir %s\n'
              'which costs seconds and rebuilds no evidence.'
              % (os.path.join(a.out_dir, 'records.jsonl'), a.out_dir))
        return 3
    print('   held-out gate and B-side gate both clean on %d records' % len(pool))

    if a.provisional_batches:
        bdir = os.path.join(a.out_dir, 'batches_provisional')
        batches, _m = S.write_batches(
            pool, bdir, a.per, seed=a.seed,
            title='DESIGN-INTENT CORPUS (PROVISIONAL SERIALS -- literature stream only)')
        # The module writes S.MANIFEST_NAME beside the batches it describes, and clears stale
        # batch_*.txt first. This script used to write two more manifest copies under its own
        # names: the same "correct file beside a plausible stale one" hazard that cost the pool its
        # heldout_join.json, and a shared schema whose output filenames are left to callers is not
        # shared.
        print('   wrote %d PROVISIONAL batches + %s to %s -- not the shipping pages'
              % (len(batches), S.MANIFEST_NAME, bdir))
    if not id_map:
        for r in pool:
            r['pair_id'] = None

    records = pool
    # ---- what happened -----------------------------------------------------------------------
    print('\n%s' % ('=' * 78))
    print('built %d records for the ONE combined pool; reason_type %s'
          % (len(records),
             dict(collections.Counter(r['paper']['reason_type'] for r in records))))
    print('dropped %d:' % len(dropped))
    for k, n in collections.Counter(w for _p, _r, w in dropped).most_common():
        print('    %-66s %d' % (k[:66], n))
    if warn:
        print('ENVELOPE CONDITION VIOLATED on %d pairs (a bookkeeping bug, not a data property):'
              % len(warn))
        for pid, why in warn[:5]:
            print('    %s -- %s' % (pid, why))
    soc = collections.Counter()
    for p in records:
        soc['pairs'] += 1
        soc['site atoms'] += len(p['site_of_change'])
        for s in p['site_of_change']:
            soc[s['role'].split(' (')[0]] += 1
        if len(p['site_of_change']) >= 2:
            soc['pairs with >=2 site atoms'] += 1
        if p['audit_only']['outcome']:
            soc['an outcome in the held-out manifest'] += 1
        if any(p['provenance']['isotope_labels_cleared']):
            soc['isotope labels cleared'] += 1
    print('\nsite_of_change: %d atoms over %d pairs (%.1f per pair); roles %s'
          % (soc['site atoms'], soc['pairs'], soc['site atoms'] / max(1, soc['pairs']),
             {k: soc[k] for k in ('CHANGED', 'ATTACHMENT POINT', 'SUBSTITUTION BOUNDARY', 'MOVED')
              if soc[k]}))
    print('held out (never rendered): an outcome on %d pairs, author prose on all of them; '
          'isotope labels cleared on %d'
          % (soc['an outcome in the held-out manifest'], soc['isotope labels cleared']))
    print('\nwrote %s' % a.out_dir)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
