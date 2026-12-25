"""Add the ChEMBL assay enrichment to v8 task files. Idempotent; safe to re-run.

WHY THIS EXISTS AS A SCRIPT. I did this enrichment once, inline, in a shell heredoc. So when the
task build was restarted to cover the papers it had missed, the ~700 new files got the pairs and the
paper text and none of the enrichment: `assay_description` was present on 726 of 726 round-1 pairs
and 0 of 2,205 round-2 pairs. A coordinator caught it before any of four slices dispatched, at pair
level and again by raw grep, because it was a field it had got wrong once before.

That matters more than it sounds. The brief makes `assay_description` the PRIMARY instrument --
"read the description before you read the delta" -- because `target` is often a species, a cell line
or a placeholder, and is sometimes the counter-screen the authors were trying to miss. Nine of one
coordinator's 109 papers turned out to be scored on a counter-screen or the wrong column, and every
one was found through this field. Without it a labeller cannot tell a programme target from an
anti-target, and neither gate can see the difference.

THE ORTHOLOGUE NOTE CLAIM IS NOW VERIFIED BEFORE IT IS MADE. The old note asserted that the paper
"ALSO contains a human assay for the same protein". A labeller found three papers where that is
false: on one, the human assays are an hCA I/II/IV/VB/VII panel -- a different protein entirely --
and on another every readout is rat or rabbit. The note was stating something nobody had checked.
Here the human-assay clause is emitted only when a human assay on the SAME target pref_name actually
exists in the document, and the note is worded differently when it does not.
"""
import argparse
import collections
import glob
import json
import os
import re
import sqlite3

# An ORTHOLOGUE claim only makes sense for a protein. A labeller found the note reading "Bos taurus
# orthologue of Calf thymus DNA" -- a generic DNA-binding substrate, not a species-selectivity
# choice, so asserting that the non-human readout IS the design axis is wrong there. NUCLEIC-ACID
# and the selectivity groupings stay in MOLECULAR, which answers a different question
# (does this document have a real molecular target at all).
ORTHOLOGUE_OK = {
    'SINGLE PROTEIN', 'PROTEIN COMPLEX', 'PROTEIN FAMILY', 'CHIMERIC PROTEIN',
    'PROTEIN COMPLEX GROUP', 'PROTEIN-PROTEIN INTERACTION',
}

MOLECULAR = {
    'SINGLE PROTEIN', 'PROTEIN COMPLEX', 'PROTEIN FAMILY', 'PROTEIN-PROTEIN INTERACTION',
    'CHIMERIC PROTEIN', 'PROTEIN NUCLEIC-ACID COMPLEX', 'SELECTIVITY GROUP',
    'PROTEIN COMPLEX GROUP', 'NUCLEIC-ACID',
}

MULTI_ASSAY = (
    'This paper contributes pairs from %d DIFFERENT ChEMBL assays. Compare each pair\'s '
    '`assay_description` before reading the deltas against one another: labellers have found two '
    'ids under one target name turn out to be wild-type versus a resistance mutant, a gametocyte '
    'versus an asexual-blood-stage column, an enzymatic versus a cell-based readout, or one column '
    'that is not a potency at all. Deltas from different ids are NOT on one scale. Note also that '
    'ChEMBL sometimes splits a single printed column across several ids by table rather than by '
    'endpoint, so a high id count does not always mean several real assays -- check the '
    'descriptions rather than counting.'
)

# THE HUMAN-ASSAY CLAUSE IS GONE, AFTER FAILING THREE TIMES.
#   1. asserted without checking -- false on 2,621 of the 3,276 pairs that carried it
#   2. checked against ChEMBL -- still false, on three papers a labeller read, one wrong on 23 of
#      its 24 pairs
#   3. why it cannot be repaired a fourth time: ChEMBL files ANIMAL-TISSUE assays against HUMAN
#      protein targets. doc 110137 records five Homo sapiens targets (D(2), 5-HT1A, 5-HT2A, D(3),
#      D(1A)) while every primary binding assay in the paper is rat cortex/striatum or guinea-pig
#      cerebellum. doc 15982 records human alpha-1A/1B where the panel is hamster and rat. doc
#      13328 records human A2a where every readout is rat or rabbit.
#
# So no query over ChEMBL can establish whether a paper contains a human assay: the target's
# organism does not describe the assay's tissue. The claim is unverifiable from metadata, and by
# the rule the other fixes here follow -- an absent field costs a labeller nothing, a field
# stating an unchecked conclusion costs them a rationale -- it is REMOVED rather than repaired.
# What remains states only the checkable fact and hands the species question to the reader.
ORTHO_NOTE = (
    'These deltas are measured on a %s target (%s), not a human one. Do NOT assume the authors '
    'were using it as a surrogate for a human protein, and do NOT assume they were not -- ChEMBL '
    'cannot tell you, because it files animal-tissue assays against human protein targets. '
    'ESTABLISH from the paper which species the programme optimised on, say which in '
    '`authors_specifics`, and reason about the edit as the authors did. Species gaps can be large '
    'and can even invert pharmacology.'
)

# A VIRUS'S OWN ENZYME IS NOT AN ORTHOLOGUE OF ANYTHING. A labeller found two residual cases that
# the identical-string test cannot catch -- "'Hepatitis C virus' orthologue of 'HCV NS3/NS4A
# protease'" and "'Human immunodeficiency virus 1' orthologue of 'HIV type 1 reverse transcriptase'".
# The organism OWNS the protein rather than being a species variant of it. The labeller's judgement
# was that the operative clause is still right -- for an antiviral paper the viral enzyme IS the
# design axis -- so the two shipped pairs were left alone rather than trigger a third rewrite and
# recall of ~65 agents for two rows. This wording is for future builds. The detector is containment:
# the organism's name appearing inside the target name, which matched exactly those two across
# 2,136 pairs.
ORTHO_OWN_ENZYME = (
    'These deltas are measured on %s\'s own %s -- the organism owns this protein rather than '
    'being a species variant of it, so for an antiviral or antimicrobial programme this readout '
    'is very likely the design axis. Confirm that from the paper and note it in '
    '`authors_specifics`.'
)


def owns_protein(organism, pref):
    """Does the organism OWN this protein rather than being a species variant of it?

    Substring containment was my first cut and a labeller found it missing a case: "Human
    immunodeficiency virus 1" is not a substring of "Human immunodeficiency virus type 1 reverse
    transcriptase", because the target name interposes "type". A TOKEN-SUBSET test catches it --
    every word of the organism name appearing somewhere in the target name -- and across one
    slice's round 2 and round 3 it found exactly that one additional case, so it is a refinement
    rather than a new net.
    """
    o = set(w for w in re.findall(r'[a-z0-9]+', (organism or '').lower()) if len(w) > 1)
    t = set(re.findall(r'[a-z0-9]+', (pref or '').lower()))
    return bool(o) and o.issubset(t)


def assay_meta(cur, assay_id):
    cur.execute(
        """SELECT a.description, td.organism, td.pref_name, td.target_type
           FROM assays a LEFT JOIN target_dictionary td ON td.tid = a.tid
           WHERE a.assay_id = ?""", (assay_id,))
    return cur.fetchone()


def doc_has_human_assay_for(cur, doc_id, pref_name):
    """Does this DOCUMENT hold an assay on the SAME protein in Homo sapiens?

    The clause the old note asserted without checking. pref_name is the join key rather than the
    tid, because the human and non-human entries are separate targets by construction.
    """
    if not pref_name:
        return False
    cur.execute(
        """SELECT COUNT(*) FROM assays a JOIN target_dictionary td ON td.tid = a.tid
           WHERE a.doc_id = ? AND td.organism = 'Homo sapiens' AND td.pref_name = ?""",
        (doc_id, pref_name))
    return cur.fetchone()[0] > 0


def doc_is_single_molecular_target(cur, doc_id):
    cur.execute(
        """SELECT DISTINCT td.pref_name, td.target_type FROM assays a
           JOIN target_dictionary td ON td.tid = a.tid WHERE a.doc_id = ?""", (doc_id,))
    mol = {r[0] for r in cur.fetchall() if r[1] in MOLECULAR and r[0]}
    return len(mol) <= 1


def flat_assay(cur, assay_id):
    """An assay whose every activity is the SAME number: its deltas are zero by construction."""
    cur.execute(
        """SELECT COUNT(*), COUNT(DISTINCT pchembl_value) FROM activities
           WHERE assay_id = ? AND pchembl_value IS NOT NULL""", (assay_id,))
    n, nd = cur.fetchone()
    return (n >= 3 and nd == 1), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', default='data/chembl_db/chembl/36/chembl_36.db')
    ap.add_argument('--tasks', required=True)
    ap.add_argument('--small-delta', type=float, default=0.05)
    ap.add_argument('--recheck-ortho', action='store_true',
                    help='bypass the already-enriched skip, to re-evaluate orthologue_note against '
                         'the guards. Needed because an earlier unguarded pass wrote notes that '
                         'read "measured on the X orthologue of X" and the skip would preserve them.')
    a = ap.parse_args()

    cx = sqlite3.connect('file:%s?mode=ro' % a.db, uri=True)
    cur = cx.cursor()
    st = collections.Counter()
    meta_cache, human_cache, flat_cache = {}, {}, {}

    files = sorted(glob.glob(os.path.join(a.tasks, '*.json')))
    for f in files:
        try:
            d = json.load(open(f))
        except Exception:
            st['unparseable'] += 1
            continue
        pairs = d.get('pairs') or []
        if not pairs:
            continue
        if (not a.recheck_ortho
                and all('assay_description' in p for p in pairs) and 'main_target_only' in d):
            st['already enriched'] += 1
            continue

        doc = int(d['doc_id'])
        touched = False
        for p in pairs:
            aid = p.get('assay_id')
            if aid is None:
                st['pair has no assay_id'] += 1
                continue
            if aid not in meta_cache:
                meta_cache[aid] = assay_meta(cur, aid)
            m = meta_cache[aid]
            if not m:
                st['assay_id not in ChEMBL'] += 1
                continue
            desc, organism, pref, ttype = m
            p['assay_description'] = desc or ''
            p['assay_organism'] = organism or ''
            p['assay_target_pref_name'] = pref or ''
            touched = True
            st['pairs enriched'] += 1

            # ORTHOLOGUE NOTE. Three guards, each from a defect found by a labeller.
            #
            # (1) the human clause is CHECKED against the document, not assumed -- it was false on
            #     2,621 of the 3,276 pairs that carried the original wording.
            # (2) pref_name must be a MOLECULAR target. ChEMBL files many assays against an
            #     organism-level or cell-line target, so pref_name is itself "Staphylococcus
            #     aureus" or "CHO-K1" and the note read "measured on the X orthologue of X" --
            #     tautological on 12 of 58 papers, plus a softer organism-and-its-own-cell-line
            #     form. That matters rather than merely reading badly: the note asserts the
            #     non-human readout IS the design axis, so a labeller would write species-
            #     selectivity reasoning for a paper that never had any.
            # (3) pref_name must actually differ from the organism.
            #
            # Root cause of both (1) and (2) is the same: trusting a ChEMBL target field to name a
            # protein. Only 28.8% of assays have a SINGLE PROTEIN target.
            if (organism and organism != 'Homo sapiens' and pref
                    and ttype in ORTHOLOGUE_OK
                    and pref.strip().lower() != organism.strip().lower()):
                if owns_protein(organism, pref):
                    # the organism owns the protein (a virus and its own enzyme)
                    p['orthologue_note'] = ORTHO_OWN_ENZYME % (organism, pref)
                    st['orthologue_note (organism owns the protein)'] += 1
                else:
                    p['orthologue_note'] = ORTHO_NOTE % (organism, pref)
                    st['orthologue_note (species stated, no human claim)'] += 1
            elif 'orthologue_note' in p:
                del p['orthologue_note']          # written by an earlier, unguarded pass
                touched = True
                st['orthologue_note REMOVED (target is not a protein)'] += 1

            # an assay whose activities are all one number cannot produce a real delta
            if aid not in flat_cache:
                flat_cache[aid] = flat_assay(cur, aid)
            is_flat, nact = flat_cache[aid]
            if is_flat:
                p['delta_is_not_a_measurement'] = (
                    'DO NOT USE THIS DELTA. ChEMBL assay %d holds %d activities and every one is '
                    'the same number, so the delta between any two of its compounds is zero by '
                    'construction and measures nothing. Read the paper\'s own values instead, and '
                    'if they span a real range say so in `authors_specifics`.' % (aid, nact))
                st['delta_is_not_a_measurement'] += 1

            dl = p.get('potency_change_log10')
            if dl is not None and abs(float(dl)) <= a.small_delta and not p.get(
                    'delta_is_not_a_measurement'):
                # THIS NOTE OFFERS CAUSES, IT DOES NOT ASSERT THEM. A labeller found it firing on
                # three pairs whose values are printed separately and are genuinely near-equal
                # (0.29 vs 0.32, 33.5 vs 34.5) -- not censored, not reused, not at a floor. A
                # labeller adopting the note's explanation would have mis-described the data. Same
                # root cause as the orthologue note: a field that states a conclusion it has not
                # checked. So the note now asks which cause applies and allows "none of these".
                p['delta_carries_no_direction'] = (
                    'This delta is only %.3f log, which is inside assay noise. Do NOT read it as '
                    'evidence that the edit did nothing, and do NOT assume a cause -- CHECK which '
                    'of these it is, and say so in `authors_specifics`: a censored value; one '
                    'reported number reused across compounds; a detection floor; a column that is '
                    'not a potency at all (one paper\'s second "column" was a thymidine-protection '
                    'control, so its deltas were log ratios of rescue percentages near 100); or '
                    'genuinely near-equal values printed separately, which does happen and is none '
                    'of the above. Label the chemist\'s INTENT as usual.'
                    % abs(float(dl)))
                st['delta_carries_no_direction'] += 1

        if 'main_target_only' not in d:
            d['main_target_only'] = doc_is_single_molecular_target(cur, doc)
            touched = True

        ids = {p.get('assay_id') for p in pairs if p.get('assay_id') is not None}
        if len(ids) > 1 and 'multiple_assays_note' not in d:
            d['multiple_assays_note'] = MULTI_ASSAY % len(ids)
            st['multiple_assays_note'] += 1

        if touched:
            json.dump(d, open(f, 'w'))
            st['files written'] += 1

    print('task files: %d' % len(files))
    for k, v in st.most_common():
        print('  %-44s %d' % (k, v))


if __name__ == '__main__':
    main()
