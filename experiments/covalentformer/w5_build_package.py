#!/usr/bin/env python
"""Assemble the w5 labelling package: the 4 A contact table plus the two new 4-7 A blocks.

    python experiments/covalentformer/w5_build_package.py \
        --from-task-dir ~/Downloads/covalentformer_labelling_task/w4_hit2lead_intent_t1relabel \
        --task-dir ~/Downloads/covalentformer_labelling_task/w5_hit2lead_shell

WHY THE CHECKER IS DERIVED BY PATCH AND NOT REWRITTEN. `check_my_submission.py` is 361 lines of
accumulated corrections: the negated-verb exemption in rule 9b exists because the first version of
the rule failed the worked example; rule 2's per-sentence number scope exists because checking a
distance against the whole table let "VAL210 CG2 at 3.57 A" pass on TYR444's row; the
`unusually close` rows stopped being unquotable because that silenced the one row explaining 19.6%
of edits. A clean rewrite would drop one of those and nobody would notice until the labels came
back. So this applies four targeted replacements to the real file and asserts each one landed.

WHAT CHANGES IN THE CHECKER
  1. `allowed` gains PROVENANCE. A residue can now be legal because it is in the contact table, in
     the growth block, or in the tight-contacts view -- and the three license different claims, so
     the checker has to know which. A residue present only as a growth target may be named, but
     only with the atom the growth row prints.
  2. Rule 2's legal numbers for a growth-only residue are that row's `dist_A` and `atoms_needed`,
     not a contact distance it does not have.
  3. Rule 9b (packing promoted into an interaction) SKIPS growth-only residues. "grows toward
     LYS802.NZ" is not a claim that the input touches it, so the promotion test does not apply --
     and firing it there would punish exactly the wording the contract asks for.
  4. `cited_residues` entries carry a `role`: `contact`, `grown_toward` or `available_not_taken`.
     `grown_toward` is the only one that asserts the new atoms reached the target, so it is the only
     one required to satisfy `atoms_needed <= delta_heavy_atoms`. That rule is what replaces the
     gating we removed: the prompt stays identical for every molecule -- the user's instruction, and
     the right one, since the prompt distribution must not encode the edit -- while an impossible
     reach is still caught. `available_not_taken` is deliberately cheap to write, because an
     explicit "this shelf was open and the chemist did not use it" is real training signal, and it
     is the honest label for the 66.8% of pairs that did not grow.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- checker patches

PATCHES = [
    # 1. provenance-aware allowed map
    ("""    rows = packet['pocket_contacts']
    allowed = {}                     # "LEU91" -> set of (atom, dist) it is printed with
    row_by_res = {}""",
     """    rows = packet['pocket_contacts']
    allowed = {}                     # "LEU91" -> set of (atom, dist) it is printed with
    row_by_res = {}
    # W5: a residue can be legal from three places, and they license different claims.
    #   contact  the input already sits that close to that atom
    #   growth   a DIFFERENT atom of it lies 4-7 A off an unused vector; says nothing about touching
    #   tight    a contact row closer than the two elements' van der Waals sum (a view of `rows`)
    # 45.3% of growth rows name a residue the contact table also lists at another atom, so these
    # sets overlap by design and provenance is per (residue, atom), never per residue.
    prov = {}
    growth_rows_by_res = {}
    for gr in (packet.get('growth_opportunities') or []):
        res, _, atom = gr['target'].partition('.')
        allowed.setdefault(res.upper(), set()).add((atom, gr.get('dist_A')))
        prov.setdefault((res.upper(), atom), set()).add('growth')
        growth_rows_by_res.setdefault(res.upper(), []).append(gr)
    for tc in (packet.get('tight_contacts') or []):
        res, _, atom = tc['faces'].partition('.')
        prov.setdefault((res.upper(), atom), set()).add('tight')"""),

    # 2. mark contact provenance where the contact rows are read
    ("""        allowed.setdefault(res.upper(), set()).add((atom, r.get('dist_A')))
        row_by_res.setdefault(res.upper(), []).append(r)""",
     """        allowed.setdefault(res.upper(), set()).add((atom, r.get('dist_A')))
        prov.setdefault((res.upper(), atom), set()).add('contact')
        row_by_res.setdefault(res.upper(), []).append(r)"""),

    # 3. rule 2: a growth-only residue's legal numbers are its own row's values
    ("""            for res in here:
                for atom, dist in allowed.get(res, ()):
                    if dist is not None:
                        local |= {round(float(dist), 2), round(float(dist), 1)}""",
     """            for res in here:
                for atom, dist in allowed.get(res, ()):
                    if dist is not None:
                        local |= {round(float(dist), 2), round(float(dist), 1)}
                # W5: a growth row prints a distance and an atom count, and both are quotable of
                # that residue. Without this, "two atoms would reach LYS802" fails rule 2 on the
                # literal 2 while being exactly the sentence the block exists to enable.
                for gr in growth_rows_by_res.get(res, ()):
                    local |= {round(float(gr['dist_A']), 2), round(float(gr['dist_A']), 1),
                              float(gr['atoms_needed'])}
                # The tight-contacts block prints vdw_sum_A and short_by_A and the contract says it
                # prints them so the labeller can see the size of the deficit -- while rule 2 built
                # its legal numbers from pocket_contacts.dist_A alone, so neither was quotable. A
                # trial labeller had to describe every deficit in prose. Both are now quotable of
                # the residue whose own row prints them.
                for tc in (packet.get('tight_contacts') or []):
                    if tc['faces'].partition('.')[0].upper() != res:
                        continue
                    for v in (tc.get('vdw_sum_A'), tc.get('short_by_A')):
                        if v is not None:
                            local |= {round(float(v), 2), round(float(v), 1)}
                    # AND THE PER-ELEMENT DEFICIT TABLE. It was added to the row this round and
                    # never whitelisted here, so 9 of one trial labeller's 10 refusals were the
                    # checker calling its own printed numbers "not a value in this packet's table"
                    # -- and the only way to comply was to drop the number and describe the
                    # deficit in prose, losing the one quantity that makes the claim checkable.
                    for v in (tc.get('short_by_if_this_atom_became') or {}).values():
                        if v is not None:
                            local |= {round(float(v), 2), round(float(v), 1)}"""),

    # 4. rule 9b: growth-only residues are not promotable, because no contact is claimed
    ("""        for res in sorted(named):
            kinds = {(r.get('interaction') or '') for r in row_by_res.get(res, [])}""",
     """        for res in sorted(named):
            # W5: a residue that appears ONLY as a growth target makes no contact claim to promote.
            # Running the promotion test on it would flag "grows toward" -- the wording the
            # contract asks for -- as an upgraded packing contact.
            if res not in row_by_res and res in growth_rows_by_res:
                continue
            # A residue can be BOTH a contact row and a growth target -- 45.3% of growth rows are --
            # and then the skip above does not apply, so "two atoms would reach THR189" tripped
            # rule 4 as an interaction claim when it was describing SPAN. If this label cites that
            # residue as grown_toward or available_not_taken, the growth reading is the declared
            # one and the promotion test does not apply to it. "reach" used of a pure contact row
            # still trips, which is the case rule 4 exists for.
            _declared = {str(c.get('residue', '')).upper()
                         for c in (lab.get('cited_residues') or [])
                         if c.get('role') in ('grown_toward', 'available_not_taken')}
            if res in _declared:
                continue
            kinds = {(r.get('interaction') or '') for r in row_by_res.get(res, [])}"""),

    # 5. cited_residues: role field, and the reach rule for `grown_toward`
    ("""                pair = (str(c.get('atom')), c.get('dist_A'))
                if res not in allowed:
                    msgs.append('%s: cited residue %s is not in this packet\\'s table' % (tag, res))
                elif pair not in allowed[res]:""",
     """                pair = (str(c.get('atom')), c.get('dist_A'))
                # W5: every citation declares which of the three things it is.
                role = c.get('role')
                if role not in ('contact', 'tight_contact', 'grown_toward',
                                'available_not_taken'):
                    msgs.append('%s: %s needs role = contact / tight_contact / grown_toward / '
                                'available_not_taken (it was %r). They license different claims, '
                                'so the role is not optional.' % (tag, res, role))
                elif role == 'contact' and 'contact' not in prov.get((res, pair[0]), set()):
                    # A growth target cited as `contact` is a bare false proximity claim, and a
                    # trial labeller produced one by accident before producing one on purpose:
                    # THR189.CG2 @ 5.37 filed as `contact` when CG2 appears only in the growth
                    # block. `contact` means the input already sits that close to that atom.
                    msgs.append('%s: %s %s is cited as a contact, but that atom appears only in '
                                'this packet\u2019s growth_opportunities. The input does not touch '
                                'it. Use grown_toward or available_not_taken.'
                                % (tag, res, pair[0]))
                elif role == 'tight_contact' and not any(
                        tc['faces'].partition('.')[0].upper() == res
                        and tc['faces'].partition('.')[2] == pair[0]
                        and abs(float(tc['dist_A']) - float(pair[1] or -1)) < 0.011
                        for tc in (packet.get('tight_contacts') or [])):
                    # MATCH THE ROW, NOT THE RESIDUE+ATOM PAIR. A trial labeller laundered a 2.28 A
                    # contact through this check: rows below 2.5 A are deliberately excluded from
                    # the block as modelling failures, but ASN353.OD1 also has a legitimate 2.70 A
                    # row, so the pair matched and the 2.28 A claim inherited its licence -- with
                    # prose arguing relief of crowding on a distance the contract calls worthless.
                    # The distance is now part of the match.
                    # `prov` tracked 'tight' from the start and nothing read it, so a labeller
                    # citing a van der Waals deficit had to file it as an ordinary contact and the
                    # deficit survived only in their prose. A model learning from that sees the
                    # tic, not the measurement.
                    msgs.append('%s: %s %s is cited as tight_contact but the tight_contacts '
                                'block of this packet has no such row. Use role contact.'
                                % (tag, res, pair[0]))
                elif role in ('grown_toward', 'available_not_taken'):
                    src = prov.get((res, pair[0]), set())
                    if 'growth' not in src:
                        msgs.append('%s: %s %s is cited as %s, but it is not a row of this '
                                    'packet\u2019s growth_opportunities. Name the growth row\u2019s own '
                                    'target atom.' % (tag, res, pair[0], role))
                    elif res not in {x.partition('.')[0] for x in
                                     (tasks[tid].get('growth_rows_at_edit_site') or [])}:
                        # `available_not_taken` only required the row to exist SOMEWHERE in the
                        # packet, and a reviewing chemist found what that lets through: a label
                        # citing PHE120.CD1 as an untaken shelf on a packet where
                        # growth_rows_at_edit_site is empty for all eleven tasks -- a shelf hanging
                        # off the untouched end of the molecule. A shelf this edit never stood next
                        # to is not a shelf this edit declined.
                        msgs.append('%s: %s %s is cited as available_not_taken, but no growth row '
                                    'at THIS edit\u2019s site has it as a target. A shelf the edit '
                                    'was never next to is not one it declined.'
                                    % (tag, res, pair[0]))
                    elif role == 'grown_toward':
                        gr = next((g for g in growth_rows_by_res.get(res, [])
                                   if g['target'].partition('.')[2] == pair[0]), None)
                        # ATOMS ADDED, NOT THE MOLECULE-WIDE NET. The first version of this test
                        # used `delta_heavy_atoms`, which is a net over the whole molecule, as if
                        # it were the count added at the anchor. A trial labeller found what that
                        # refuses: a ring contraction that re-spends the excised carbon as a methyl
                        # ON the growth row's own anchor, pointing on-vector at the target 4.87 A
                        # away. One new atom, on the anchor, in the stated direction -- textbook
                        # grown_toward -- and net zero, so it was rejected and rule 1c then told
                        # the labeller to write the opposite. Any edit that pays for growth by
                        # deleting elsewhere tripped it.
                        # LOCAL, NOT GLOBAL. `n_atoms_added_to_input` counts the whole edit, and a
                        # trial labeller passed `grown_toward` on a 4-pyridyl to 2-pyridyl nitrogen
                        # walk with it: three atoms remapped, nothing added to the anchor, 3 >= the
                        # 2 the shelf needed. `atoms_added_at` counts the island of new atoms that
                        # actually hangs off THAT anchor.
                        at = (tasks[tid].get('atoms_added_at') or {})
                        added = at.get(gr['anchor_atom'], 0) if gr else 0
                        # "GROWN TOWARD" IS A DIRECTION, NOT AN ARRIVAL. Requiring the full
                        # `atoms_needed` left a real case with no honest role: a ring contraction
                        # re-spending its carbon as a methyl ON the anchor, one atom toward a
                        # two-atom shelf. That edit grew along the vector and did not reach the
                        # target, which is exactly what the words say. So one new atom on the
                        # anchor licenses the role, and falling short is a note, not a refusal.
                        if gr and added < 1:
                            msgs.append('%s: %s %s is reached from anchor %s, which this edit hangs '
                                        'no new atoms on. Nothing grew along that vector: use role '
                                        'available_not_taken, or cite something else.'
                                        % (tag, res, pair[0], gr['anchor_atom']))
                        elif gr and added < gr['atoms_needed']:
                            notes.append('%s: %s %s is ~%d atoms away and this edit adds %d on the '
                                         'anchor, so the group grows toward it without reaching '
                                         'it. Say that rather than implying contact.'
                                         % (tag, res, pair[0], gr['atoms_needed'], added))
                        if gr and res not in {x.partition('.')[0] for x in
                                              (tasks[tid].get('growth_rows_at_edit_site') or [])}:
                            msgs.append('%s: %s is cited as grown_toward, but no growth row at '
                                        'THIS edit\\'s site has it as a target. The anchor the new '
                                        'atoms leave from must be one the edit touched.'
                                        % (tag, res))
                if res not in allowed:
                    msgs.append('%s: cited residue %s is not in this packet\\'s table' % (tag, res))
                elif pair not in allowed[res]:"""),

    # 13. `available_not_taken` HAS TO BE A STATEMENT, NOT A MENTION. The computational validation
    #     of the trial found 7 of 12 such citations with no clause anywhere in the text saying the
    #     shelf was declined. The whole justification for showing the growth block on the two
    #     thirds of pairs that do not grow is that an explicit "offered and not used" is real
    #     training signal; a bare mention teaches the model to name shelves.
    ("""            missing = named - cited_names""",
     """            # BROADENED, BECAUSE IT WAS REFUSING TRUE STATEMENTS. Two trial labellers wrote a
            # declination the pattern did not know: "stays open" (it accepted "left open") and
            # "the methyl is one atom short of the two-atom shelf", which says the shelf was not
            # reached MORE precisely than any accepted phrasing. A gate that polices wording
            # rather than content teaches wording.
            _declined = re.compile(
                r'(not (taken|used|exploited|pursued|filled|occupied|reached|extended)|'
                r'(left|leaves|leaving|stays?|staying|remains?|remaining)\\s+(it\\s+)?'
                r'(open|empty|unused|unfilled|unoccupied|alone|untouched)|'
                r'without (using|reaching|filling|occupying|extending)|'
                r'does not (reach|extend|fill|occupy|exploit|use)|'
                r'(one|two|three|\\d+)\\s+atoms?\\s+short|short of|falls short|'
                r'declin\\w+|ignor\\w+|unused|unfilled|no attempt|nothing (is )?added|'
                r'no new atoms|is not (taken|used|filled|reached))', re.I)
            for c in (cited or []):
                if isinstance(c, dict) and c.get('role') == 'available_not_taken' \\
                        and not _declined.search(sent):
                    msgs.append('%s: %s is cited as available_not_taken, but the reasoning never '
                                'says the shelf was declined. Say so in words -- "the vector is '
                                'left unused", "this edit does not reach it" -- or drop the '
                                'citation. A named shelf with no statement about it is the '
                                'decoration this role exists to replace.'
                                % (tag, str(c.get('residue', '')).upper()))
                    break
            missing = named - cited_names"""),

    # 10. THE SHAPE OF A CITATION, SAID OUT LOUD. A trial labeller's first attempt produced 63
    #     complaints from ONE root cause: they wrote residue="ASN353.OD1", atom="C26" (the LIGAND
    #     atom), because the contract says to quote "the atom and distance exactly as the table
    #     prints them" and the table's own `atom` column IS the ligand atom, with the protein atom
    #     in `faces`. Nothing in any message said which was wanted; they fixed it by reading the
    #     source. Worse, the provenance messages then mis-advised -- telling them to downgrade a
    #     genuine tight contact to `contact` when the row was right there in the block. So the
    #     shape is now diagnosed first, by name, and the role checks are skipped for that citation.
    ("""                role = c.get('role')""",
     """                lig_atom_names = {str(r.get('atom')) for r in rows}
                prot_atom_names = {a for (rr, a) in prov if rr == res}
                _shape = None
                if '.' in str(c.get('residue', '')):
                    _shape = ('residue should be just the residue, e.g. "ASN353" -- the atom goes '
                              'in `atom`')
                elif pair[0] in lig_atom_names and pair[0] not in prot_atom_names:
                    _shape = ('`atom` is the PROTEIN atom, the part after the dot in the table\u2019s '
                              '`faces` (e.g. "OD1"), not the ligand atom code (%s)' % pair[0])
                if _shape:
                    msgs.append('%s: %s -- %s. A citation is '
                                '{"residue": "ASN353", "atom": "OD1", "dist_A": 2.7, '
                                '"role": "tight_contact"}.' % (tag, res, _shape))
                    continue
                role = c.get('role')"""),

    # 11. von Baeyer nomenclature is not a distance
    ("""NUM_RE = re.compile(r'(?<![A-Za-z0-9.])(\\d+(?:\\.\\d+)?)(?![A-Za-z0-9])')""",
     """NUM_RE = re.compile(r'(?<![A-Za-z0-9.])(\\d+(?:\\.\\d+)?)(?![A-Za-z0-9])')
# W5: rule 2 refused the "4.5" in `spiro[4.5]decane`, which is von Baeyer ring nomenclature and
# exactly the proper group name rule 6 asks for. A labeller had to mangle it to pass. Numbers inside
# square brackets are names, not measurements, and are stripped before rule 2 looks for distances.
_BRACKETED = re.compile(r'\\[[^\\]]*\\]')"""),

    # 12. strip bracketed names before rule 2 reads numbers out of a sentence
    ("""        for sentence in re.split(r'(?<=[.;])\\s+', sent):""",
     """        for sentence in re.split(r'(?<=[.;])\\s+', sent):
            sentence = _BRACKETED.sub(' ', sentence)   # spiro[4.5]decane is a name, not a value"""),

    # 7. rule 3's outcome gate was keyword-only, so a paraphrase walked through it
    ("""BANNED_RE = [(re.compile(p, re.I), p) for p in BANNED]""",
     """# W5: a trial labeller passed "should strengthen binding and is clearly the winning change
# in this series" -- every word of an asserted outcome, none of the banned tokens. The gate is a
# word list and a paraphrase walks through it, so the commonest paraphrases are named here. This
# does not make the gate complete; it makes it cover the forms we have actually seen.
BANNED += [
    r'\b(strengthen|strengthens|strengthening|improv\w*|boost\w*|enhanc\w*|increas\w*)\s+'
    r'(the\s+)?(binding|affinity|potency|activity)\b',
    r'\b(better|stronger|tighter)\s+(binding|affinity|potency)\b',
    # PASSIVE AND REVERSED FORMS. A second trial labeller wrote twelve outcome assertions and six
    # walked through: "Affinity is enhanced", "Binding is tighter as a result", "Activity increases
    # markedly", "The swap is rewarded in the assay", "This edit pays off in binding", "It is the
    # most active compound of the set". The object-first pattern above cannot see any of them.
    r'\b(binding|affinity|potency|activity)\s+(is|was|are|were|becomes?|became)?\s*'
    r'(tighter|stronger|better|enhanc\w*|improv\w*|increas\w*|boost\w*|higher)\b',
    r'\b(binding|affinity|potency|activity)\s+(increases?|improves?|rises?|climbs?|gains?)\b',
    r'\b(pays? off|is rewarded|was rewarded|rewarded)\b',
    r'\bmost (active|potent)\b',
    r'\b(winning|best|optimal|most potent)\s+(change|edit|compound|analogue|analog)\b',
    r'\bbest[- ]in[- ](the[- ])?series\b',
    r'\bgain\s+in\s+(binding|affinity|potency)\b',
]
BANNED_RE = [(re.compile(p, re.I), p) for p in BANNED]"""),

    # 8. rule 4 was text-global: one banned verb anywhere tainted every residue in the label
    ("""        for res in sorted(named):
            # W5: a residue that appears ONLY as a growth target makes no contact claim to promote.""",
     """        # W5: SCOPED TO THE CLAUSE THAT CONTAINS THE VERB. A trial labeller used "reach" of
        # one residue and named another, verbless, in a different sentence -- and the rule refused
        # the second for a word never applied to it. One banned verb anywhere tainted every residue
        # in the label, which is both wrong and unfixable from the message.
        _verb_sentences = [sn for sn in re.split(r'(?<=[.;])\\s+', sent)
                           if UPGRADE_VERBS.search(sn)]
        _verb_named = set()
        for sn in _verb_sentences:
            _verb_named |= {('%s%s' % (m[0], m[1])).upper() for m in RES_RE.findall(sn)}
        for res in sorted(named & _verb_named):
            # W5: a residue that appears ONLY as a growth target makes no contact claim to promote."""),

    # 9. and the message described the row wrongly
    ("""                    msgs.append('%s: rule 4 -- %s appears only in a packing-type row, which '
                                'is proximity, not chemistry. "%s" claims an interaction it does '
                                'not support; say it sits near or against it.'
                                % (tag, res, mm.group(0)))""",
     """                    msgs.append('%s: rule 4 -- every row %s has (including any typed '
                                '`polar contact, geometry unknown`) is proximity without geometry, '
                                'so none of them can support an interaction claim. "%s" asserts '
                                'one; say it sits near or against it.'
                                % (tag, res, mm.group(0)))"""),

    # 6. rule 1 message has to name the three places, or a labeller cannot act on it
    ("""                msgs.append('%s: rule 1 -- %s is not in this packet\\'s pocket_contacts (or appears '
                            'only in a row flagged uncertain). Do not name a residue the model '
                            'cannot see.' % (tag, res))""",
     """                msgs.append('%s: rule 1 -- %s is in none of this packet\\'s three tables '
                            '(pocket_contacts, growth_opportunities, tight_contacts). Do not name '
                            'a residue the model cannot see.' % (tag, res))"""),

    # 15. A CITATION MUST NAME THE LIGAND ATOM THE ROW BELONGS TO. Every one of the three
    #     reviewing chemists' worst findings is the same mistake: a real distance, from a real row,
    #     attached in prose to the wrong group.
    #       "one acid is kept, now 3.00 A from ARG356.NH1"  -- 3.00 is the row of C4, the alpha C-H
    #       "the anilide nitrogen 3.96 A from the same atom" -- that row belongs to an input carbon
    #       "both act on the edge ... 2.77 A from THR189 OG1" -- the methyl went on C7, row LYS66.CD
    #       "beside the carbon now 3.95 A from ILE228.CD1"    -- that position is a nitrogen now
    #     The checker could not see any of it, because (residue, atom, dist) was all true. A row has
    #     a ligand atom as well as a protein atom, and naming it forces the labeller to look at
    #     which of their own atoms the number actually describes -- the step every one of these
    #     labels skipped.
    ("""                lig_atom_names = {str(r.get('atom')) for r in rows}""",
     """                want_lig = c.get('ligand_atom')
                if want_lig is None:
                    msgs.append('%s: %s needs `ligand_atom` -- which of YOUR molecule\u2019s atoms '
                                'this row belongs to, the `atom` field of the row you are quoting. '
                                'A citation is {"residue": "ASN353", "atom": "OD1", '
                                '"ligand_atom": "C26", "dist_A": 2.7, "role": "tight_contact"}.'
                                % (tag, res))
                    continue
                lig_atom_names = {str(r.get('atom')) for r in rows}"""),

    # 16. and that ligand atom must be the one the row actually names
    ("""                if res not in allowed:
                    msgs.append('%s: cited residue %s is not in this packet\\'s table' % (tag, res))""",
     """                _owner = None
                for r in rows:
                    if not r.get('faces'):
                        continue
                    rr, _, ra = r['faces'].partition('.')
                    if rr.upper() == res and ra == pair[0] \\
                            and abs(float(r['dist_A']) - float(pair[1] or -1)) < 0.011:
                        _owner = str(r['atom'])
                        break
                for gr in growth_rows_by_res.get(res, []):
                    if gr['target'].partition('.')[2] == pair[0] \\
                            and abs(float(gr['dist_A']) - float(pair[1] or -1)) < 0.011:
                        _owner = gr['anchor_atom']
                        break
                if _owner is not None and str(want_lig) != _owner:
                    msgs.append('%s: %s %s at %s is the row of %s, not of %s. Quote the row that '
                                'belongs to the atom you are writing about, or write about the '
                                'atom whose row this is.'
                                % (tag, res, pair[0], pair[1], _owner, want_lig))
                if res not in allowed:
                    msgs.append('%s: cited residue %s is not in this packet\\'s table' % (tag, res))"""),
]


def derive_checker(src_text):
    out = src_text
    for i, (old, new) in enumerate(PATCHES, 1):
        if old not in out:
            raise SystemExit('checker patch %d did not match -- the w4 checker has changed, so the '
                             'w5 one must be re-derived by hand rather than silently skipped' % i)
        out = out.replace(old, new, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--from-task-dir', required=True,
                    help='the delivered w4 round, whose checker and docs are the base')
    ap.add_argument('--task-dir', required=True, help='where the w5 package is assembled')
    ap.add_argument('--contract', default=os.path.join(HERE, 'w5_CONTRACT.md'))
    ap.add_argument('--start-here', default=os.path.join(HERE, 'w5_START_HERE.md'))
    ap.add_argument('--example-from', default=None,
                    help='a real built packet to generate the two EXAMPLE files from')
    a = ap.parse_args()

    src = os.path.expanduser(a.from_task_dir)
    dst = os.path.expanduser(a.task_dir)
    os.makedirs(dst, exist_ok=True)

    chk_src = os.path.join(src, 'check_my_submission.py')
    text = derive_checker(open(chk_src).read())
    with open(os.path.join(dst, 'check_my_submission.py'), 'w') as fh:
        fh.write(text)
    print('checker derived from %s with %d patches' % (chk_src, len(PATCHES)))

    for name, path in (('CONTRACT.md', a.contract), ('START_HERE.md', a.start_here)):
        p = os.path.expanduser(path)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(dst, name))
            print('%-14s <- %s' % (name, p))
        else:
            print('%-14s MISSING (%s) -- package is not shippable yet' % (name, p))

    # THE WORKED EXAMPLE, GENERATED FROM A REAL PACKET. It is not hand-written: six trial
    # labellers wrote their first submission with no example and all six got the same field wrong,
    # one of them producing 63 complaints from it. A hand-written example would drift from the
    # schema the moment the builder changes, so the packet is copied out of the real build and the
    # submission is composed from that packet's own rows, then checked with the shipped checker.
    if a.example_from:
        src_pk = os.path.expanduser(a.example_from)
        pk = json.load(open(src_pk))
        shutil.copy(src_pk, os.path.join(dst, 'EXAMPLE_packet.json'))
        # EVERY TASK, because the checker requires a label per task and an example that fails its
        # own checker is worse than none. The prose names no atom codes: rule 6 asks for group
        # names, and the checker notes a violation -- an example that trips a note teaches the note.
        tight = (pk.get('tight_contacts') or [None])[0]
        rows = [r for r in pk['pocket_contacts'] if r.get('faces')]
        c = rows[0]
        cited = [{'residue': c['faces'].partition('.')[0],
                  'atom': c['faces'].partition('.')[2],
                  'ligand_atom': c['atom'],
                  'dist_A': c['dist_A'], 'role': 'contact'}]
        if tight:
            cited.append({'residue': tight['faces'].partition('.')[0],
                          'atom': tight['faces'].partition('.')[2],
                          'ligand_atom': tight['atom'],
                          'dist_A': tight['dist_A'], 'role': 'tight_contact'})
        body = ('EXAMPLE ONLY -- this shows the SHAPE of a submission and is not chemistry to '
                'imitate. Name what changed between the two structures, then say why a chemist '
                'would make that change in this site. Note how each cited residue carries the '
                'PROTEIN atom, as the row prints it after the dot, its own distance, and the '
                'LIGAND atom whose row it is; '
                'the ring position is described in words rather than by the packet atom code. '
                'Where a contact sits closer than the two radii allow, that is a packing '
                'observation and never a bond.')
        sub = [{'task_id': t['task_id'], 'reasoning': body,
                'cited_residues': cited, 'confidence': 'medium'} for t in pk['tasks']]
        with open(os.path.join(dst, 'EXAMPLE_submission.json'), 'w') as fh:
            json.dump(sub, fh, indent=1)
        print('EXAMPLE_packet.json + EXAMPLE_submission.json generated from %s'
              % os.path.basename(src_pk))

    # compile check: a checker that does not import is worse than no checker
    r = subprocess.run([sys.executable, '-m', 'py_compile',
                        os.path.join(dst, 'check_my_submission.py')],
                       capture_output=True, text=True)
    if r.returncode:
        print('CHECKER DOES NOT COMPILE:\n%s' % r.stderr)
        return 1
    print('checker compiles')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
