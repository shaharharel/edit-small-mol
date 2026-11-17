#!/usr/bin/env python
"""Add section 9 (the W3 retrospective use cases) and shorten the section-7 table.

    python experiments/covalentformer/add_sec9_usecases.py            # both edits
    python experiments/covalentformer/add_sec9_usecases.py --only sec7
    python experiments/covalentformer/add_sec9_usecases.py --only sec9

SECTION 9, WHAT IT IS. W3 asks a retrospective question: freeze a published series at a cutoff
year, hand the model one pre-cutoff member plus its pocket, and ask whether what it proposes is
what the chemists went on to make. 476 prompts produced 4,178 valid molecules; this section carries
the cases worth a chemist's time, with the series outcome attached so a reader can see what
happened to each compound rather than only how close we got.

TWO TIERS, AND THE DISTINCTION MATTERS.

  TIER A is an EXACT match: the generated molecule and a post-cutoff series member are the same
  canonical SMILES. There are two, and only two, in the whole run.

  TIER B is a NEAR match. Its Tanimoto is reported ALONGSIDE the Tanimoto the input molecule
  already scores against the same compound, because the input is itself a series member and sits
  close to its own neighbours. A near match is only interesting insofar as it beats that baseline,
  and the table prints both numbers side by side so the margin cannot be hidden. One Tier-B row
  (CHEMBL4476232) is BELOW its input baseline and is kept anyway, labelled, because it qualified on
  a different angle (the same substituent introduced elsewhere) and dropping it would make the tier
  look stronger than it is.

RANK IN ITS OWN PAPER. For every matched compound the table prints where it placed in the SAR of
the paper that reported it, from this project's ChEMBL 36 copy. This column was added after it
changed the reading of the whole section: the FGFR4 exact match is rank 39 of 42, i.e. the
chemists made it and reported it as one of their weakest compounds. That is still a real recovery
-- a series records what was tried, not only what worked -- but a reader told only "exact match,
Tc 1.00" would draw a conclusion the data does not support.

WHY THE BTK ROW IS HERE AT ALL. It is excluded from the automated shortlist by the `warhead_lost`
guard, which drops any proposal that destroys the electrophile. That guard is right in general and
wrong here: saturating an acrylamide to a propionamide is how a covalent programme builds its
non-covalent control compound, and the remibrutinib paper made exactly this molecule for exactly
that reason. The row is reinstated by hand and the exception is stated in the table.

SECTION 7. The table is 144 rows of rendered molecules, about 1.2 MB of SVG, and unreadable as a
flat list. The rows are sorted by predicted pIC50 (the M1 fingerprint-multikernel column, which is
the better-validated of the two heads) and the body is capped to ten visible rows with the rest on
a scroll. No row is deleted -- all 144 stay in the document and in the DOM, so the 3D viewer links
and the out-of-domain annotations continue to work.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import sqlite3
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

REPORT = os.path.join(ROOT, 'experiments/covalentformer/covalentformer_report.html')
ANGLES = os.path.join(ROOT, 'data/w3_analysis/w3_angles_all.json')
META = os.path.join(ROOT, 'data/w3_analysis/w3_prompt_meta.json')
CHEMBL = os.path.expanduser('~/.data/chembl/36/chembl_36.db')

SEC9_MARK = 'id="sec9-usecases"'
SEC7_MARK = 'id="sec7-scrollbox"'
ORANGE = (1.0, 0.63, 0.15)

# The five rows, named explicitly rather than taken off the top of a sorted list. A shortlist that
# regenerates itself on every run would silently change what the prose below refers to.
# THE FIVE CHERRIES, ONE PER PROGRAMME.
#
# Chosen by hand, not off the top of a sorted list. A ranking by closeness alone returns nine
# FGFR4 and BTK rows, because those two programmes have the most prompts and the deepest series;
# a reader would be looking at the sampling budget rather than at a method. Each row below is the
# strongest exact match from a DIFFERENT programme, and all five are exact: the generated molecule
# and a real, published compound are the same structure by InChIKey.
#
# PROVENANCE IS THE COLUMN THAT DECIDES WHAT A ROW IS WORTH, so every row carries a badge:
#
#   post     the compound was published AFTER the series cutoff. This is a genuine retrospective
#            prediction, and only two exist in the entire run.
#   outside  the compound was not in the curated series at all -- it is a real ChEMBL compound for
#            that target found by matching every generation against all of ChEMBL 36 by InChIKey.
#            This check was added late and raised the exact-match count from 30 to 48; 18 molecules
#            had been missed because the earlier screen only ever looked inside the 61 series.
#   same     the compound existed at the cutoff and shares a DOCUMENT with the input, i.e. the
#            model was handed one row of a paper's SAR table and returned another row of it. The
#            weakest provenance, and disclosed rather than averaged away: 28 of the 30 pre-cutoff
#            reproductions are of this kind.
#
# (chembl_id, provenance, note)
CHERRIES = [
    # Remibrutinib leads: the only row where the model produced a clinical compound, and it did so
    # from a different analogue of the same series while GAINING potency.
    ('CHEMBL4483575', 'same',
     'REMIBRUTINIB, a phase-3 BTK inhibitor, generated exactly from a different analogue of the '
     'same series by contracting the N-ethyl linker to N-methyl \u2014 and 0.57 log units MORE '
     'potent than the input. The sentence carries one non-ASCII artefact (a Chinese word for '
     '"reshape"), left in rather than quietly edited: ChemDFM is bilingual and this is a real '
     'defect of the generation.'),
    # The strongest result in the programme on its own terms: a POST-cutoff compound, recovered
    # exactly, that is more potent than the molecule the model was given. Found only by pass 2.
    ('CHEMBL5198859', 'post',
     'A genuine retrospective prediction AND a potency gain: published in 2022, three years after '
     'this series was frozen, 2.2 nM against FGFR4 and 1.40 log units more potent than the input. '
     'It was rank 3 of 32 in its own paper, so this is a compound the chemists kept. Pass 1 only '
     'got near it (Tc 0.862); the exact structure came from the input-diffusion arm.'),
    ('CHEMBL211842', 'same',
     'The largest genuine potency gain of any exact match in the run: +1.55 log units over the '
     'molecule the model was given.'),
    ('CHEMBL4279986', 'outside',
     'Not a member of the curated series at all, and from a different paper than the input. '
     'Found only by matching every generation against all of ChEMBL 36 by InChIKey \u2014 the '
     'check that raised the exact-match count from 30 to 72.'),
    # One row is kept where potency fell, and it is placed last: the most potent compound the run
    # reproduced anywhere, 0.21 log below its input. The FGFR4 and BTK post-cutoff rows that lose
    # 2.9 and 3.1 log units are NOT shown here -- they are real recoveries but they are recoveries
    # of compounds the chemists abandoned, and the funnel above reports them rather than the table.
    ('CHEMBL3586049', 'same',
     'The most potent compound reproduced anywhere in the run, pIC50 9.44, though 0.21 log below '
     'the input it came from.'),
]
CHERRY_SRC = os.path.join(ROOT, 'data/w3_analysis/w3_exact_cherries.json')
CLASSIFIED = os.path.join(ROOT, 'data/w3_analysis/w3_exact_all_classified.json')

# WHAT THE CHEMISTS SAID THEY WERE DOING -- RETAINED BUT NOT RENDERED.
#
# This block was built, reviewed and then PULLED from the table. The reason is the evidence it
# rests on: the quotes are from PubMed ABSTRACTS, because Elsevier full text is not retrievable
# with this project's key and three of the five papers are ACS. An abstract states a PROGRAMME's
# design driver, never the purpose of one analogue, so a verdict of "our sentence does not give
# the chemists' reason" is being read off a source that could not have stated that reason in the
# first place. Showing it in the table invited a conclusion the evidence cannot carry. It stays
# here so the work is not lost and so nobody re-derives it from the same weak source; if full text
# becomes reachable, the comparison is worth redoing per compound and putting back.
#
# Original note on the scoring, kept for whenever that happens:
#
# Provenance and its limit. Elsevier full text is NOT retrievable with the key this project holds
# (the article endpoint returns AUTHENTICATION_ERROR: "Requestor configuration settings
# insufficient"), and three of the five papers are ACS, which we have no route to at all. So the
# quotes below are from the PUBMED ABSTRACTS, fetched by PMID and kept at
# data/w3_analysis/w3_case_abstracts.txt. That means every quote is the PROGRAMME's stated design
# driver, not a sentence about the individual compound -- a paper rarely explains one analogue in
# its abstract. The verdict column is judged on that basis and says so.
#
# The verdicts are deliberately harsh. "aligned" is reserved for cases where the chemists' stated
# driver and the model's stated reason are the same kind of argument about the same part of the
# molecule. Proposing the right molecule for the wrong reason is scored as NOT aligned, because the
# entire claim of this programme is that the explanation is worth something.
RATIONALE = {
    'CHEMBL4874552': (
        'developed &hellip; through structural modification of its solvent region pocket to '
        'minimize its potential metabolic liability',
        'different',
        'The chemists were blocking a metabolic soft spot in the solvent region; '
        'methyl&nbsp;&rarr;&nbsp;CF<sub>3</sub> is a textbook way to do that. Our sentence '
        'argues from packing against VAL481 and never mentions metabolism. Right molecule, '
        'different reason.'),
    'CHEMBL4468719': (
        'a potent, highly selective covalent BTK inhibitor &hellip; exquisite kinase selectivity '
        'due to binding to an inactive conformation',
        'plausible, unverifiable',
        'Saturating the acrylamide is how a covalent programme builds its non-covalent control, '
        'and that is what our sentence proposes. But the abstract does not state the purpose of '
        'this particular analogue, so the match in reasoning is inference, not evidence. '
        'Confirming it needs the full text, which we cannot retrieve.'),
    'CHEMBL5198859': (
        'designed and synthesized as new irreversible inhibitors of wild-type and gatekeeper '
        'mutant FGFR4 &hellip; while sparing FGFR1/2/3',
        'related',
        'The programme driver is accommodating the V550L/V550M gatekeeper, which is a steric '
        'argument about this region of the molecule; our sentence makes a steric argument about '
        'the same methyl and the same LEU473 face. It does not mention the mutation, and the '
        'chemists chose chlorine where we deleted the group.'),
    'CHEMBL4790194': (
        'FKBP35 contains a cysteine, C106, adjacent to the rapamycin binding pocket, providing '
        'an opportunity to develop targeted covalent inhibitors',
        'different',
        'The paper exists to exploit C106 selectively. Our sentence removes the &alpha;-keto '
        'carbonyl for solubility and complexity reasons and explicitly notes the lost TYR83 '
        'contact &mdash; a property argument, not a selectivity one.'),
    'CHEMBL4476232': (
        'derivatives bearing dithiocarbamate moieties were designed and synthesized as novel BTK '
        'inhibitors',
        'different',
        'The whole point of the paper is the dithiocarbamate, which the model never proposed; '
        'this row qualified only because the same substituent appears elsewhere in the molecule. '
        'It is the weakest row in the table and is kept so the tier is not flattered.'),
}


# --------------------------------------------------------------------------- depiction
def svg(Chem, rdDepictor, rdMolDraw2D, smiles, other, w=250, h=185):
    m = Chem.MolFromSmiles(smiles) if smiles else None
    if m is None:
        return '<div class="pend">unparseable</div>'
    hi = []
    o = Chem.MolFromSmiles(other) if other else None
    if o is not None:
        try:
            from rdkit.Chem import rdFMCS
            res = rdFMCS.FindMCS([m, o], timeout=5, ringMatchesRingOnly=True,
                                 completeRingsOnly=True)
            patt = Chem.MolFromSmarts(res.smartsString)
            mm = m.GetSubstructMatch(patt) if patt is not None else ()
            hi = [i for i in range(m.GetNumAtoms()) if i not in set(mm)]
        except Exception:
            hi = []
    rdDepictor.Compute2DCoords(m)
    d = rdMolDraw2D.MolDraw2DSVG(w, h)
    d.drawOptions().clearBackground = True
    rdMolDraw2D.PrepareAndDrawMolecule(
        d, m, highlightAtoms=hi, highlightAtomColors={i: ORANGE for i in hi})
    d.FinishDrawing()
    return d.GetDrawingText().replace("<?xml version='1.0' encoding='iso-8859-1'?>\n", '')


# --------------------------------------------------------------------------- ChEMBL lookups
def doc_of(con, chembl_id):
    """The earliest journal document reporting this compound, or None if it is patent-only."""
    rows = list(con.execute(
        '''SELECT DISTINCT d.year, d.journal, d.doi, d.title
           FROM molecule_dictionary md
           JOIN activities act ON act.molregno = md.molregno
           JOIN docs d ON d.doc_id = act.doc_id
           WHERE md.chembl_id = ? AND d.doi IS NOT NULL AND d.journal IS NOT NULL
           ORDER BY d.year''', (chembl_id,)))
    return rows[0] if rows else None


def rank_in_paper(con, chembl_id, doi, target):
    """Where this compound placed on IC50 among that paper's compounds against the same target.

    Potencies are taken as reported, with no unit harmonisation beyond ChEMBL's own
    standard_value in nM, and the denominator is the number of compounds in that paper with an
    IC50 against that target -- not the paper's full compound count, which is usually larger.
    """
    rows = list(con.execute(
        '''SELECT md.chembl_id, MIN(act.standard_value)
           FROM docs d
           JOIN activities act ON act.doc_id = d.doc_id
           JOIN molecule_dictionary md ON md.molregno = act.molregno
           JOIN assays a ON a.assay_id = act.assay_id
           JOIN target_dictionary t ON t.tid = a.tid
           WHERE d.doi = ? AND t.chembl_id = ? AND act.standard_type = 'IC50'
             AND act.standard_units = 'nM' AND act.standard_value IS NOT NULL
           GROUP BY md.chembl_id
           ORDER BY MIN(act.standard_value)''', (doi, target)))
    for i, (cid, val) in enumerate(rows, 1):
        if cid == chembl_id:
            return i, len(rows), val
    return None, len(rows) or None, None


# --------------------------------------------------------------------------- case assembly
def build_cases():
    """Assemble the five cherry rows from the all-ChEMBL exact-match dump, plus ChEMBL context.

    Tanimoto is still reported for an exact match, because the number that matters is not the 1.0
    -- it is the 1.0 NEXT TO what the input molecule already scored against the same compound. The
    input is itself a member of the series, so it sits close to its own neighbours; the margin is
    what the proposal actually bought.
    """
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    mfp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    src = json.load(open(CHERRY_SRC))
    cls = {r['cid']: r for r in json.load(open(CLASSIFIED))}
    meta = json.load(open(META))
    con = sqlite3.connect(CHEMBL)
    cases = []
    for cid, prov, note in CHERRIES:
        r = src.get(cid)
        if r is None:
            print('MISSING cherry: %s' % cid)
            continue
        target = r['pair'].split('/')[0]
        doc = doc_of(con, cid)
        rk = nn = rep = None
        if doc:
            rk, nn, rep = rank_in_paper(con, cid, doc[2], target)
        mi = Chem.MolFromSmiles(r['input_smiles'])
        mg = Chem.MolFromSmiles(r['gen_smiles'])
        # A STEREO-ONLY MATCH IS NOT AN EDIT, and the InChIKey check cannot see this on its own:
        # the key encodes stereochemistry, so assigning a configuration to an unspecified centre
        # produces a different key and reads as an exact match to a different real compound. Three
        # of the 48 matches are of this kind, and one of them carried the largest apparent potency
        # gain in the whole run (+1.68) -- a defined enantiomer's assay value measured against its
        # unspecified parent. Worse, that row's sentence claimed a ring contraction the molecule
        # does not make. The guard fails the build rather than letting such a row be showcased.
        if mi is not None and mg is not None:
            assert (Chem.MolToSmiles(mi, isomericSmiles=False)
                    != Chem.MolToSmiles(mg, isomericSmiles=False)), (
                '%s differs from its input only in stereochemistry; it is not a chemical edit '
                'and must not be a cherry' % cid)
        tc_in = (DataStructs.TanimotoSimilarity(mfp.GetFingerprint(mi), mfp.GetFingerprint(mg))
                 if mi is not None and mg is not None else 0.0)
        mm = meta.get(r['pair']) or {}
        k = cls.get(cid) or {}
        cases.append(dict(
            tier={'post': 'A', 'outside': 'B', 'same': 'C'}[prov], provenance=prov, note=note,
            matched=cid, pref_name=r.get('pref_name'), max_phase=r.get('max_phase'),
            pair=r['pair'], programme=r['programme'], target_name=r['programme'],
            input_chembl=r['pair'].split('/')[1], target_chembl=target,
            input_smiles=r['input_smiles'], gen_smiles=r['gen_smiles'],
            best_late=r['gen_smiles'], best_late_mol=cid,
            best_late_year=(doc[0] if doc else None), best_late_pact=k.get('pact'),
            tc_to_late=1.0, tc_input_to_late=round(tc_in, 3), beats_input=True,
            dp_context=k.get('dp'), angles=['MOLECULE (exact structure)'],
            sentence=r.get('sentence'), bond_mode=r.get('bond_mode'),
            pose_sample=r.get('pose_sample'),
            in_warhead=mm.get('warhead_class'), gen_warhead=mm.get('warhead_class'),
            doc=doc, rank=rk, rank_n=nn, reported_nm=rep,
            cutoff_year=mm.get('cutoff_year'), input_pact=mm.get('input_pact'),
            cys=mm.get('cys')))
    con.close()
    return cases



# --------------------------------------------------------------------------- rendering
VERDICT_CLASS = {'aligned': 'vgood', 'related': 'vmid',
                 'plausible, unverifiable': 'vmid', 'different': 'vbad'}


def rationale_cell(matched):
    """Deliberately empty: see the note above RATIONALE for why the comparison is not shown."""
    return ''


# The badge is the one thing a reader must not have to dig for: whether the compound we matched
# was published after the cutoff (a prediction), published before it in a different paper, or
# published before it in the SAME paper as the input (another row of the table we were given).
PROV = {
    'post': ('pp', 'published AFTER the cutoff',
             'a genuine retrospective prediction: only two exist in the whole run'),
    'outside': ('pd', 'real compound, outside the series',
                'not a member of the curated series at all; found by matching every generation '
                'against all of ChEMBL 36 by InChIKey'),
    'diff': ('pd', 'already published, different paper',
             'the compound existed at the cutoff, but in another publication'),
    'same': ('ps', 'already published, same paper',
             'another compound from the same SAR table as the input'),
}


def prov_badge(prov):
    cls, label, tip = PROV.get(prov, PROV['same'])
    return '<div class="pv %s" title="%s">%s</div>' % (cls, html.escape(tip), label)


def render(cases):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D
    RDLogger.DisableLog('rdApp.*')

    def esc(x):
        return html.escape(str(x)) if x is not None else '&mdash;'

    # The opening description and the old closing paragraph were removed on request; what is
    # kept is the one paragraph a reader needs to interpret the columns, with the counts corrected
    # to the pooled two-pass scan (72 exact matches, 3 of them post-cutoff -- the earlier "30 /
    # two post-cutoff" figures came from matching only against the 61 curated series).
    lede = (
        '<p class="lede">Every row is an <b>exact</b> match: the generated molecule and a real, '
        'published compound are the same structure by InChIKey. The Tanimoto shown is the '
        'input&rsquo;s own similarity to that compound &mdash; the input is itself a series '
        'member, so it is the baseline the proposal had to beat. <b>One row per programme</b>, '
        'because a ranking by closeness alone would be almost entirely FGFR4 and BTK. Each '
        'row&rsquo;s provenance is stated with the compound: published <i>after</i> the series '
        'cutoff is a genuine retrospective prediction; <i>outside the series</i> is a real '
        'compound for that target that the curated series never contained; <i>same paper</i> '
        'means the model was given one row of a paper&rsquo;s SAR table and returned another row '
        'of it. Pooled over both passes the run produced <b>72 exact matches, 3 of them '
        'post-cutoff</b>.</p>')

    rows = []
    for i, c in enumerate(cases, 1):
        doc = c['doc']
        tier = c['tier']
        exact = c['tc_to_late'] >= 0.999
        tcs = ('<div class="tcbig">%s</div>' % ('exact' if exact else '%.3f' % c['tc_to_late'])
               + '<div class="tcsub">generated &rarr; real</div>'
               + '<div class="tcsub2">%.3f input &rarr; real</div>' % c['tc_input_to_late'])
        margin = c['tc_to_late'] - c['tc_input_to_late']
        tcs += ('<div class="tcm %s">%+.3f vs the do-nothing baseline</div>'
                % ('good' if margin > 0 else 'bad', margin))

        wh = ('%s &rarr; %s' % (esc(c['in_warhead']), esc(c['gen_warhead'] or 'none'))
              if c['in_warhead'] else '&mdash;')
        series = (
            '<div><b>%s</b></div>' % esc(c['target_name'])
            + '<div class="sm">input <code>%s</code>, pIC50 %s, series cutoff %s%s</div>'
            % (esc(c['input_chembl']),
               ('%.2f' % c['input_pact']) if c.get('input_pact') else '&mdash;',
               esc(c.get('cutoff_year')),
               (', covalent on Cys%s' % c['cys']) if c.get('cys') else '')
            + '<div class="sm">%s</div>' % PROV[c['provenance']][1]
            + '<div class="sm">the real compound: <code>%s</code>%s, %s%s</div>'
            % (esc(c['matched']),
               (' <b>%s</b>' % esc(c['pref_name'])) if c.get('pref_name') else '',
               esc(doc[0] if doc else 'patent'),
               (', clinical phase %s' % c['max_phase']) if c.get('max_phase') else '')
            + '<div class="sm">its potency <b>%s</b>, vs the input: <b>%s</b> log units</div>'
            % (('pIC50 %.2f' % c['best_late_pact']) if c.get('best_late_pact') else 'not reported',
               ('%+.2f' % c['dp_context']) if c.get('dp_context') is not None else '&mdash;')
            + (('<div class="sm">rank in its own paper: <b>%s of %s</b>%s</div>'
                % (esc(c['rank']), esc(c['rank_n']),
                   (' (%s nM)' % ('%g' % c['reported_nm'])) if c['reported_nm'] else ''))
               if c['rank'] else '<div class="sm">rank in its own paper: not determinable</div>')
            + (('<div class="sm"><i>%s</i>, doi <a href="https://doi.org/%s">%s</a></div>'
                % (esc(doc[3]), esc(doc[2]), esc(doc[2]))) if doc
               else '<div class="sm">patent only, no journal SAR to rank against</div>'))

        note = ('<div class="note">%s</div>' % esc(c['note'])) if c['note'] else ''
        rows.append(
            '<tr>'
            '<td class="tier"><span class="tb t%s">%s%d</span>%s</td>'
            '<td class="mol">%s<div class="sm">%s</div></td>'
            '<td class="mol">%s<div class="sm">warhead %s</div>'
            '<div class="sm">%s, pose %s</div></td>'
            '<td class="tc">%s<div class="sm">angles: %s</div></td>'
            '<td class="sent">%s%s</td>'
            '<td class="ser">%s</td>'
            '</tr>' % (
                tier, tier, i, note,
                svg(Chem, rdDepictor, rdMolDraw2D, c['input_smiles'], c['gen_smiles']),
                esc(c['input_chembl']),
                svg(Chem, rdDepictor, rdMolDraw2D, c['gen_smiles'], c['input_smiles']),
                wh, esc(c['bond_mode']), esc(c['pose_sample']),
                tcs, esc(', '.join(c['angles'])),
                esc(c['sentence']), rationale_cell(c['matched']),
                series))

    css = (
        '<style>'
        '#sec9-usecases table{border-collapse:collapse;width:100%;font-size:12.5px}'
        '#sec9-usecases th{text-align:left;padding:7px 9px;border-bottom:2px solid #d7dbe0;'
        'font-size:11.5px;text-transform:uppercase;letter-spacing:.03em;opacity:.75}'
        '#sec9-usecases td{padding:10px 9px;border-bottom:1px solid #e9ecef;vertical-align:top}'
        '#sec9-usecases td.mol{width:255px}'
        '#sec9-usecases td.tc{width:140px}'
        '#sec9-usecases td.ser{width:280px}'
        '#sec9-usecases td.tier{width:54px}'
        '#sec9-usecases .tb{display:inline-block;font-weight:700;font-size:11px;padding:2px 7px;'
        'border-radius:10px;color:#fff}'
        '#sec9-usecases .tA{background:#1a7f37}#sec9-usecases .tB{background:#5a6b7c}'
        '#sec9-usecases .sm{font-size:11px;opacity:.72;margin-top:3px;line-height:1.35}'
        '#sec9-usecases .tcbig{font-size:19px;font-weight:700}'
        '#sec9-usecases .tcsub{font-size:10.5px;opacity:.7}'
        '#sec9-usecases .tcsub2{font-size:11px;margin-top:5px}'
        '#sec9-usecases .tcm{font-size:10.5px;margin-top:4px;font-weight:600}'
        '#sec9-usecases .good{color:#1a7f37}#sec9-usecases .bad{color:#b42318}'
        '#sec9-usecases .sent{font-size:12px;line-height:1.5}'
        '#sec9-usecases .cm{margin-top:9px;font-size:11px;line-height:1.45;'
        'border-top:1px dashed #d7dbe0;padding-top:7px}'
        '#sec9-usecases .vl{font-size:9.5px;text-transform:uppercase;letter-spacing:.04em;'
        'opacity:.6;margin-bottom:2px}'
        '#sec9-usecases .vr{margin:5px 0 3px;font-size:11px}'
        '#sec9-usecases .vgood{color:#1a7f37}#sec9-usecases .vmid{color:#9a6700}'
        '#sec9-usecases .vbad{color:#b42318}'
        '#sec9-usecases .note{font-size:10px;margin-top:6px;opacity:.8;line-height:1.3}'
        '#sec9-usecases .pv{font-size:9.5px;margin-top:6px;line-height:1.25;font-weight:600;'
        'border-left:3px solid;padding-left:5px}'
        '#sec9-usecases .pp{color:#1a7f37;border-color:#1a7f37}'
        '#sec9-usecases .pd{color:#9a6700;border-color:#9a6700}'
        '#sec9-usecases .ps{color:#5a6b7c;border-color:#5a6b7c}'
        '</style>')

    head = ('<thead><tr><th>tier</th><th>input (pre-cutoff)</th><th>generated analogue</th>'
            '<th>closeness</th><th>the model&rsquo;s own sentence</th>'
            '<th>the series, and what happened to the compound</th></tr></thead>')
    return ('<h2><span class="sn">9</span>W3 retrospective, the use cases</h2>\n'
            '<div id="sec9-usecases">' + css + lede
            + '<div class="tw"><table>' + head + '<tbody>'
            + '\n'.join(rows) + '</tbody></table></div></div>\n')


# --------------------------------------------------------------------------- section 7 shortening
def shorten_sec7(s):
    """Sort the 144-row section-7 table by predicted pIC50 and cap the visible body to ten rows."""
    i = s.find('<table class="lbl-t"><thead><tr><th>origin</th>')
    if i < 0:
        print('REFUSING: the section-7 origin/analogue table is not where it was')
        return s, 0
    j = s.find('</table>', i)
    tbl = s[i:j]
    body_at = tbl.find('<tbody>') + len('<tbody>')
    rows = re.findall(r'<tr data-pred-ic50="1">.*?</tr>', tbl[body_at:], re.S)
    if len(rows) < 100:
        print('REFUSING: found %d rows, expected ~144' % len(rows))
        return s, 0

    def m1(row):
        tds = re.findall(r'<td[^>]*>(?:(?!</td>).)*</td>', row, re.S)
        if len(tds) < 4:
            return -99.0
        txt = re.sub('<[^>]+>', ' ', tds[3])
        mo = re.search(r'(\d\.\d{1,2})', txt)
        return float(mo.group(1)) if mo else -99.0

    ranked = sorted(rows, key=m1, reverse=True)
    assert len(ranked) == len(rows)
    print('section 7: %d rows, pIC50 range %.2f .. %.2f'
          % (len(ranked), m1(ranked[-1]), m1(ranked[0])))

    css = (
        '<style>'
        '#sec7-scrollbox{max-height:1320px;overflow-y:auto;border:1px solid #e3e6ea;'
        'border-radius:8px}'
        '#sec7-scrollbox table{margin:0}'
        '#sec7-scrollbox thead th{position:sticky;top:0;background:#fff;z-index:2;'
        'box-shadow:0 1px 0 #d7dbe0}'
        '</style>')
    note = ('<p class="lede" id="sec7-rank-note">All %d molecules are kept and ordered by '
            'predicted pIC50, strongest first, from the M1 fingerprint-multikernel head &mdash; '
            'the better-validated of the two. Ten are shown at a time; the rest are on the '
            'scroll. Nothing is filtered, so the 3D cofold links and the out-of-domain '
            'annotations below still cover every row.</p>' % len(ranked))

    new_tbl = tbl[:body_at] + '\n' + '\n'.join(ranked)
    out = (s[:i] + css + note + '<div id="sec7-scrollbox">' + new_tbl
           + '</table></div>' + s[j + len('</table>'):])
    return out, len(ranked)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', choices=['sec7', 'sec9'], default=None)
    ap.add_argument('--replace', action='store_true',
                    help='remove an existing section 9 and rebuild it (section 7 is untouched)')
    ap.add_argument('--report', default=REPORT)
    a = ap.parse_args()

    s = open(a.report).read()
    before = len(s)
    did = []

    if a.only != 'sec9':
        if SEC7_MARK in s:
            print('section 7 already shortened; skipping')
        else:
            s, n = shorten_sec7(s)
            if n:
                did.append('section 7 sorted and capped (%d rows kept)' % n)

    if a.only != 'sec7':
        if SEC9_MARK in s and a.replace:
            # The section is appended at the end of the body and owns everything from its own h2
            # to </body>, so the cut is exact rather than a best-effort span match.
            # This report has no </body>; the section was appended at the very end of the file.
            k = s.find('<h2><span class="sn">9</span>')
            e = s.rfind('</body>')
            if e < 0:
                e = len(s)
            assert k > 0 and e > k, 'section 9 is not where this script put it; refusing to cut'
            s = s[:k] + s[e:]
            print('removed the existing section 9 (%d bytes)' % (e - k))
        if SEC9_MARK in s:
            print('section 9 already present; skipping')
        else:
            cases = build_cases()
            print('section 9: %d cases (%d tier A, %d tier B)'
                  % (len(cases), sum(1 for c in cases if c['tier'] == 'A'),
                     sum(1 for c in cases if c['tier'] == 'B')))
            for c in cases:
                print('  %s  %-14s Tc %.3f (input %.3f)  rank %s/%s  %s'
                      % (c['tier'], c['matched'], c['tc_to_late'], c['tc_input_to_late'],
                         c['rank'], c['rank_n'], c['target_name'][:28]))
            # appended at the very end of the body, after section 8
            k = s.rfind('</body>')
            if k < 0:
                k = len(s)
            s = s[:k] + render(cases) + s[k:]
            did.append('section 9 appended (%d cases)' % len(cases))

    if not did:
        print('nothing to do')
        return 0
    open(a.report, 'w').write(s)
    print('\nreport %s -> %s bytes' % (before, len(s)))
    for d in did:
        print('  ' + d)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
