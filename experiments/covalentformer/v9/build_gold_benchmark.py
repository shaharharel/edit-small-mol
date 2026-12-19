#!/usr/bin/env python
"""Build the FROZEN GOLD BENCHMARK candidate set for design-reasoning extraction.

WHY THIS EXISTS. Every quality round so far drew a fresh sample and wrote a fresh rubric, so the
numbers moved (faithfulness 64.0% in E23, 72% in E27's repair baseline on overlapping material) and
we could not say whether a change helped or whether the measuring stick moved. This builds a fixed
item set so that future pipeline versions are scored against the same items, by the same rubric,
without re-adjudicating.

WHAT THIS SCRIPT DOES AND DOES NOT DO. It builds the INSTRUMENT: it selects items and assembles the
evidence an adjudicator needs. It assigns no verdicts. Every verdict field in the emitted schema is
absent, not null-with-a-guess, and nothing that could be read as a verdict is written into the
adjudicator-facing file.

TWO FILES, ON PURPOSE.
  CANDIDATES.json          adjudicator-facing. Anchor + extracted record + evidence. No strata,
                           no detector flags, no prior verdicts, no answer key. Items are emitted
                           in a seeded shuffle so neither paper order nor cell order leaks a prior.
  STRATA_DO_NOT_SHIP.json  ours. item_id -> cell, detector flags, denominators, fill log. Telling
                           an adjudicator that an item was drawn from the "overstatement" cell is
                           handing them the hypothesis; the stratum must therefore live outside the
                           file they read. It is sampling metadata, not verdicts.

SAMPLING, IN TWO STAGES, AND WHY IT IS NOT A PREVALENCE ESTIMATE.
  Stage 1, FAILURE-MODE CELLS (purposive). Each named failure mode has a DETECTOR -- a cheap,
    written-down, reproducible signal that an item *might* exhibit it. Items are drawn from each
    detector's pool, scarcest mode first so the per-paper cap cannot starve it. A detector is a
    sampling filter, NEVER a verdict: "hedge present in the source quote and absent from the
    paraphrase" is a reason to look, not a finding of overstatement.
  Stage 2, BACKBONE CELLS (representative). A stratified random draw over paper type x reasoning
    depth, plus yield cells, so the benchmark is not made entirely of pathology and a future
    version cannot look good by fixing only the exotic cases.
  CONSEQUENCE, stated loudly: the benchmark deliberately OVER-SAMPLES rare failures. A rate
    computed over all items is not a corpus rate. Rates must be reported per cell, and any
    corpus-level claim must reweight by the recorded population denominators.

POPULATION AND DENOMINATORS. Papers, submissions, episodes, pairs and unique pairs are counted
separately and all five are written to STRATA_DO_NOT_SHIP.json. Only the primary ("__a") submission
of each paper enters the pool: the 25 "__b" duplicate submissions are a different question
(inter-extractor agreement) and including them would put the same pair in twice.

Usage:
  conda run -n quris python experiments/covalentformer/v9/build_gold_benchmark.py \
      --out data/v9_gold --seed 20261219
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
import re
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure_molecular_consistency import build_index, resolve, norm_key  # noqa: E402

try:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
except ImportError:                                                      # pragma: no cover
    sys.exit('needs rdkit: conda activate quris')

SOURCES = ['v9_pilot100', 'v9_repr20']
LEVELS = ['objective', 'hypothesis', 'strategy', 'constraints']
WINDOW = 1400          # characters of surrounding paper text served with each located quote

# --- E29's three CONFIRMED identity contradictions. Public record in DATA_GENERATION_AUDIT.md.
# They are included because the lead requires the mode represented and the corpus contains almost
# nothing else that detects as one. They are NOT blind: see SAMPLING_NOTES in the output.
E29_CONFIRMED_CONTRADICTIONS = {
    ('doc_127553', '24b'), ('doc_50305', '33'), ('doc_109135', '(-)-21'),
}

# --------------------------------------------------------------------------------------- detectors
HEDGE = re.compile(
    r'\b(may|might|could|would|should|possibly|perhaps|presumably|appear(?:s|ed|ing)?|'
    r'suggest(?:s|ed|ing)?|seem(?:s|ed)?|hypothesi[sz]\w*|speculat\w*|likely|potential(?:ly)?|'
    r'we reasoned|we wondered|whether|assum\w*|propos\w*|anticipat\w*|presum\w*|'
    r'in the hope|it was hoped|thought to)\b', re.I)

POSITION = re.compile(
    r'(\b[CNOS]-?\d{1,2}\b|\bR\d\b|\b\d-position\b|\bposition\s+\d|\bpara\b|\bmeta\b|\bortho\b|'
    r'\b\d-(?:substitut|amino|methyl|chlor|fluor|hydroxy|methoxy)\w*|\bC-?terminus\b|\bN-?terminus\b)', re.I)

GROUP = re.compile(
    r'\b(methyl|ethyl|n-propyl|isopropyl|butyl|phenyl|benzyl|benzoyl|pyridyl|pyridine|pyrimidin\w*|'
    r'morpholin\w*|piperazin\w*|piperidin\w*|pyrrolidin\w*|azetidin\w*|amide|ester|sulfonamide|sulfone|'
    r'nitrile|cyano|trifluoromethyl|CF3|halogen|chloro|fluoro|bromo|iodo|methoxy|ethoxy|hydroxyl?|'
    r'carboxyl\w*|amino|cyclopropyl|cyclohexyl|tetrazol\w*|oxadiazol\w*|triazol\w*|imidazol\w*|urea|'
    r'carbamate|acrylamide|nitro|thiophene|furan|indol\w*|naphthyl|biphenyl)\b', re.I)

NON_DESIGN_REL = {'synthetic_relationship', 'isolation_or_resolution', 'representation_variant'}

# Label-level identity strata, after E29. A label is the unit identity is actually decided at:
# coverage ("could this be checked at all") is a property of the label, not of the pair it sits in.
RE_TABLE_SCOPED = re.compile(r'(?i)(table|fig|series|row|cpd|scheme)')
RE_STEREO = re.compile(r'(?i)([()]|\(\+\)|\(-\)|\b[RS]\b|cis|trans|epimer|enantiomer|racem)')
RE_NUMBERED = re.compile(r'^\s*[0-9]+[a-z]{0,3}\s*$', re.I)

# Characterisation cues: a window containing one of these is where a paper states what a compound
# actually is, which is the only place an identity claim can be checked.
RE_CHARACTERISATION = re.compile(
    r'(?i)(HRMS|HPLC|\bNMR\b|calcd|calculated for|m\.?p\.?\s|melting point|yield|ESI|\[M\s*\+|'
    r'anal\.? calcd|elemental analysis|\bMS\b|molecular formula|C\d+H\d+)')


def label_stratum(lab):
    s = str(lab)
    if RE_TABLE_SCOPED.search(s):
        return 'table_scoped'
    if RE_STEREO.search(s):
        return 'stereochemical'
    if RE_NUMBERED.match(s):
        return 'numbered'
    return 'named_drug'

# ------------------------------------------------------------------------------- paper-type signals
RE_DOCTYPE = re.compile(r'(?mi)^\s*(Article|Perspective|Review|Letter|Note|Drug Annotation|Brief Article)\s*$')
RE_TITLE_REVIEW = re.compile(
    r'(?i)\b(review|perspective|mini[- ]?perspective|recent (?:advances|contributions|progress|developments)|'
    r'current (?:advances|status|perspectives)|progress in|advances in|synopsis|from bench to clinic|'
    r'how far have we come|state of the art|an? (?:epigrammatic|overview)|new frontier|'
    r'next[- ]generation agents|what.?s new)\b')
RE_EXPSEC = re.compile(
    r'(?im)^\s*(experimental section|experimental part|chemistry\.|general methods|'
    r'materials and methods|general procedure|general experimental)')
RE_FIRSTHAND = re.compile(
    r'(?i)\b(herein,? we report|we report (?:herein|the|on)|we describe (?:herein|the)|'
    r'in this (?:paper|work|study|article),? we|we (?:now )?(?:disclose|present)|'
    r'we have (?:designed|synthesi[sz]ed|prepared))\b')


def squash(s):
    """Lowercase alphanumerics only, with an index back into the original string.

    Quotes carry ligatures, soft hyphens and line-break hyphenation that defeat plain substring
    search; squashing both sides finds 92.4% of quote anchors against 87.2% for whitespace
    normalisation alone. The remaining misses are overwhelmingly extractor-composed descriptions of
    table contents, which the contract permits and which are not verbatim text to begin with.
    """
    s = unicodedata.normalize('NFKD', s or '').lower()
    out, idx = [], []
    for i, ch in enumerate(s):
        if ch.isalnum():
            out.append(ch)
            idx.append(i)
    return ''.join(out), idx


def locate(raw, sq, idx, quote, window=WINDOW):
    """Find a quote in the paper text and return the surrounding window.

    Returns (found: bool, start: int|None, text: str|None). Elisions ('...') are cut: the leading
    fragment is the anchor. A quote too short to anchor safely is reported as not located rather
    than matched loosely.
    """
    if not quote:
        return False, None, None
    head = re.split(r'\.\.\.|…', str(quote))[0]
    frag = squash(head)[0][:60]
    if len(frag) < 20:
        return False, None, None
    pos = sq.find(frag)
    if pos < 0:
        return False, None, None
    s = idx[pos]
    e = idx[min(pos + len(frag) - 1, len(idx) - 1)]
    return True, s, raw[max(0, s - window // 2): min(len(raw), e + window)]


def label_windows(raw, label, limit=6, window=WINDOW):
    """Where a paper talks about one compound label, characterisation passages first.

    An identity verdict needs the places the publication says what the compound IS -- the
    characterisation block, the R-group table caption, the stereochemical specification -- not the
    hundreds of places a number appears in a sentence. Windows carrying a characterisation cue are
    served first; the full paper text ships alongside so nothing is hidden by this ordering.
    """
    lab = str(label).strip()
    if not lab:
        return []
    hits = []
    for m in re.finditer(r'(?<![A-Za-z0-9])' + re.escape(lab) + r'(?![A-Za-z0-9])', raw):
        s = max(0, m.start() - window // 2)
        e = min(len(raw), m.end() + window // 2)
        hits.append({'char_offset': m.start(), 'paper_text_window': raw[s:e],
                     'has_characterisation_cue': bool(RE_CHARACTERISATION.search(raw[s:e]))})
    hits.sort(key=lambda h: (not h['has_characterisation_cue'], h['char_offset']))
    return hits[:limit], len(hits)


def levels_of(ep):
    """Populated reasoning levels, in ladder order. constraints is a list, the others are objects."""
    out = []
    for L in LEVELS[:3]:
        v = ep.get(L)
        if isinstance(v, dict) and (v.get('text') or '').strip():
            out.append(L)
    cons = ep.get('constraints') or []
    if isinstance(cons, list) and any((c or {}).get('text') for c in cons):
        out.append('constraints')
    return out


def level_payload(ep):
    """The reasoning levels exactly as extracted, text and quote together."""
    out = {}
    for L in LEVELS[:3]:
        v = ep.get(L)
        if isinstance(v, dict) and (v.get('text') or '').strip():
            out[L] = {'text': v.get('text'), 'quote': v.get('quote')}
    cons = [c for c in (ep.get('constraints') or []) if (c or {}).get('text')]
    if cons:
        out['constraints'] = [{'text': c.get('text'), 'quote': c.get('quote')} for c in cons]
    return out


def classify_paper(task):
    """primary_research | review, with the signals that decided it recorded alongside.

    No metadata field in the corpus states document type, so this is a heuristic over the title
    (which survives as the head of paper_text and in the PDF filename), the ACS/Elsevier document-
    type line, the presence of an experimental section, and compound-label count -- reviews cite
    hundreds of other people's compounds and synthesise none. The signals travel with every item so
    an adjudicator can see, and correct, the call. Paper type is used only for stratification.
    """
    raw = task.get('paper_text') or ''
    head = raw[:1500]
    pdf = os.path.basename(task.get('source_pdf') or '').replace('_', ' ')
    m = RE_DOCTYPE.search(head)
    doctype = m.group(1) if m else None
    sig = {
        'doctype_line': doctype,
        'title_review_words': bool(RE_TITLE_REVIEW.search(head)) or bool(RE_TITLE_REVIEW.search(pdf)),
        'has_experimental_section': bool(RE_EXPSEC.search(raw)),
        'firsthand_phrasing': bool(RE_FIRSTHAND.search(raw[:40000])),
        'n_compound_labels': task.get('n_compound_labels'),
        'pdf_title': pdf[:160],
    }
    review_votes = (
        (doctype or '').lower() in ('review', 'perspective'),
        sig['title_review_words'],
        (not sig['has_experimental_section']) and (task.get('n_compound_labels') or 0) >= 100,
    )
    sig['review_votes'] = sum(bool(v) for v in review_votes)
    ptype = 'review' if sig['review_votes'] >= 2 or (doctype or '').lower() in ('review', 'perspective') \
        else 'primary_research'
    return ptype, sig


def depth_bin(n):
    return {0: 'depth0_no_reasoning', 1: 'depth1_single_level', 2: 'depth2_two_levels'}.get(
        n, 'depth3plus_full_ladder')


# ------------------------------------------------------------------------------------------ build
def collect(args):
    """Walk the corpus and build the item pool, with denominators kept distinct."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    pool, papers, denom = [], {}, collections.Counter()
    unique_pairs = set()

    for src in SOURCES:
        key = json.load(open(f'data/{src}/ANSWER_KEY_DO_NOT_SHIP.json'))
        idx = build_index(key)
        for f in sorted(glob.glob(f'data/{src}/out/*__a.json')):
            pid = os.path.basename(f).replace('__a.json', '')
            task = json.load(open(f'data/{src}/tasks/{pid}.json'))
            doc = str(task.get('doc_id'))
            sub = json.load(open(f))
            raw = task.get('paper_text') or ''
            sq, sqidx = squash(raw)
            ptype, psig = classify_paper(task)
            lookup = idx.get(doc, ({}, {}))

            # structures that more than one label in this paper claims -> sibling labels
            canon = collections.defaultdict(set)
            for lab, ents in (key.get(doc) or {}).items():
                for ent in ents or []:
                    m = Chem.MolFromSmiles(ent.get('smiles') or '')
                    if m is not None:
                        canon[Chem.MolToSmiles(m)].add(str(lab))
            sib_label = {l: sorted(ls) for c, ls in canon.items() if len(ls) > 1 for l in ls}

            eps = sub.get('episodes') or []
            npairs_paper = sum(len(e.get('pair_changes') or []) for e in eps)
            papers[pid] = {
                'paper': pid, 'src': src, 'doc_id': doc, 'doi': task.get('doi'),
                'pdf_title': psig['pdf_title'], 'paper_type': ptype, 'paper_type_signals': psig,
                'n_tables': task.get('n_tables'), 'n_compound_labels': task.get('n_compound_labels'),
                'paper_text_chars': len(raw), 'n_episodes': len(eps), 'n_pairs': npairs_paper,
                'extractor_paper_note': sub.get('paper_note'),
            }
            denom['papers'] += 1
            denom['submissions'] += 1
            denom['episodes'] += len(eps)
            denom['pairs'] += npairs_paper
            if npairs_paper == 0:
                denom['zero_yield_papers'] += 1
            elif npairs_paper <= 2:
                denom['low_yield_papers'] += 1

            for ep in eps:
                pops = levels_of(ep)
                lvl = level_payload(ep)
                text_blob = ' '.join(
                    [v['text'] for k, v in lvl.items() if k != 'constraints'] +
                    [c['text'] for c in lvl.get('constraints', [])])
                quote_blob = ' '.join(
                    [v.get('quote') or '' for k, v in lvl.items() if k != 'constraints'] +
                    [c.get('quote') or '' for c in lvl.get('constraints', [])])
                sh = ' '.join(filter(None, [
                    (lvl.get('strategy') or {}).get('text'), (lvl.get('hypothesis') or {}).get('text')]))

                ep_flags = {
                    'hedge_in_quote_not_in_text': bool(quote_blob) and bool(text_blob)
                                                  and bool(HEDGE.search(quote_blob))
                                                  and not bool(HEDGE.search(text_blob)),
                    'post_hoc_hypothesis_role': ep.get('hypothesis_role') == 'post_hoc_explanation',
                    'author_interpretation': ep.get('intent_class') == 'author_interpretation',
                    'position_and_group_in_strategy_or_hypothesis':
                        bool(POSITION.search(sh)) and bool(GROUP.search(sh)),
                    'group_named_in_strategy_or_hypothesis': bool(GROUP.search(sh)),
                    'non_design_relationship': ep.get('relationship_type') in NON_DESIGN_REL,
                    'non_design_decision': ep.get('decision_type') == 'synthetic_feasibility',
                    'n_levels': len(pops),
                    'depth_bin': depth_bin(len(pops)),
                }

                # quote windows, one per distinct quote, located in the paper text
                windows, qstats = [], collections.Counter()
                seen_q = set()
                for name, q in ([(f'level.{k}', v.get('quote')) for k, v in lvl.items() if k != 'constraints']
                                + [(f'level.constraints[{i}]', c.get('quote'))
                                   for i, c in enumerate(lvl.get('constraints', []))]
                                + [('hypothesis_role_quote', ep.get('hypothesis_role_quote'))]):
                    if not q or q in seen_q:
                        continue
                    seen_q.add(q)
                    found, start, win = locate(raw, sq, sqidx, q)
                    qstats['located' if found else 'not_located'] += 1
                    windows.append({'field': name, 'quote': q, 'verbatim_located': found,
                                    'char_offset': start, 'paper_text_window': win})

                ep_core = {
                    'episode_id': ep.get('episode_id'),
                    'reasoning_levels': lvl,
                    'episode_fields': {k: ep.get(k) for k in (
                        'intent_class', 'basis', 'decision_type', 'relationship_type',
                        'hypothesis_role', 'hypothesis_role_quote', 'parent_basis', 'direction_basis',
                        'synthesis_status', 'section', 'source_remove', 'ambiguous', 'alternative',
                        'note', 'no_change_reason') if ep.get(k) is not None},
                }

                pcs = ep.get('pair_changes') or []
                if not pcs:
                    pool.append({'kind': 'episode_no_pair', 'paper': pid, 'src': src, 'doc_id': doc,
                                 'ep_core': ep_core, 'windows': windows, 'qstats': dict(qstats),
                                 'flags': dict(ep_flags, zero_yield_paper=npairs_paper == 0,
                                               low_yield_paper=0 < npairs_paper <= 2),
                                 'paper_n_pairs': npairs_paper})
                    denom['episodes_without_pairs'] += 1
                    continue

                for pc in pcs:
                    b, a = pc.get('before'), pc.get('after')
                    unique_pairs.add((doc, str(b), str(a)))
                    sb, sa = resolve(lookup, b), resolve(lookup, a)
                    struct = {'before': {'label': b, 'chembl_smiles': sb[0] if sb else None,
                                         'resolved': bool(sb)},
                              'after': {'label': a, 'chembl_smiles': sa[0] if sa else None,
                                        'resolved': bool(sa)}}
                    null_edit, tan = False, None
                    if sb and sa:
                        mb, ma = Chem.MolFromSmiles(sb[0]), Chem.MolFromSmiles(sa[0])
                        if mb is not None and ma is not None:
                            cb, ca = Chem.MolToSmiles(mb), Chem.MolToSmiles(ma)
                            struct['before']['canonical_smiles'] = cb
                            struct['after']['canonical_smiles'] = ca
                            null_edit = cb == ca
                            if not null_edit:
                                tan = round(DataStructs.TanimotoSimilarity(
                                    gen.GetFingerprint(mb), gen.GetFingerprint(ma)), 3)
                    struct['tanimoto'] = tan
                    sibs = {}
                    for side, lab in (('before', b), ('after', a)):
                        k = str(lab)
                        if k in sib_label:
                            sibs[side] = sib_label[k]
                        elif norm_key(lab) in sib_label:
                            sibs[side] = sib_label[norm_key(lab)]
                    # Always emitted, empty when there are none: a key that appeared only on
                    # sibling items would itself tell an adjudicator which cell the item came from.
                    struct['labels_sharing_a_structure'] = sibs

                    pwin = list(windows)
                    pq = collections.Counter(qstats)
                    for name in ('change_quote', 'mechanism_quote', 'intent_pair_link_quote'):
                        q = pc.get(name)
                        if not q or q in seen_q:
                            continue
                        found, start, win = locate(raw, sq, sqidx, q)
                        pq['located' if found else 'not_located'] += 1
                        pwin.append({'field': name, 'quote': q, 'verbatim_located': found,
                                     'char_offset': start, 'paper_text_window': win})

                    flags = dict(ep_flags)
                    flags.update({
                        'intent_pair_link_unsupported': pc.get('intent_pair_link') == 'unsupported',
                        'unsupported_link_with_reasoning': pc.get('intent_pair_link') == 'unsupported'
                                                           and len(pops) > 0,
                        'null_edit_same_structure': null_edit,
                        'sibling_labels_involved': bool(sibs),
                        'identity_unresolved': not (sb and sa),
                        'e29_confirmed_contradiction': bool(
                            {(pid, str(b)), (pid, str(a))} & E29_CONFIRMED_CONTRADICTIONS),
                        'low_tanimoto': tan is not None and tan < 0.25,
                        'zero_yield_paper': False,
                        'low_yield_paper': 0 < npairs_paper <= 2,
                    })
                    pool.append({'kind': 'pair', 'paper': pid, 'src': src, 'doc_id': doc,
                                 'ep_core': ep_core,
                                 'pair': {k: pc.get(k) for k in (
                                     'before', 'after', 'pair_source', 'change_quote', 'mechanism_quote',
                                     'pair_evidence', 'intent_pair_link', 'intent_pair_link_quote',
                                     'before_inferred', 'assignment_by_order', 'outcomes', 'note')},
                                 'structures': struct, 'windows': pwin, 'qstats': dict(pq),
                                 'flags': flags, 'paper_n_pairs': npairs_paper})

    denom['unique_pairs'] = len(unique_pairs)
    denom['pair_items_in_pool'] = sum(1 for p in pool if p['kind'] == 'pair')
    denom['episode_no_pair_items_in_pool'] = sum(1 for p in pool if p['kind'] == 'episode_no_pair')
    return pool, papers, denom


# ------------------------------------------------------------------------------------------- cells
def cell_definitions():
    """(cell_id, kind, target, predicate, prose rationale). Order is FILL order: scarcest first."""
    def f(name):
        return lambda it: bool(it['flags'].get(name))

    modes = [
        ('M7_null_edit', 'failure_mode', 10, f('null_edit_same_structure'),
         'Both legs resolve to the same canonical structure: the record asserts a change the '
         'structures say did not happen.'),
        ('M6_identity_contradiction', 'failure_mode', 10,
         lambda it: it['flags'].get('e29_confirmed_contradiction') or it['flags'].get('identity_unresolved'),
         'A label whose ChEMBL structure E29 adjudicated as contradicting the publication, or a '
         'label that resolves to no structure at all.'),
        ('M8_sibling_labels', 'failure_mode', 12, f('sibling_labels_involved'),
         'A leg whose structure is claimed by more than one label in the same paper -- the paper '
         'reports them as distinct substances with distinct potencies.'),
        ('M4_structural_leakage', 'failure_mode', 12, f('position_and_group_in_strategy_or_hypothesis'),
         'strategy or hypothesis names both a site and a chemical group, the shape of every leak '
         'E24/E25 found.'),
        ('M5_non_design_transformation', 'failure_mode', 12,
         lambda it: it['flags'].get('non_design_relationship') or it['flags'].get('non_design_decision'),
         'The relationship between the two molecules is synthetic, an isolation/resolution, or a '
         'representation variant rather than a design decision.'),
        ('M3_unsupported_claim', 'failure_mode', 14, f('unsupported_link_with_reasoning'),
         'Reasoning levels are populated but nothing in the paper ties them to this pair '
         '(intent_pair_link = unsupported).'),
        ('M2_retrospective', 'failure_mode', 14,
         lambda it: it['flags'].get('post_hoc_hypothesis_role') or it['flags'].get('author_interpretation'),
         'The reasoning is recorded as a post-hoc explanation or as the extractor\'s reading of the '
         'authors, not as a stated intention.'),
        ('M1_overstatement', 'failure_mode', 14, f('hedge_in_quote_not_in_text'),
         'The source quote hedges and the paraphrase does not -- E23\'s dominant defect shape.'),
    ]
    yields = [
        ('Y1_zero_yield_paper', 'yield', 8, f('zero_yield_paper'),
         'An episode from a paper whose submission produced no pairs at all. Tests whether '
         'declining was right.'),
        ('Y2_low_yield_paper', 'yield', 8, f('low_yield_paper'),
         'An item from a paper whose submission produced one or two pairs.'),
    ]
    backbone = []
    for pt in ('primary_research', 'review'):
        for db in ('depth0_no_reasoning', 'depth1_single_level', 'depth2_two_levels',
                   'depth3plus_full_ladder'):
            backbone.append((
                f'B_{pt}__{db}', 'backbone', 7,
                (lambda _pt, _db: (lambda it: it['paper_type'] == _pt and it['flags']['depth_bin'] == _db))(pt, db),
                f'Representative draw: {pt}, {db.replace("_", " ")}.'))
    return modes + yields + backbone


def build_label_items(papers, selected_papers, rng, n_per_stratum=3):
    """Label-level identity items: the three CONFIRMED contradictions plus blind controls.

    WHY THIS EXISTS AS A SEPARATE ITEM KIND. The identity axis is decided per label, not per pair:
    E29 reported coverage (checkable at all) separately from accuracy (of the checkable, how many
    are right), and coverage is a property of the label. More pressingly, the three contradictions
    E29 confirmed are NOT reachable from the pair pool -- none of `doc_127553` 24b, `doc_50305` 33
    or `doc_109135` (-)-21 is used as a leg of any extracted pair -- so without this item kind the
    identity-contradiction stratum is empty.

    WHY CONTROLS. Three items alone would be three items whose answer we already know. Controls,
    stratified over the same label strata E29 used and indistinguishable in the adjudicator file,
    make the set blind AND make it a calibration check on the adjudication round itself: if the new
    adjudicators recover the three known contradictions from a field of lookalikes, the instrument
    is working. The three are flagged `prior_adjudication_exists` in STRATA_DO_NOT_SHIP.json only.
    """
    keys = {src: json.load(open(f'data/{src}/ANSWER_KEY_DO_NOT_SHIP.json')) for src in SOURCES}
    by_stratum = collections.defaultdict(list)
    confirmed = []
    # A confirmed-contradiction paper joins the benchmark even if no pair item selected it; its
    # paper text then ships like any other, so the item is not distinguishable by what came with it.
    scope = set(selected_papers) | {pid for pid, _lab in E29_CONFIRMED_CONTRADICTIONS}
    for pid in sorted(p for p in scope if p in papers):
        p = papers[pid]
        labels = keys[p['src']].get(p['doc_id']) or {}
        for lab, ents in labels.items():
            sm = next((e.get('smiles') for e in (ents or []) if e.get('smiles')), None)
            if not sm:
                continue
            rec = (pid, str(lab), sm, next((e.get('molregno') for e in ents if e.get('smiles')), None))
            if (pid, str(lab)) in E29_CONFIRMED_CONTRADICTIONS:
                confirmed.append(rec)
            else:
                by_stratum[label_stratum(lab)].append(rec)

    picked = list(confirmed)
    for st in ('numbered', 'named_drug', 'stereochemical', 'table_scoped'):
        cands = sorted(by_stratum.get(st, []))
        rng.shuffle(cands)
        per_paper = collections.Counter()
        took = 0
        for rec in cands:
            if took >= n_per_stratum:
                break
            if per_paper[rec[0]] >= 1:
                continue
            per_paper[rec[0]] += 1
            picked.append(rec)
            took += 1
    # no contradiction paper may be identifiable by contributing exactly one label item
    for pid in sorted({c[0] for c in confirmed}):
        if sum(1 for r in picked if r[0] == pid) < 2:
            extra = [r for st in by_stratum for r in by_stratum[st] if r[0] == pid and r not in picked]
            if extra:
                picked.append(rng.choice(sorted(extra)))
    return picked, {st: len(v) for st, v in by_stratum.items()}, len(confirmed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data/v9_gold')
    ap.add_argument('--seed', type=int, default=20261219)
    ap.add_argument('--per-paper-cap', type=int, default=4)
    ap.add_argument('--per-paper-cap-modes', type=int, default=6,
                    help='Relief cap for failure-mode cells. Two modes (unsupported-claim, '
                         'identity) are concentrated in a handful of papers -- the audit already '
                         'found `unsupported` to be concentrated, not diffuse -- so the uniform cap '
                         'empties them. Recorded, not silent.')
    ap.add_argument('--label-items-per-stratum', type=int, default=3)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(a.out, 'papers'), exist_ok=True)

    pool, papers, denom = collect(a)
    for it in pool:
        it['paper_type'] = papers[it['paper']]['paper_type']

    cells = cell_definitions()
    chosen, by_paper, assigned = [], collections.Counter(), {}
    fill = []
    for cid, kind, target, pred, why in cells:
        cap = a.per_paper_cap_modes if kind == 'failure_mode' else a.per_paper_cap
        eligible = [i for i, it in enumerate(pool) if i not in assigned and pred(it)]
        pool_size = sum(1 for it in pool if pred(it))
        rng.shuffle(eligible)
        took = []
        for i in eligible:
            if len(took) >= target:
                break
            if by_paper[pool[i]['paper']] >= cap:
                continue
            took.append(i)
            by_paper[pool[i]['paper']] += 1
            assigned[i] = cid
        fill.append({'cell': cid, 'kind': kind, 'target': target, 'filled': len(took),
                     'per_paper_cap_applied': cap,
                     'pool_size_total': pool_size, 'pool_size_unassigned': len(eligible),
                     'papers_in_pool': len({pool[i]['paper'] for i, it in enumerate(pool) if pred(it)}),
                     'rationale': why,
                     'shortfall_reason': None if len(took) >= target else (
                         'detector pool exhausted' if len(eligible) <= len(took)
                         else 'per-paper cap')})
        chosen.extend(took)

    # Label-level identity items, drawn only from papers the benchmark already carries.
    selected_papers = {pool[i]['paper'] for i in chosen}
    label_picks, label_pool_sizes, n_confirmed = build_label_items(
        papers, selected_papers, rng, a.label_items_per_stratum)

    units = [('pair_or_episode', i) for i in chosen] + [('label', k) for k in range(len(label_picks))]
    rng.shuffle(units)

    items, strata = [], []
    paper_texts = set()
    n = 0
    for utype, uref in units:
        n += 1
        iid = 'GOLD-%04d' % n
        if utype == 'label':
            pid, lab, smiles, molregno = label_picks[uref]
            p = papers[pid]
            raw = open(f"data/{p['src']}/tasks/{pid}.json").read()
            raw = json.loads(raw).get('paper_text') or ''
            wins, n_occ = label_windows(raw, lab)
            canon = None
            m = Chem.MolFromSmiles(smiles or '')
            if m is not None:
                canon = Chem.MolToSmiles(m)
            paper_texts.add((p['src'], pid))
            items.append({
                'item_id': iid,
                'anchor': {'paper': pid, 'doc_id': p['doc_id'], 'doi': p['doi'],
                           'item_kind': 'label_identity', 'label': lab},
                'paper': {'title': p['pdf_title'], 'doi': p['doi'], 'doc_id': p['doc_id'],
                          'paper_type_heuristic': p['paper_type'],
                          'paper_type_signals': p['paper_type_signals'],
                          'n_tables': p['n_tables'], 'n_compound_labels': p['n_compound_labels'],
                          'paper_text_file': f'papers/{pid}.txt',
                          'extractor_paper_note': p['extractor_paper_note']},
                'extracted_record': {'compound_label': lab,
                                     'mapped_structure': {'chembl_smiles': smiles,
                                                          'canonical_smiles': canon,
                                                          'molregno': molregno}},
                'evidence': {'label_occurrences_in_paper': n_occ,
                             'label_windows': wins,
                             'note': 'Windows carrying a characterisation cue are listed first. '
                                     'The full paper text ships in paper_text_file.'},
            })
            strata.append({'item_id': iid, 'cell': 'M6a_identity_contradiction_or_control',
                           'paper': pid, 'item_kind': 'label_identity',
                           'label_stratum': label_stratum(lab),
                           'detector_flags': {'e29_confirmed_contradiction':
                                              (pid, str(lab)) in E29_CONFIRMED_CONTRADICTIONS},
                           'paper_type_heuristic': p['paper_type'], 'also_matches_cells': [],
                           'prior_adjudication_exists':
                               (pid, str(lab)) in E29_CONFIRMED_CONTRADICTIONS})
            continue
        i = uref
        it = pool[i]
        p = papers[it['paper']]
        paper_texts.add((it['src'], it['paper']))
        anchor = {'paper': it['paper'], 'doc_id': it['doc_id'], 'doi': p['doi'],
                  'episode_id': it['ep_core']['episode_id'], 'item_kind': it['kind']}
        if it['kind'] == 'pair':
            anchor['before_label'] = it['pair']['before']
            anchor['after_label'] = it['pair']['after']
        rec = {
            'item_id': iid,
            'anchor': anchor,
            'paper': {'title': p['pdf_title'], 'doi': p['doi'], 'doc_id': p['doc_id'],
                      'paper_type_heuristic': p['paper_type'],
                      'paper_type_signals': p['paper_type_signals'],
                      'n_tables': p['n_tables'], 'n_compound_labels': p['n_compound_labels'],
                      'paper_text_file': f"papers/{it['paper']}.txt",
                      'extractor_paper_note': p['extractor_paper_note']},
            'extracted_record': dict(it['ep_core'], **({'pair_change': it['pair']} if it['kind'] == 'pair' else {})),
            'evidence': {
                'quote_windows': it['windows'],
                'resolved_structures': it.get('structures'),
                'quote_location_counts': it['qstats'],
            },
        }
        if it['kind'] == 'pair':
            rec['evidence']['outcome_tables'] = sorted({
                o.get('table_id') for o in (it['pair'].get('outcomes') or []) if o.get('table_id')})
        items.append(rec)
        strata.append({'item_id': iid, 'cell': assigned[i], 'paper': it['paper'],
                       'item_kind': it['kind'], 'detector_flags': it['flags'],
                       'paper_type_heuristic': it['paper_type'],
                       'also_matches_cells': sorted(
                           c for c, k, t, pr, w in cells if c != assigned[i] and pr(it)),
                       'prior_adjudication_exists': bool(it['flags'].get('e29_confirmed_contradiction'))})

    # the papers themselves: an adjudicator needs the source text, and 160 x ~130 KB does not
    # belong inline in a file anyone has to open.
    for src, pid in sorted(paper_texts):
        t = json.load(open(f'data/{src}/tasks/{pid}.json'))
        with open(os.path.join(a.out, 'papers', pid + '.txt'), 'w') as fh:
            fh.write(t.get('paper_text') or '')
        if t.get('tables'):
            with open(os.path.join(a.out, 'papers', pid + '.tables.json'), 'w') as fh:
                json.dump(t['tables'], fh, indent=1)

    qloc = collections.Counter()
    for r in items:
        qloc.update(r['evidence'].get('quote_location_counts') or {})

    # Adjudication cost, in reviewer-items. Faithfulness is scored PER LEVEL independently, so a
    # full-ladder item costs four faithfulness decisions; identity is per structure leg; leakage is
    # one decision over the reasoning bundle an item carries.
    cost = collections.Counter()
    for r in items:
        kind = r['anchor']['item_kind']
        lv = r['extracted_record'].get('reasoning_levels') or {}
        nlev = sum(len(v) if isinstance(v, list) else 1 for v in lv.values())
        cost['faithfulness_level_decisions'] += nlev
        if kind == 'pair':
            cost['identity_leg_decisions'] += 2
        elif kind == 'label_identity':
            cost['identity_leg_decisions'] += 1

    # The leakage pass cannot see the product, and the faithfulness/identity pass must see
    # everything. One file cannot serve both, so the leakage view is emitted separately, in the
    # shape reveal_harness.py already consumes (defect D38's structural fix), keyed by item_id so
    # its verdicts join back to the frozen item.
    leak_records = []
    for r in items:
        if r['anchor']['item_kind'] != 'pair':
            continue
        lv = r['extracted_record'].get('reasoning_levels') or {}
        if not lv:
            continue
        before = (r['evidence'].get('resolved_structures') or {}).get('before') or {}
        if not before.get('chembl_smiles'):
            continue
        flat = {}
        for k, v in lv.items():
            flat[k] = '; '.join(c['text'] for c in v) if isinstance(v, list) else v['text']
        leak_records.append({
            'record_id': r['item_id'], 'paper': r['anchor']['paper'],
            'episode_id': r['anchor']['episode_id'],
            'parent_label': before.get('label'), 'parent_smiles': before.get('chembl_smiles'),
            'levels': flat, 'n_levels': len(flat)})
    json.dump({
        'benchmark': 'v9 GOLD BENCHMARK -- leakage pass view',
        'seed': a.seed, 'n': len(leak_records),
        'design': ('Progressive disclosure, one reasoning level at a time, driven by '
                   'reveal_harness.py. The PRODUCT IS WITHHELD: these records carry the parent '
                   'structure only. record_id is the frozen item_id, so verdicts join back to '
                   'CANDIDATES.json. Do not hand this file to a validator directly -- that was '
                   'defect D38; serve it through the harness.'),
        'classes': ['goal_conditioned', 'strategy_conditioned', 'product_revealing',
                    'informative_open', 'too_vague'],
        'records': leak_records,
    }, open(os.path.join(a.out, 'LEAKAGE_TASK.json'), 'w'), indent=1)

    # Leakage is one decision per record the leakage pass can actually serve: a pair item with at
    # least one reasoning level AND a resolved parent, since the pass conditions on the parent.
    cost['leakage_decisions'] = len(leak_records)
    cost['total_reviewer_items'] = (cost['faithfulness_level_decisions']
                                    + cost['leakage_decisions'] + cost['identity_leg_decisions'])

    cand = {
        'benchmark': 'v9 design-reasoning GOLD BENCHMARK (candidate set, NOT yet adjudicated)',
        'built': '2026-12-19',
        'builder': 'experiments/covalentformer/v9/build_gold_benchmark.py',
        'seed': a.seed,
        'n_items': len(items),
        'pipeline_version_under_review': 'v9.1 / v9.1a extractions (data/v9_pilot100, data/v9_repr20)',
        'read_this_first': (
            'Each item is one unit of adjudication. Decide per the vocabularies in SCHEMA.md. '
            'This file contains NO verdicts and NO answer key; the cell each item was drawn from is '
            'deliberately withheld so it cannot act as a prior. Judge the record against the paper, '
            'not against your guess about why it was selected. `paper_type_heuristic` is a '
            'stratification guess, not a fact -- correct it if it is wrong.'),
        'adjudication_cost_reviewer_items': dict(cost),
        'items': items,
    }
    json.dump(cand, open(os.path.join(a.out, 'CANDIDATES.json'), 'w'), indent=1)

    strata_out = {
        'DO_NOT_SHIP_TO_ADJUDICATORS': (
            'Cell membership is the hypothesis under test. Showing an adjudicator that an item came '
            'from the overstatement cell is handing them the answer. This file is sampling '
            'metadata, not verdicts: no verdict is recorded here either.'),
        'seed': a.seed, 'per_paper_cap': a.per_paper_cap,
        'per_paper_cap_modes': a.per_paper_cap_modes,
        'population_denominators': dict(denom),
        'denominator_note': (
            'papers, submissions, episodes, pairs and unique_pairs are DISTINCT counts. '
            'pairs counts pair_change records in the primary (__a) submissions; unique_pairs '
            'collapses (doc_id, before, after) duplicates across episodes. The 25 duplicate "__b" '
            'submissions are excluded from the pool and from every count here.'),
        'sampling_procedure': (
            'Stage 1 purposive failure-mode cells, filled scarcest-first so the per-paper cap '
            'cannot starve a rare mode; Stage 2 representative backbone and yield cells. Within a '
            'cell, items are drawn uniformly at random from the eligible unassigned pool under '
            'random.Random(seed) after a shuffle, subject to at most per_paper_cap items per paper. '
            'An item is assigned to exactly one cell, the first that claims it in fill order; every '
            'other cell it matches is recorded in also_matches_cells. Label-identity items are '
            'drawn last, only from papers the benchmark already carries, stratified over the four '
            'label strata E29 used, and shuffled into the item list with everything else.'),
        'NOT_A_PREVALENCE_ESTIMATE': (
            'Failure-mode cells are purposive oversamples. A rate computed across all items is not '
            'a corpus rate. Report rates per cell and reweight by population_denominators for any '
            'corpus-level claim.'),
        'detector_definitions': {c: w for c, k, t, pr, w in cells},
        'cell_fill': fill,
        'label_identity_cell': {
            'n_items': sum(1 for x in strata if x['item_kind'] == 'label_identity'),
            'n_confirmed_contradictions': n_confirmed,
            'n_controls': sum(1 for x in strata if x['item_kind'] == 'label_identity') - n_confirmed,
            'label_pool_sizes_in_selected_papers': label_pool_sizes,
            'stratum_fill': dict(collections.Counter(
                x.get('label_stratum') for x in strata if x['item_kind'] == 'label_identity')),
            'note': ('The three contradictions E29 confirmed are NOT reachable from the pair pool: '
                     'none of doc_127553 24b, doc_50305 33, doc_109135 (-)-21 is a leg of any '
                     'extracted pair. Without this cell the identity-contradiction stratum is '
                     'empty. Controls make the set blind and turn it into a calibration check on '
                     'the adjudication round.')},
        'quote_location': dict(qloc),
        'adjudication_cost_reviewer_items': dict(cost),
        'paper_type_distribution': dict(collections.Counter(p['paper_type'] for p in papers.values())),
        'items': strata,
    }
    json.dump(strata_out, open(os.path.join(a.out, 'STRATA_DO_NOT_SHIP.json'), 'w'), indent=1)

    print('=== gold benchmark candidate set ===')
    kinds = collections.Counter(r['anchor']['item_kind'] for r in items)
    print('items selected : %d  %s' % (len(items), dict(kinds)))
    print('distinct papers: %d of %d in the corpus' % (len({r['anchor']['paper'] for r in items}), denom['papers']))
    print('\npopulation denominators:')
    for k in ('papers', 'submissions', 'episodes', 'episodes_without_pairs', 'pairs', 'unique_pairs',
              'zero_yield_papers', 'low_yield_papers'):
        print('   %-24s %6d' % (k, denom[k]))
    print('\ncell fill:')
    for c in fill:
        print('   %-34s %3d/%-3d  pool=%-5d papers=%-3d %s'
              % (c['cell'], c['filled'], c['target'], c['pool_size_total'], c['papers_in_pool'],
                 c['shortfall_reason'] or ''))
    print('   %-34s %3d      (confirmed %d + controls %d)'
          % ('M6a_label_identity', kinds['label_identity'], n_confirmed,
             kinds['label_identity'] - n_confirmed))
    print('\nquote anchors located: %s' % dict(qloc))
    print('reviewer-items (adjudication cost): %s' % json.dumps(cost, indent=0).replace('\n', ' '))
    print('leakage-pass records (product withheld): %d' % len(leak_records))
    print('\nwrote %s/{CANDIDATES.json, LEAKAGE_TASK.json, STRATA_DO_NOT_SHIP.json}' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
