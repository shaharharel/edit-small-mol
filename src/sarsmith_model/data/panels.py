"""Two nested training populations, the field policy, and the matched core.

NAMING, AS ORDERED. The large view built from mechanical proxies is ``PROXY_FILTERED``.
The small view whose evidence was actually adjudicated by the two blinded W4 panels is
``AUDITED``. A quote match is NOT scientific validation and nothing here calls it that.
Unresolved cases keep an explicit ``unknown`` status; they are neither admitted nor
treated as refuted.

    BROAD          "Broad attempted designs"     -- a passing primary reading, a usable
                                                    non-identical X/Y, a supported
                                                    direction, no known mapping error and
                                                    no unresolved comparison.
    PROXY_FILTERED "Evidence-filtered attempts"  -- BROAD plus a linked pre-outcome
                                                    scientific intent, a supported parent,
                                                    recorded rationale scope, no known
                                                    retrospective explanation and no
                                                    detected answer leakage.
    AUDITED        the adjudicated subset        -- PROXY_FILTERED restricted to pairs the
                                                    W4 panels read, where BOTH raters
                                                    cleared molecular identity, comparator
                                                    validity and prospectivity.

FIELD POLICY, ENFORCED IN CODE (``FORBIDDEN_IN_PROMPT`` and ``assert_prompt_clean``):

  * ``author_stated``, ``objective_met_basis``, inferred roles and unvalidated mechanisms
    are NOT truth.  They are carried as manifest columns and never as supervision.
  * The extraction engine never enters a prompt.  It is a report stratum.
  * Objectives that REVEAL THE PRODUCT are excluded from the primary task.  Objectives
    that reveal the EDIT are flagged and their results are kept separate.
  * Answer ids, literal product structures, publication-specific references and
    retrospective outcomes are masked or excluded.  No quotes and no paper text in inputs.
  * A parent-only group or a residue mention is NOT by itself answer leakage.
  * G and O are separate.  Negative, neutral, unknown and missing outcomes are kept as
    they are; none of them is translated into success.

MISSING IS NOT NEGATIVE. An absent H or S is an absent annotation. It is never
reconstructed from a quote in another field; recoverable cases are logged
(``recoverable_hypothesis``) for later and left out of supervision.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from .loader import (D5K, ENGINES, Corpus, LoadError, attach_components, flag, must,
                     present, text)

# ---------------------------------------------------------------------------------
# field policy
# ---------------------------------------------------------------------------------

#: Columns that must never reach a rendered prompt.  Asserted by ``assert_prompt_clean``
#: and by tests/sarsmith_model/test_panels.py.
FORBIDDEN_IN_PROMPT = (
    'engine', 'paper_id', 'doi', 'title', 'journal', 'year', 'paper_note',
    'reading_uid', 'episode_uid', 'pair_uid', 'outcome_uid', 'hypothesis_uid',
    'before_label', 'after_label', 'table_ref', 'table_id', 'column', 'figure_id',
    'figure_ref', 'product_smiles', 'change_quote', 'pair_evidence',
    'objective_quote', 'hypothesis_quote', 'strategy_quote', 'mechanism_quote',
    'comparison_quote', 'intent_pair_link_quote', 'hypothesis_role_quote',
    'value_before', 'value_after', 'units', 'endpoint', 'observed_direction',
    'desired_direction', 'objective_met', 'objective_met_basis', 'fold_change',
    'outcome_note', 'pair_note', 'episode_note', 'alternative', 'interpretation',
)

#: Relationship types that are provenance or representation links, not design attempts.
#: Spellings of a held-out programme that `packaging/verify_package.py` greps every
#: shipped prompt for. Kept IDENTICAL to that checker's HELD_OUT_PROGRAMS on purpose:
#: if the two drift, the panel passes a check the reviewer's copy fails.
HELD_OUT_PROGRAMME_PATTERN = re.compile(
    r'FGFR[-\s]?4|ZAP[-\s]?70|fisogatinib|BLU[-\s]?554', re.I)


def names_a_held_out_programme(objective, hypothesis, strategy) -> bool:
    """Does any field that enters a prompt name a held-out programme?

    THIS IS NOT THE MOLECULAR CLOSURE AND DOES NOT REPLACE IT. The closure excludes
    papers that share chemistry with FGFR4/ZAP70; this excludes papers that merely say
    the words. The two catch different things, and the gap between them is real:
    measured on this corpus, 20 episode objectives match the pattern, 18 on closure
    papers and **2 on doc_122709, which is NOT in the closure** because it shares no
    molecules -- its objectives describe OTHER groups' FGFR4 programmes ("The reported
    Blueprint Medicines program sought isoform-selective FGFR4 inhibitors"). That is a
    legitimate mention, not leaked chemistry.

    It is excluded anyway, for a reason that is about the checker rather than the
    science: `verify_package.py` greps shipped prompts for these strings, so such a row
    fails the reviewer's leakage check whatever its provenance. Before this predicate the
    row was kept out only by the population filter (it is `author_interpretation`, hence
    `filtered_out`) while sitting in the `train` partition -- so anything training on
    BROAD would have shipped it. An accident is not a guarantee.

    The alternative was to relax the checker. That would be the wrong trade: the checker
    is cheap and the thing it protects is expensive, and 2 rows of 139,360 is not a cost
    worth weakening it for.
    """
    for t in (objective, hypothesis, strategy):
        if t and HELD_OUT_PROGRAMME_PATTERN.search(t):
            return True
    return False


NON_DESIGN_RELATIONSHIPS = ('synthetic_relationship', 'representation_variant')

#: Parent bases that do not support the recorded parent.
UNSUPPORTED_PARENT_BASIS = ('unknown', 'structural_inference')


# ---------------------------------------------------------------------------------
# quarantine: confirmed identity / structural mapping defects, BOTH engines
# ---------------------------------------------------------------------------------

#: Correction classes that are IDENTITY or STRUCTURAL MAPPING defects.  Every record in
#: PROPOSED_CORRECTIONS.jsonl carries ``applied: false``; none is applied here.  The
#: affected records are EXCLUDED and the reason is logged.
IDENTITY_DEFECT_CLASSES = (
    'structure_connectivity_formula_invisible', 'structure_connectivity_shared_error',
    'structure_connectivity_one_nitrogen_short', 'structure_substituent_shared_error',
    'structure_regiochemistry', 'structure_regiochemistry_shared_error',
    'stereo_descriptor_carryover', 'stereo_overspecified_racemate',
    'missing_parent', 'wrong_comparator_stereo',
)
#: Correction classes that are NOT identity defects.  A unit label or an attribution
#: defect does not make the structural attempt wrong, and removing it would discard a
#: scientifically valid record over a measurement the model never sees.
NON_IDENTITY_DEFECT_CLASSES = (
    'unit_label_1000x', 'unit_label_truncated', 'misattributed_reasoning',
    'objective_met_contradicts_source', 'false_source_attribution',
    'direction_contradicts_source', 'field_assignment_single_instance',
)


def load_quarantine(corpus: Corpus) -> dict:
    """Resolve PROPOSED_CORRECTIONS.jsonl to concrete (engine, pair_uid) exclusions.

    SHARED STRUCTURE LOOKUP MEANS IDENTITY AGREEMENT CANNOT VERIFY THE MAPPER. Both
    engines resolve structures through the same answer key, so the 1.000 parent/product
    agreement reported for the duplicate readings tests the mapper, not the extractors,
    and mapping accuracy is NEVER inferred from it. The quarantine therefore covers BOTH
    engines for every confirmed defect, including those raised against one engine's
    reading, because the fault is in the shared mapping.

    Resolution routes:
      * GPT    ``pair_key`` IS a ``pair_uid``.  Checked against the pairs table.
      * Claude ``pair_key`` is ``<workspace>|<paper>__ep<N>|<pair_index>``; the workspace
        prefixes ``readings.source_file``, ``ep<N>`` is ``episodes.episode_index`` and the
        last field is ``pairs.pair_index``.
      * Where neither resolves, the whole PAPER is quarantined in both engines.  That is
        deliberately conservative: an unresolvable pointer to a confirmed structural
        defect is not evidence that the rest of the paper is clean.
    """
    corr_path = os.path.join(D5K, 'PROPOSED_CORRECTIONS.jsonl')
    must(os.path.exists(corr_path), 'missing %s' % corr_path)
    records = [json.loads(l) for l in open(corr_path) if l.strip()]
    must(len(records) == 31, 'expected 31 proposed corrections, found %d' % len(records))
    must(all(r.get('applied') is False for r in records),
         'a PROPOSED_CORRECTIONS record is marked applied; this package never applies them')

    # case_id -> sampling frame record (paper, engine, pair keys)
    frames: Dict[str, dict] = {}
    for fn in ('w4_sample.json', 'w4_sample_supplement.json'):
        p = os.path.join(D5K, fn)
        if not os.path.exists(p):
            continue
        blob = json.load(open(p))
        cases = blob['cases'] if isinstance(blob, dict) else blob
        for c in cases:
            frames[c['case_id']] = c

    # Claude pair_key -> pair_uid index
    cr = corpus.t('claude', 'readings')
    ws = text(cr, 'source_file', engine='claude').str.split('/').str[0]
    reading_by_ws_paper = dict(zip(zip(ws, cr['paper_id'].astype('string')),
                                   cr['reading_uid'].astype('string')))
    ce = corpus.t('claude', 'episodes')
    ep_by_reading_index = dict(zip(
        zip(ce['reading_uid'].astype('string'),
            pd.to_numeric(ce['episode_index'], errors='coerce').astype('Int64')),
        ce['episode_uid'].astype('string')))
    cp = corpus.t('claude', 'pairs')
    pair_by_ep_index = dict(zip(
        zip(cp['episode_uid'].astype('string'),
            pd.to_numeric(cp['pair_index'], errors='coerce').astype('Int64')),
        cp['pair_uid'].astype('string')))
    gpt_pair_uids = set(corpus.t('gpt', 'pairs')['pair_uid'].astype('string'))
    claude_pair_uids = set(cp['pair_uid'].astype('string'))

    def resolve_claude(key: Optional[str]) -> Optional[str]:
        if not key or '|' not in key:
            return None
        try:
            wsname, epname, idx = key.split('|')
            paper = epname.split('__ep')[0]
            epi = int(epname.split('__ep')[1])
            ruid = reading_by_ws_paper.get((wsname, paper))
            if ruid is None:
                return None
            euid = ep_by_reading_index.get((ruid, epi))
            if euid is None:
                return None
            return pair_by_ep_index.get((euid, int(idx)))
        except (ValueError, IndexError):
            return None

    resolved: List[dict] = []
    pairs_q: Dict[str, Set[str]] = {e: set() for e in ENGINES}
    papers_q: Set[str] = set()
    for r in records:
        case = r['case_id']
        fr = frames.get(case, {})
        paper = fr.get('paper_id') or (r.get('paper') if str(r.get('paper', '')).startswith('doc_')
                                       else None)
        cls = r['class']
        identity = cls in IDENTITY_DEFECT_CLASSES
        ent = {'case_id': case, 'class': cls, 'field': r['field'],
               'severity': r.get('severity'), 'replicated': bool(r.get('replicated', False)),
               'is_identity_or_structural': identity,
               'paper_id': paper, 'resolved_pairs': {}, 'resolution': None,
               'w4_paper_code': r.get('paper')}
        if not identity:
            ent['resolution'] = 'not an identity/structural mapping defect; NOT quarantined'
            resolved.append(ent)
            continue
        gk = fr.get('pair_key') if fr.get('engine') == 'gpt' else fr.get('gpt_pair_key')
        ck = fr.get('pair_key') if fr.get('engine') == 'claude' else fr.get('claude_pair_key')
        got = False
        if gk and gk in gpt_pair_uids:
            pairs_q['gpt'].add(gk)
            ent['resolved_pairs']['gpt'] = gk
            got = True
        cu = resolve_claude(ck)
        if cu and cu in claude_pair_uids:
            pairs_q['claude'].add(cu)
            ent['resolved_pairs']['claude'] = cu
            got = True
        if got:
            ent['resolution'] = 'pair-level quarantine'
        elif paper:
            papers_q.add(paper)
            ent['resolution'] = ('pair pointer unresolvable; PAPER quarantined in both '
                                 'engines (conservative)')
        else:
            ent['resolution'] = 'UNRESOLVABLE: neither pair nor paper identified; reported only'
        resolved.append(ent)

    n_ident = sum(1 for e in resolved if e['is_identity_or_structural'])
    out = {
        'source': os.path.relpath(corr_path, os.path.dirname(os.path.dirname(D5K))),
        'n_records': len(records),
        'all_applied_false': True,
        'n_identity_or_structural': n_ident,
        'n_other_classes': len(records) - n_ident,
        'quarantined_pair_uids': {e: sorted(v) for e, v in pairs_q.items()},
        'quarantined_papers_both_engines': sorted(papers_q),
        'records': resolved,
        'shared_structure_caveat': (
            'Both engines resolve structures through the SAME answer key, so identity '
            'agreement between them tests the mapper and not the extractors. Mapping '
            'accuracy is never inferred from agreement, and every confirmed structural '
            'defect is quarantined on both sides.'),
        'unit_contradiction_policy': (
            'unit_self_contradiction is a DETECTOR WARNING and is THREE-STATE (fired / '
            'did not fire / never ran, 361 NaN rows). It is recorded, never used to '
            'remove a structurally valid design attempt, and the three states are never '
            'collapsed. The GPT arm has no such column at all, which is a coverage gap.'),
    }
    return out


# ---------------------------------------------------------------------------------
# answer-leakage proxies, calibrated against the adjudicated W4 disclosure labels
# ---------------------------------------------------------------------------------

_EDIT_VERBS = re.compile(
    r'\b(replac\w*|substitut\w*|introduc\w*|install\w*|append\w*|append|remov\w*|delet\w*|'
    r'swap\w*|exchang\w*|convert\w*|homologat\w*|cycliz\w*|cyclis\w*|truncat\w*|'
    r'bioisoster\w*|isoster\w*|methylat\w*|fluorinat\w*|chlorinat\w*|acylat\w*|'
    r'alkylat\w*|amidat\w*|esterif\w*)\b', re.I)
_GROUP_WORDS = re.compile(
    r'\b(methyl|ethyl|propyl|butyl|phenyl|benzyl|pyridyl|pyridine|piperazine|piperidine|'
    r'morpholine|amide|ester|ether|ketone|nitrile|sulfonamide|sulfone|tetrazole|urea|'
    r'carbamate|hydroxyl|amine|amino|halogen|fluorine|fluoro|chloro|bromo|trifluoromethyl|'
    r'cyclopropyl|azetidine|oxetane|triazole|imidazole|thiophene|furan|indole|acrylamide|'
    r'warhead|nitro|carboxyl|aldehyde)\b', re.I)
_RESULT_WORDS = re.compile(
    r'\b(more potent|less potent|improved|increased|decreased|reduced|enhanced|abolished|'
    r'loss of activity|most potent|inactive|no activity|better|worse|superior|'
    r'[0-9]+(?:\.[0-9]+)?\s*(?:n|μ|µ|m)m\b|[0-9]+(?:\.[0-9]+)?-fold)\b', re.I)
_LABEL_TOKEN = re.compile(r'^[0-9]{1,3}[a-zA-Z]{0,3}$')


def _label_revealed(label: str, txt: str) -> bool:
    """Is a compound label named in this text as a standalone token?

    A bare number is NOT treated as a label hit: '4' occurs in 'position 4' and in
    'IC50 of 4 nM', and treating every digit as a compound reference would mark most of
    the corpus product-revealing. Only labels carrying at least one letter ('8e', '12k')
    are matched, plus explicitly introduced bare labels ('compound 7').
    """
    if not label or not txt:
        return False
    lab = label.strip()
    if not _LABEL_TOKEN.match(lab):
        return False
    if any(ch.isalpha() for ch in lab):
        return re.search(r'(?<![A-Za-z0-9])%s(?![A-Za-z0-9])' % re.escape(lab), txt) is not None
    return re.search(r'\bcompounds?\s+%s(?![A-Za-z0-9])' % re.escape(lab), txt,
                     re.I) is not None


def disclosure_proxy(objective: str, hypothesis: str, strategy: str,
                     after_label: str, product_smiles: str,
                     before_label: str = '') -> Dict[str, bool]:
    """Mechanical disclosure flags over the fields that WILL be serialised into a prompt.

    THIS IS A PROXY, NOT AN ADJUDICATION. ``calibrate_disclosure_proxy`` measures it
    against the W4 panels' own ``disclosure`` labels and reports sensitivity and
    specificity; nothing downstream treats a proxy hit as a finding of fact.

    A PARENT-ONLY GROUP OR A RESIDUE MENTION IS NOT ANSWER LEAKAGE: the parent is given
    in the prompt, so naming its substituents or a binding-site residue discloses
    nothing the model was not handed.
    """
    txt = ' \n '.join(x for x in (objective, hypothesis, strategy) if x)
    prod = (product_smiles or '').strip()
    product_revealing = bool(
        (prod and len(prod) >= 8 and prod in txt) or _label_revealed(after_label, txt))
    # the PARENT's own label is given to the model, so naming it is not leakage
    if product_revealing and before_label and not _label_revealed(after_label, txt) \
            and not (prod and prod in txt):
        product_revealing = False
    edit_revealing = bool(_EDIT_VERBS.search(txt) and _GROUP_WORDS.search(txt))
    result_revealing = bool(_RESULT_WORDS.search(txt))
    return {'product_revealing': product_revealing,
            'edit_revealing': edit_revealing,
            'result_revealing': result_revealing}


def calibrate_disclosure_proxy(ann: pd.DataFrame) -> dict:
    """Agreement of the mechanical proxy with the W4 panels' adjudicated labels.

    The panels rated 240 cases twice (partitions A and B).  Their ``disclosure`` column
    is a pipe-joined set over {edit_revealing, product_revealing, result_revealing,
    informative_open, too_vague}; some cells are a stringified dict with a note, which is
    parsed rather than dropped.  Both raters' labels are reported, and the union and
    intersection separately, because inter-rater agreement on this corpus's softer
    judgements has been as low as 62.5% and a single rater is not ground truth.
    """
    path = os.path.join(D5K, 'w4_readings.csv')
    if not os.path.exists(path):
        return {'available': False, 'reason': 'w4_readings.csv absent'}
    w4 = pd.read_csv(path)
    samp = {}
    for fn in ('w4_sample.json', 'w4_sample_supplement.json'):
        p = os.path.join(D5K, fn)
        if os.path.exists(p):
            blob = json.load(open(p))
            for c in (blob['cases'] if isinstance(blob, dict) else blob):
                samp[c['case_id']] = c

    def parse_disc(v) -> Set[str]:
        if not isinstance(v, str) or not v.strip():
            return set()
        s = v.strip()
        if s.startswith('{'):
            try:
                import ast
                return set(ast.literal_eval(s).get('values', []))
            except Exception:
                return set()
        return set(x.strip() for x in s.split('|') if x.strip())

    # map case -> our pair rows (both engines where the case covers both)
    by_pair = {}
    for engine in ENGINES:
        sub = ann[ann.engine == engine]
        by_pair[engine] = dict(zip(sub['pair_uid'], sub.index))

    rows = []
    for case, grp in w4.groupby('case_id'):
        fr = samp.get(case)
        if not fr:
            continue
        labels = {str(r['partition']): parse_disc(r.get('disclosure')) for _, r in grp.iterrows()}
        labels = {k: v for k, v in labels.items() if v}
        if not labels:
            continue
        idx = None
        for engine, keyname in (('gpt', 'pair_key' if fr.get('engine') == 'gpt' else 'gpt_pair_key'),
                                ('claude', 'pair_key' if fr.get('engine') == 'claude'
                                 else 'claude_pair_key')):
            k = fr.get(keyname)
            if k and k in by_pair[engine]:
                idx = by_pair[engine][k]
                break
        if idx is None:
            continue
        r = ann.loc[idx]
        prompt_text = ' \n '.join([r['objective'], r['hypothesis'], r['strategy']])
        cq = r.get('change_quote', '') or ''
        prod = (r['product_smiles'] or '').strip()
        rows.append({'case_id': case,
                     'rater_union': sorted(set().union(*labels.values())),
                     'rater_intersection': sorted(set.intersection(*labels.values())),
                     'n_raters': len(labels),
                     'proxy_product': bool(r['proxy_product_revealing']),
                     'proxy_edit': bool(r['proxy_edit_revealing']),
                     'proxy_result': bool(r['proxy_result_revealing']),
                     # WHERE the disclosure actually sits: prompt fields vs evidence field
                     'product_named_in_prompt_fields': bool(
                         _label_revealed(r['after_label'], prompt_text) or
                         (prod and len(prod) >= 8 and prod in prompt_text)),
                     'product_named_in_change_quote': bool(
                         _label_revealed(r['after_label'], cq) or
                         (prod and len(prod) >= 8 and prod in cq)),
                     'has_change_quote': bool(cq)})
    if not rows:
        return {'available': False,
                'reason': 'no W4 case resolved onto an annotated pair row',
                'positive_control': 'FAILED -- investigate before trusting the proxy'}
    df = pd.DataFrame(rows)
    out = {'available': True, 'n_cases_matched': int(len(df)),
           'note': ('Agreement of a LEXICAL PROXY with a BLINDED PANEL label. Neither is '
                    'ground truth for the other; the panels disagreed with each other on '
                    'softer judgements in earlier rounds, so union and intersection are '
                    'reported separately and no single number is quoted as accuracy.'),
           'THE_PANEL_RATED_A_DIFFERENT_OBJECT': (
               'MEASURED, not argued: of the W4 cases the panels labelled '
               'product_revealing, NONE name the product in the fields that enter a '
               'prompt (objective / hypothesis / strategy), while roughly half name it '
               'in change_quote -- a field the contract already keeps out of every '
               'prompt. The panels rated the extraction RECORD; this proxy rates the '
               'model INPUT. Low sensitivity against the panel label is therefore the '
               'expected result and is NOT evidence that prompts leak. See '
               'field_localisation below.')}
    pr = df['rater_union'].apply(lambda s: 'product_revealing' in s)
    out['field_localisation'] = {
        'n_cases': int(len(df)),
        'panel_product_revealing': int(pr.sum()),
        'of_those_product_named_in_PROMPT_fields':
            int(df.loc[pr, 'product_named_in_prompt_fields'].sum()),
        'of_those_product_named_in_change_quote':
            int(df.loc[pr, 'product_named_in_change_quote'].sum()),
        'cases_with_a_change_quote': int(df['has_change_quote'].sum()),
        'conclusion': ('the disclosure the panels saw is localised in change_quote and '
                       'the other evidence fields, which FORBIDDEN_IN_PROMPT already '
                       'excludes; it is not in the objective'),
    }
    for lab, col in (('edit_revealing', 'proxy_edit'),
                     ('product_revealing', 'proxy_product'),
                     ('result_revealing', 'proxy_result')):
        for agg in ('rater_union', 'rater_intersection'):
            truth = df[agg].apply(lambda s: lab in s)
            pred = df[col]
            tp = int((truth & pred).sum()); fp = int((~truth & pred).sum())
            fn_ = int((truth & ~pred).sum()); tn = int((~truth & ~pred).sum())
            out['%s__%s' % (lab, agg)] = {
                'tp': tp, 'fp': fp, 'fn': fn_, 'tn': tn,
                'sensitivity': round(tp / (tp + fn_), 4) if (tp + fn_) else None,
                'specificity': round(tn / (tn + fp), 4) if (tn + fp) else None,
                'panel_positive_rate': round(float(truth.mean()), 4),
                'proxy_positive_rate': round(float(pred.mean()), 4)}
    return out


# ---------------------------------------------------------------------------------
# annotation: one row per headline pair row, every derived column, every exclusion
# ---------------------------------------------------------------------------------

def annotate(corpus: Corpus, quarantine: Optional[dict] = None, *,
             verbose: bool = True) -> pd.DataFrame:
    """Headline pair rows with every derived column needed by the populations.

    Episode fields reach a pair row by MAP (``episode_uid`` proved unique).  Outcome
    information reaches it only as an AGGREGATE computed per pair_uid and assigned back;
    outcomes are never merged, because that would multiply training rows -- the error
    the handoff names explicitly.
    """
    q = quarantine if quarantine is not None else load_quarantine(corpus)
    hp = corpus.headline_pairs().reset_index(drop=True)
    comp = attach_components(corpus, hp).reset_index(drop=True)

    a = pd.DataFrame(index=hp.index)
    for c in ('engine', 'paper_id', 'reading_uid', 'episode_uid', 'pair_uid', 'pair_index',
              'before_label', 'after_label'):
        a[c] = hp[c].astype('string').fillna('') if c in hp.columns else ''
    a['parent_smiles'] = text(hp, 'parent_smiles')
    a['product_smiles'] = text(hp, 'product_smiles')
    # Evidence field, carried for DIAGNOSTICS ONLY (disclosure localisation). It is in
    # FORBIDDEN_IN_PROMPT and never serialised into a prompt or into manifest.csv.
    a['change_quote'] = text(hp, 'change_quote')
    a['objective'] = comp['objective']
    a['hypothesis'] = comp['hypothesis']
    a['strategy'] = comp['strategy']
    for c in ('has_objective', 'has_hypothesis_text', 'has_strategy', 'has_mechanism',
              'has_constraints', 'has_hypothesis_assoc', 'has_objective_quote',
              'has_hypothesis_quote', 'has_strategy_quote', 'intent_class',
              'hypothesis_role', 'decision_type', 'n_constraints'):
        a[c] = comp[c]

    # --- typed flags, per engine, through flag() ---------------------------------
    for c in ('use_structural', 'use_quantitative', 'use_design_reasoning',
              'structures_resolved', 'null_edit', 'has_no_outcome_record'):
        a[c] = 0
        for e in ENGINES:
            m = hp.engine == e
            a.loc[m, c] = flag(hp[m], c, engine=e, verbose=False).values
    # three-state, preserved as such
    a['unit_self_contradiction'] = pd.array([pd.NA] * len(hp), dtype='Int64')
    for e in ENGINES:
        m = hp.engine == e
        a.loc[m, 'unit_self_contradiction'] = flag(
            hp[m], 'unit_self_contradiction', engine=e, allow_missing=True,
            three_state=True, verbose=False).values
    # THE THREE-STATE FLAG IS BUILT FROM A FILLED INTEGER, NOT FROM A NULLABLE COMPARISON.
    # `a['unit_self_contradiction'] == 1` on an Int64 column containing pd.NA raises
    # "boolean value of NA is ambiguous" inside np.where -- the same NA-comparison trap
    # that silently dropped 2,694 rows elsewhere in this project, here failing loudly
    # because the comparison is consumed by numpy rather than by a boolean mask.
    _usc = a['unit_self_contradiction'].fillna(-1).astype('int64')
    # FOUR states, not three.  An earlier version of this line labelled 83,959 rows
    # 'never_ran', conflating two different things: the GPT arm has NO
    # unit_self_contradiction COLUMN (an absent detector, a coverage gap), while the
    # Claude arm has 361 rows where the detector exists and did not run.  Reporting one
    # number for both repeats reviewer item 1's own mistake at a smaller scale.
    _has_detector = a['engine'] == 'claude'
    a['unit_contradiction_state'] = np.select(
        [~_has_detector.values, _usc.values == -1, _usc.values == 1],
        ['absent_detector', 'never_ran', 'fired'], default='did_not_fire')

    # --- evidence/enum views -----------------------------------------------------
    for c in ('relationship_type', 'pair_basis', 'parent_basis', 'direction_basis',
              'pair_source', 'duplicate_status', 'dedup_basis', 'parent_resolution',
              'product_resolution', 'pair_identity'):
        a[c] = text(hp, c)
    amb = text(hp, 'ambiguous').str.lower()
    a['ambiguous'] = amb.isin(('true', '1', '1.0'))
    a['ambiguous_recorded'] = amb.ne('')
    bi = text(hp, 'before_inferred').str.lower()
    a['before_inferred'] = bi.isin(('true', '1', '1.0'))
    a['has_alternative_reading'] = present(hp, 'alternative')

    # --- outcome AGGREGATES, computed per pair and assigned (never merged) --------
    a['n_outcomes'] = 0
    a['n_outcomes_numeric_kind'] = 0
    a['outcome_directions'] = ''
    a['objective_met_states'] = ''
    a['has_author_stated_outcome'] = False
    a['has_objective_met_basis'] = False
    for e in ENGINES:
        m = hp.engine == e
        if not m.any():
            continue
        oc = corpus.t(e, 'outcomes')
        oc = oc[oc['pair_uid'].astype('string').isin(set(a.loc[m, 'pair_uid']))]
        key = oc['pair_uid'].astype('string')
        g = oc.assign(_k=key).groupby('_k')
        n = g.size()
        kind = text(oc, 'outcome_kind', engine=e)
        nk = oc.assign(_k=key, _n=(kind == 'numerical_comparison').astype(int)) \
               .groupby('_k')['_n'].sum()
        dirs = oc.assign(_k=key, _d=text(oc, 'observed_direction', engine=e)) \
                 .groupby('_k')['_d'].apply(lambda s: '|'.join(sorted(set(x for x in s if x))))
        met = oc.assign(_k=key, _m=text(oc, 'objective_met', engine=e)) \
                .groupby('_k')['_m'].apply(
                    lambda s: '|'.join(sorted(set(x if x else 'missing' for x in s))))
        omb = text(oc, 'objective_met_basis', engine=e)
        as_pairs = set(key[omb == 'author_stated'])
        omb_pairs = set(key[omb != ''])
        pu = a.loc[m, 'pair_uid']
        a.loc[m, 'n_outcomes'] = pu.map(n).fillna(0).astype('int64').values
        a.loc[m, 'n_outcomes_numeric_kind'] = pu.map(nk).fillna(0).astype('int64').values
        a.loc[m, 'outcome_directions'] = pu.map(dirs).fillna('').values
        a.loc[m, 'objective_met_states'] = pu.map(met).fillna('missing').values
        a.loc[m, 'has_author_stated_outcome'] = pu.isin(as_pairs).values
        a.loc[m, 'has_objective_met_basis'] = pu.isin(omb_pairs).values
        must(len(as_pairs) > 0,
             'positive control failed: no %s pair carries an author_stated outcome, but '
             'the corpus is known to carry the class (the broken-match signature)' % e)

    # --- disclosure proxies ------------------------------------------------------
    disc = [disclosure_proxy(o, h, s, al, ps, bl) for o, h, s, al, ps, bl in zip(
        a['objective'], a['hypothesis'], a['strategy'], a['after_label'],
        a['product_smiles'], a['before_label'])]
    a['proxy_product_revealing'] = [d['product_revealing'] for d in disc]
    a['proxy_edit_revealing'] = [d['edit_revealing'] for d in disc]
    a['proxy_result_revealing'] = [d['result_revealing'] for d in disc]

    # --- quarantine --------------------------------------------------------------
    qp = q['quarantined_pair_uids']
    qpapers = set(q['quarantined_papers_both_engines'])
    a['quarantined'] = False
    for e in ENGINES:
        m = a.engine == e
        a.loc[m, 'quarantined'] = a.loc[m, 'pair_uid'].isin(set(qp.get(e, ()))).values
    a['quarantined'] = a['quarantined'] | a['paper_id'].isin(qpapers)

    # --- recoverable-but-not-reconstructed ---------------------------------------
    # An H that is absent but whose episode carries a hypothesis QUOTE is a RECOVERABLE
    # case. It is logged and left out of supervision; reconstructing H from a quote in
    # another field is forbidden and is not done here.
    a['recoverable_hypothesis'] = (~a['has_hypothesis_text']) & a['has_hypothesis_quote']
    a['recoverable_strategy'] = (~a['has_strategy']) & a['has_strategy_quote']

    if verbose:
        print('\n=== annotated %d headline pair rows ===' % len(a))
        for c in ('relationship_type', 'direction_basis', 'parent_basis', 'intent_class',
                  'unit_contradiction_state'):
            print('   %-26s %s' % (c, dict(list(
                a[c].value_counts(dropna=False).items())[:7])))
    return a


def shared_core_report(ann: pd.DataFrame, mask: pd.Series, *,
                       sample: int = 0, seed: int = 20261222) -> dict:
    """How often is a "matched pair" actually matched?

    FOUND BY HAND, NOT BY A PREDICATE. Inspection slot ``gpt_missing_strategy`` returned
    doc_109660, inside PROXY_FILTERED, whose parent and product share no common core:
    ``COc1cc(N2CCCC2)c(OC)cc1/C=C1/NC(=O)NC1=O`` against
    ``CC(=O)c1cc2c(cc1NC(=O)CCC(=O)O)OCO2``. Its objective is "Find similar compounds to
    help understand structure-activity relationships" and its hypothesis is the generic
    similar-property principle -- a similarity-search episode recorded as a directed
    design pair. ``relationship_type`` is ``sar_comparison``, ``parent_basis`` is
    ``stated_series_parent`` and ``direction_basis`` is ``explicit_design_progression``,
    so NOTHING in the extraction's own evidence columns marks it.

    This measures the rate rather than fixing it. No row is removed on the strength of a
    similarity number: the corpus's own established gate for literature SAR pairs is
    Tanimoto plus a potency delta, and a scaffold hop is a legitimate design move. The
    report exists so a consumer can apply a gate knowingly.
    """
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdFingerprintGenerator
        from rdkit.Chem.Scaffolds import MurckoScaffold
        RDLogger.DisableLog('rdApp.*')
    except Exception as exc:                                     # pragma: no cover
        return {'available': False, 'reason': '%s: %s' % (type(exc).__name__, exc)}
    sub = ann[mask]
    if sample and len(sub) > sample:
        sub = sub.loc[sorted(sub.index, key=lambda i: _stable_rank(
            [sub.at[i, 'pair_uid']], 'core|%d' % seed)[0])[:sample]]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    tani, same_scaffold, unparseable = [], 0, 0
    for a_s, b_s in zip(sub['parent_smiles'], sub['product_smiles']):
        ma, mb = Chem.MolFromSmiles(a_s), Chem.MolFromSmiles(b_s)
        if ma is None or mb is None:
            unparseable += 1
            continue
        from rdkit import DataStructs
        tani.append(DataStructs.TanimotoSimilarity(gen.GetFingerprint(ma),
                                                  gen.GetFingerprint(mb)))
        try:
            same_scaffold += int(
                MurckoScaffold.MurckoScaffoldSmiles(mol=ma) ==
                MurckoScaffold.MurckoScaffoldSmiles(mol=mb))
        except Exception:
            pass
    if not tani:
        return {'available': False, 'reason': 'no parseable pair in the population'}
    t = np.array(tani)
    return {
        'available': True, 'n_pairs_measured': int(len(t)),
        'n_unparseable': int(unparseable),
        'tanimoto_morgan_r2_2048': {
            'p05': round(float(np.percentile(t, 5)), 4),
            'p25': round(float(np.percentile(t, 25)), 4),
            'median': round(float(np.median(t)), 4),
            'p75': round(float(np.percentile(t, 75)), 4),
            'mean': round(float(t.mean()), 4)},
        'fraction_below_0.40': round(float((t < 0.40).mean()), 4),
        'fraction_below_0.50': round(float((t < 0.50).mean()), 4),
        'n_below_0.40': int((t < 0.40).sum()),
        'fraction_sharing_a_murcko_scaffold': round(same_scaffold / len(t), 4),
        'interpretation': (
            'A low Tanimoto is NOT by itself an error: a scaffold hop is a real design '
            'move and this corpus records them. The number is reported because nothing '
            'in the extraction flags a similarity-search episode recorded as a directed '
            'pair, and a consumer that wants a matched-pair gate must add one '
            'deliberately. No row was removed on this measurement.'),
        'provenance': 'found by hand inspection, not by any predicate in this package',
    }


# ---------------------------------------------------------------------------------
# the two nested populations
# ---------------------------------------------------------------------------------

@dataclass
class Populations:
    broad: pd.Series
    proxy_filtered: pd.Series
    audited: pd.Series
    status: pd.Series            # filtered_in | filtered_out | unknown
    exclusions: Dict[str, int]
    report: dict = field(default_factory=dict)


def build_populations(ann: pd.DataFrame, *, verbose: bool = True) -> Populations:
    """BROAD, PROXY_FILTERED and AUDITED, with a counted reason for every exclusion.

    Every predicate prints the raw ``value_counts`` of the column it reads before it
    filters, and each exclusion reason is recorded with its own count. The reasons are
    NON-EXCLUSIVE by construction: a row can fail several, and they are reported both
    as first-failure (which partitions) and as any-failure (which does not).
    """
    n = len(ann)
    reasons: Dict[str, pd.Series] = {}

    def add(name, mask, note=''):
        reasons[name] = mask.fillna(False) if hasattr(mask, 'fillna') else mask
        if verbose:
            print('   [excl] %-42s %7d  %s' % (name, int(reasons[name].sum()), note))

    if verbose:
        print('\n=== BROAD: "Broad attempted designs" ===')
        print('   source distributions before any filter:')
        for c in ('relationship_type', 'direction_basis', 'ambiguous'):
            print('     %-22s %s' % (c, dict(list(
                ann[c].value_counts(dropna=False).items())[:7])))

    add('structure_unresolved_or_null_edit', ann['use_structural'] == 0,
        'structures_resolved==0 or null_edit==1')
    add('non_design_relationship', ann['relationship_type'].isin(NON_DESIGN_RELATIONSHIPS),
        'pure synthesis/representation link')
    add('direction_unsupported', ann['direction_basis'] == 'unknown',
        'direction_basis == unknown')
    add('unresolved_comparison', ann['ambiguous'],
        'the extraction itself records the comparison as ambiguous')
    add('identity_defect_quarantine', ann['quarantined'],
        'confirmed identity/structural mapping defect (both engines)')
    add('no_parent_structure', ann['parent_smiles'].eq(''))
    add('no_product_structure', ann['product_smiles'].eq(''))
    add('parent_equals_product', ann['parent_smiles'].eq(ann['product_smiles']) &
        ann['parent_smiles'].ne(''))
    add('names_a_held_out_programme',
        pd.Series([names_a_held_out_programme(o, h, st) for o, h, st in
                   zip(ann['objective'], ann['hypothesis'], ann['strategy'])],
                  index=ann.index),
        'a prompt field names FGFR4/ZAP70; see names_a_held_out_programme() -- this is '
        'a PROMPT-TEXT guard, separate from and additional to the molecular closure')

    broad_excl = ['structure_unresolved_or_null_edit', 'non_design_relationship',
                  'direction_unsupported', 'unresolved_comparison',
                  'identity_defect_quarantine', 'no_parent_structure',
                  'no_product_structure', 'parent_equals_product',
                  'names_a_held_out_programme']
    broad = pd.Series(True, index=ann.index)
    for r in broad_excl:
        broad &= ~reasons[r]

    if verbose:
        print('   BROAD = %d of %d (%.1f%%)' % (broad.sum(), n, 100 * broad.mean()))
        print('\n=== PROXY_FILTERED: "Evidence-filtered attempts" ===')

    add('no_hypothesis_association', ~ann['has_hypothesis_assoc'],
        'no explicit pair_hypotheses link -- the rationale would be INHERITED')
    add('no_objective', ~ann['has_objective'])
    add('no_hypothesis_text', ~ann['has_hypothesis_text'],
        'absent annotation, NOT a negative')
    add('known_retrospective_explanation',
        ann['hypothesis_role'] == 'post_hoc_explanation',
        'the extraction itself records a post-hoc explanation')
    add('unsupported_parent', ann['parent_basis'].isin(UNSUPPORTED_PARENT_BASIS) |
        ann['before_inferred'],
        'parent_basis unknown/inferred, or before_inferred')
    add('answer_leakage_product_revealed', ann['proxy_product_revealing'],
        'PROXY: the objective/plan names the product label or structure')

    unresolved = (ann['intent_class'] != 'author_stated_intent') & \
                 (ann['intent_class'] != '')
    add('intent_not_author_stated', unresolved,
        'author_interpretation or unclear -> UNKNOWN, not refuted')
    add('intent_class_missing', ann['intent_class'].eq(''))

    pf_excl = broad_excl + ['no_hypothesis_association', 'no_objective',
                            'no_hypothesis_text', 'known_retrospective_explanation',
                            'unsupported_parent', 'answer_leakage_product_revealed']
    pf_core = pd.Series(True, index=ann.index)
    for r in pf_excl:
        pf_core &= ~reasons[r]
    proxy_filtered = pf_core & (ann['intent_class'] == 'author_stated_intent')
    status = pd.Series('filtered_out', index=ann.index, dtype='object')
    status[pf_core & ~proxy_filtered] = 'unknown'
    status[proxy_filtered] = 'filtered_in'

    # series intent: allowed, and TAGGED.  It is not a claim that every modification has
    # its own pair-specific hypothesis -- the opposite: v7 measured 77.4% series vs 11.0%
    # pair-specific reasoning in this literature.
    series_intent = ann['pair_basis'] == 'stated_series'

    if verbose:
        print('   PROXY_FILTERED = %d (filtered_in) | unknown %d | filtered_out %d'
              % ((status == 'filtered_in').sum(), (status == 'unknown').sum(),
                 (status == 'filtered_out').sum()))

    # --- AUDITED: the adjudicated subset -----------------------------------------
    audited, audit_report = _audited_mask(ann)
    audited = audited & proxy_filtered
    if verbose:
        print('\n=== AUDITED (adjudicated by the two blinded W4 panels) ===')
        print('   AUDITED = %d rows; %s' % (audited.sum(), audit_report.get('note', '')))

    first_fail = pd.Series('', index=ann.index, dtype='object')
    for r in pf_excl:
        m = reasons[r] & first_fail.eq('')
        first_fail[m] = r

    rep = {
        'n_headline_rows': int(n),
        'BROAD': {'n': int(broad.sum()), 'fraction': round(float(broad.mean()), 6),
                  'predicates': broad_excl},
        'PROXY_FILTERED': {
            'n': int(proxy_filtered.sum()),
            'n_unknown': int((status == 'unknown').sum()),
            'n_filtered_out': int((status == 'filtered_out').sum()),
            'predicates': pf_excl + ['intent_class == author_stated_intent'],
            'naming': ('PROXY_FILTERED, not VALIDATED. Every predicate is a mechanical '
                       'proxy read off the extraction\'s own evidence columns. A quote '
                       'match is not scientific validation.')},
        'AUDITED': dict(audit_report, n=int(audited.sum())),
        'series_intent_tagged': int((series_intent & proxy_filtered).sum()),
        'exclusions_any_failure': {r: int(reasons[r].sum()) for r in reasons},
        'exclusions_first_failure': {k: int(v) for k, v in
                                     first_fail[first_fail.ne('')].value_counts().items()},
        'exclusions_note': ('any_failure is NON-EXCLUSIVE and does not sum to the removed '
                            'total; first_failure partitions the removed rows in the '
                            'predicate order listed.'),
        'by_engine': {e: {'rows': int((ann.engine == e).sum()),
                          'broad': int((broad & (ann.engine == e)).sum()),
                          'proxy_filtered': int((proxy_filtered & (ann.engine == e)).sum()),
                          'audited': int((audited & (ann.engine == e)).sum())}
                      for e in ENGINES},
        'edit_revealing_kept_separate': {
            'proxy_edit_revealing_in_proxy_filtered':
                int((ann['proxy_edit_revealing'] & proxy_filtered).sum()),
            'policy': ('edit-revealing objectives are FLAGGED and their results are '
                       'reported separately; they are not removed, because a strategy '
                       'may legitimately state an edit for a GENERATED H/S.')},
        'outcome_policy': {
            'objective_met_states_present': {
                k: int(v) for k, v in
                ann.loc[proxy_filtered, 'objective_met_states'].value_counts().head(8).items()},
            'policy': ('G and O are separate. Negative, neutral, unknown and missing '
                       'outcomes are all retained; none is translated into success, and '
                       'no quantitative endpoint is required for design imitation.')},
    }
    return Populations(broad=broad, proxy_filtered=proxy_filtered, audited=audited,
                       status=status, exclusions={r: int(reasons[r].sum()) for r in reasons},
                       report=rep)


def _audited_mask(ann: pd.DataFrame) -> Tuple[pd.Series, dict]:
    """Pairs the W4 panels actually read, cleared by BOTH raters on identity, comparator
    validity and prospectivity.

    Only cases where both partitions (A and B) filed a verdict count.  A single rater is
    not an adjudication on this corpus: chem_soundness agreed exactly only 62.5% of the
    time between two raters in an earlier round.
    """
    path = os.path.join(D5K, 'w4_readings.csv')
    mask = pd.Series(False, index=ann.index)
    if not os.path.exists(path):
        return mask, {'available': False, 'reason': 'w4_readings.csv absent'}
    w4 = pd.read_csv(path)
    samp = {}
    for fn in ('w4_sample.json', 'w4_sample_supplement.json'):
        p = os.path.join(D5K, fn)
        if os.path.exists(p):
            blob = json.load(open(p))
            for c in (blob['cases'] if isinstance(blob, dict) else blob):
                samp[c['case_id']] = c
    by_pair = {e: dict(zip(ann[ann.engine == e]['pair_uid'],
                           ann[ann.engine == e].index)) for e in ENGINES}
    clean, dirty, unmatched, single = 0, 0, 0, 0
    for case, grp in w4.groupby('case_id'):
        fr = samp.get(case)
        if not fr:
            unmatched += 1
            continue
        rated = grp[grp['molecular_identity'].notna()]
        if rated['partition'].nunique() < 2:
            single += 1
            continue
        ok = bool(
            (rated['molecular_identity'] == 'both_correct').all() and
            rated['parent_comparator_validity'].isin(
                ('valid_sar_comparator', 'valid_synthetic_parent')).all() and
            rated['prospective_vs_retrospective'].isin(
                ('prospective_design_rationale', 'mixed')).all() and
            ~rated['disclosure'].astype(str).str.contains('product_revealing', na=False).any())
        idx = None
        for engine, keyname in (('gpt', 'pair_key' if fr.get('engine') == 'gpt' else 'gpt_pair_key'),
                                ('claude', 'pair_key' if fr.get('engine') == 'claude'
                                 else 'claude_pair_key')):
            k = fr.get(keyname)
            if k and k in by_pair[engine]:
                idx = by_pair[engine][k]
                break
        if idx is None:
            unmatched += 1
            continue
        if ok:
            mask[idx] = True
            clean += 1
        else:
            dirty += 1
    return mask, {
        'available': True, 'n_cases_cleared_by_both_raters': clean,
        'n_cases_with_a_defect': dirty,
        'n_cases_not_resolvable_onto_a_headline_pair_row': unmatched,
        'n_cases_with_only_one_rater': single,
        'criteria': ('both raters: molecular_identity == both_correct, '
                     'parent_comparator_validity valid, prospective_vs_retrospective in '
                     '(prospective_design_rationale, mixed), and no product_revealing '
                     'disclosure'),
        'note': ('this is an ADJUDICATED panel, hence tiny; it is the only view in this '
                 'package backed by human reading, and it is not a validated scalable rule'),
    }


# ---------------------------------------------------------------------------------
# records
# ---------------------------------------------------------------------------------

def restrict(pops: Populations, index) -> Populations:
    """Re-index a Populations onto a SUBSET of the annotated frame.

    ``build_splits`` removes the held-out programme rows, so the masks built over the
    full annotation no longer align with it. ``mask & ann['col'].ne('')`` across two
    different indexes silently reindexes to their UNION and introduces NA -- pandas warns
    and will change behaviour, but the result is already wrong. Every consumer of a mask
    after the exclusion step goes through here.
    """
    idx = pd.Index(index)
    missing = idx.difference(pops.broad.index)
    must(len(missing) == 0,
         'restrict() was given %d rows absent from the population masks' % len(missing))
    return Populations(broad=pops.broad.loc[idx], proxy_filtered=pops.proxy_filtered.loc[idx],
                       audited=pops.audited.loc[idx], status=pops.status.loc[idx],
                       exclusions=dict(pops.exclusions), report=dict(pops.report))


def to_records(ann: pd.DataFrame, mask: pd.Series, *,
               historical_assignment=None, unaudited_reason=None):
    """Build ``tasks.Record`` objects.  Provenance travels in ``meta``, never in a prompt.

    THE HISTORICAL-ASSIGNMENT DECISION IS REQUIRED, NEVER DEFAULTED. Pass either
    `historical_assignment=<path>` -- the HISTORICAL artifact, verified BY HASH, not the
    in-tree SPLIT_ASSIGNMENT.json, which is the re-run file -- or `unaudited_reason=<str>`
    stating why this population is not being audited. Omitting both RAISES.

    WHY A DEFAULT IS NOT ACCEPTABLE HERE. On 2026-12-27 the expanded 9,271-row panel was found
    to contain 132 historical TEST publications, 36 of them the blind chemist panel's own
    adjudication evidence, and two expanded arms consumed them -- M3-R's selected checkpoint
    drew 23 of those 36. The panel had been built and verified under the assignment that was
    live at the time. A default of "not audited" would make that the silent case again, and
    this project has already recorded a default silently selecting a regime
    (GATE_PANEL_MAX_QUERIES) and a clean property surviving only as a side effect of a cap.

    The audit reads PUBLICATION IDS only: no example, no outcome, no test text.
    """
    from ..tasks import Record
    if historical_assignment is None and not unaudited_reason:
        raise ValueError(
            'to_records() requires an explicit historical-assignment decision: pass '
            'historical_assignment=<path to the HISTORICAL artifact, verified by hash> or '
            'unaudited_reason=<why this population is not audited>. Neither was given, and a '
            'default of "unaudited" is how a contaminated panel gets built twice.')
    if historical_assignment is not None:
        from sarsmith_eval.splits.historical_assignment import load_historical, assert_clean
        hist = load_historical(historical_assignment)      # BY HASH, not by path
        assert_clean(sorted({str(x) for x in ann[mask]['paper_id']}), hist,
                     label='panels.to_records population')
    out = []
    sub = ann[mask]
    for _, r in sub.iterrows():
        out.append(Record(
            parent_smiles=r['parent_smiles'] or None,
            objective=r['objective'] or None,
            hypothesis=r['hypothesis'] or None,
            strategy=r['strategy'] or None,
            product=r['product_smiles'] or None,
            paper_id=r['paper_id'] or None,
            episode_uid=r['episode_uid'] or None,
            pair_uid=r['pair_uid'] or None,
            engine=r['engine'] or None,
            meta={'proxy_edit_revealing': bool(r['proxy_edit_revealing']),
                  'proxy_result_revealing': bool(r['proxy_result_revealing']),
                  'series_intent': r['pair_basis'] == 'stated_series',
                  'unit_contradiction_state': r['unit_contradiction_state'],
                  'use_quantitative': int(r['use_quantitative']),
                  'objective_met_states': r['objective_met_states'],
                  'n_outcomes': int(r['n_outcomes'])}))
    return out


def _spans(hay: str, needle: str):
    out, i = [], hay.find(needle)
    while i != -1:
        out.append((i, i + len(needle)))
        i = hay.find(needle, i + 1)
    return out


def _locate(body: str, product: str, parent: Optional[str]):
    """Split occurrences of the product in a prompt into inside-the-parent and outside.

    Deliberately NOT ``body.replace(parent, '')``: when the parent is a SHORT string that
    also occurs inside the product, the blanket replace deletes the product's own
    characters and a genuine leak disappears. (Caught by a fixture: parent ``CCO``,
    product ``CCOCCO``, objective "Make CCOCCO" -- replacing every ``CCO`` leaves
    ``Make`` and the check passed something it must refuse.) Containment is tested on
    SPANS instead, so an occurrence counts as benign only when some single occurrence of
    the parent string encloses it.
    """
    if not product:
        return [], []
    par = _spans(body, parent) if parent else []
    inside, outside = [], []
    for a, b in _spans(body, product):
        (inside if any(pa <= a and b <= pb for pa, pb in par) else outside).append(a)
    return inside, outside


def assert_prompt_clean(records, tasks=('M1', 'M2', 'M3-R', 'M3-M'),
                        pocket_mode: str = 'none') -> dict:
    """Render every prompt and prove no forbidden value appears in it.

    Checks the ACTUAL rendered bytes, not the intent of the serializer: identifiers,
    quotes, the engine name, the product string and any outcome text must be absent.
    """
    from ..tasks import TASK_SPECS, render_prompt_body
    checked = 0
    substring_of_parent = 0
    for rec in records:
        for task in tasks:
            required, outputs = TASK_SPECS[task]
            if not all(rec.get_field(f) is not None for f in required):
                continue
            body = render_prompt_body(rec, task, pocket_mode)
            checked += 1
            for bad, what in ((rec.engine, 'engine'), (rec.paper_id, 'paper_id'),
                              (rec.pair_uid, 'pair_uid'), (rec.episode_uid, 'episode_uid')):
                if bad and str(bad) in body:
                    raise LoadError('%s leaked into a %s prompt: %r' % (what, task, bad))
            if 'product' in outputs and rec.product:
                # THE PARENT IS GIVEN TO THE MODEL BY DESIGN, so the product string being
                # a SUBSTRING of the parent string discloses nothing extra -- it is a
                # property of SMILES notation for a truncation pair (product 'CCc1...'
                # sits inside parent 'CCCc1...').  Measured on the real population: 53
                # of 32,676 M1 prompts contain the product string, ALL 53 of them inside
                # the parent SMILES and NONE in the objective text.  The product is
                # therefore searched for in the prompt with the parent token removed;
                # the substring cases are counted, not raised.
                inside, outside = _locate(body, rec.product, rec.parent_smiles)
                if outside:
                    raise LoadError(
                        'the product structure leaked into the %s prompt outside the '
                        'given parent, at offset %d: %r'
                        % (task, outside[0], rec.product[:60]))
                if inside:
                    substring_of_parent += 1
    return {'prompts_rendered_and_checked': checked,
            'product_is_substring_of_the_given_parent': substring_of_parent,
            'substring_note': ('counted, not treated as leakage: the parent is supplied '
                               'in the prompt, so a product string contained within it '
                               'reveals nothing the model was not handed'),
            'forbidden_fields': list(FORBIDDEN_IN_PROMPT)}


# ---------------------------------------------------------------------------------
# the matched core and the two tiny panels the training owner is blocked on
# ---------------------------------------------------------------------------------

def _stable_rank(values: Iterable[str], salt: str) -> List[float]:
    return [int(hashlib.sha256(('%s|%s' % (salt, v)).encode()).hexdigest()[:12], 16)
            for v in values]


def matched_core(ann: pd.DataFrame, mask: pd.Series, assignment: Dict[str, str], *,
                 n_episodes: int = 512, dev_episodes: int = 64,
                 seed: int = 20261222) -> dict:
    """An identical clean X/G/H/S/Y subset for M1, M2 and M3.

    NO QUANTITATIVE REQUIREMENT -- design imitation does not need a measured endpoint.
    Episodes are drawn deterministically by a stable hash of the episode id (so the same
    episodes are selected whatever the row order), from TRAIN-side papers only; the
    held-out dev examples come from papers in the VALIDATION partition, which are
    different publications by construction.
    """
    complete = mask & ann['parent_smiles'].ne('') & ann['objective'].ne('') & \
        ann['hypothesis'].ne('') & ann['strategy'].ne('') & ann['product_smiles'].ne('')
    sub = ann[complete].copy()
    sub['partition'] = sub['paper_id'].map(assignment).fillna('unassigned')
    train = sub[sub.partition == 'train']
    dev = sub[sub.partition == 'validation']

    def pick(frame, k, salt):
        eps = sorted(frame['episode_uid'].unique())
        order = sorted(eps, key=lambda e: _stable_rank([e], '%s|%d' % (salt, seed))[0])
        return set(order[:k])

    tr_eps = pick(train, n_episodes, 'matched-core-train')
    dv_eps = pick(dev, dev_episodes, 'matched-core-dev')
    tr = train[train.episode_uid.isin(tr_eps)]
    dv = dev[dev.episode_uid.isin(dv_eps)]
    must(len(set(tr.paper_id) & set(dv.paper_id)) == 0,
         'matched core train and dev share a publication')
    return {
        'train_rows': tr.index.tolist(), 'dev_rows': dv.index.tolist(),
        'report': {
            'definition': ('complete X/G/H/S/Y inside PROXY_FILTERED; identical records '
                           'for M1, M2, M3-R and M3-M. No quantitative requirement.'),
            'complete_records_available': int(complete.sum()),
            'train_episodes': len(tr_eps), 'train_rows': int(len(tr)),
            'train_papers': int(tr.paper_id.nunique()),
            'dev_episodes': len(dv_eps), 'dev_rows': int(len(dv)),
            'dev_papers': int(dv.paper_id.nunique()),
            'papers_shared_between_train_and_dev': 0,
            'by_engine_train': {e: int((tr.engine == e).sum()) for e in ENGINES},
            'by_engine_dev': {e: int((dv.engine == e).sum()) for e in ENGINES},
            'seed': seed,
        }}


def overfit_records(ann: pd.DataFrame, mask: pd.Series, assignment: Dict[str, str], *,
                    n: int = 12, max_smiles: int = 70, max_text: int = 200,
                    seed: int = 20261222) -> dict:
    """8-16 short, unambiguous, TRAINING-ONLY records for the real-weight overfit gate.

    Unambiguous means: exactly one distinct product for its (prompt, plan) group, so a
    greedy exact-product target is well defined and a miss is a learning failure rather
    than a one-to-many artefact. Short means a small token budget, so the gate is cheap
    and is not confounded by truncation.
    """
    complete = mask & ann['parent_smiles'].ne('') & ann['objective'].ne('') & \
        ann['hypothesis'].ne('') & ann['strategy'].ne('') & ann['product_smiles'].ne('')
    sub = ann[complete].copy()
    sub['partition'] = sub['paper_id'].map(assignment).fillna('unassigned')
    sub = sub[sub.partition == 'train']
    sub = sub[(sub.parent_smiles.str.len() <= max_smiles) &
              (sub.product_smiles.str.len() <= max_smiles) &
              (sub.objective.str.len() <= max_text) &
              (sub.hypothesis.str.len() <= max_text) &
              (sub.strategy.str.len() <= max_text) &
              (~sub.proxy_product_revealing)]
    # one distinct product per (parent, objective, hypothesis, strategy) group
    gkey = (sub.parent_smiles + '\x1f' + sub.objective + '\x1f' + sub.hypothesis +
            '\x1f' + sub.strategy)
    nprod = gkey.map(sub.assign(_k=gkey).groupby('_k')['product_smiles'].nunique())
    sub = sub[nprod == 1]
    sub = sub.drop_duplicates(subset=['parent_smiles', 'objective', 'hypothesis',
                                      'strategy', 'product_smiles'])
    sub = sub.loc[sorted(sub.index, key=lambda i: _stable_rank(
        [sub.at[i, 'pair_uid']], 'overfit|%d' % seed)[0])]
    sub = sub.drop_duplicates(subset=['paper_id']).head(n)
    must(len(sub) >= 8, 'only %d overfit records qualify; the gate needs 8-16' % len(sub))
    return {'rows': sub.index.tolist(),
            'report': {'n': int(len(sub)), 'papers': int(sub.paper_id.nunique()),
                       'partition': 'train (training-only, never scored as dev)',
                       'criteria': ('complete X/G/H/S/Y, one distinct product per plan '
                                    'group, SMILES <= %d chars, text fields <= %d chars, '
                                    'no proxy product disclosure, one record per paper'
                                    % (max_smiles, max_text)),
                       'max_parent_len': int(sub.parent_smiles.str.len().max()),
                       'max_product_len': int(sub.product_smiles.str.len().max()),
                       'by_engine': {e: int((sub.engine == e).sum()) for e in ENGINES}}}


# ---------------------------------------------------------------------------------
# connectivity eligibility (reviewer finding, 2026-12-25)
# ---------------------------------------------------------------------------------

#: A disconnected record is one of two different facts and they must never be pooled:
#: a published SALT form (the molecule plus a counterion -- correct extraction of a
#: correct paper) or MULTIPLE SUBSTANTIVE FRAGMENTS (very likely an extraction defect).
#: Whichever is larger would hide behind the other if they shared a counter.
DISCONNECTION_SALT = 'formulation_artifact'

#: THE CRITERION, in its PROVENANCE form -- superseding the vocabulary-membership
#: wording, because that wording described an implementation and this describes the thing
#: being decided:
#:
#:   A disconnected record is a FORMULATION ARTIFACT if every fragment but one comes from
#:   how the compound was salted, solvated or co-crystallised. It is an EXTRACTION OR
#:   ENCODING ERROR if two or more fragments are substantive species.
#:
#: WHY THE EARLIER WORDING WAS REPLACED: it said "a species that occurs as a pharmaceutical
#: counterion", and the list behind it was built by enumerating the fragments this panel
#: happened to contain. That makes a fragment a counterion BECAUSE IT RECURS, so the error
#: category could only ever hold rare fragments whatever their chemistry, and the 8 -> 0
#: was partly guaranteed by the construction rather than demonstrated by it. The provenance
#: form does not depend on counting, and all three calls survive it:
#:
#:   formate solvate                      -> formulation   (how it was crystallised)
#:   doc_46215 racemate as two enantiomers -> encoding error (one substance, written as two)
#:   doc_17142 appended benzamidine        -> extraction error (a fragment that is not there)
#:
#: WHY THE NAMES CHANGED WITH IT: ``salt_or_counterion`` and
#: ``multiple_substantive_fragments`` describe the SHAPE of the SMILES, while the criterion
#: is about where the extra fragment came from. ``doc_46215`` is the case that separates
#: them -- a racemate is two substantive fragments, and it is an encoding error, not a
#: failed extraction. See REASON_VOCABULARY_MIGRATION for the old spellings.
#:
#: WHAT THIS CRITERION STILL DOES NOT DECIDE: whether a formulation record is a *salt* (an
#: ion pair) or a *co-crystal/solvate* (a neutral co-former). That depends on the partner's
#: charge state. **This corpus does not record it.** Measured over every disconnected
#: record in the matched core, 336 minor fragments:
#:
#:     written as an ION      31   ([I-] 24, [Na+] 4, ...)
#:     written NEUTRAL       305   (Cl 190, TFA 26, Br 20, O=CO 13, mesylic 10, ...)
#:
#: All 190 hydrochlorides are written ``.Cl`` -- neutral -- and nobody disputes that a
#: hydrochloride is a counterion. Formic acid is written ``.O=CO`` by *the same
#: convention*, so a charge-based criterion would class HCl and formate together and class
#: both as neutral. Two implementations ruled this out by measurement independently.
#: Crucially the unresolved axis is ORTHOGONAL to the one above: formate is a counterion or
#: a co-former, and under either reading it is formulation rather than error.
COUNTERION_CRITERION = (
    'a disconnected record is a FORMULATION ARTIFACT if every fragment but one comes from '
    'how the compound was salted, solvated or co-crystallised, and an EXTRACTION OR '
    'ENCODING ERROR if two or more fragments are substantive species; this does NOT decide '
    'salt vs co-crystal, which depends on charge state that this corpus does not record '
    '-- 305 of 336 minor fragments are written neutral, including all 190 hydrochlorides'
)

DISCONNECTION_MULTI = 'extraction_or_encoding_error'


#: The old spellings, kept because a consumer reads ``reason`` and a silent rename is a
#: broken consumer. Published in the artifact so the mapping is not folklore.
REASON_VOCABULARY_MIGRATION = {
    'salt_or_counterion': DISCONNECTION_SALT,
    'multiple_substantive_fragments': DISCONNECTION_MULTI,
}


#: THE CORPUS SPECIES THIS PANEL CONTRIBUTED, kept as provenance only -- the live
#: vocabulary is the evaluator's, imported below. Enumerating these from the matched core
#: found six species the evaluator lacked (tartrate, tosylate, fumarate, sulfamate,
#: sulfurous acid, ethyl acetate), and they were load-bearing: without tartrate the
#: cascade picked tartaric acid as the molecule on a tartrate salt.
#:
#: WHY THIS IS NO LONGER THE LOOKUP, recorded because the construction was criticised and
#: the criticism was right: enumerating "the minor fragments actually present in the panel"
#: makes a fragment a counterion BECAUSE IT RECURS, so the defect category could only ever
#: hold RARE fragments whatever their chemistry. The 8 -> 0 was therefore partly guaranteed
#: by the construction rather than demonstrated by it: a genuinely substantive co-former
#: appearing 13 times would have crossed into the salt bucket on exactly the evidence that
#: moved formate. Frequency is a decent proxy -- there are only ~20 pharmaceutically common
#: counterions -- but a proxy that coincides with the truth is still a proxy, which is the
#: thing I said about someone else's ``count > 0`` guard before it was true of my own fix.
CORPUS_DERIVED_SPECIES = frozenset({
    'O=CO',                                 # formic acid / formate      (13)
    'O=C(O)[C@H](O)[C@@H](O)C(=O)O',        # L-tartaric                 (11)
    'O=C(O)C(O)C(O)C(=O)O',                 # tartaric, stereo unspecified (2)
    'CS(=O)(=O)O',                          # methanesulfonic / mesylate (10)
    'O=C(O)C(=O)O',                         # oxalic                      (6)
    'CC(=O)O',                              # acetic                      (6)
    'O=C(O)/C=C/C(=O)O',                    # fumaric                     (3)
    'O=C(O)/C=C\\C(=O)O',                   # maleic                      (2)
    'O=S(O)O',                              # sulfurous                   (2)
    'NS(=O)(=O)O',                          # sulfamic                    (1)
    'CCOC(C)=O',                            # ethyl acetate (solvate)     (2)
    'O=S(=O)(O)O',                          # sulfuric
    'OC(=O)CC(O)(CC(=O)O)C(=O)O',           # citric
    'O=S(=O)(O)c1ccc(C)cc1',                # tosylate
})


def _salt_remover():
    from rdkit.Chem import SaltRemover
    return SaltRemover.SaltRemover()


def _is_recognised_counterion(frag_smiles: str, remover=None) -> bool:
    """Is this fragment, ON ITS OWN, a formulation species?

    Identity, never size, and tested per fragment so the answer cannot depend on what it
    happens to sit beside. **The vocabulary is the evaluator's single copy**, imported
    rather than mirrored: with two lists, "checkable against an external reference" is
    ambiguous about which list the reference is meant to check. Its membership is
    stereo-blind, which was not a refinement but a live defect -- this panel writes
    tartaric acid with stereocentres and a flat entry never matched it.

    An unmatched vocabulary entry **fails OPEN into whatever the lookup falls back on**, so
    a short list is silent: a lookup that falls back on a miss cannot report that it
    missed. That is why the RDKit fallback below is a *supplement* and not the rule.
    """
    from rdkit import Chem
    from sarsmith_eval.scoring.cascade import _is_formulation_fragment
    m = Chem.MolFromSmiles(frag_smiles)
    if m is None:
        return False
    if _is_formulation_fragment(m):
        return True
    try:
        stripped = (remover or _salt_remover()).StripMol(m)
    except Exception:
        return False
    # RDKit strips a salt down to nothing when the whole molecule IS the salt
    return stripped is None or stripped.GetNumAtoms() == 0


def split_fragments(mol, remover=None):
    """Partition fragments into recognised counterions and everything else.

    **SIZE IS NOT USED ANYWHERE HERE, and that is the whole point.** The previous version
    of this function returned "every fragment except the largest", which is wrong twice
    over and was caught both times by someone else's bug:

    * The inference owner found a genuine tartrate salt whose COUNTERION IS LARGER than
      the drug -- tartaric acid is 10 heavy atoms against ethoxybenzene's 8 -- so
      "minor" named the drug. The label survived only because a fallback happened to
      rescue it; the reported fragment was still the wrong molecule.
    * ``doc_46215``'s racemate is two 10-atom enantiomers, so ``max()`` broke the tie by
      POSITION and "minor" was an arbitrary one of the two.

    The training owner reached the same conclusion from the other direction, retracting a
    7-heavy-atom cutoff that filed real counterions as extraction defects. Three
    independent routes to one finding: **a size threshold cannot tell a published
    counterion from a broken extraction. Only the vocabulary can.**
    """
    from rdkit import Chem
    rem = remover or _salt_remover()
    frags = Chem.GetMolFrags(mol, asMols=True)
    if len(frags) < 2:
        return [], []
    counterions, others = [], []
    for f in frags:
        smi = Chem.MolToSmiles(f)
        (counterions if _is_recognised_counterion(smi, rem) else others).append(smi)
    return counterions, others


def classify_disconnection(smiles: str, remover=None) -> Optional[str]:
    """Why is this record disconnected? Returns None when it is not.

    RDKit's curated salt definitions are used **to classify only**. Nothing here modifies
    a shipped record: arbitrary desalting is out of scope and would be a contract change,
    and repairing a reference would credit a model for a molecule the paper did not
    report. The stripped copy is discarded.
    """
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    m = Chem.MolFromSmiles(smiles or '')
    if m is None or m.GetNumAtoms() == 0:
        return None
    if len(Chem.GetMolFrags(m)) == 1:
        return None
    # THE RULE, on identity alone: a record is a salt iff exactly one of its fragments is
    # not a recognised counterion -- i.e. one substance plus any number of counterions and
    # solvates. Two unrecognised pieces means two substances, whatever their sizes.
    _, others = split_fragments(m, remover)
    return DISCONNECTION_SALT if len(others) == 1 else DISCONNECTION_MULTI


def reference_eligibility(products: Sequence[str], remover=None) -> dict:
    """Split a reference set into recoverable and excluded, with reasons as a LIST.

    ``recoverable_rate`` is **None when there are no references at all**, never 0.0. The
    boundary is zero TRIALS, not zero content: a reference set that was examined and
    genuinely has no recoverable member keeps its honest 0.0, because that is a
    measurement. A rate computed from an empty denominator is not.
    """
    from sarsmith_eval.molkey import accept_generated
    rem = remover or _salt_remover()
    recoverable, excluded = [], []
    for s in products:
        mk = accept_generated(s)
        if mk.ok:
            recoverable.append(mk.key)
            continue
        reason = mk.reason
        if reason == 'disconnected':
            reason = classify_disconnection(s, rem) or 'disconnected'
        # the minor fragments are recorded so the CATEGORY IS AUDITABLE. A reader can
        # see 'O=CO' and judge the call themselves instead of trusting the label -- which
        # is how the formic-acid misclassification was caught.
        counterions, others = [], []
        try:
            from rdkit import Chem
            _m = Chem.MolFromSmiles(s or '')
            if _m is not None:
                counterions, others = split_fragments(_m, rem)
        except Exception:
            pass
        excluded.append({'smiles': s, 'reason': reason,
                         'n_fragments': int(mk.n_fragments),
                         # named by IDENTITY, so an auditor sees which piece is which and
                         # not whichever happened to be smaller
                         'counterion_fragments': counterions,
                         'unrecognised_fragments': others,
                         'minor_fragments': counterions})
    n = len(products)
    return {
        'n_references': n,
        'n_recoverable': len(recoverable),
        'recoverable_keys': recoverable,
        'excluded_references': excluded,
        'n_excluded_salt_or_counterion': sum(
            1 for e in excluded if e['reason'] == DISCONNECTION_SALT),
        'n_excluded_multiple_substantive_fragments': sum(
            1 for e in excluded if e['reason'] == DISCONNECTION_MULTI),
        'n_excluded_unparseable': sum(
            1 for e in excluded if e['reason'] in ('unparseable', 'empty')),
        'recoverable_rate': (None if n == 0 else round(len(recoverable) / n, 4)),
        'rate_is_none_because': (None if n > 0 else
                                 'no references at all -- zero trials, not zero content'),
        'scorable': len(recoverable) > 0,
    }


#: Fields the prompt renderer MAY render. A closed set defined by PURPOSE -- what the model
#: legitimately sees -- not an open set of names someone remembered to forbid. That
#: inversion is the day's recurring lesson: an enumerated blocklist of observed bad cases
#: stood in for a criterion three times today (a counterion list built from fragments we
#: happened to see, a 6-heavy-atom cutoff, and a gold-field blocklist that spelled
#: ``reference_product`` singular while the artifact writes ``reference_products`` and so
#: accepted a scoring record). A whitelist cannot fail that way: a field is present because
#: it is a known input, not absent because someone remembered it.
RENDERABLE_QUERY_FIELDS = ('parent_smiles', 'objective')

#: The flat keys written to the JSONL the inference owner's ``load_queries`` consumes. Every
#: one is a declared ``Query`` field, so the loader's whitelist accepts them by construction
#: rather than by my remembering to match it.
QUERY_INPUT_JSONL_FIELDS = ('query_id', 'parent_smiles', 'objective', 'paper_id')

#: Join keys. Carried so a result can be matched back to the panel, and **structurally
#: separated from the renderable fields so the renderer cannot reach them**.
#:
#: ``paper_id`` is the reason this separation is structural rather than conventional. Our
#: own R-arm work measured that longer training buys PAPER IDENTIFICATION rather than
#: specificity, and that 85.4% of an apparent specificity gap was paper identification. A
#: paper_id reaching a prompt is the single highest-value memorisation handle in this
#: corpus.
QUERY_JOIN_KEYS = ('query_id', 'paper_id')


#: How ``source_sha256`` is computed. Published as a STRING in the artifact, because a
#: hash whose convention does not travel with it is not checkable -- three people
#: independently recomputed this stamp under three different conventions (raw file bytes,
#: canonical-compact, queries-only) and all three got a mismatch that read as staleness.
STAMP_CONVENTION = ("sha256 of json.dumps(DEV_QUERIES.json's parsed object, sort_keys=True)"
                    ".encode() -- NOT of the file's raw bytes, which differ by indentation "
                    "and key order; call verify_source_stamp() instead of reimplementing it")


def source_stamp(dev: dict) -> str:
    """The one implementation of the stamp. Consumers call this, never their own hash."""
    return hashlib.sha256(json.dumps(dev, sort_keys=True).encode()).hexdigest()


def verify_source_stamp(dev: dict, artifact: dict) -> dict:
    """Is ``artifact`` fresh against ``dev``? The CONSUMER'S entry point.

    Exists because reimplementing the hash per consumer is a provenance measurement that
    exists for whichever consumer was touched most recently. Three independent
    recomputations of this stamp missed under three different conventions, and each
    mismatch read as staleness rather than as a convention error -- so a consumer about to
    record STALE was about to record it about a fresh artifact.

    Returns a verdict rather than raising, so a caller can report rather than crash, and
    names the convention in the result so a mismatch is diagnosable without reading this
    file.
    """
    expected = source_stamp(dev)
    found = artifact.get('source_sha256')
    return {
        'fresh': found == expected,
        'expected_source_sha256': expected,
        'found_source_sha256': found,
        'convention': STAMP_CONVENTION,
        'if_mismatched': (
            'before recording STALE, check you used this convention: a hash of the raw '
            'file bytes will NOT match and is the most common wrong guess'),
    }


def dev_query_input_rows(dev: dict) -> List[dict]:
    """The rows ``load_queries`` actually consumes: FLAT JSONL, one query per line.

    WHY THIS EXISTS SEPARATELY FROM THE MANIFEST, recorded because the first version of this
    projection was unusable: I published a single JSON object whose queries were nested
    ``{join_keys, inputs}``, which expresses the structural separation beautifully and
    **cannot be loaded**. ``load_queries`` reads one flat JSON object per line and refuses
    any field that is not a declared ``Query`` field. My tests passed because they tested
    the projection against my own schema; the consumer was never in the loop. An artifact
    verified only against its producer is not verified.

    ``paper_id`` is carried because it is a declared ``Query`` field and the join has to
    work. It is safe because ``render_prompt_body`` NAMES the fields it renders rather than
    iterating the record -- a property to preserve, not one to rebuild here.
    """
    rows = []
    for q in dev['queries']:
        rows.append({k: q.get(k) for k in QUERY_INPUT_JSONL_FIELDS})
    return rows


def write_query_inputs_jsonl(path: str, rows: Sequence[dict]) -> dict:
    """Write the inputs JSONL, then LOAD IT BACK WITH THE CONSUMER'S OWN LOADER.

    The round-trip is the point. The first projection was verified against my schema and
    was unloadable by the only thing that reads it, so writing this file without calling
    ``load_queries`` on it would repeat the error in a new shape. If the loader refuses the
    file, this raises here -- at build time, in the owner's own pipeline -- rather than in
    someone else's run.
    """
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + '\n')
    try:
        from ..inference import load_queries
    except Exception as exc:                                  # pragma: no cover
        return {'path': path, 'n': len(rows),
                'consumer_roundtrip': 'SKIPPED: %s' % exc}
    loaded = load_queries(path)
    if len(loaded) != len(rows):
        raise LoadError('%s: wrote %d queries and the consumer loaded %d'
                         % (path, len(rows), len(loaded)))
    return {'path': path, 'n': len(rows), 'consumer_roundtrip': 'load_queries OK'}


def dev_query_inputs(dev: dict) -> dict:
    """The inputs-only projection of DEV_QUERIES.json, derived and hash-stamped.

    ``DEV_QUERIES.json`` carries gold by design and must never be the model's input, so a
    separate artifact is needed -- but a hand-written one is not the panel. This is
    generated from the panel by the same code that writes it, and stamped with the panel's
    hash so staleness is detectable rather than silent. Two artifacts went stale today;
    this is the most stale-prone kind there is, because republication of its source is
    routine.

    ``parent_is_disconnected`` and ``engine`` are deliberately absent: the first is
    derivable from ``parent_smiles`` so excluding it loses nothing and avoids inviting a
    renderer to condition on it, and the second would label which records are hand-written.
    """

    queries = []
    for q in dev['queries']:
        queries.append({
            'join_keys': {k: q.get(k) for k in QUERY_JOIN_KEYS},
            'inputs': {k: q.get(k) for k in RENDERABLE_QUERY_FIELDS},
        })
    return {
        'queries': queries,
        'n_queries': len(queries),
        'renderable_fields': list(RENDERABLE_QUERY_FIELDS),
        'join_key_fields': list(QUERY_JOIN_KEYS),
        'derived_from': 'DEV_QUERIES.json',
        'source_sha256': source_stamp(dev),
        'stamp_convention': STAMP_CONVENTION,
        'verify_with': ('sarsmith_model.data.panels.verify_source_stamp(dev, this) '
                        '-- do not reimplement the hash'),
        'THIS_FILE_IS_NOT_AN_INPUT': (
            'This JSON is the MANIFEST: provenance, the field contract and the stamp. It '
            'is deliberately not loadable by load_queries -- its queries are nested '
            '{join_keys, inputs} to keep join keys structurally out of reach of the '
            'renderer. Loading it as the input file is the failure this field exists to '
            'prevent, because it would surface as a loader bug. The model\'s input is '
            'loadable_artifact below.'),
        'loadable_artifact': 'dev_query_inputs_v1.jsonl',
        'loadable_sha256': hashlib.sha256(
            ''.join(json.dumps(r, sort_keys=True) + '\n'
                    for r in dev_query_input_rows(dev)).encode()).hexdigest(),
        'jsonl_fields': list(QUERY_INPUT_JSONL_FIELDS),
        'contract': {
            'renderable': ('only the fields under "inputs" may reach a prompt'),
            'join_keys_are_not_inputs': (
                'the fields under "join_keys" exist to match a result back to the panel '
                'and MUST NOT be rendered; paper_id especially, because our own R-arm '
                'measurement showed 85.4%% of an apparent specificity gap was paper '
                'identification'),
            'excluded_on_purpose': {
                'parent_is_disconnected': (
                    'NOT merely redundant with parent_smiles: it encodes a JUDGEMENT that '
                    'two independent implementations got wrong today, so shipping a '
                    'precomputed verdict as an input would freeze whichever version of the '
                    'rule was live when the projection was built. Derived at use, there is '
                    'one rule. This is the stale-artifact defect in a field rather than in '
                    'a file.'),
                'engine': 'provenance; would label the hand-written records',
                'source': 'provenance about a record is not input to the problem',
                'gold': 'every reference_* field, plus pair_uids and episode_uids',
            },
            'why_a_whitelist_cannot_miss_these': (
                'the projection names what is ALLOWED, so a field is absent unless it was '
                'deliberately included -- a blocklist is absent only if someone thought of '
                'its name, which is how a guard spelling reference_product singular '
                'accepted an artifact writing reference_products plural'),
        },
    }


def connectivity_report(ann: pd.DataFrame, rows: Sequence[int]) -> dict:
    """The same connectivity policy, applied to the matched TRAINING comparison.

    The order requires the policy to reach training and not only the dev queries. The
    two sides are not symmetric and the asymmetry is the point:

    * The **product** is the supervision target and is what the model will be scored on.
      Training a model to emit a disconnected product teaches it the one thing
      ``accept_generated`` will always reject, so a disconnected product makes the row
      actively harmful, not merely unusable.
    * The **parent** is an INPUT the model is handed. ``accept_generated`` is a
      generation-side rule; applying it to an input over-extends it. Salt forms occur in
      the published literature and a model that never sees one will meet them anyway.

    So this reports both and recommends excluding on the product alone. The parent count
    is carried so the training owner can decide with the number in front of them rather
    than inheriting my judgement silently.
    """
    from sarsmith_eval.molkey import accept_generated
    rem = _salt_remover()
    out = {'n_rows': len(rows), 'parent': {}, 'product': {}}
    tally = {'parent': Counter(), 'product': Counter()}
    bad_product_pairs, bad_parent_pairs = [], []
    for i in rows:
        r = ann.loc[i]
        for side, col in (('parent', 'parent_smiles'), ('product', 'product_smiles')):
            mk = accept_generated(r[col])
            if mk.ok:
                tally[side]['ok'] += 1
                continue
            reason = mk.reason
            if reason == 'disconnected':
                reason = classify_disconnection(r[col], rem) or 'disconnected'
            tally[side][reason] += 1
            # Name the fragments BY IDENTITY, so the training owner's membership
            # cross-check can see which piece is which rather than which was smaller.
            # Without this the consumer has to re-derive the partition to audit a
            # label, which is a second implementation of the rule -- the thing this
            # artifact exists to make unnecessary.
            counterions, others = [], []
            try:
                from rdkit import Chem
                _m = Chem.MolFromSmiles(r[col] or '')
                if _m is not None:
                    counterions, others = split_fragments(_m, rem)
            except Exception:
                pass
            (bad_product_pairs if side == 'product' else bad_parent_pairs).append(
                {'pair_uid': r['pair_uid'], 'paper_id': r['paper_id'],
                 'engine': r['engine'], 'reason': reason,
                 'counterion_fragments': counterions,
                 'unrecognised_fragments': others})
    for side in ('parent', 'product'):
        t = tally[side]
        n = sum(t.values())
        out[side] = {
            'ok': int(t['ok']),
            'salt_or_counterion': int(t[DISCONNECTION_SALT]),
            'multiple_substantive_fragments': int(t[DISCONNECTION_MULTI]),
            'formulation_artifact': int(t[DISCONNECTION_SALT]),
            'extraction_or_encoding_error': int(t[DISCONNECTION_MULTI]),
            'unparseable': int(t['unparseable'] + t['empty']),
            'connected_rate': (None if n == 0 else round(t['ok'] / n, 4)),
        }
    out['excluded_pair_uids_product_disconnected'] = bad_product_pairs
    out['flagged_pair_uids_parent_disconnected'] = bad_parent_pairs
    out['reason_vocabulary_migration'] = dict(REASON_VOCABULARY_MIGRATION)
    out['policy'] = {
        'exclude_on': 'product (the supervision target)',
        'flag_only': 'parent (an input the model is handed, not something it emits)',
        'rationale': ('accept_generated is a GENERATION-side rule; a disconnected '
                      'product is what the scorer will always reject, while a salt '
                      'parent is a real input that occurs in the literature'),
        'desalting': 'NOT performed -- out of scope, and a contract change',
        'data_preserved': 'no record repaired, desalted or regenerated',
    }
    return out


def _multi_fragment_positive_control() -> dict:
    """Prove the multi-fragment detector fires, so a zero count means 'measured'.

    Two probes with known answers. If these do not come back as stated, every
    ``multiple_substantive_fragments`` count in this package is uninterpretable --
    including, and especially, the zeroes.
    """
    # The expectations below follow from COUNTERION_CRITERION. They are a DECISION about
    # a class of molecules, applied consistently, not a measurement of each one -- and the
    # criterion is published beside them so another implementation can adopt the rule
    # rather than copy the membership.
    probes = {
        'two_substantive_rings': ('c1ccccc1.c1ccncc1', DISCONNECTION_MULTI),
        'enantiomer_pair_as_two_fragments': (
            'N[C@@H]1C[C@H]1c1ccccc1.N[C@H]1C[C@@H]1c1ccccc1', DISCONNECTION_MULTI),
        'hydrochloride_salt': ('CCCCc1ccccc1.Cl', DISCONNECTION_SALT),
        'formate_solvate': ('CCCCc1ccccc1.O=CO', DISCONNECTION_SALT),
        'connected_molecule': ('CCCCc1ccccc1', None),
    }
    results, ok = {}, True
    for name, (smi, expected) in probes.items():
        got = classify_disconnection(smi)
        results[name] = {'expected': expected, 'got': got, 'agrees': got == expected}
        ok = ok and got == expected
    return {
        'detector_verified': ok,
        'probes': results,
        'criterion': COUNTERION_CRITERION,
        'what_the_criterion_does_not_decide': (
            'salt vs co-crystal. That depends on the partner\'s charge state, which this '
            'corpus does not record: 305 of 336 minor fragments are written neutral, '
            'including all 190 hydrochlorides, so a charge-based rule would class HCl '
            'and formate together and class both as neutral. The axis is orthogonal to '
            'the one this category decides -- correct extraction vs defect -- so both '
            'readings of formate give the same label.'),
        'contested': (
            'The formate call moved 8 references from multiple_substantive_fragments to '
            'salt_or_counterion. The inference owner\'s independent classifier read it '
            'the other way. Recorded because the complement of the salt count is zero on '
            'this pool PARTLY BECAUSE OF THIS CALL, which a reader cannot see from the '
            'number alone.'),
        'detector_fires_on_real_data': (
            'This control proves the detector RUNS when the count is zero. It fires on '
            'PROBES, not on data, and that distinction is load-bearing: a zero complement '
            'must NOT be read as "no errors exist in the corpus". The real-data evidence '
            'is this panel\'s own 4 records -- doc_46215 x3, a racemate written as two '
            'enantiomer fragments, and doc_17142 x1, the benzamidine the edit removed '
            'concatenated onto the product. A previously cited second source (28 '
            'multi-fragment defects reported by the training owner) IS RETRACTED: their '
            'cutoff was "second-largest fragment <= 6 heavy atoms", so a 7-heavy-atom '
            'counterion beside a 43-atom drug read as an error; corrected to 114/1. It '
            'was never the independent confirmation it was offered as.'),
        'why': ('a zero multiple_substantive_fragments count is only meaningful if the '
                'detector can fire at all; this shows it separates a genuine two-piece '
                'record from a salt, including the formate case that an earlier version '
                'of the classifier called a defect'),
    }


def dev_queries(ann: pd.DataFrame, mask: pd.Series, assignment: Dict[str, str], *,
                n: int = 16, seed: int = 20261222) -> dict:
    """8-16 exact matched dev queries for the first scoring run.

    One query per PAPER, from the validation partition, each with its full reference set
    (every distinct product recorded for that prompt+plan) kept SEPARATE from the inputs.
    A query with several valid references keeps them together; no single arbitrary
    reference becomes the sole correct answer.
    """
    complete = mask & ann['parent_smiles'].ne('') & ann['objective'].ne('') & \
        ann['hypothesis'].ne('') & ann['strategy'].ne('') & ann['product_smiles'].ne('')
    sub = ann[complete].copy()
    sub['partition'] = sub['paper_id'].map(assignment).fillna('unassigned')
    sub = sub[(sub.partition == 'validation') & (~sub.proxy_product_revealing)]
    gkey = (sub.parent_smiles + '\x1f' + sub.objective)
    sub = sub.assign(_q=gkey)
    rem = _salt_remover()
    queries, unscorable = [], []
    for paper, grp in sub.groupby('paper_id'):
        # DETERMINISTIC REPLACEMENT, not a re-draw. Candidate prompts are ranked by the
        # same stable key as before; the only change is that a candidate must have at
        # least one RECOVERABLE reference to be chosen. Previously the lowest-ranked
        # candidate was taken unconditionally, which is how three queries with
        # exclusively disconnected references (doc_37284, doc_15926, doc_120830) became
        # impossible rather than merely hard -- three guaranteed misses in every arm's
        # denominator. A paper with no scorable candidate is recorded and dropped; the
        # papers that take its place are simply the next in the existing order, so no
        # new randomness and no dependence on iteration order enters the selection.
        ranked = sorted(grp['_q'].unique(),
                        key=lambda v: _stable_rank([v], 'devq|%d' % seed)[0])
        qk, elig, tried = None, None, []
        for cand in ranked:
            e = reference_eligibility(
                sorted(set(grp[grp['_q'] == cand]['product_smiles'])), rem)
            tried.append(e)
            if e['scorable']:
                qk, elig = cand, e
                break
        if qk is None:
            pooled = [x for e in tried for x in e['excluded_references']]
            unscorable.append({
                'paper_id': paper,
                'n_candidate_prompts': len(ranked),
                'n_references_examined': sum(e['n_references'] for e in tried),
                'n_recoverable': 0,
                'recoverable_rate': (0.0 if sum(e['n_references'] for e in tried)
                                     else None),
                'excluded_references': pooled,
                'n_excluded_salt_or_counterion': sum(
                    1 for e in pooled if e['reason'] == DISCONNECTION_SALT),
                'n_excluded_multiple_substantive_fragments': sum(
                    1 for e in pooled if e['reason'] == DISCONNECTION_MULTI),
                'reason': ('every reference of every candidate prompt fails '
                           'accept_generated, so no model can score this query'),
                'data_preserved': ('the record is unchanged: not repaired, not desalted, '
                                   'not regenerated'),
            })
            continue
        g = grp[grp['_q'] == qk]
        queries.append({
            'query_id': 'devq_%s' % hashlib.sha256(
                ('%s|%s' % (paper, qk)).encode()).hexdigest()[:12],
            'paper_id': paper, 'engine': sorted(set(g.engine))[0],
            'episode_uids': sorted(set(g.episode_uid)),
            'pair_uids': sorted(set(g.pair_uid)),
            'parent_smiles': g.iloc[0]['parent_smiles'],
            'objective': g.iloc[0]['objective'],
            'reference_products': sorted(set(g['product_smiles'])),
            'reference_plans': sorted({(h, s) for h, s in zip(g.hypothesis, g.strategy)}),
            'n_references': int(g['product_smiles'].nunique()),
            # the scored denominator the inference owner must use: recoverable only
            'reference_eligibility': elig,
            'n_recoverable_references': elig['n_recoverable'],
            'recoverable_reference_keys': elig['recoverable_keys'],
            # a disconnected PARENT is recorded, not excluded: accept_generated is a
            # GENERATION-side rule and the parent is an input the model is handed, not
            # something it emits. doc_16427 has a salt parent and ten clean references,
            # so it is scorable and stays. Flagged because a model handed a salt and
            # scored against a desalted reference is being asked a different question.
            'parent_is_disconnected': not __import__(
                'sarsmith_eval.molkey', fromlist=['x']
            ).accept_generated(g.iloc[0]['parent_smiles']).ok,
        })
    queries.sort(key=lambda q: _stable_rank([q['query_id']], 'devq-order|%d' % seed)[0])
    queries = queries[:n]
    must(len(queries) >= 8, 'only %d dev queries qualify; the first scoring run needs 8-16'
         % len(queries))
    must(all(q['n_recoverable_references'] > 0 for q in queries),
         'a query with zero recoverable references survived selection')
    n_salt = sum(u['n_excluded_salt_or_counterion'] for u in unscorable)
    n_multi = sum(u['n_excluded_multiple_substantive_fragments'] for u in unscorable)
    return {'queries': queries,
            'unscorable_papers_excluded': unscorable,
            'report': {'n': len(queries),
                       'papers': len({q['paper_id'] for q in queries}),
                       'multi_reference_queries': sum(1 for q in queries
                                                      if q['n_references'] > 1),
                       'partition': 'validation (provisional)',
                       'total_references': sum(q['n_references'] for q in queries),
                       'total_recoverable_references': sum(
                           q['n_recoverable_references'] for q in queries),
                       'queries_with_a_disconnected_parent': sum(
                           1 for q in queries if q['parent_is_disconnected']),
                       'n_papers_excluded_as_unscorable': len(unscorable),
                       'papers_excluded_as_unscorable': [u['paper_id']
                                                         for u in unscorable],
                       # Old key spellings retained: a consumer's test asserts them, and
                       # a silent rename is a broken consumer.
                       'excluded_references_salt_or_counterion': n_salt,
                       'excluded_references_multiple_substantive_fragments': n_multi,
                       'excluded_references_formulation_artifact': n_salt,
                       'excluded_references_extraction_or_encoding_error': n_multi,
                       'reason_vocabulary_migration': dict(REASON_VOCABULARY_MIGRATION),
                       'salt_vs_defect_note': (
                           'reported separately and never pooled: a published salt form '
                           'is a correct extraction of a correct paper, multiple '
                           'substantive fragments is very likely an extraction defect, '
                           'and pooling them would hide whichever is larger'),
                       'desalting': 'NOT performed -- out of scope, and a contract change',
                       # A ZERO MUST BE DISTINGUISHABLE FROM AN ABSENT MEASUREMENT.
                       # excluded_references_multiple_substantive_fragments is legitimately
                       # 0 on this selection pool, so a consumer cannot tell from the
                       # number alone whether the detector ran. This control answers that
                       # without requiring the pool to contain a defect: it feeds the
                       # classifier a known two-piece molecule and a known salt and
                       # asserts it separates them. If the control is absent or failing,
                       # the zero above means nothing.
                       'multi_fragment_detector_positive_control':
                           _multi_fragment_positive_control(),
                       'note': ('references are stored HERE and never in the generation '
                                'input; a query with several references keeps all of '
                                'them. The scored denominator is '
                                'n_recoverable_references, not n_references.')}}


# ---------------------------------------------------------------------------------
# JSONL emission in the trainer's own record shape
# ---------------------------------------------------------------------------------

#: The exact key set ``tasks.Record`` is constructed from, so a panel file can replace
#: the training owner's hand-written stopgap with no code change on their side.
RECORD_JSONL_KEYS = ('parent_smiles', 'objective', 'hypothesis', 'strategy', 'product',
                     'paper_id', 'pair_uid', 'episode_uid', 'plan_id', 'engine')


def write_records_jsonl(ann: pd.DataFrame, rows: Sequence[int], path: str, *,
                        extra: Sequence[str] = ()) -> dict:
    """Write panel rows as JSONL in ``tasks.Record``'s own key set.

    ``plan_id`` is the exact-text plan key from ``sampling.plan_key``, so two rows that
    share a plan share a ``plan_id`` and the grouped sampler sees the same structure it
    would see from the DataFrame. No quote, no outcome value and no paper text is
    written; ``engine`` is present because the trainer keys report strata on it and it is
    asserted out of every prompt by ``assert_prompt_clean``.
    """
    from ..sampling import plan_key
    from ..tasks import Record
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = 0
    with open(path, 'w') as fh:
        for i in rows:
            r = ann.loc[i]
            rec = Record(parent_smiles=r['parent_smiles'] or None,
                         objective=r['objective'] or None,
                         hypothesis=r['hypothesis'] or None,
                         strategy=r['strategy'] or None,
                         product=r['product_smiles'] or None)
            d = {'parent_smiles': r['parent_smiles'] or None,
                 'objective': r['objective'] or None,
                 'hypothesis': r['hypothesis'] or None,
                 'strategy': r['strategy'] or None,
                 'product': r['product_smiles'] or None,
                 'paper_id': r['paper_id'] or None,
                 'pair_uid': r['pair_uid'] or None,
                 'episode_uid': r['episode_uid'] or None,
                 'plan_id': plan_key(rec),
                 'engine': r['engine'] or None}
            for k in extra:
                d[k] = r[k] if not isinstance(r[k], (np.bool_, np.integer)) else \
                    (bool(r[k]) if isinstance(r[k], np.bool_) else int(r[k]))
            fh.write(json.dumps(d, ensure_ascii=False) + '\n')
            n += 1
    return {'path': path, 'n_records': n, 'keys': list(RECORD_JSONL_KEYS) + list(extra)}


def onetomany_panel(ann: pd.DataFrame, mask: pd.Series, assignment: Dict[str, str], *,
                    n_multi: int = 6, n_single: int = 6, seed: int = 20261222) -> dict:
    """A REAL one-to-many stress panel: multi-reference groups + matched single controls.

    A group is one X/G/H/S prompt carrying 2-5 DISTINCT products -- distinct after
    canonicalisation, so two spellings of one molecule are one reference and not a fake
    second answer. The matched single-answer controls are drawn to the same shape
    (same partition, comparable text and SMILES lengths) so the comparison measures
    fanout and not record length.

    The repeated-label imbalance the gate needs is REAL here where the corpus supplies
    it: ``raw_rows_per_reference`` records how many source rows carry each distinct
    product, so a reference written about six times is visible rather than silently
    becoming the gold answer.
    """
    from .loader import ENGINES as _E
    from ..sampling import canonical_product
    complete = mask & ann['parent_smiles'].ne('') & ann['objective'].ne('') & \
        ann['hypothesis'].ne('') & ann['strategy'].ne('') & ann['product_smiles'].ne('')
    sub = ann[complete].copy()
    sub['partition'] = sub['paper_id'].map(assignment).fillna('unassigned')
    sub = sub[sub.partition == 'train']
    sub['canon'] = [canonical_product(s) for s in sub['product_smiles']]
    gkey = (sub.parent_smiles + '\x1f' + sub.objective + '\x1f' + sub.hypothesis +
            '\x1f' + sub.strategy)
    sub = sub.assign(_g=gkey)
    nref = sub.groupby('_g')['canon'].nunique()
    multi_keys = [k for k, v in nref.items() if 2 <= v <= 5]
    single_keys = [k for k, v in nref.items() if v == 1]
    order = lambda ks, salt: sorted(ks, key=lambda k: _stable_rank([k], '%s|%d' % (salt, seed))[0])
    multi_keys = order(multi_keys, 'o2m-multi')[:n_multi]
    single_keys = order(single_keys, 'o2m-single')[:n_single]

    def pack(keys, kind):
        out = []
        for k in keys:
            g = sub[sub._g == k]
            counts = Counter(g['canon'])
            out.append({
                'group_id': '%s_%s' % (kind, hashlib.sha256(k.encode()).hexdigest()[:10]),
                'kind': kind,
                'paper_ids': sorted(set(g.paper_id)),
                'engines': sorted(set(g.engine)),
                'parent_smiles': g.iloc[0]['parent_smiles'],
                'objective': g.iloc[0]['objective'],
                'hypothesis': g.iloc[0]['hypothesis'],
                'strategy': g.iloc[0]['strategy'],
                'distinct_products': sorted(counts),
                'n_distinct_products': len(counts),
                'raw_rows_per_reference': {kk: int(vv) for kk, vv in counts.items()},
                'raw_rows': int(len(g)),
                'pair_uids': sorted(set(g.pair_uid)),
            })
        return out

    groups = pack(multi_keys, 'multi') + pack(single_keys, 'single')
    multi = [g for g in groups if g['kind'] == 'multi']
    imbalance = [g for g in multi if max(g['raw_rows_per_reference'].values()) >= 3]
    return {'groups': groups,
            'report': {
                'n_multi_reference_groups': len(multi),
                'n_single_answer_controls': len(groups) - len(multi),
                'distinct_products_per_multi_group': [g['n_distinct_products']
                                                      for g in multi],
                'groups_with_a_real_repeated_label_imbalance': len(imbalance),
                'partition': 'train',
                'dedup': ('references are counted on the CANONICAL product, so two '
                          'spellings of one molecule are one reference'),
                'note': ('row-uniform sampling weights a reference by how many rows '
                         'carry it; raw_rows_per_reference is that weight, reported so '
                         'the most-written-about product cannot quietly become the gold '
                         'answer'),
                'seed': seed}}


# ---------------------------------------------------------------------------------
# config entry point:  bin/sars prepare CONFIG
#   -> python -m sarsmith_model.data.panels --config CONFIG
# ---------------------------------------------------------------------------------

#: Keys this module reads out of the config's ``data`` section, with the value the
#: panels were actually built with. A config that disagrees is refused rather than
#: quietly honoured on some keys and ignored on others.
CONFIG_CONTRACT = {
    'panel_dir': 'data/covf_v93_panels',
    'population': 'matched_core',
    'split_seed': 20261222,
    'split_fractions': [0.75, 0.10, 0.15],
    'split_group_by': 'paper_id',
    'held_out_programs': ['FGFR4', 'ZAP70', 'historical_evaluation'],
    'max_train_episodes': 512,
    'pocket_mode': 'none',
    'enable_partial_tasks': False,
}


def _reject_constant(x):
    raise LoadError(
        'the config contains the non-JSON literal %r. Python\'s json accepts and emits '
        'NaN/Infinity, which no other parser will read, and a NaN that reaches a record '
        'renders the string "nan" into a prompt as an input molecule.' % x)


def load_config(path: str) -> dict:
    """Read a sars config, refusing NaN/Infinity on the way in."""
    with open(path) as fh:
        cfg = json.load(fh, parse_constant=_reject_constant)
    must(cfg.get('config_version') == 'sars/1',
         'unexpected config_version %r' % cfg.get('config_version'))
    must('data' in cfg, 'config has no "data" section')
    return cfg


def check_config(cfg: dict) -> dict:
    """Compare the config's data section against what the panels were built with.

    Deliberately strict on `split_seed`, `split_fractions` and `held_out_programs`: those
    three decide which rows a model may see, so a disagreement between the config and the
    artifacts is a reproducibility defect and not a preference. ``population``,
    ``max_train_episodes`` and ``pocket_mode`` are reported as requested-vs-built so a
    caller can see what they would change.
    """
    d = cfg['data']
    report, mismatches = {}, []
    for k, built in CONFIG_CONTRACT.items():
        got = d.get(k, '<<absent>>')
        same = (got == built)
        report[k] = {'config': got, 'panels_built_with': built, 'agrees': bool(same)}
        if not same and k in ('split_seed', 'split_fractions', 'split_group_by',
                              'held_out_programs', 'panel_dir'):
            mismatches.append(k)
    must(not mismatches,
         'config disagrees with the built panels on %r -- these decide which rows a '
         'model may see, so this is a reproducibility defect, not a preference: %s'
         % (mismatches, {k: report[k] for k in mismatches}))
    return report


def main(argv=None) -> int:
    import argparse
    from . import cli as _cli
    ap = argparse.ArgumentParser(
        prog='python -m sarsmith_model.data.panels',
        description='Build/refresh the SARsmith v9.3 train+dev panels.')
    ap.add_argument('--config', required=True, help='sars config JSON (config_version sars/1)')
    ap.add_argument('--fast', action='store_true',
                    help='skip the fanout + tokenizer pass')
    ap.add_argument('--check-only', action='store_true',
                    help='validate the config against the built panels and stop')
    ns = ap.parse_args(argv)

    cfg = load_config(ns.config)
    rep = check_config(cfg)
    print('=== config %s (run_id %s) ===' % (ns.config, cfg.get('run_id')))
    for k, v in rep.items():
        print('   %-20s %-28r %s' % (k, v['config'], 'ok' if v['agrees']
                                     else 'DIFFERS (built: %r)' % v['panels_built_with']))
    from .splits import resolve_config_programmes
    prog = resolve_config_programmes(cfg['data']['held_out_programs'])
    print('   held-out programmes resolve to: excluded=%r reserved_test=%r'
          % (prog['excluded'], prog['reserved_test']))
    if ns.check_only:
        return 0
    return _cli.main(['--fast'] if ns.fast else [])


if __name__ == '__main__':                                   # pragma: no cover
    raise SystemExit(main())
