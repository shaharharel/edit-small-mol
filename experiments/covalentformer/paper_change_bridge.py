#!/usr/bin/env python
"""Use the paper's OWN words for the structural change as the bridge, and audit whether they fit.

WHY THIS EXISTS BEFORE ANY NEW EXTRACTION ROUND. The literature target states the chemist's intent
and then jumps to a molecule; supplying the missing structural step is the one intervention that
has moved the molecule objective (SMILES 0.1837 -> 0.1387). Two supervisors have been tried, both
synthetic: an MCS sentence ("*C(C)C is replaced by *C1CCCC1"), which cannot say why, and a sampled
bridge verified against the chemist's molecule, which cites the pocket in 6.4% of cases. The third
supervisor is the chemist's own sentence -- and it turns out we already have it. The v3 episode
extraction asked for the structural change and the submissions carry `change_from` / `change_to`
on 11,939 of 12,201 episodes (98%), across four packages including the 2,000-paper round.
build_lit_triplets_v54.py reads `design_rationale` and never reads those two fields, so the
literature's own bridge has been sitting unused in the submissions directory.

THE JOIN IS ON THE PAPER'S COMPOUND LABELS, NOT ON AN EPISODE ID. A corpus row is
"<doc>::<label_a>-><label_b>"; an episode lists `compounds_before` and `compounds_after`. A pair
belongs to an episode when its labels appear on the matching sides. That is checkable from the
data alone, needs no intent_id bookkeeping, and fails loudly rather than attaching the nearest
episode -- the failure mode that made build_lit_triplets_v54 match 0 of 28,679 pairs on its first
run.

WHAT THE AUDIT MEASURES, because a paraphrase is not a bridge:
  coverage        how many corpus pairs an episode-level change can be attached to at all.
  MCS agreement   whether the named change corresponds to the edit the two molecules actually
                  differ by. `change_to` is written at SERIES level ("7-amino and 7-dialkylamino
                  benzoxazinones") and one episode can cover eight compounds, so the sentence may
                  describe a direction rather than this pair's edit. Agreement is tested by asking
                  whether the text names the fragment RDKit says appeared.
  outcome leak    whether the change text smuggles in the result ("improved 10-fold", "IC50 of
                  3 nM"). Outcome language must never reach a training target: at inference the
                  model cannot know the result, and 60.7% of extracted reasons in the 100-paper QA
                  were outcomes rather than intent, so this corpus leans that way.
  verbatim        whether the text is quoted from the paper or composed by the extractor. v3 asked
                  for a paraphrase, so a low rate here is a finding about the CONTRACT, not about
                  the extractors.

    python experiments/covalentformer/paper_change_bridge.py --qa \
        --corpus <corpus>/sft_pocket.jsonl --packages <dir with lit_episodes_* dirs>
    python experiments/covalentformer/paper_change_bridge.py --build ... --out <corpus>
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re

SMILES_MARK = '\nSMILES:'

# A named substituent and the fragment SMILES it should correspond to. Only the common ones: the
# audit asks "does the text name what RDKit found", and an unmapped fragment is reported as
# unknown rather than counted as a disagreement.
NAMES = {
    'C': ('methyl', 'me '), 'CC': ('ethyl',), 'CCC': ('propyl', 'n-propyl'),
    'CC(C)': ('isopropyl', 'i-propyl'), 'CC(C)C': ('isobutyl', 'tert-butyl', 't-butyl', 'butyl'),
    'Cl': ('chloro', 'chlorine', 'chloride'), 'F': ('fluoro', 'fluorine'),
    'Br': ('bromo', 'bromine'), 'I': ('iodo',),
    'O': ('hydroxy', 'hydroxyl', 'alcohol', 'oxygen'), 'OC': ('methoxy', 'ome', 'methyl ether'),
    'OCC': ('ethoxy',), 'N': ('amino', 'amine', 'nitrogen', 'nh2'),
    'NC': ('methylamino', 'n-methyl'), 'C(F)(F)F': ('trifluoromethyl', 'cf3'),
    'C#N': ('cyano', 'nitrile', 'cn'), 'C(N)=O': ('carboxamide', 'amide', 'carbamoyl'),
    'C(=O)O': ('carboxylic', 'carboxyl', 'acid'), 'C(C)=O': ('acetyl', 'ketone'),
    'S(N)(=O)=O': ('sulfonamide',), 'S(C)(=O)=O': ('methylsulfonyl', 'mesyl'),
    'c1ccccc1': ('phenyl', 'benzene', 'aryl'), 'C1CCCCC1': ('cyclohexyl',),
    'C1CCCC1': ('cyclopentyl',), 'C1CCC1': ('cyclobutyl',), 'C1CC1': ('cyclopropyl',),
    'O=[N+][O-]': ('nitro',),
}
OUTCOME = re.compile(r'\b\d+(\.\d+)?\s*[-\s]?fold|improv|increas\w+ potency|decreas|'
                     r'\bIC50\b|\bEC50\b|\bKi\b|\d+\s*(nM|uM|µM|mM)|more potent|less potent|'
                     r'loss of activity|activity was', re.I)


def episodes(pkg_root):
    """-> {doc_id: [episode, ...]} over every lit_episodes_* submissions directory."""
    out = collections.defaultdict(list)
    pats = sorted(glob.glob(os.path.join(os.path.expanduser(pkg_root), 'lit_episodes_*')))
    for pkg in pats:
        for f in glob.glob(os.path.join(pkg, 'submissions', '*.json')):
            try:
                d = json.load(open(f))
            except Exception:
                continue
            stem = os.path.basename(f)
            doc = re.sub(r'^doc_', '', stem.split('__')[0])
            for e in (d.get('episodes') if isinstance(d, dict) else d) or []:
                if isinstance(e, dict):
                    e['_pkg'] = os.path.basename(pkg)
                    e['_file'] = stem
                    out[doc].append(e)
    return out


def labels_of(pair):
    """"10402::5b->5c" -> ("10402", "5b", "5c")"""
    m = re.match(r'^(.+?)::(.+?)->(.+)$', pair or '')
    return m.groups() if m else (None, None, None)


def attach(rows, eps):
    """-> {pair: episode} where the pair's own labels sit on the episode's two sides."""
    hit = {}
    for r in rows:
        doc, la, lb = labels_of(r.get('pair'))
        if not doc:
            continue
        for e in eps.get(doc, []):
            before = {str(x).strip() for x in (e.get('compounds_before') or [])}
            after = {str(x).strip() for x in (e.get('compounds_after') or [])}
            if la in before and lb in after:
                hit[r['pair']] = e
                break
    return hit


def fragment_names(smi_a, smi_b):
    """-> (set of lowercase names the appearing fragment could be called, fragment smiles)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFMCS
    RDLogger.DisableLog('rdApp.*')
    a, b = Chem.MolFromSmiles(smi_a or ''), Chem.MolFromSmiles(smi_b or '')
    if a is None or b is None:
        return set(), ''
    try:
        m = rdFMCS.FindMCS([a, b], timeout=3, completeRingsOnly=True, ringMatchesRingOnly=True,
                           atomCompare=rdFMCS.AtomCompare.CompareElements,
                           bondCompare=rdFMCS.BondCompare.CompareOrder)
    except Exception:
        return set(), ''
    if m.canceled or not m.smartsString:
        return set(), ''
    core = Chem.MolFromSmarts(m.smartsString)
    if core is None or not b.GetSubstructMatch(core):
        return set(), ''
    try:
        rest = Chem.ReplaceCore(b, core, labelByIndex=False)
    except Exception:
        return set(), ''
    if rest is None:
        return set(), ''
    try:
        frags = [re.sub(r'\[\d*\*\]', '', Chem.MolToSmiles(f))
                 for f in Chem.GetMolFrags(rest, asMols=True, sanitizeFrags=True)]
    except Exception:
        return set(), ''
    names = set()
    for f in frags:
        for key, syn in NAMES.items():
            if f == key:
                names |= {s.strip() for s in syn}
    return names, ';'.join(frags)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--packages', required=True)
    ap.add_argument('--qa', action='store_true')
    ap.add_argument('--build', action='store_true')
    ap.add_argument('--out', default='')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--strict', action='store_true',
                    help='also reject a change quote that lists alternatives with "or"')
    ap.add_argument('--require-mcs', dest='require_mcs', action='store_true',
                    help='keep a paper change only where it matches the computed edit')
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(os.path.expanduser(a.corpus))]
    train = [r for r in rows if r.get('split') == 'train']
    if a.limit:
        train = train[:a.limit]
    eps = episodes(a.packages)
    print('papers with episodes: %d | episodes: %d'
          % (len(eps), sum(len(v) for v in eps.values())))
    hit = attach(train, eps)
    print('corpus train pairs: %d | attached to an episode: %d (%.1f%%)'
          % (len(train), len(hit), 100.0 * len(hit) / max(1, len(train))))

    t = collections.Counter()
    for r in train:
        e = hit.get(r.get('pair'))
        if not e:
            continue
        cf = ' '.join((e.get('change_from') or '').split())
        ct = ' '.join((e.get('change_to') or '').split())
        if not (cf and ct):
            t['attached but no change_from/to'] += 1
            continue
        t['has a named change'] += 1
        if OUTCOME.search(cf + ' ' + ct):
            t['OUTCOME LEAK in the change text'] += 1
        names, frag = fragment_names(r.get('input_smiles'), r.get('analogue_smiles'))
        if not names:
            t['fragment not in the name table (unscored)'] += 1
        elif any(n in ct.lower() for n in names):
            t['MCS agrees: text names the appearing fragment'] += 1
        else:
            t['MCS DISAGREES with the named change'] += 1
        # verbatim: is the change text quoted from the evidence the extractor cited?
        ev = ' '.join((e.get('evidence_quote') or '').split()).lower()
        if ct and ev and ct.lower() in ev:
            t['change text is verbatim within the cited evidence'] += 1
    for k, v in t.most_common():
        print('  %-52s %6d' % (k, v))
    scored = t['MCS agrees: text names the appearing fragment'] + t['MCS DISAGREES with the named change']
    if scored:
        print('  MCS AGREEMENT RATE (of scorable pairs): %.1f%%'
              % (100.0 * t['MCS agrees: text names the appearing fragment'] / scored))
    if t['has a named change']:
        print('  OUTCOME LEAK RATE: %.1f%%  |  VERBATIM RATE: %.1f%%'
              % (100.0 * t['OUTCOME LEAK in the change text'] / t['has a named change'],
                 100.0 * t['change text is verbatim within the cited evidence']
                 / t['has a named change']))

    if a.build:
        if not a.out:
            raise SystemExit('--build needs --out')
        n = 0
        for r in rows:
            if r.get('split') != 'train':
                continue
            e = hit.get(r.get('pair'))
            if not e:
                continue
            cf = ' '.join((e.get('change_from') or '').split())
            ct = ' '.join((e.get('change_to') or '').split())
            if not (cf and ct) or OUTCOME.search(cf + ' ' + ct):
                continue                      # outcome text never reaches a target
            if a.strict and re.search(r'\bor\b', ct, re.I):
                # THE DISJUNCTION GATE. MCS agreement only proves the right fragment is MENTIONED.
                # Measured over the 1,754 bridges that pass it, 44.2% still contain an "or"/"and"
                # listing alternatives -- "to 7-chloro, 7-fluoro, or 7-methyl substitution" is a
                # true statement about a series and tells a model nothing about WHICH analogue
                # this row's SMILES is. Training on it teaches the model to hedge across
                # alternatives exactly where it should commit. This is the defect v4's per-pair
                # rule exists to remove at the source.
                continue
            if a.require_mcs:
                # THE FIDELITY GATE. Audited over 1,500 pairs, coverage is 92.0% but the named
                # change matches the fragment RDKit finds in only 40.7% of scorable pairs: v3
                # asked for a paraphrase and an episode covers a whole series, so `change_to`
                # often states a DIRECTION ("7-amino and 7-dialkylamino benzoxazinones") rather
                # than this pair's edit. Training on the ungated text would put a change
                # statement that does not describe the molecule on three rows in five -- worse
                # than the terse MCS sentence, which is right by construction. Gated, what
                # survives is the chemist's own words CONFIRMED against the chemistry.
                names, _frag = fragment_names(r.get('input_smiles'), r.get('analogue_smiles'))
                if not names or not any(n in ct.lower() for n in names):
                    continue
            s = 'The change: from %s to %s.' % (cf.rstrip('.'), ct.rstrip('.'))
            comp = r['completion']
            cut = comp.find(SMILES_MARK)
            if cut == -1:
                continue
            head = comp[:cut].rstrip()
            r['completion'] = head + ' ' + s + comp[cut:]
            r['bridge_char_start'] = len(head) + 1
            r['edit_sentence'] = s
            r['bridge_style'] = 'paper_change'
            n += 1
        os.makedirs(os.path.dirname(os.path.expanduser(a.out)) or '.', exist_ok=True)
        with open(os.path.expanduser(a.out), 'w') as fh:
            for r in rows:
                fh.write(json.dumps(r) + '\n')
        print('built %s with %d paper-written bridges' % (a.out, n))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
