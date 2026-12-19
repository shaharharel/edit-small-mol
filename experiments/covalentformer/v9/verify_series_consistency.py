#!/usr/bin/env python3
"""Series-level molecular identity verification: do a paper's compound SERIES hang together?

WHY THE SERIES AND NOT THE COMPOUND.  A 100-mapping stratified audit (DATA_GENERATION_AUDIT E29)
found that label->structure errors CLUSTER BY SERIES, not by compound: one wrong series offset or
one wrong ChEMBL core takes 20-30 structures with it.  Per-compound checks (verify_molecular_identity
.py, which needs a stated formula) are both expensive and low-coverage; a label-format filter was
tried and rejected because it targets unverifiability, not inaccuracy.  This script takes the series
as the unit instead and looks for INTERNAL INCONSISTENCY, which needs no paper text at all.

WHAT IT DOES NOT DO.  It flags candidates for human verification.  It never rewrites, deletes,
corrects or drops a structure, and it emits no "corrected" SMILES.  Every anomaly is a hypothesis
about a mapping, to be settled by a human reading the publication.

The two signatures that motivated it (doc_49661's uniform tert-butyl ester, doc_8441's extra ring
nitrogen) are deliberately NOT encoded as rules.  The detector knows nothing about tert-butyl esters
or triazines: it asks only whether a feature is uniform inside one series and rare in the rest of the
same paper, with the feature vocabulary (Morgan atom environments, ring heteroatom composition)
derived from the data.  Whether that generalises past those two papers is an empirical question this
script is meant to answer, not to assume.

ANOMALY TYPES
  A  minority_scaffold      -- an otherwise scaffold-consistent series containing a few members on a
                              different Murcko scaffold.  Candidate mis-mapping of those members.
  B1 sibling_uniform_fragment -- a series whose members ALL carry a substructure that a sibling
                              series on the SAME dominant Murcko scaffold does not carry, and that
                              is rare in the rest of the paper.  Candidate wrong-core series.
  B2 ring_composition_outlier -- a series uniformly carrying a ring-heteroatom composition that is
                              rare in the rest of the paper.  Candidate wrong-heterocycle series.

USAGE
  python verify_series_consistency.py \
      --key data/v9_pilot100/ANSWER_KEY_DO_NOT_SHIP.json \
      --key data/v9_repr20/ANSWER_KEY_DO_NOT_SHIP.json \
      --audit data/v9_identity/audit_0.json ... --task data/v9_identity/TASK.json \
      --out data/v9_series_check
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import sys

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')

# ---------------------------------------------------------------- label parsing

_STEREO_PREFIX = re.compile(
    r'^\(\s*(?:[+\-±]|\+/\-|[RSrs]|[0-9]+[RSrs](?:\s*,\s*[0-9]+[RSrs])*|E|Z|cis|trans)\s*\)'
    r'\s*[-‐-―]?\s*', re.I)
_WORD_PREFIX = re.compile(r'^(?:rac|racemic|cis|trans|ent|epi)[-‐-―]\s*', re.I)
_TRAIL_BRACKET = re.compile(r'\s*[\(\{\[][^\)\}\]]*[\)\}\]]\s*$')
_SCOPE_SUFFIX = re.compile(r'[,:;]\s*(?:table|tbl|fig(?:ure)?|si|scheme|chart|supp\w*)\b.*$', re.I)
_TOKEN = re.compile(r'^([A-Za-z]{0,4})(\d+)([a-z]{0,3})$')


def normalise_label(raw: str) -> str:
    """Reduce a raw compound_key to the paper's own label, without judging its format.

    No format is treated as unreliable here -- a label-format blacklist was tried and rejected
    (E29).  Normalisation only strips things that are demonstrably not part of the label: a
    secondary label after ';', a stereochemical prefix, a trailing parenthetical gloss, and a
    ChEMBL curator table/figure scope.
    """
    s = str(raw or '').strip()
    s = re.split(r';', s)[0].strip()
    for _ in range(3):
        before = s
        s = _STEREO_PREFIX.sub('', s)
        s = _WORD_PREFIX.sub('', s)
        if s == before:
            break
    s = _SCOPE_SUFFIX.sub('', s).strip()
    for _ in range(3):
        before = s
        s = _TRAIL_BRACKET.sub('', s).strip()
        if s == before:
            break
    return s.strip(' ,.-')


def _token_parts(core: str):
    toks = [t for t in core.split('-') if t != '']
    if not toks:
        return None
    parts = [_TOKEN.match(t) for t in toks]
    if any(p is None for p in parts):
        return None
    return [(p.group(1), p.group(2), p.group(3)) for p in parts]


def assign_stems(labels):
    """label -> (stem, stem_kind).  Series key = the label minus its single varying position.

    Single-token labels ('20l', '29aa', '35', 'G12'): the trailing lowercase run is the member
    variant, so the stem is prefix+number.  Multi-token hyphenated labels ('4-1', '10b-1-8'): which
    hyphen position carries the variant differs between papers, so it is read off the paper itself
    -- the position with the most distinct values within that paper's labels of the same token count
    is the variant, and the remaining positions are the stem.  Anything that is not a
    letters+digits+letters token sequence ('Table S1, R91C1', 'Zn-5E2', 'NSC-306702') keeps its whole
    normalised label as its stem, so curator indices become singletons rather than a fake series.
    """
    parsed = {}
    for lab in labels:
        core = normalise_label(lab)
        parsed[lab] = (core, _token_parts(core) if core else None)

    # which hyphen position varies, per token-count group, within this paper
    bygroup = collections.defaultdict(list)
    for lab, (core, parts) in parsed.items():
        if parts and len(parts) > 1:
            bygroup[len(parts)].append(parts)
    varying = {}
    for n, rows in bygroup.items():
        distinct = [len({''.join(r[i]) for r in rows}) for i in range(n)]
        varying[n] = int(max(range(n), key=lambda i: distinct[i]))

    out = {}
    for lab, (core, parts) in parsed.items():
        if not core:
            out[lab] = (('?' + str(lab)).lower(), 'unparsed')
        elif parts is None:
            out[lab] = (core.lower(), 'other')
        elif len(parts) == 1:
            pre, num, _suf = parts[0]
            out[lab] = ((pre + num).lower(), 'numeric')
        else:
            p = varying[len(parts)]
            keep = [''.join(parts[i][:2] if i == p else parts[i])
                    for i in range(len(parts)) if i != p]
            out[lab] = ('-'.join(keep).lower() or core.lower(), 'numeric')
    return out


# ---------------------------------------------------------------- molecule features

class MolCache:
    def __init__(self, env_radius=3):
        self.env_radius = env_radius
        self._f = {}

    def features(self, smiles):
        if smiles in self._f:
            return self._f[smiles]
        f = None
        m = Chem.MolFromSmiles(smiles)
        if m is not None:
            try:
                scaf = MurckoScaffold.GetScaffoldForMol(m)
                scaf_smi = Chem.MolToSmiles(scaf) if scaf.GetNumAtoms() else ''
            except Exception:
                scaf_smi = ''
            try:
                generic = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(
                    MurckoScaffold.GetScaffoldForMol(m))) if scaf_smi else ''
            except Exception:
                generic = ''
            ring_comp = collections.Counter(
                a.GetSymbol() for a in m.GetAtoms() if a.IsInRing() and a.GetSymbol() != 'C')
            bi = {}
            AllChem.GetMorganFingerprint(m, self.env_radius, bitInfo=bi)
            f = {
                'scaffold': scaf_smi,
                'generic_scaffold': generic,
                'ring_comp': ''.join('%s%d' % (e, ring_comp[e]) for e in sorted(ring_comp)) or 'none',
                'n_heavy': m.GetNumHeavyAtoms(),
                'bits': frozenset(bi),
            }
        self._f[smiles] = f
        return f

    def bit_fragment(self, smiles, bit):
        """Render one Morgan bit as a fragment SMILES, for a human reading the flag."""
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return None
        bi = {}
        AllChem.GetMorganFingerprint(m, self.env_radius, bitInfo=bi)
        if bit not in bi:
            return None
        atom, rad = max(bi[bit], key=lambda ar: ar[1])
        if rad == 0:
            return m.GetAtomWithIdx(atom).GetSymbol()
        env = Chem.FindAtomEnvironmentOfRadiusN(m, rad, atom)
        atoms = {atom}
        for b in env:
            bd = m.GetBondWithIdx(b)
            atoms.add(bd.GetBeginAtomIdx())
            atoms.add(bd.GetEndAtomIdx())
        try:
            return Chem.MolFragmentToSmiles(m, atomsToUse=sorted(atoms), bondsToUse=list(env),
                                            canonical=True)
        except Exception:
            return None


# ---------------------------------------------------------------- loading

def load_mappings(paths):
    """-> {doc_id: {label: smiles}} from the v9 answer keys (doc -> label -> [{smiles, molregno}])."""
    docs = {}
    multi = 0
    for p in paths:
        with open(p) as fh:
            key = json.load(fh)
        for doc, labels in key.items():
            if not isinstance(labels, dict):
                continue
            tgt = docs.setdefault(str(doc), {})
            for lab, ents in labels.items():
                smis = []
                for e in (ents or []):
                    if isinstance(e, dict) and e.get('smiles'):
                        smis.append(e['smiles'])
                    elif isinstance(e, str):
                        smis.append(e)
                if not smis:
                    continue
                if len(set(smis)) > 1:
                    multi += 1
                tgt[lab] = smis[0]
    return docs, multi


def load_known(task_path, audit_paths):
    """The audited mappings and their verdicts, for recall measurement.  Ground truth only."""
    if not task_path or not audit_paths:
        return {}
    try:
        task = json.load(open(task_path))
    except Exception:
        return {}
    byid = {r['record_id']: r for r in task.get('records', [])}
    out = {}
    for ap in audit_paths:
        try:
            a = json.load(open(ap))
        except Exception:
            continue
        for r in a.get('records', []):
            rid = r.get('record_id')
            v = r.get('verdict') or r.get('identity_verdict')
            if not rid or rid not in byid or not v:
                continue
            t = byid[rid]
            out[rid] = {'record_id': rid, 'doc_id': str(t.get('doc_id')),
                        'label': t.get('label'), 'verdict': v,
                        'molregno': t.get('molregno')}
    return out


# ---------------------------------------------------------------- series + anomalies

def build_series(docs, cache):
    series = []
    for doc, labels in sorted(docs.items()):
        stems = assign_stems(labels.keys())
        groups = collections.defaultdict(list)
        for lab, smi in labels.items():
            stem, kind = stems[lab]
            groups[(stem, kind)].append((lab, smi))
        for (stem, kind), members in sorted(groups.items()):
            rows = []
            for lab, smi in sorted(members):
                f = cache.features(smi)
                if f is None:
                    continue
                rows.append({'label': lab, 'smiles': smi, **f})
            if not rows:
                continue
            scaf = collections.Counter(r['scaffold'] for r in rows)
            dom, dom_n = scaf.most_common(1)[0]
            # A member can differ from the series' Murcko scaffold for two very different reasons:
            # its CORE is different, or it merely carries a ring in a side chain (Murcko keeps that
            # ring, so the scaffold string changes while the core is untouched). Hand-adjudication of
            # 12 flags found the second case was the majority of type-A false positives, so a member
            # that CONTAINS the series' dominant scaffold is recorded but not treated as a core
            # mismatch.
            domq = Chem.MolFromSmiles(dom) if dom else None
            core_out, super_out = [], []
            for r in rows:
                if r['scaffold'] == dom:
                    continue
                m = Chem.MolFromSmiles(r['smiles'])
                contains = bool(domq is not None and m is not None and domq.GetNumAtoms()
                                and m.HasSubstructMatch(domq))
                if contains:
                    super_out.append({'label': r['label'], 'smiles': r['smiles'],
                                      'scaffold': r['scaffold'], 'relation': 'side_chain_ring'})
                    continue
                # Hand-adjudication separated two kinds of core mismatch. The outlier whose own
                # scaffold is CONTAINED in the series consensus is missing part of the core -- a bare
                # ring where the series carries a whole pharmacophore -- which is what a synthetic
                # precursor looks like, and was the most convincing sub-class by hand. Everything
                # else is a core difference that a designed analogue can also produce.
                oq = Chem.MolFromSmiles(r['scaffold']) if r['scaffold'] else None
                truncated = bool(oq is not None and domq is not None and oq.GetNumAtoms()
                                 and domq.HasSubstructMatch(oq)
                                 and domq.GetNumAtoms() > oq.GetNumAtoms())
                core_out.append({'label': r['label'], 'smiles': r['smiles'],
                                 'scaffold': r['scaffold'],
                                 'relation': 'truncated_core' if truncated else 'different_core'})
            series.append({
                'doc_id': doc, 'stem': stem, 'stem_kind': kind,
                'n_members': len(rows),
                'n_distinct_scaffolds': len(scaf),
                'dominant_scaffold': dom,
                'dominant_fraction': dom_n / len(rows),
                'members': rows,
                'outliers': core_out,
                'n_core_mismatch': len(core_out),
                'n_scaffold_superset': len(super_out),
                'scaffold_superset_labels': [o['label'] for o in super_out],
            })
    return series


def flag_minority_scaffold(series, min_members, min_dom, max_out_frac):
    """(a) a few members of an otherwise consistent series sit on a different scaffold."""
    out = []
    for s in series:
        n, k = s['n_members'], len(s['outliers'])
        if n < min_members or k == 0:
            continue
        if s['dominant_fraction'] < min_dom or k / n > max_out_frac:
            continue
        if not s['dominant_scaffold']:
            continue  # acyclic series: Murcko says nothing
        n_trunc = sum(1 for o in s['outliers'] if o['relation'] == 'truncated_core')
        out.append({
            'type': ('A_truncated_core' if n_trunc else 'A_minority_scaffold'),
            'doc_id': s['doc_id'], 'stem': s['stem'],
            'n_members': n, 'dominant_fraction': round(s['dominant_fraction'], 3),
            'dominant_scaffold': s['dominant_scaffold'],
            'flagged_labels': [o['label'] for o in s['outliers']],
            'n_flagged': k,
            'n_truncated_core': n_trunc,
            'outlier_relations': {o['label']: o['relation'] for o in s['outliers']},
            'outlier_scaffolds': sorted({o['scaffold'] for o in s['outliers']}),
            'n_scaffold_superset_excluded': s['n_scaffold_superset'],
            'detail': ('%d of %d members have a CORE that does not contain the series consensus '
                       'scaffold (a further %d differ only by a side-chain ring and are not flagged)'
                       % (k, n, s['n_scaffold_superset'])),
            'score': round(s['dominant_fraction'] * math.log2(n) * (1 - k / n)
                           * (2.0 if n_trunc else 1.0), 3),
        })
    return out


def flag_series_specific_features(series, cache, min_members, min_in, max_out, min_rest,
                                  min_paper_mode):
    """(b) a feature uniform inside one series and rare across the rest of its paper.

    Feature vocabulary comes from the molecules, not from a list of known-bad groups:
      - Morgan atom environments (radius 3)  -> B1, gated on a sibling series that shares the
        series' dominant Murcko scaffold, i.e. the same chemotype carrying a constant extra piece.
      - ring heteroatom composition          -> B2, no chemotype gate.
    """
    bydoc = collections.defaultdict(list)
    for s in series:
        bydoc[s['doc_id']].append(s)

    out = []
    for doc, ss in bydoc.items():
        all_rows = [r for s in ss for r in s['members']]
        if len(all_rows) < min_members + min_rest:
            continue
        bit_total = collections.Counter()
        for r in all_rows:
            bit_total.update(r['bits'])
        comp_total = collections.Counter(r['ring_comp'] for r in all_rows)

        for s in ss:
            n = s['n_members']
            rest_n = len(all_rows) - n
            if n < min_members or rest_n < min_rest:
                continue
            rows = s['members']

            # ---- B2: ring heteroatom composition
            comp = collections.Counter(r['ring_comp'] for r in rows)
            c_val, c_n = comp.most_common(1)[0]
            rest_c = (comp_total[c_val] - c_n) / rest_n
            rest_mode = collections.Counter(
                r['ring_comp'] for s2 in ss if s2 is not s for r in s2['members']).most_common(1)
            rest_mode_frac = (rest_mode[0][1] / rest_n) if rest_mode else 0.0
            # The paper must itself have ONE dominant heterocycle for a deviation to mean anything;
            # in a paper of many unrelated chemotypes every series deviates and the signal is empty.
            if (c_val != 'none' and c_n / n >= min_in and rest_c <= max_out
                    and rest_mode_frac >= min_paper_mode):
                out.append({
                    'type': 'B2_ring_composition_outlier', 'doc_id': doc, 'stem': s['stem'],
                    'n_members': n, 'dominant_fraction': round(s['dominant_fraction'], 3),
                    'dominant_scaffold': s['dominant_scaffold'],
                    'feature': 'ring_heteroatoms=' + c_val,
                    'frac_in_series': round(c_n / n, 3), 'frac_in_rest_of_paper': round(rest_c, 3),
                    'paper_modal_feature': ('ring_heteroatoms=' + rest_mode[0][0]) if rest_mode else None,
                    'paper_modal_fraction': round(rest_mode_frac, 3),
                    'flagged_labels': [r['label'] for r in rows if r['ring_comp'] == c_val],
                    'n_flagged': c_n,
                    'detail': ('every member of this series carries ring heteroatoms %s, which '
                               '%.1f%% of the rest of the paper carries' % (c_val, 100 * rest_c)),
                    'score': round((c_n / n) * (1 - rest_c) * math.log2(n), 3),
                })

            # ---- B1: a constant extra fragment vs a same-chemotype sibling
            siblings = [s2 for s2 in ss
                        if s2 is not s and s2['dominant_scaffold'] == s['dominant_scaffold']
                        and s2['n_members'] >= min_members]
            if not siblings:
                continue
            in_series = collections.Counter()
            for r in rows:
                in_series.update(r['bits'])
            cand = []
            for bit, c in in_series.items():
                if c / n < min_in:
                    continue
                rest_frac = (bit_total[bit] - c) / rest_n
                if rest_frac > max_out:
                    continue
                sib_fracs = [sum(1 for r in s2['members'] if bit in r['bits']) / s2['n_members']
                             for s2 in siblings]
                # at least one sibling on the same chemotype must not carry it at all; a different
                # sibling carrying it too is expected (real protected intermediates exist) and must
                # not suppress the flag
                n_clean = sum(1 for f in sib_fracs if f <= max_out)
                if not n_clean:
                    continue
                cand.append((bit, c / n, rest_frac, min(sib_fracs), n_clean))
            if not cand:
                continue
            # render several distinguishing environments: one radius-3 environment alone is a poor
            # witness for a human, so report the largest few and let them read the set
            frags = []
            for bit, f_in, f_rest, f_sib, n_clean in sorted(cand, key=lambda x: (x[2], -x[1]))[:60]:
                fs = cache.bit_fragment(rows[0]['smiles'], bit)
                if fs:
                    frags.append((len(fs), fs, bit, f_in, f_rest, f_sib, n_clean))
            if not frags:
                continue
            frags.sort(reverse=True)
            seen, picked = set(), []
            for fr in frags:
                if fr[1] in seen:
                    continue
                seen.add(fr[1])
                picked.append(fr)
                if len(picked) == 5:
                    break
            _, fs, bit, f_in, f_rest, f_sib, n_clean = picked[0]
            out.append({
                'type': 'B1_sibling_uniform_fragment', 'doc_id': doc, 'stem': s['stem'],
                'n_members': n, 'dominant_fraction': round(s['dominant_fraction'], 3),
                'dominant_scaffold': s['dominant_scaffold'],
                'feature': 'fragment=' + fs,
                'witness_fragments': [{'fragment': fr[1], 'frac_in_series': round(fr[3], 3),
                                       'frac_in_rest_of_paper': round(fr[4], 3)} for fr in picked],
                'frac_in_series': round(f_in, 3), 'frac_in_rest_of_paper': round(f_rest, 3),
                'sibling_stems': [s2['stem'] for s2 in siblings],
                'min_frac_in_sibling': round(f_sib, 3),
                'n_siblings_without_fragment': n_clean,
                'n_distinguishing_environments': len(cand),
                'flagged_labels': [r['label'] for r in rows if bit in r['bits']],
                'n_flagged': sum(1 for r in rows if bit in r['bits']),
                'detail': ('every member carries %s; %d of %d sibling series on the SAME dominant '
                           'Murcko scaffold (%s) do not'
                           % (fs, n_clean, len(siblings),
                              ','.join(s2['stem'] for s2 in siblings[:4]))),
                'score': round(f_in * (1 - f_rest) * (1 - f_sib) * math.log2(n)
                               * min(n_clean, 3), 3),
            })
    return out


# ---------------------------------------------------------------- evaluation

def evaluate(anomalies, known, series):
    """Recall against the audited contradictions, with the reason for every miss.

    A contradiction counts as CAUGHT only if the audited label itself is in a flag's
    flagged_labels.  A flag on the right series but not the right label is reported separately
    as series-level, because it would not send a human to that record.
    """
    flags_by_label = collections.defaultdict(list)
    flags_by_series = collections.defaultdict(list)
    for a in anomalies:
        for lab in a['flagged_labels']:
            flags_by_label[(a['doc_id'], lab)].append(a['type'])
        flags_by_series[(a['doc_id'], a['stem'])].append(a['type'])

    stem_of = {}
    for s in series:
        for r in s['members']:
            stem_of[(s['doc_id'], r['label'])] = s['stem']

    rows = []
    for rid, k in sorted(known.items()):
        doc, lab = k['doc_id'], k['label']
        stem = stem_of.get((doc, lab))
        rows.append({
            'record_id': rid, 'doc_id': doc, 'label': lab, 'audit_verdict': k['verdict'],
            'stem': stem, 'in_corpus': (doc, lab) in stem_of,
            'flagged_label': sorted(set(flags_by_label.get((doc, lab), []))),
            'flagged_series': sorted(set(flags_by_series.get((doc, stem), []))) if stem else [],
        })
    contra = [r for r in rows if r['audit_verdict'] == 'contradicted']
    verified = [r for r in rows if r['audit_verdict'] == 'verified']
    return {
        'n_audited': len(rows),
        'n_contradicted': len(contra),
        'contradicted_caught_at_label': sum(1 for r in contra if r['flagged_label']),
        'contradicted_caught_at_series_only': sum(
            1 for r in contra if not r['flagged_label'] and r['flagged_series']),
        'n_verified': len(verified),
        'verified_flagged_at_label': sum(1 for r in verified if r['flagged_label']),
        'records': rows,
    }


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--key', action='append', required=True,
                    help='answer-key JSON: doc -> label -> [{smiles, molregno}] (repeatable)')
    ap.add_argument('--out', default='data/v9_series_check')
    ap.add_argument('--task', help='data/v9_identity/TASK.json, for recall measurement')
    ap.add_argument('--audit', action='append', default=[],
                    help='data/v9_identity/audit_N.json (repeatable)')
    ap.add_argument('--min-members-a', type=int, default=4)
    ap.add_argument('--min-members-b', type=int, default=5)
    ap.add_argument('--min-dominance', type=float, default=0.7)
    ap.add_argument('--max-outlier-frac', type=float, default=0.34)
    ap.add_argument('--min-in-series', type=float, default=0.9)
    ap.add_argument('--max-in-rest', type=float, default=0.10)
    ap.add_argument('--min-rest', type=int, default=20)
    ap.add_argument('--min-paper-mode', type=float, default=0.5,
                    help='B2 only: the rest of the paper must agree on one ring composition at '
                         'least this often, else a deviation is meaningless')
    ap.add_argument('--env-radius', type=int, default=3)
    ap.add_argument('--top', type=int, default=60, help='rows printed to stdout')
    a = ap.parse_args(argv)

    docs, n_multi = load_mappings(a.key)
    print('[load] %d papers, %d labels (%d labels map to >1 distinct structure; first used)'
          % (len(docs), sum(len(v) for v in docs.values()), n_multi), file=sys.stderr)

    cache = MolCache(env_radius=a.env_radius)
    series = build_series(docs, cache)
    print('[series] %d series over %d papers' % (len(series), len(docs)), file=sys.stderr)

    anomalies = flag_minority_scaffold(series, a.min_members_a, a.min_dominance,
                                       a.max_outlier_frac)
    anomalies += flag_series_specific_features(series, cache, a.min_members_b, a.min_in_series,
                                               a.max_in_rest, a.min_rest, a.min_paper_mode)
    anomalies.sort(key=lambda x: -x['score'])

    known = load_known(a.task, a.audit)
    ev = evaluate(anomalies, known, series) if known else None

    os.makedirs(a.out, exist_ok=True)
    kinds = collections.Counter(s['stem_kind'] for s in series)
    sized = [s for s in series if s['n_members'] >= a.min_members_a]
    summary = {
        'inputs': a.key,
        'thresholds': {k: getattr(a, k) for k in
                       ('min_members_a', 'min_members_b', 'min_dominance', 'max_outlier_frac',
                        'min_in_series', 'max_in_rest', 'min_rest', 'min_paper_mode',
                        'env_radius')},
        'n_papers': len(docs),
        'n_labels': sum(len(v) for v in docs.values()),
        'n_series': len(series),
        'n_series_by_stem_kind': dict(kinds),
        'n_series_ge_min_members': len(sized),
        'n_singleton_series': sum(1 for s in series if s['n_members'] == 1),
        'median_dominant_fraction_sized_series': (
            sorted(s['dominant_fraction'] for s in sized)[len(sized) // 2] if sized else None),
        'n_anomalies': len(anomalies),
        'n_anomalies_by_type': dict(collections.Counter(x['type'] for x in anomalies)),
        'n_papers_with_anomaly': len({x['doc_id'] for x in anomalies}),
        'n_structures_flagged': sum(x['n_flagged'] for x in anomalies),
        'evaluation_vs_audit': {k: v for k, v in (ev or {}).items() if k != 'records'},
        'DISCLAIMER': ('Anomaly-detection candidates for HUMAN verification only. This script does '
                       'not correct, rewrite or drop any structure, and a flag is not a verdict.'),
    }
    with open(os.path.join(a.out, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(a.out, 'anomalies.json'), 'w') as fh:
        json.dump(anomalies, fh, indent=2)
    with open(os.path.join(a.out, 'series_report.json'), 'w') as fh:
        json.dump([{k: v for k, v in s.items() if k != 'members'} for s in series], fh, indent=2)
    if ev:
        with open(os.path.join(a.out, 'evaluation_vs_audit.json'), 'w') as fh:
            json.dump(ev, fh, indent=2)
    with open(os.path.join(a.out, 'anomalies.tsv'), 'w') as fh:
        cols = ['score', 'type', 'doc_id', 'stem', 'n_members', 'n_flagged', 'dominant_fraction',
                'feature', 'frac_in_rest_of_paper', 'flagged_labels', 'detail']
        fh.write('\t'.join(cols) + '\n')
        for x in anomalies:
            fh.write('\t'.join(
                ','.join(map(str, x[c]))[:300] if isinstance(x.get(c), list) else str(x.get(c, ''))
                for c in cols) + '\n')

    print(json.dumps(summary, indent=2))
    # scores are comparable only within a type, so rank within type
    for t in {x['type'] for x in anomalies}:
        for i, x in enumerate([y for y in anomalies if y['type'] == t]):
            x['rank_within_type'] = i + 1
    if a.top:
        print('\nTOP CANDIDATES PER TYPE (for human verification -- NOT corrections)')
        for t in sorted({x['type'] for x in anomalies}):
            rows = [x for x in anomalies if x['type'] == t]
            print('\n  %s  (%d flags)' % (t, len(rows)))
            for x in rows[:a.top]:
                print('   %7.3f  doc_%-7s series %-10s n=%-4d flag=%-4d %s'
                      % (x['score'], x['doc_id'], x['stem'], x['n_members'], x['n_flagged'],
                         x.get('feature', x['detail'])[:88]))
    if ev:
        print('\nAGAINST THE AUDITED MAPPINGS')
        for r in ev['records']:
            if r['audit_verdict'] == 'contradicted' or r['flagged_label']:
                print('  %-5s doc_%-7s %-22s %-14s stem=%-8s label_flags=%s series_flags=%s'
                      % (r['record_id'], r['doc_id'], r['label'], r['audit_verdict'],
                         r['stem'], r['flagged_label'] or '-', r['flagged_series'] or '-'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
