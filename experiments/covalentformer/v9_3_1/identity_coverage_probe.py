#!/usr/bin/env python3
"""Can a pair endpoint be resolved to a STRUCTURE at all? -- coverage, reported apart from accuracy.

The v9.3.1 external record carries bare compound labels ('7', '19c'). Nothing in the external
pipeline joins those labels to a structure, so "identity verified" has meant 'the label exists in
the paper'. This probe asks the separate, prior question: FOR WHAT FRACTION OF ENDPOINTS DOES A
STRUCTURE EXIST TO BE VERIFIED AGAINST?

It reproduces the production resolution exactly and adds nothing:
  * the label -> molecule table of build_v9_tasks.py (ChEMBL compound_records.compound_key joined
    to compound_structures.canonical_smiles, per ChEMBL doc_id)
  * the lookup of score_all.py: exact spelling first, case-folded fallback only where no two
    distinct structures claim the folded spelling (doc_16893 prints `7l` and `7L` as different
    compounds).

READS ONLY. Writes one report to the path given by --out; touches no packet, answer or audit file.
Run with python3 -I: the answer directories are untrusted.
"""
from __future__ import annotations
import argparse, collections, glob, json, os, re, sqlite3


def doc_num(x):
    s = str(x or '').strip()
    m = re.match(r'^doc[_-]?(\d+)$', s, re.I)
    return m.group(1) if m else s


def chembl_key(db, doc_ids):
    """label -> [smiles] per doc, by the production query."""
    cx = sqlite3.connect('file:%s?mode=ro' % db, uri=True)
    key = {}
    for d in doc_ids:
        rows = cx.execute(
            '''select cr.compound_key, cs.canonical_smiles
               from compound_records cr
               left join compound_structures cs on cs.molregno = cr.molregno
               where cr.doc_id = ? and cr.compound_key is not null''', (int(d),)).fetchall()
        m = collections.defaultdict(list)
        for k, s in rows:
            m[str(k)].append(s)
        key[str(d)] = dict(m)
    cx.close()
    return key


def build_label_index(labels):
    exact, folded = {}, {}
    for lab, sms in (labels or {}).items():
        sm = [s for s in (sms or []) if s]
        if not sm:
            continue
        exact[str(lab)] = sm[0]
        f = str(lab).strip().lower()
        if f in folded and folded[f] is not None and folded[f] != sm[0]:
            folded[f] = None
        elif f not in folded:
            folded[f] = sm[0]
    return exact, folded


def resolve(index, label):
    exact, folded = index
    k = str(label if label is not None else '')
    if k in exact:
        return exact[k], 'exact'
    f = k.strip().lower()
    if f in folded:
        return (folded[f], 'folded') if folded[f] else (None, 'folded_collision')
    return None, 'absent_from_chembl_labels'


ENANT = re.compile(r'^\s*[\(\[]\s*[+\-−RSrs,/ ]{1,8}\s*[\)\]]')
RANGEY = re.compile(r'[–—\-]|/|,| and | or ', re.I)


def why(label, packet, chembl_labels):
    """Why an endpoint does not resolve -- checkable reasons, in priority order.

    Measured on the 50-paper cohort: EVERY unresolved endpoint in either arm is a compound
    label the paper prints but ChEMBL never curated for that document (ChEMBL registers only
    the compounds that carry activity data in the paper). None is OCR damage, a stereo-prefixed
    label such as `(-)-24b`, or a figure-only label -- those spellings ARE in the curation
    (doc_74365 curates `(+)-24b` and `(-)-[11C]24b` verbatim) and they resolve.
    """
    s = str(label or '').strip()
    if not s:
        return 'empty_label'
    if s in (packet.get('compound_labels') or []):
        return 'in_packet_label_list_but_chembl_has_no_structure'
    if ENANT.match(s):
        return 'stereo_prefixed_label_not_curated'
    if RANGEY.search(s) and len(s) > 2:
        return 'multi_or_range_label'
    if len(s) > 12 or (re.fullmatch(r'[A-Za-z]{2,}[\w\-]*', s) and not re.search(r'\d', s)):
        return 'name_or_word_not_a_numbered_label'
    return 'author_label_never_curated_in_chembl_for_this_doc'


def arm(answers_glob, tasks, key):
    first = {}
    for f in sorted(glob.glob(answers_glob)):
        if f.endswith('.meta.json'):
            continue
        p = os.path.basename(f)[:-5]
        first.setdefault(p, f)                  # FIRST reading per paper
    counts = collections.Counter()
    reasons = collections.Counter()
    unres = []
    per_paper = {}
    for paper, f in sorted(first.items()):
        pkt = json.load(open(os.path.join(tasks, paper + '.json')))
        idx = build_label_index(key.get(doc_num(paper), {}))
        d = json.load(open(f))
        pc = collections.Counter()
        for e in (d.get('episodes') or []):
            for i, p in enumerate(e.get('pair_changes') or []):
                for side in ('before', 'after'):
                    lab = p.get(side)
                    sm, how = resolve(idx, lab)
                    counts[how] += 1
                    pc['resolved' if sm else 'unresolved'] += 1
                    if not sm:
                        r = why(lab, pkt, idx)
                        reasons[r] += 1
                        unres.append({'paper': paper, 'episode': e.get('episode_id'),
                                      'pair': i, 'side': side, 'label': lab,
                                      'how': how, 'reason': r})
        per_paper[paper] = dict(pc)
    total = sum(counts.values())
    resolved = counts['exact'] + counts['folded']
    return {'endpoints_total': total, 'resolved': resolved,
            'unresolved': total - resolved,
            'resolved_pct': round(100.0 * resolved / total, 2) if total else None,
            'by_mechanism': dict(counts), 'unresolved_reasons': dict(reasons.most_common()),
            'per_paper': per_paper, 'unresolved_examples': unres}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', required=True)
    ap.add_argument('--db', required=True)
    ap.add_argument('--arm', action='append', required=True, metavar='NAME=GLOB')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    docs = sorted({doc_num(os.path.basename(f)[:-5])
                   for f in glob.glob(os.path.join(a.tasks, 'doc_*.json'))})
    key = chembl_key(a.db, docs)
    rep = {'tasks': a.tasks, 'n_papers': len(docs), 'db': a.db,
           'chembl_labels_total': sum(len(v) for v in key.values()),
           'chembl_labels_with_structure': sum(
               sum(1 for s in v.values() if any(s)) for v in key.values()),
           'arms': {}}
    for spec in a.arm:
        name, g = spec.split('=', 1)
        rep['arms'][name] = arm(g, a.tasks, key)
    with open(a.out, 'w') as fh:
        json.dump(rep, fh, indent=1)
    for n, r in rep['arms'].items():
        print('%-10s endpoints=%4d resolved=%4d (%5.2f%%) unresolved=%3d'
              % (n, r['endpoints_total'], r['resolved'], r['resolved_pct'], r['unresolved']))
        for k, v in list(r['unresolved_reasons'].items())[:6]:
            print('            %-42s %d' % (k, v))
    print('report -> %s' % a.out)


if __name__ == '__main__':
    main()
