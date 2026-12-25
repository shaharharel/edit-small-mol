"""Three-way comparison of the v6, v7 and v8 extractions on the SAME papers.

WHY THE PAPER SET MATTERS. v6 holds 2,971 documents and v7 ~2,926, so a comparison on whatever
each version happens to contain measures corpus composition, not brief quality. This restricts to
the intersection with the v8 round-70 papers, where all three versions saw the same literature.

WHAT IS AND IS NOT COMPARABLE:
  * COMPARABLE -- properties of the rationale TEXT: does it state a purpose, does it commit to a
    mechanism for the specific edit, does it carry paper-only knowledge, how often is one sentence
    reused across rows.
  * NOT COMPARABLE -- raw pair yield. Every v8 task is capped at 12 pairs while v6 has up to 112
    on the same paper, so "v8 produced fewer rows" is an artefact of the task builder. The ratio is
    printed so the artefact is visible rather than mistaken for a finding.

The commitment test is the one that matters and the one my earlier checker got wrong. It reported
13.4% probe-only by looking for a short list of probing verbs plus the ABSENCE of a commit word,
so "walk a substituent around the ring to find which position the pocket prefers" passed on the
word "pocket" while committing to nothing. Here a row counts as committed only if it asserts a
physical mechanism, and exploratory phrasing is detected on its own.
"""
import argparse
import collections
import csv
import glob
import json
import os
import re

csv.field_size_limit(10 ** 7)

# asserts a specific physical reason THIS edit should work
MECH = re.compile(r'\b(hydrogen[- ]bond|H[- ]bond|salt bridge|pi[- ]stack|π|chelat|coordinat|'
                  r'dipole|lone pair|basicity|pKa|cLogP|logP|lipophilic|polar surface|solubilit|'
                  r'metabolic|labile|clearance|permeabilit|efflux|P-?gp|steric|twist|out of plane|'
                  r'conformation|rigidif|planar|dihedral|van der Waals|vdW|desolvat|buried|'
                  r'occupy|fill|reach|extend toward|point toward|displace|shield|block)\b', re.I)
# the goal is to DISCOVER what the pocket wants, not to exploit a known feature
EXPLORE = re.compile(r'\b(to (find|see|determine|establish|map|measure|assess|test|probe|explore|'
                     r'define|gauge)\b|\b(walk|scan|step|vary|sweep|cycle)\s+(a|the|one|single|each)\b'
                     r'|which (position|group|substituent|feature|variant)\b'
                     r'|how (far|long|much|many)\b|one at a time|broadly define)', re.I)
PURPOSE = re.compile(r'\b(to |in order to|so that|thereby|aim|intend|improve|increase|reduce|block|'
                     r'avoid|enhance|exploit|fill|gain|probe|measure|restrict|rigidif|lower|raise|'
                     r'prevent|retain|maintain|confer|because|since|would|should)\b', re.I)
# paper-only knowledge: the v7 defect
PAPER_LOCAL = re.compile(r'\b(compounds?|analogues?|derivatives?|examples?|entry|entries|series|'
                         r'tables?|schemes?|figures?|isomers?)\s+\d+[a-z]?\b|\b[Rr]\d\b', re.I)
MEASURED = re.compile(r'\b\d+(?:\.\d+)?\s*(?:nM|uM|µM|pM|mM)\b|\b\d+(?:\.\d+)?[- ]?fold\b|'
                      r'\b(?:IC50|EC50|Ki|Kd|pIC50|t1/2|half-life)\b', re.I)
ATTRIB = re.compile(r'\b(the authors?|they (?:reasoned|found|showed|observed)|reported(?:ly)?|'
                    r'it was found|was rationalized)\b', re.I)


def pct(pat, xs):
    return 100.0 * sum(1 for s in xs if pat.search(s)) / max(1, len(xs))


def load_v8(d):
    out = collections.defaultdict(list)
    for f in glob.glob(os.path.join(d, '*.jsonl')):
        doc = os.path.basename(f).replace('paper_', '').replace('.jsonl', '')
        for l in open(f):
            if not l.strip():
                continue
            try:
                out[doc].append(json.loads(l))
            except Exception:
                pass
    return out


def load_v7(root, docs):
    """v7 answers: ONE file per paper under answers/, each line {pair_id, rationale, quote, ...}.

    An earlier version of this function globbed root/**/* and so ingested the `tasks/` tree as
    well, whose files carry the whole paper plus a `pairs` array. That produced 35,828 "v7
    rationales" from 40 papers (896 per paper) at 0.3% distinct -- the tell that it was reading
    task material, not answers. Restricted to answers/ and to the `rationale` field.
    """
    out = collections.defaultdict(list)
    ans = os.path.join(root, 'answers')
    if not os.path.isdir(ans):
        return out
    for doc in docs:
        f = os.path.join(ans, 'paper_%s.jsonl' % doc)
        if not os.path.exists(f):
            continue
        for l in open(f):
            if not l.strip():
                continue
            try:
                out[doc].append(json.loads(l))
            except Exception:
                pass
    return out


def text_of(r, keys):
    for k in keys:
        v = r.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v8', default='data/v8_round70/answers')
    ap.add_argument('--v7-root', default=os.path.expanduser(
        '~/Downloads/covalentformer_labelling_task/lit_v7_3k_SEND'))
    ap.add_argument('--v6-csv', default='data/lit_extract/v6_pairs_resolved.csv')
    ap.add_argument('--out', default='results/v8/compare_v6_v7_v8.json')
    a = ap.parse_args()

    v8 = load_v8(a.v8)
    docs = set(v8)
    if not docs:
        raise SystemExit('no v8 answers yet')

    v7 = load_v7(a.v7_root, docs) if os.path.isdir(a.v7_root) else {}
    v6 = collections.defaultdict(list)
    if os.path.exists(a.v6_csv):
        for x in csv.DictReader(open(a.v6_csv)):
            if x.get('doc_id') in docs:
                v6[x['doc_id']].append(x)

    shared = sorted(docs & set(v6)) if v6 else []
    print('PAPER SETS')
    print('  v8 round70 papers           : %d' % len(docs))
    print('  of those, present in v6     : %d' % len(shared))
    print('  of those, present in v7     : %d' % len(docs & set(v7)))
    print()

    sets = {}
    sets['v8'] = [text_of(r, ('rationale_prospective',)) for d in docs for r in v8[d]]
    sets['v8'] = [s for s in sets['v8'] if s]
    if v6:
        sets['v6'] = [text_of(r, ('purpose', 'sentence', 'reason', 'intent_type'))
                      for d in shared for r in v6[d]]
        sets['v6'] = [s for s in sets['v6'] if s]
    if v7:
        sets['v7'] = [text_of(r, ('rationale',))
                      for d in (docs & set(v7)) for r in v7[d]]
        sets['v7'] = [s for s in sets['v7'] if s]

    print('RATIONALE TEXT PROPERTIES (same papers; higher is better except the paper-only rows)')
    hdr = '  %-34s' + ''.join('%9s' % k for k in sets)
    print(hdr % 'metric')
    rows = [
        ('n rationales', lambda xs: len(xs)),
        ('has a purpose clause %', lambda xs: pct(PURPOSE, xs)),
        ('asserts a mechanism %', lambda xs: pct(MECH, xs)),
        ('exploratory phrasing %', lambda xs: pct(EXPLORE, xs)),
        ('paper compound label %', lambda xs: pct(PAPER_LOCAL, xs)),
        ('measured outcome %', lambda xs: pct(MEASURED, xs)),
        ('attribution to authors %', lambda xs: pct(ATTRIB, xs)),
        ('mean words', lambda xs: sum(len(s.split()) for s in xs) / max(1, len(xs))),
        ('distinct %', lambda xs: 100.0 * len(set(xs)) / max(1, len(xs))),
    ]
    summary = {}
    for name, fn in rows:
        line = '  %-34s' % name
        for k, xs in sets.items():
            v = fn(xs)
            line += ('%9.1f' % v) if isinstance(v, float) else ('%9d' % v)
            summary.setdefault(k, {})[name] = v
        print(line)

    print()
    print('PAIR YIELD -- NOT a quality measure, shown so the 12-pair task cap stays visible')
    if shared:
        n6 = sum(len(v6[d]) for d in shared)
        n8 = sum(len(v8[d]) for d in shared)
        print('  v6 pairs on shared papers   : %d' % n6)
        print('  v8 pairs on shared papers   : %d  (ratio %.2f)' % (n8, n8 / max(1, n6)))
        print('  every v8 task is capped at 12 pairs, so this ratio is a builder artefact')

    print()
    print('v8-ONLY FIELDS (no counterpart in v6/v7, which is the point of them)')
    allr = [r for d in docs for r in v8[d]]
    po = sum(1 for r in allr if r.get('probe_only'))
    sr = sum(1 for r in allr if (r.get('series_rule') or '').strip())
    opt = sum(1 for r in allr if any(r.get(k) for k in
              ('not_a_design_pair', 'no_reason_in_paper', 'direction_wrong')))
    sr_on_opt = sum(1 for r in allr if (r.get('series_rule') or '').strip()
                    and any(r.get(k) for k in ('not_a_design_pair', 'no_reason_in_paper')))
    hc = sum(1 for r in allr if r.get('hypothesis_contradicted'))
    print('  rows                        : %d' % len(allr))
    print('  probe_only (honest, uninvented) : %d (%.0f%%)' % (po, 100.0 * po / max(1, len(allr))))
    print('  carries a series_rule       : %d (%.0f%%)' % (sr, 100.0 * sr / max(1, len(allr))))
    print('  opted out                   : %d' % opt)
    print('  series_rule ON an opt-out   : %d  <- knowledge v6/v7 discarded entirely' % sr_on_opt)
    print('  hypothesis_contradicted     : %d' % hc)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({'papers': {'v8': len(docs), 'shared_v6': len(shared),
                          'shared_v7': len(docs & set(v7))},
               'text_properties': summary,
               'v8_fields': {'rows': len(allr), 'probe_only': po, 'series_rule': sr,
                             'opted_out': opt, 'series_rule_on_optout': sr_on_opt,
                             'hypothesis_contradicted': hc}},
              open(a.out, 'w'), indent=1)
    print()
    print('  wrote %s' % a.out)


if __name__ == '__main__':
    main()
