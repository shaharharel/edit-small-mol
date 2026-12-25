"""Quality metrics for v6/v7/v8 rationale text on the SAME 775 matched pairs.

This is the matched-pair version of compare_v6_v7_v8.py. That script compares the three contracts
on the same PAPERS, so a difference can still come from which pairs each generation happened to
pick. Here every number is computed on one set of pairs that all three described, so the only thing
varying is the contract.

THE TWO METRICS THAT DECIDE WHETHER A ROW IS TRAINABLE:
  * LEAK -- paper-internal knowledge (compound labels, table/scheme refs, measured potencies,
    attribution to the authors). A row that leaks teaches the model to recite a result it will not
    have at generation time. This is the v7 defect and the reason v7 was rewritten.
  * REUSE -- one sentence pasted across many pairs of a paper. A reused sentence cannot be the
    reason for a particular edit; at the extreme it is a per-paper constant, and a model trained on
    it learns to identify the paper rather than to reason about the edit.

LENGTH IS A CONFOUND, NOT A RESULT. v8 is 2.4x longer than v6, and almost every quality regex fires
more often in longer text, so a raw rate comparison flatters whichever contract is wordiest. Every
rate is therefore also reported per 100 words, and `mech_per_100w` is the one to read.
"""
import argparse
import collections
import json
import re

MECH = re.compile(r'\b(hydrogen[- ]bond|H[- ]bond|salt bridge|pi[- ]stack|π|chelat|coordinat|'
                  r'dipole|lone pair|basicity|pKa|cLogP|logP|lipophilic|polar surface|solubilit|'
                  r'metabolic|labile|clearance|permeabilit|efflux|P-?gp|steric|twist|out of plane|'
                  r'conformation|rigidif|planar|dihedral|van der Waals|vdW|desolvat|buried|'
                  r'occupy|fill|reach|extend toward|point toward|displace|shield|block)\b', re.I)
EXPLORE = re.compile(r'\b(to (find|see|determine|establish|map|measure|assess|test|probe|explore|'
                     r'define|gauge)\b|\b(walk|scan|step|vary|sweep|cycle)\s+(a|the|one|single|each)\b'
                     r'|which (position|group|substituent|feature|variant)\b'
                     r'|how (far|long|much|many)\b|one at a time|broadly define)', re.I)
LABEL = re.compile(r'\b(compounds?|analogues?|derivatives?|examples?|entry|entries|series|'
                   r'tables?|schemes?|figures?|isomers?)\s+\d+[a-z]?\b|\b[Rr]\d\b', re.I)
MEASURED = re.compile(r'\b\d+(?:\.\d+)?\s*(?:nM|uM|µM|pM|mM)\b|\b\d+(?:\.\d+)?[- ]?fold\b|'
                      r'\b(?:IC50|EC50|Ki|Kd|pIC50|t1/2|half-life)\b', re.I)
ATTRIB = re.compile(r'\b(the authors?|they (?:reasoned|found|showed|observed)|reported(?:ly)?|'
                    r'it was found|was rationalized)\b', re.I)
OUTCOME = re.compile(r'\b(was|were|proved|turned out|resulted in|led to|showed|gave|retained|lost|'
                     r'improved|increased|decreased|dropped|fell|rose)\b.{0,40}'
                     r'\b(potent|potency|activ|selectiv|fold|loss|gain|better|worse|equipotent)',
                     re.I)
IMPERATIVE = re.compile(r'^(keep|put|move|join|add|remove|replace|swap|walk|extend|cap|block|'
                        r'shorten|lengthen|contract|expand|trim|install|hang|leave|avoid|retain|'
                        r'close|open|flip|invert|reduce|oxidis|oxidiz|methylat|fluorinat)', re.I)


def stats(texts, by_doc):
    n = max(1, len(texts))
    words = [len(t.split()) for t in texts]
    tot_w = max(1, sum(words))
    # reuse: share of rows whose text is a duplicate of another row's text in the SAME paper
    dup = 0
    for doc, ts in by_doc.items():
        c = collections.Counter(ts)
        dup += sum(v for v in c.values() if v > 1)
    leak = [bool(LABEL.search(t) or MEASURED.search(t) or ATTRIB.search(t)) for t in texts]
    return {
        'n': len(texts),
        'mean_words': round(sum(words) / n, 1),
        'median_words': sorted(words)[len(words) // 2] if words else 0,
        'distinct_pct': round(100.0 * len(set(texts)) / n, 1),
        'reused_within_paper_pct': round(100.0 * dup / n, 1),
        'leak_any_pct': round(100.0 * sum(leak) / n, 1),
        'leak_compound_label_pct': round(100.0 * sum(bool(LABEL.search(t)) for t in texts) / n, 1),
        'leak_measured_value_pct': round(100.0 * sum(bool(MEASURED.search(t)) for t in texts) / n, 1),
        'leak_author_attrib_pct': round(100.0 * sum(bool(ATTRIB.search(t)) for t in texts) / n, 1),
        'reports_outcome_pct': round(100.0 * sum(bool(OUTCOME.search(t)) for t in texts) / n, 1),
        'mechanism_pct': round(100.0 * sum(bool(MECH.search(t)) for t in texts) / n, 1),
        'exploratory_pct': round(100.0 * sum(bool(EXPLORE.search(t)) for t in texts) / n, 1),
        'starts_imperative_pct': round(100.0 * sum(bool(IMPERATIVE.search(t.strip())) for t in texts) / n, 1),
        # length-normalised: the only fair way to compare a 13-word contract with a 33-word one
        'mech_per_100w': round(100.0 * sum(len(MECH.findall(t)) for t in texts) / tot_w, 2),
        'leak_markers_per_100w': round(100.0 * sum(
            len(LABEL.findall(t)) + len(MEASURED.findall(t)) + len(ATTRIB.findall(t))
            for t in texts) / tot_w, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--join', default='results/v8/pair_join_v6_v7_v8.json')
    ap.add_argument('--out', default='results/v8/shared_pair_quality.json')
    a = ap.parse_args()
    rows = json.load(open(a.join))['rows']

    res = {'n_shared_pairs': len(rows), 'n_papers': len({r['doc_id'] for r in rows}), 'arms': {}}
    for arm in ('v6', 'v7', 'v8'):
        texts = [r[arm] for r in rows]
        by_doc = collections.defaultdict(list)
        for r in rows:
            by_doc[r['doc_id']].append(r[arm])
        res['arms'][arm] = stats(texts, by_doc)

    # v8's own self-reported flags on these same pairs: the contract asks the labeller to mark a
    # pair it cannot explain prospectively, which is a quality signal no regex can recover.
    res['v8_flags'] = {
        'field_series_rule': sum(r['v8_field'] == 'series_rule' for r in rows),
        'field_rationale_prospective': sum(r['v8_field'] == 'rationale_prospective' for r in rows),
        'probe_only': sum(bool(r['v8_probe_only']) for r in rows),
        'not_a_design_pair': sum(bool(r['v8_not_a_design_pair']) for r in rows),
        'hypothesis_contradicted': sum(bool(r['v8_hypothesis_contradicted']) for r in rows),
        'applies_to_this_pair': sum(r['v8_applies_to'] == 'this pair' for r in rows),
        'applies_to_series': sum(r['v8_applies_to'] == 'series' for r in rows),
    }
    res['v7_flags'] = {
        'applies_to_this_pair': sum(r['v7_applies_to'] == 'this pair' for r in rows),
        'applies_to_series': sum(r['v7_applies_to'] == 'series' for r in rows),
        'has_quote': sum(bool(r['v7_quote']) for r in rows),
    }

    json.dump(res, open(a.out, 'w'), indent=1)
    keys = list(res['arms']['v6'])
    print('%d shared pairs over %d papers\n' % (res['n_shared_pairs'], res['n_papers']))
    print('%-28s %10s %10s %10s' % ('metric', 'v6', 'v7', 'v8'))
    for k in keys:
        print('%-28s %10s %10s %10s'
              % (k, res['arms']['v6'][k], res['arms']['v7'][k], res['arms']['v8'][k]))
    print('\nv8 flags:', json.dumps(res['v8_flags']))
    print('v7 flags:', json.dumps(res['v7_flags']))
    print('\nwrote', a.out)


if __name__ == '__main__':
    main()
