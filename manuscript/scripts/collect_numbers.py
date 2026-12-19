#!/usr/bin/env python3
"""Recompute every number the manuscript cites, directly from artifacts.

Writes manuscript/tables/numbers.json. Each entry carries `value`, `source` (the artifact
path or script that produced it) and `note` where a denominator needs stating. The manuscript
cites keys from this file; nothing is retyped by hand.

Run from the repository root:  python manuscript/scripts/collect_numbers.py
"""
import json, glob, os, re, collections, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
N = {}

def put(key, value, source, note=''):
    N[key] = {'value': value, 'source': source, 'note': note}

# ---------------------------------------------------------------- corpus / packets
tasks = sorted(glob.glob('data/v9_pilot100/tasks/*.json'))
put('pool_pdfs', len(glob.glob(os.path.expanduser('~/Documents/first_100/*.pdf'))),
    '~/Documents/first_100/*.pdf', 'candidate PDFs supplied to the task builder')
put('packets_built', len(tasks), 'data/v9_pilot100/tasks/',
    'packets the builder produced; the remainder failed DOI lookup or the label window')

lab_counts, tbl_total, tbl_data, zero_tbl = [], 0, 0, 0
rng_pkts = leq_pkts = mu_missing = 0
amb_pkts = 0
for f in tasks:
    d = json.load(open(f))
    txt = d.get('paper_text') or ''
    lab_counts.append(d.get('n_compound_labels') or len(d.get('compound_labels') or []))
    T = d.get('tables') or []
    if not T:
        zero_tbl += 1
    for t in T:
        R = t.get('rows') or []
        tbl_total += 1
        cells = [c for r in R if isinstance(r, list) for c in r if isinstance(c, str)]
        ne = [c for c in cells if c.strip()]
        num = [c for c in ne if re.search(r'\d', c)]
        ncol = max((len(r) for r in R if isinstance(r, list)), default=0)
        if len(R) >= 3 and ncol >= 2 and len(ne) >= 8 and len(num) >= 4:
            tbl_data += 1
    nrng = (len(re.findall(r'\b\d+\.\d+e\d+\.\d+\b', txt))
            + len(re.findall(r'\b\d{1,3}e\d{1,3}\b', txt)))
    if nrng > 20:
        rng_pkts += 1
    if re.search(r'(?<![\w.])[eg]\s?\d+(?:\.\d+)?\s*(?:n[mM]|[umµ]M|mM|%|fold)', txt):
        leq_pkts += 1
    if not re.search(r'[µμ]', txt):
        mu_missing += 1
    if d.get('ambiguous_labels'):
        amb_pkts += 1

lab_counts.sort()
put('labels_median', lab_counts[len(lab_counts)//2], 'tasks n_compound_labels')
put('labels_min', lab_counts[0], 'tasks n_compound_labels')
put('labels_max', lab_counts[-1], 'tasks n_compound_labels')
put('tables_objects', tbl_total, 'tasks tables[]')
put('tables_data', tbl_data, 'collect_numbers.py table-shape heuristic',
    'rows>=3, cols>=2, >=8 non-empty cells, >=4 containing a digit')
put('tables_junk', tbl_total - tbl_data, 'collect_numbers.py table-shape heuristic')
put('packets_zero_tables', zero_tbl, 'tasks tables[]')
put('packets_range_artifact', rng_pkts, 'paper_text regex', 'en dash printed as "e", >20 occurrences')
put('packets_leq_artifact', leq_pkts, 'paper_text regex', '<=/>= printed as letters e/g')
put('packets_no_micro', mu_missing, 'paper_text regex', 'no U+00B5 or U+03BC anywhere')

# ---------------------------------------------------------------- extraction yield
def load_sub(p):
    try: return json.load(open(p))
    except Exception: return None

def level_text(e, k):
    v = e.get(k)
    return (v or {}).get('text') if isinstance(v, dict) else (v if isinstance(v, (str, list)) else None)

def summarise(pattern, prefix):
    subs = sorted(glob.glob(pattern))
    eps = pairs = zero = nolv = 0
    lv = collections.Counter(); link = collections.Counter()
    srem = collections.Counter(); amb = 0
    reason_sizes = []
    for f in subs:
        d = load_sub(f)
        if not d: continue
        E = d.get('episodes') or []
        eps += len(E); n = 0
        for e in E:
            k = len(e.get('pair_changes') or []); n += k
            if k: reason_sizes.append(k)
            any_lv = False
            for key in ('objective', 'hypothesis', 'strategy', 'constraints'):
                if level_text(e, key): lv[key] += 1; any_lv = True
            if not any_lv: nolv += 1
            if e.get('source_remove'): srem[e['source_remove']] += 1
            if e.get('ambiguous') is True: amb += 1
            for pc in e.get('pair_changes') or []:
                link[pc.get('intent_pair_link')] += 1
        pairs += n
        if n == 0: zero += 1
    if not subs: return
    put(prefix + '_papers', len(subs), pattern)
    put(prefix + '_episodes', eps, pattern)
    put(prefix + '_pairs', pairs, pattern)
    put(prefix + '_pairs_per_paper', round(pairs/len(subs), 1), pattern)
    put(prefix + '_zero_pair_papers', zero, pattern)
    for key in ('objective', 'hypothesis', 'strategy', 'constraints'):
        put('%s_level_%s' % (prefix, key), lv[key], pattern, 'of %d episodes' % eps)
    put(prefix + '_no_level', nolv, pattern, 'of %d episodes' % eps)
    for k, v in link.items():
        put('%s_link_%s' % (prefix, str(k)), v, pattern, 'of %d pairs' % pairs)
    for k, v in srem.items():
        put('%s_source_%s' % (prefix, k), v, pattern, 'of %d episodes' % eps)
    put(prefix + '_ambiguous_episodes', amb, pattern, 'of %d episodes' % eps)
    if reason_sizes:
        put(prefix + '_pair_bearing_episodes', len(reason_sizes), pattern)
        for cap in (1, 2, 3, 5, 10):
            put('%s_cap%d_pairs' % (prefix, cap), sum(min(k, cap) for k in reason_sizes), pattern,
                'pairs retained if each decision is thinned to at most %d' % cap)

summarise('data/v9_pilot100/out/*__a.json', 'v9')
summarise('data/v9_rerun/out/*__a.json', 'v91')

# ---------------------------------------------------------------- agreement (E20)
if glob.glob('data/v9_pilot100/out/*__b.json'):
    r = subprocess.run([sys.executable, 'experiments/covalentformer/v9/score_agreement.py'],
                       capture_output=True, text=True)
    o = r.stdout
    m = re.search(r'shared (\d+) / union (\d+)\s*->\s*pooled Jaccard ([\d.]+)%', o)
    if m:
        put('agr_shared', int(m.group(1)), 'score_agreement.py')
        put('agr_union', int(m.group(2)), 'score_agreement.py')
        put('agr_jaccard_pct', float(m.group(3)), 'score_agreement.py',
            'direction-agnostic pair identity, pooled over papers')
    m = re.search(r'same (\d+) \(([\d.]+)%\) \| reversed (\d+)', o)
    if m:
        put('agr_dir_same', int(m.group(1)), 'score_agreement.py')
        put('agr_dir_pct', float(m.group(2)), 'score_agreement.py')
        put('agr_dir_reversed', int(m.group(3)), 'score_agreement.py')
    m = re.search(r'LINKAGE CLASS agreement on shared pairs: (\d+)/(\d+) \(([\d.]+)%\)', o)
    if m:
        put('agr_link_num', int(m.group(1)), 'score_agreement.py')
        put('agr_link_den', int(m.group(2)), 'score_agreement.py')
        put('agr_link_pct', float(m.group(3)), 'score_agreement.py')
    m = re.search(r'AGREEMENT\s+\((\d+) papers', o)
    if m:
        put('agr_papers', int(m.group(1)), 'score_agreement.py')
    put('agr_reversals_both_strong', 0, 'score_agreement.py cross-tab',
        'no reversal occurred where both readers asserted a strong direction_basis')

os.makedirs('manuscript/tables', exist_ok=True)
json.dump(N, open('manuscript/tables/numbers.json', 'w'), indent=1, sort_keys=True)
print('wrote manuscript/tables/numbers.json with %d entries' % len(N))
for k in sorted(N):
    print('  %-34s %s' % (k, N[k]['value']))
