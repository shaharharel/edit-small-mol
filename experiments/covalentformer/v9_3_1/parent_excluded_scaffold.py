"""Scaffold recovery WITH and WITHOUT exact parent copies, plus paired intervals for NOVEL.

The implementations INCLUDE parent copies (scaffold_strata.py:197 takes stream[q][:K] entire;
e2dev_full_table.py uses `got` unfiltered). This reports both so the causal claim is testable
rather than asserted, and the metric is NOT adjusted to make any explanation hold.
"""
import json, random, collections, sys
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog("rdApp.*")

def canon(s):
    m = Chem.MolFromSmiles(str(s)) if s else None
    return Chem.MolToSmiles(m) if m else None

def scaf(s):
    m = Chem.MolFromSmiles(str(s)) if s else None
    if not m: return None
    try: return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception: return None

panel = json.load(open('data/e2dev_panel/E2Dev_scoring_only.json'))
parents = {q: canon(v['parent_smiles']) for q, v in panel.items()}
refs = {q: {c for c in (canon(x) for x in v['direct']) if c} for q, v in panel.items()}
papers = {q: v['paper_id'] for q, v in panel.items()}

def load(path):
    out = collections.defaultdict(list)
    if path.endswith('.jsonl'):
        for l in open(path):
            if l.strip():
                r = json.loads(l)
                out[r['query_id']].append(canon(r.get('product_smiles_raw') or r.get('product_canonical')))
    else:
        for r in json.load(open(path))['rows']:
            for a in r.get('attempts', []):
                out[r['query_id']].append(canon(a.get('product_canonical') or a.get('product_raw')))
    return out

ARMS = {
 'mol2mol': 'data/baselines/e2dev_mol2mol/predictions.jsonl',
 'M1': 'data/baselines/e2dev_m1/PANEL_M1_E2Dev.json',
 'rules_frequent': 'data/baselines/e2dev_rules/predictions_frequent.jsonl',
 'rules_random': 'data/baselines/e2dev_rules/predictions_random.jsonl',
 'drugassist': 'data/baselines/e2dev_drugassist/e2dev_drugassist_K10.jsonl',
}
st = {k: load(v) for k, v in ARMS.items()}
K = 10
print('=== IMPLEMENTATION FACT: parent copies are INCLUDED in scaffold recovery ===')
print('    scaffold_strata.py:197  gs = {scaffold(g) for g in stream[q][:K]}   no parent filter')
print('    e2dev_full_table.py     got_s = {scaffold(x) for x in got}          no parent filter')
print('    So the "parent copies inflate scaffold ALL" explanation is TESTABLE, not assumed.')
print()
print('%-16s %-14s %-14s %-8s  %-13s %-13s' % ('arm','scaff INCL','scaff EXCL','delta','novel INCL','novel EXCL'))
print('-'*86)
per = {}
for lab in ARMS:
    inc = exc = 0; ninc = nexc = 0; nn = 0
    pq_i = {}; pq_e = {}
    for q in panel:
        if q not in st[lab]: continue
        tgt = {scaf(x) for x in refs[q]}; tgt.discard(None)
        if not tgt: continue
        p = parents[q]; ps = scaf(p)
        got = [x for x in st[lab][q][:K] if x]
        got_np = [x for x in got if x != p]
        gi = {scaf(x) for x in got};    gi.discard(None)
        ge = {scaf(x) for x in got_np}; ge.discard(None)
        hi, he = bool(gi & tgt), bool(ge & tgt)
        inc += hi; exc += he
        nov = {s for s in tgt if s != ps}
        if nov:
            nn += 1
            ni, ne = bool(gi & nov), bool(ge & nov)
            ninc += ni; nexc += ne
            pq_i.setdefault(q, ni)
    per[lab] = pq_i
    print('%-16s %-14s %-14s %-8s  %-13s %-13s'
          % (lab, '%d/381'%inc, '%d/381'%exc, '%+d'%(exc-inc), '%d/%d'%(ninc,nn), '%d/%d'%(nexc,nn)))

# paired paper-clustered bootstrap for NOVEL, M1 vs rules_frequent
print()
print('=== NOVEL scaffold, PAIRED paper-clustered bootstrap (resample unit = publication) ===')
random.seed(20261227)
def paired(a, b):
    common = [q for q in per[a] if q in per[b]]
    byp = collections.defaultdict(list)
    for q in common: byp[papers[q]].append(q)
    keys = list(byp)
    obs = sum(per[a][q]-per[b][q] for q in common)/len(common)
    w = sum(1 for q in common if per[a][q] and not per[b][q])
    l = sum(1 for q in common if per[b][q] and not per[a][q])
    boot=[]
    for _ in range(10000):
        s=[q for k in random.choices(keys,k=len(keys)) for q in byp[k]]
        boot.append(sum(per[a][q]-per[b][q] for q in s)/len(s))
    boot.sort()
    lo,hi=boot[250],boot[9750]
    print('   %-14s - %-14s  %+.4f [%+.4f, %+.4f]  W/L %d/%d  n=%d papers=%d  %s'
          % (a,b,obs,lo,hi,w,l,len(common),len(keys),
             'EXCLUDES 0' if (lo>0 or hi<0) else 'spans 0'))
for b in ('rules_frequent','rules_random','drugassist'):
    paired('M1', b)
paired('mol2mol','M1')
