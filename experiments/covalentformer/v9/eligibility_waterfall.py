#!/usr/bin/env python3
"""Eligibility waterfall in CONSISTENT units: episodes and unique pairs reported side by side.

Earlier reporting compared 276 episodes against 455 pairs and drew a conclusion from the gap --
different denominators, so the comparison was void. This counts both units at every stage and
keeps structure RESOLUTION (a SMILES exists for the label) distinct from identity VERIFICATION
(the structure is the compound the paper calls that label), which is not yet measured.

A PAPER MISSING FROM THE ANSWER KEY RAISES. `K.get(doc) or ({}, {})` resolved zero structures for
that paper and the waterfall printed a smaller "both structures resolved" row with nothing to say
a lookup had missed -- an unmeasured path that silently lowers a reported stage count.
"""
import json, glob, os, re, sys, collections
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

def as_text(v):
    if v is None: return None
    if isinstance(v, dict): return v.get('text')
    if isinstance(v, str): return v
    if isinstance(v, list):
        o = [as_text(x) for x in v]; o = [x for x in o if x]
        return '; '.join(o) if o else None
    return None

def nk(s):
    s = str(s or '').strip(); s = re.split(r'[;,]', s)[0]
    return re.sub(r'\s*\([^)]*\)\s*$', '', s).strip().lower()

def keyindex(p):
    k = json.load(open(p)); idx = {}
    for doc, labels in k.items():
        ex, nm = {}, {}
        if isinstance(labels, dict):
            for lab, ents in labels.items():
                sm = [e.get('smiles') for e in (ents or []) if isinstance(e, dict) and e.get('smiles')]
                if not sm: continue
                ex[str(lab).strip().lower()] = sm[0]; n = nk(lab)
                if n in nm and nm[n] and nm[n] != sm[0]: nm[n] = None
                elif n not in nm: nm[n] = sm[0]
        idx[str(doc)] = (ex, nm)
    return idx

def res(maps, lab):
    ex, nm = maps; k = str(lab or '').strip().lower()
    return ex.get(k) or nm.get(nk(lab))

POPS = [('representative', 'data/v9_repr20/out/*__a.json', 'data/v9_repr20/tasks',
         'data/v9_repr20/ANSWER_KEY_DO_NOT_SHIP.json'),
        ('high-compound (orig pilot)', 'data/v9_rerun/out/*__a.json', 'data/v9_pilot100/tasks',
         'data/v9_pilot100/ANSWER_KEY_DO_NOT_SHIP.json')]
STAGES = ['all extracted', 'containing reasoning', 'containing a molecular pair',
          'both structures resolved', 'both identities verified',
          'faithful, informative, leakage-free']

def main():
    out = {}
    for name, pat, tasks, keyp in POPS:
        K = keyindex(keyp)
        ep = collections.Counter(); pr = collections.Counter()
        upairs = collections.defaultdict(set)
        for f in sorted(glob.glob(pat)):
            pid = os.path.basename(f).replace('__a.json', '')
            tp = os.path.join(tasks, pid + '.json')
            if not os.path.exists(tp): continue
            doc = str(json.load(open(tp)).get('doc_id'))
            if doc not in K:
                raise LookupError(
                    'paper %s (doc_id %r) is absent from the answer key %s. The old fallback to an '
                    'empty lookup resolved ZERO structures for that paper and looked exactly like '
                    'a paper whose labels are not in ChEMBL -- the waterfall then understated '
                    '"both structures resolved" with nothing in the output to say so.'
                    % (pid, doc, keyp))
            maps = K[doc]
            for e in json.load(open(f)).get('episodes') or []:
                lv = {k: as_text(e.get(k)) for k in ('objective','hypothesis','strategy','constraints')}
                has_reason = any(lv.values())
                pairs = e.get('pair_changes') or []
                ep['all extracted'] += 1
                for p in pairs:
                    pr['all extracted'] += 1
                    upairs['all extracted'].add((doc, str(p.get('before')), str(p.get('after'))))
                if has_reason:
                    ep['containing reasoning'] += 1
                    for p in pairs:
                        pr['containing reasoning'] += 1
                        upairs['containing reasoning'].add((doc, str(p.get('before')), str(p.get('after'))))
                if pairs:
                    ep['containing a molecular pair'] += 1
                    if has_reason: ep['_reason_and_pair'] += 1
                resolved_any = False
                for p in pairs:
                    a, b = res(maps, p.get('before')), res(maps, p.get('after'))
                    if not (a and b): continue
                    ma, mb = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
                    if ma is None or mb is None: continue
                    if Chem.MolToSmiles(ma) == Chem.MolToSmiles(mb): continue
                    resolved_any = True
                    pr['both structures resolved'] += 1
                    upairs['both structures resolved'].add((doc, Chem.MolToSmiles(ma), Chem.MolToSmiles(mb)))
                if resolved_any:
                    ep['both structures resolved'] += 1
                    if has_reason: ep['_reason_and_resolved'] += 1
        out[name] = (ep, pr, upairs)

    for name, (ep, pr, up) in out.items():
        print('\n=== %s ===' % name.upper())
        print('%-34s %10s %14s %14s' % ('stage', 'episodes', 'pairs', 'unique pairs'))
        for s in STAGES:
            e = ep.get(s); p = pr.get(s); u = len(up.get(s, ()))
            if s == 'both identities verified':
                print('%-34s %10s %14s %14s' % (s, 'NOT MEASURED', '-', '-')); continue
            if s == 'faithful, informative, leakage-free':
                print('%-34s %10s %14s %14s' % (s, 'pending', 'pending', 'pending')); continue
            print('%-34s %10s %14s %14s'
                  % (s, e if e is not None else '-', p if p is not None else '-', u if u else '-'))
        print('%-34s %10s' % ('  (reasoning AND a pair)', ep.get('_reason_and_pair', 0)))
        print('%-34s %10s' % ('  (reasoning AND resolved)', ep.get('_reason_and_resolved', 0)))

    tot_ep = sum(o[0].get('_reason_and_resolved', 0) for o in out.values())
    tot_up = len(set().union(*[o[2].get('both structures resolved', set()) for o in out.values()]))
    print('\nCOMBINED: %d episodes carry both reasoning and a resolved pair; '
          '%d unique resolved pairs.' % (tot_ep, tot_up))
    print('\nNOTE: "both structures resolved" means a SMILES was found for each label. It is NOT')
    print('identity verification -- a mis-mapped compound_key resolves perfectly well. Identity')
    print('remains unmeasured (D39), so no row below it can yet be filled.')
    return 0

if __name__ == '__main__':
    sys.exit(main())
