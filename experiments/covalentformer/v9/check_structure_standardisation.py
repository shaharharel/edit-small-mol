#!/usr/bin/env python3
"""Detect structure-representation defects that every other check is blind to.

Three silent corruptions, none visible to molecular consistency (which only asks whether a pair is
two distinct related structures) or to the submission checker:

  A. SAME-STRUCTURE SIBLINGS -- several labels in ONE paper resolving to the identical structure.
     The paper reports them as distinct substances with distinct potencies, so a pair drawn across
     them is a same-structure pair carrying a real measured difference: noise shaped exactly like SAR.
  B. TAUTOMER / SALT INCONSISTENCY WITHIN A PAPER -- the right compound written the wrong way,
     inconsistently. A pair across the inconsistency shows a spurious core edit on top of the real
     one. InChIKeys are identical, so nothing flags it.
  C. SCAFFOLD-LEVEL SPURIOUS EDITS -- the lead's correction: InChIKey grouping cannot catch a
     tautomer artefact between two GENUINELY different analogues. So compare each pair's Murcko
     scaffolds before and after tautomer normalisation; a pair whose scaffolds differ before but
     agree after carries a representation artefact, not a design edit.

Originals are never modified: standardised forms are reported alongside, never substituted.
"""
import json, glob, os, re, sys, collections
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')

_enum = rdMolStandardize.TautomerEnumerator()
_un = rdMolStandardize.Uncharger()

def parent(sm):
    m = Chem.MolFromSmiles(sm)
    if m is None: return None
    try: m = rdMolStandardize.FragmentParent(m)
    except Exception: pass
    return m

def canon(m):
    return Chem.MolToSmiles(m) if m is not None else None

def taut_canon(m):
    if m is None: return None
    try: return Chem.MolToSmiles(_enum.Canonicalize(_un.uncharge(m)))
    except Exception: return Chem.MolToSmiles(m)

def scaffold(m):
    if m is None: return None
    try: return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception: return None

def main():
    keys = [('repr20', 'data/v9_repr20/ANSWER_KEY_DO_NOT_SHIP.json'),
            ('pilot',  'data/v9_pilot100/ANSWER_KEY_DO_NOT_SHIP.json')]
    sib = []; inconsist = []
    per_doc = {}
    for pop, kp in keys:
        for doc, labs in json.load(open(kp)).items():
            if not isinstance(labs, dict): continue
            bysm = collections.defaultdict(list)     # canonical -> labels
            bytaut = collections.defaultdict(set)    # tautomer-canonical -> distinct canonicals
            store = {}
            for lab, ents in labs.items():
                sm = next((e.get('smiles') for e in (ents or []) if isinstance(e, dict) and e.get('smiles')), None)
                if not sm: continue
                m = parent(sm)
                c = canon(m)
                if not c: continue
                store[lab] = (c, taut_canon(m), scaffold(m))
                bysm[c].append(lab)
                bytaut[store[lab][1]].add(c)
            per_doc[doc] = store
            for c, labels in bysm.items():
                if len(labels) > 1:
                    sib.append((pop, doc, sorted(labels), c))
            for tc, cs in bytaut.items():
                if len(cs) > 1:
                    labels = sorted(l for l in store if store[l][1] == tc)
                    inconsist.append((pop, doc, labels, len(cs)))

    print('=== A. SAME-STRUCTURE SIBLINGS (several labels, one structure, one paper) ===')
    n_lab = sum(len(s[2]) for s in sib)
    print('   %d structures carry >1 label, covering %d labels, in %d papers'
          % (len(sib), n_lab, len({s[1] for s in sib})))
    for pop, doc, labels, c in sorted(sib, key=lambda x: -len(x[2]))[:8]:
        print('   %-8s %-12s %2d labels: %s' % (pop, doc, len(labels), ', '.join(map(str, labels[:7]))))

    print('\n=== B. TAUTOMER / CHARGE INCONSISTENCY WITHIN ONE PAPER ===')
    print('   %d tautomer groups hold >1 distinct written form, in %d papers'
          % (len(inconsist), len({i[1] for i in inconsist})))
    for pop, doc, labels, k in sorted(inconsist, key=lambda x: -len(x[2]))[:8]:
        print('   %-8s %-12s %d forms across %d labels: %s'
              % (pop, doc, k, len(labels), ', '.join(map(str, labels[:7]))))

    print('\n=== C. SPURIOUS CORE EDITS IN RECORDED PAIRS ===')
    tot = same_after = 0; examples = []
    for pat, tasks, kp in (('data/v9_repr20/out/*__a.json', 'data/v9_repr20/tasks', 'repr20'),
                           ('data/v9_rerun/out/*__a.json', 'data/v9_pilot100/tasks', 'pilot')):
        for f in sorted(glob.glob(pat)):
            pid = os.path.basename(f).replace('__a.json', '')
            tp = os.path.join(tasks, pid + '.json')
            if not os.path.exists(tp): continue
            doc = str(json.load(open(tp)).get('doc_id'))
            store = per_doc.get(doc) or {}
            for e in json.load(open(f)).get('episodes') or []:
                for p in e.get('pair_changes') or []:
                    a, b = store.get(p.get('before')), store.get(p.get('after'))
                    if not (a and b): continue
                    tot += 1
                    # scaffolds differ as written, but agree after tautomer normalisation
                    if a[2] and b[2] and a[2] != b[2]:
                        ta, tb = scaffold(Chem.MolFromSmiles(a[1])), scaffold(Chem.MolFromSmiles(b[1]))
                        if ta and tb and ta == tb:
                            same_after += 1
                            if len(examples) < 6:
                                examples.append((doc, p.get('before'), p.get('after')))
                    if a[0] == b[0]:
                        if len(examples) < 6:
                            examples.append((doc, p.get('before'), p.get('after')))
    print('   recorded pairs with both legs resolvable: %d' % tot)
    print('   pairs whose scaffolds differ as written but AGREE after tautomer normalisation: %d (%.2f%%)'
          % (same_after, 100*same_after/max(1, tot)))
    for doc, a, b in examples:
        print('      %-12s %s -> %s' % (doc, a, b))
    print('\nNOTE: originals are untouched. Standardised forms are for DETECTION only; a pipeline')
    print('that substitutes them would change the chemistry the paper reported.')
    return 0

if __name__ == '__main__':
    sys.exit(main())
