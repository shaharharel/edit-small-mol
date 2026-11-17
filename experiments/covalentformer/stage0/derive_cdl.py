#!/usr/bin/env python
"""DERIVE CDL FROM PAIRS, AND RUN THE ENTROPY AUDIT (gate G-CDL1) IN THE SAME PASS.

The audit is not a separate script on purpose. The precedent (ReactSeq, ConfSeq, Chain-of-Fragment)
is unanimous that a useful intermediate is an abstraction of the TARGET; a field computable from
the INPUT alone is a re-encoding of the prompt and teaches nothing. So every field is derived and
immediately priced in bits, and the pricing ships with the data rather than after it.

GATE: H(field | pocket, hit) < ~0.2 bits  ==>  the field is decoration and moves to the SOURCE
side, exactly as ReactSeq puts reaction class on the source.

H(field | input) is estimated two ways, both reported, because neither alone is honest:
  H(field | protein)  -- protein identity is the strongest single input cue and 38.5% of pairs are
                         ONE protein (Mpro), so this is the leakage-shaped estimate.
  H(field | kNN-hit)  -- leave-one-out nearest neighbour by ECFP4 on the HIT molecule, i.e. "can
                         you guess the edit from the starting material alone".
The reported conditional entropy is the MAX of the two (the most favourable-to-the-field estimate),
so a field only fails the gate if BOTH routes say it is predictable.
"""
from __future__ import annotations
import os, sys, json, math, argparse, collections

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rdkit import Chem, RDLogger, DataStructs                       # noqa: E402
from rdkit.Chem import rdFMCS, AllChem                              # noqa: E402
RDLogger.DisableLog('rdApp.*')
from covalent_filter import classify                                # noqa: E402


def entropy(labels):
    n = len(labels)
    if not n:
        return 0.0
    c = collections.Counter(labels)
    return -sum((v/n) * math.log2(v/n) for v in c.values() if v)


def cond_entropy_by_key(labels, keys):
    """H(label | key) = sum_k p(k) H(label | k)."""
    n = len(labels)
    if not n:
        return 0.0
    g = collections.defaultdict(list)
    for l, k in zip(labels, keys):
        g[k].append(l)
    return sum(len(v)/n * entropy(v) for v in g.values())


def cond_entropy_knn(labels, fps):
    """Residual entropy after a leave-one-out 1-NN guess from the HIT fingerprint.

    Converted from accuracy to bits via Fano-style bookkeeping: we report the empirical entropy of
    the RESIDUAL (label != prediction) partition, which is an upper bound on what the field can
    still teach once the input is known.
    """
    n = len(labels)
    if n < 3:
        return entropy(labels)
    correct, resid = 0, []
    for i in range(n):
        best, bi = -1.0, None
        for j in range(n):
            if i == j:
                continue
            s = DataStructs.TanimotoSimilarity(fps[i], fps[j])
            if s > best:
                best, bi = s, j
        if bi is not None and labels[bi] == labels[i]:
            correct += 1
        else:
            resid.append(labels[i])
    # entropy carried by the rows the input could NOT call
    return (len(resid)/n) * entropy(resid) if resid else 0.0


def warhead_class(smi):
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return None
    c = classify(m)
    if not c or not c.get('ok'):
        return 'none'
    acc = c.get('accepted')
    if isinstance(acc, (list, tuple)) and acc:
        return str(acc[0])
    return str(acc) if acc else 'none'


def derive_edit(smi_a, smi_b):
    """MCS-based edit description: locus size, operation class, heavy-atom delta."""
    ma, mb = Chem.MolFromSmiles(smi_a), Chem.MolFromSmiles(smi_b)
    if ma is None or mb is None:
        return None
    try:
        # timeout=2, not 5. At 5,689 pairs a 5 s worst case is an 8-HOUR silent job, which is
        # exactly the shape of the fetch stall. MCS that does not converge in 2 s on drug-size
        # molecules is not going to produce a usable locus anyway.
        res = rdFMCS.FindMCS([ma, mb], timeout=2, ringMatchesRingOnly=True,
                             completeRingsOnly=False)
    except Exception:
        return None
    if not res or res.numAtoms == 0:
        return None
    na, nb = ma.GetNumHeavyAtoms(), mb.GetNumHeavyAtoms()
    core = res.numAtoms
    d = nb - na
    kept_frac = core / max(na, 1)
    # operation class from what the MCS leaves behind on each side
    ra, rb = na - core, nb - core          # atoms removed from hit / added in analogue
    if ra == 0 and rb > 0:
        op = 'GROW'
    elif ra > 0 and rb == 0:
        op = 'TRIM'
    elif ra == 0 and rb == 0:
        op = 'NONE'
    elif abs(d) <= 2:
        op = 'REPLACE'
    elif d > 0:
        op = 'LINK_EXTEND'
    else:
        op = 'LINK_SHORTEN'
    return {'op': op, 'core_atoms': core, 'kept_frac': round(kept_frac, 3),
            'atoms_removed': ra, 'atoms_added': rb, 'heavy_delta': d}


def intent_from_ifp(ifp_a, ifp_b, wh_a, wh_b):
    sa, sb = set(ifp_a or []), set(ifp_b or [])
    added, dropped = sorted(sb - sa), sorted(sa - sb)
    wchange = (wh_a != wh_b) and wh_a is not None and wh_b is not None
    contact_change = bool(added or dropped)
    if wchange and contact_change:
        intent = 'BOTH'
    elif wchange:
        intent = 'REACTION'
    elif contact_change:
        intent = 'RECOGNITION'
    else:
        intent = 'NEITHER'
    return intent, added, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default='data/instructions/pocket_pairs_v3.jsonl')
    ap.add_argument('--complexes', default='data/complexes.jsonl')
    ap.add_argument('--out', default='data/cdl.jsonl')
    ap.add_argument('--audit', default='results/gates/CDL_ENTROPY_AUDIT.json')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()

    cx = {}
    for line in open(a.complexes):
        r = json.loads(line)
        if r.get('status') == 'ok':
            cx[r['pdb']] = r
    print('complexes with ok status: %d' % len(cx)); sys.stdout.flush()

    rows = [json.loads(l) for l in open(a.pairs)]
    if a.limit:
        rows = rows[:a.limit]
    out, skipped = [], collections.Counter()
    import time as _t
    _t0 = _t.time()
    for _i, r in enumerate(rows):
        # PROGRESS EVERY 250 ROWS. The first version of this loop printed nothing between "start"
        # and "done", so a job that was merely slow was indistinguishable from a job that had
        # hung -- and I killed it to find out. Never ship a long loop without a heartbeat.
        if _i and _i % 250 == 0:
            el = _t.time() - _t0
            print('  %5d/%5d  %6.1fs  kept %d  skipped %s  (eta %.0fs)'
                  % (_i, len(rows), el, len(out), dict(skipped),
                     el / _i * (len(rows) - _i)))
            sys.stdout.flush()
        pa, pb = str(r.get('pdb_a', '')).upper(), str(r.get('pdb_b', '')).upper()
        ca, cb = cx.get(pa), cx.get(pb)
        if not ca or not cb:
            skipped['no_complex'] += 1; continue
        ed = derive_edit(r['a'], r['b'])
        if ed is None:
            skipped['mcs_fail'] += 1; continue
        wa, wb = warhead_class(r['a']), warhead_class(r['b'])
        intent, added, dropped = intent_from_ifp(ca.get('ifp'), cb.get('ifp'), wa, wb)
        out.append({
            'protein': r.get('protein'), 'pdb_a': pa, 'pdb_b': pb,
            'hit': r['a'], 'analogue': r['b'], 'tc': r.get('tc'),
            'cdl': {
                'OP': ed['op'],
                'WARHEAD': ('KEEP' if wa == wb else 'SWAP_TO:%s' % wb),
                'INTENT': intent,
                'CONTACT_ADD': added[:6], 'CONTACT_DROP': dropped[:6],
                'LOCUS_core_atoms': ed['core_atoms'], 'kept_frac': ed['kept_frac'],
                'heavy_delta': ed['heavy_delta'],
            },
            'nuc_res': ca['nuc']['res'],
            'rxn_residue': ca['nuc']['res'],
        })
    print('CDL rows: %d | skipped %s' % (len(out), dict(skipped))); sys.stdout.flush()
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w') as fo:
        for o in out:
            fo.write(json.dumps(o) + '\n')

    # ---------------------------------------------------------------- G-CDL1 entropy audit
    if not out:
        print('NO ROWS -- audit skipped'); return 2
    fps = []
    for o in out:
        m = Chem.MolFromSmiles(o['hit'])
        fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) if m else None)
    ok = [i for i, f in enumerate(fps) if f is not None]
    prot = [out[i]['protein'] for i in ok]
    fps_ok = [fps[i] for i in ok]

    FIELDS = {
        'OP': lambda o: o['cdl']['OP'],
        'WARHEAD': lambda o: o['cdl']['WARHEAD'],
        'INTENT': lambda o: o['cdl']['INTENT'],
        'rxn_residue': lambda o: o['rxn_residue'],
        'heavy_delta_sign': lambda o: ('+' if o['cdl']['heavy_delta'] > 0
                                       else ('-' if o['cdl']['heavy_delta'] < 0 else '0')),
        'CONTACT_ADD_any': lambda o: str(bool(o['cdl']['CONTACT_ADD'])),
    }
    audit = {'n_rows': len(out), 'n_scored': len(ok), 'gate_bits': 0.2,
             'redundancy_bits': 0.2, 'fields': {}}
    print('\n%-20s %8s %10s %10s %10s  %s' %
          ('field', 'H', 'H|protein', 'H|kNN-hit', 'H_cond', 'verdict'))
    for name, fn in FIELDS.items():
        labs = [fn(out[i]) for i in ok]
        h = entropy(labs)
        hp = cond_entropy_by_key(labs, prot)
        hk = cond_entropy_knn(labs, fps_ok)
        hc = max(hp, hk)                     # most favourable-to-the-field estimate
        verdict = 'KEEP' if hc >= audit['gate_bits'] else 'DECORATION -> source side'
        audit['fields'][name] = {'H': round(h, 4), 'H_given_protein': round(hp, 4),
                                 'H_given_knn_hit': round(hk, 4), 'H_cond': round(hc, 4),
                                 'verdict': verdict,
                                 'distribution': dict(collections.Counter(labs).most_common(6))}
        print('%-20s %8.3f %10.3f %10.3f %10.3f  %s' % (name, h, hp, hk, hc, verdict))

    # ---------------------------------------------------------------- G-CDL4 REDUNDANCY
    # THE HOLE THAT LET `INTENT` THROUGH. The loop above prices every field against the INPUT and
    # never against the OTHER FIELDS. INTENT scored 0.818 bits that way and was called KEEP -- but
    # it is defined as (WARHEAD != KEEP) x (contacts changed), so H(INTENT | those two) = 0.0000
    # EXACTLY, verified on 5,079 rows. A field that is a deterministic function of fields already
    # in the grammar teaches the model nothing, however informative it looks against the input.
    print('\n%-20s %10s %10s  %s' % ('field', 'H', 'H|others', 'redundancy verdict'))
    labsets = {name: [fn(out[i]) for i in ok] for name, fn in FIELDS.items()}
    for name in FIELDS:
        others = [k for k in FIELDS if k != name]
        keys = list(zip(*[labsets[k] for k in others]))
        h = entropy(labsets[name])
        ho = cond_entropy_by_key(labsets[name], keys)
        verdict = ('RELABELLING of other fields -> DROP' if ho < audit['redundancy_bits']
                   else 'independent')
        audit['fields'][name]['H_given_other_fields'] = round(ho, 4)
        audit['fields'][name]['redundancy_verdict'] = verdict
        if ho < audit['redundancy_bits']:
            audit['fields'][name]['verdict'] = 'DROP (redundant given other CDL fields)'
        print('%-20s %10.3f %10.3f  %s' % (name, h, ho, verdict))

    # G-CDL2 / G-CDL3
    wh = [out[i]['cdl']['WARHEAD'] for i in ok]
    swap_rate = sum(1 for x in wh if x != 'KEEP') / max(len(wh), 1)
    it = collections.Counter(out[i]['cdl']['INTENT'] for i in ok)
    top_intent = it.most_common(1)[0][1] / max(len(ok), 1)
    audit['G_CDL2_warhead_swap_rate'] = round(swap_rate, 4)
    audit['G_CDL2_verdict'] = 'PASS' if swap_rate >= 0.10 else 'FAIL -> drop <WARHEAD>'
    audit['G_CDL3_top_intent_share'] = round(top_intent, 4)
    audit['G_CDL3_verdict'] = 'PASS' if top_intent <= 0.80 else 'FAIL -> <INTENT> carries nothing'
    audit['G_CDL3_distribution'] = dict(it)
    print('\nG-CDL2 warhead swap rate %.1f%%  -> %s' % (100*swap_rate, audit['G_CDL2_verdict']))
    print('G-CDL3 top INTENT share  %.1f%%  -> %s  %s'
          % (100*top_intent, audit['G_CDL3_verdict'], dict(it)))

    os.makedirs(os.path.dirname(a.audit) or '.', exist_ok=True)
    with open(a.audit, 'w') as fo:
        json.dump(audit, fo, indent=2)
    print('\nwrote %s and %s' % (a.out, a.audit))


if __name__ == '__main__':
    main()
