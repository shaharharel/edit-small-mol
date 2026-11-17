#!/usr/bin/env python
"""APPROACH ANGLE from the COVALENT COMPLEX -- observed, not docked, not modelled.

#205 measured d(electrophile -> Cys SG) at sd 0.106 A: in these structures the approach DISTANCE
has collapsed to a bond length, because every complex is POST-reaction. The ANGLE has not
collapsed. The Nu-C-X angles in the formed adduct retain the stereoelectronics of the attack
trajectory (the Burgi-Dunitz geometry for addition to a trigonal carbon is ~105-107 deg), so the
angle is a real observable here where the distance is not.

MEASURED, NOT INFERRED: nucleophile coordinates come from the pocket atom list matched on
(res, resnum, atom); the electrophilic carbon is the ligand atom flagged is_elec; its substituents
are ligand heavy atoms within 1.8 A. No docking, no conformer generation, no label invention.
"""
import json, math, collections, sys

def vsub(a,b): return [a[i]-b[i] for i in range(3)]
def norm(v): return math.sqrt(sum(x*x for x in v))
def angle(a,b,c):
    u,v = vsub(a,b), vsub(c,b)
    nu,nv = norm(u), norm(v)
    if nu<1e-6 or nv<1e-6: return None
    d = sum(u[i]*v[i] for i in range(3))/(nu*nv)
    return math.degrees(math.acos(max(-1.0,min(1.0,d))))

rows=[]; skip=collections.Counter()
for line in open('data/complexes.jsonl'):
    r=json.loads(line)
    if r.get('status')!='ok': skip['not_ok']+=1; continue
    nuc=r.get('nuc') or {}
    sg=None
    for p in r.get('pocket',[]):
        if p.get('res')==nuc.get('res') and str(p.get('resnum'))==str(nuc.get('resnum')) and p.get('name')==nuc.get('atom'):
            sg=p['xyz']; break
    if sg is None: skip['no_nuc_xyz']+=1; continue
    la=r.get('ligand_atoms',[])
    e=[a for a in la if a.get('is_elec')]
    if not e: skip['no_elec']+=1; continue
    e=e[0]
    nb=[a for a in la if a is not e and norm(vsub(a['xyz'],e['xyz']))<1.8 and a.get('el')!='H']
    if not nb: skip['no_neighbour']+=1; continue
    d_nu=norm(vsub(sg,e['xyz']))
    angs=[angle(sg,e['xyz'],a['xyz']) for a in nb]
    angs=[a for a in angs if a is not None]
    if not angs: skip['angle_fail']+=1; continue
    rows.append({'pdb':r['pdb'],'res':nuc.get('res'),'d_nu_e':d_nu,
                 'n_subst':len(nb),'ang_min':min(angs),'ang_max':max(angs),
                 'ang_mean':sum(angs)/len(angs)})

import statistics as st
print("complexes with a computable angle: %d   skipped: %s"%(len(rows),dict(skip)))
if not rows: sys.exit(0)
def stats(k, xs):
    xs=sorted(xs)
    print("  %-10s n=%d  median %7.2f  mean %7.2f  sd %6.3f  IQR %.2f-%.2f  range %.2f-%.2f"
          %(k,len(xs),st.median(xs),st.mean(xs),st.pstdev(xs),
            xs[len(xs)//4],xs[3*len(xs)//4],xs[0],xs[-1]))
print("\nALL COMPLEXES")
stats('d(Nu-E) A',[r['d_nu_e'] for r in rows])
stats('ang_mean',[r['ang_mean'] for r in rows])
stats('ang_min',[r['ang_min'] for r in rows])
stats('ang_max',[r['ang_max'] for r in rows])
print("\nPER NUCLEOPHILE RESIDUE (never pooled)")
by=collections.defaultdict(list)
for r in rows: by[r['res']].append(r)
for res,g in sorted(by.items(), key=lambda kv:-len(kv[1])):
    if len(g)<5: continue
    a=[x['ang_mean'] for x in g]; d=[x['d_nu_e'] for x in g]
    print("  %-5s n=%-5d  ang_mean %6.2f (sd %5.2f)   d %5.3f (sd %5.3f)"
          %(res,len(g),st.median(a),st.pstdev(a),st.median(d),st.pstdev(d)))
json.dump(rows, open('results/gates/attack_angle.json','w'))
print("\nwrote results/gates/attack_angle.json")
