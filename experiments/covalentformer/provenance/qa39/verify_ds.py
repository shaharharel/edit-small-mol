"""Split/leakage/balance/gate verification for any steer_pairs dataset. Read-only."""
import sys, os, json, numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
REPO='/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer'
ACR=Chem.MolFromSmarts('[CH2]=[CH]C(=O)N')
def canon(s):
    m=Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m else None

for ds in sys.argv[1:]:
    p=f'{REPO}/data/{ds}/steer_pairs.csv'
    if not os.path.exists(p): print(f'\n######## {ds}: ABSENT'); continue
    P=pd.read_csv(p); print(f'\n######## {ds}: {len(P)} rows, cols={list(P.columns)}')
    st=json.load(open(f'{REPO}/data/{ds}/steer_pairs_stamp.json')) if os.path.exists(f'{REPO}/data/{ds}/steer_pairs_stamp.json') else {}
    # ---- source_sha vs provenance/builders
    ss=st.get('source_sha')
    if ss:
        sha=ss.get('build_steer_pairs')
        # GLOB, DO NOT RECONSTRUCT THE FILENAME. This line used to build the path as
        # 'build_steer_pairs.{sha[:12]}.py' -- a literal dot and a silent 12-char truncation of a
        # 16-char stamp. A snapshot saved with an UNDERSCORE separator therefore reported
        # "snapshot in builders/: False" for a file that existed and was byte-identical, i.e. the
        # repo's own provenance checker emitted a FALSE NEGATIVE about tonight's headline dataset,
        # on the exact cross-check the stamp instructs the reader to perform. A check that reports
        # a problem which is not there is the same defect class as one that cannot report a
        # problem that is -- and this file exists to catch that class.
        # Globbing on the sha prefix absorbs any future separator or length drift.
        import glob as _glob
        hits = [h for h in _glob.glob(f'{REPO}/provenance/builders/build_steer_pairs*.py')
                if sha[:12] in os.path.basename(h)]
        print(f'  source_sha build_steer_pairs={sha}  snapshot in builders/: {bool(hits)}'
              + (f'  -> {os.path.basename(hits[0])}' if hits else
                 f'  (searched for any filename containing {sha[:12]})'))
        if len(hits) > 1:
            print(f'  WARNING: {len(hits)} snapshots match this sha prefix: '
                  f'{[os.path.basename(h) for h in hits]}')
        import hashlib
        cur=hashlib.sha256(open(f'{REPO}/stage0/build_steer_pairs.py','rb').read()).hexdigest()[:16]
        print(f'  current stage0 file sha={cur}  {"MATCHES stamp" if cur==sha else "DIFFERS from stamp (file edited since)"}')
    else:
        print('  source_sha: ABSENT from stamp')
    # ---- split
    if 'split' not in P.columns: print('  no split column'); continue
    tr,va=P[P.split=='train'],P[P.split=='valid']
    print(f'  split: train {len(tr)} / valid {len(va)}  ({100*len(va)/len(P):.1f}% valid)')
    for lbl,fn in [('RAW string',lambda s:s),('CANONICAL',canon)]:
        trm=set(map(fn,tr.parent))|set(map(fn,tr.variant))
        vam=set(map(fn,va.parent))|set(map(fn,va.variant))
        trm.discard(None); vam.discard(None)
        ov=trm&vam
        # role-specific
        pp=set(map(fn,tr.parent))&set(map(fn,va.parent))
        vv=set(map(fn,tr.variant))&set(map(fn,va.variant))
        xr1=set(map(fn,tr.parent))&set(map(fn,va.variant))
        xr2=set(map(fn,tr.variant))&set(map(fn,va.parent))
        print(f'  [{lbl:9s}] ANY-ROLE molecule overlap: {len(ov)}   '
              f'parent-parent {len(pp)}  variant-variant {len(vv)}  '
              f'cross-role {len(xr1)+len(xr2)}   -> {"CLEAN" if len(ov)==0 else "LEAK"}')
    # ---- class balance / extent
    if 'extent_dir' in P.columns:
        for nm,sub in [('ALL',P),('train',tr),('valid',va)]:
            vc=sub.extent_dir.value_counts(normalize=True).sort_index()
            print(f'  extent_dir {nm:6s}: '+'  '.join(f'{k}={v:.3f}' for k,v in vc.items())+
                  f'   max-class {vc.max():.3f}')
    db=st.get('deadband',{}).get('extent')
    if db is not None and 'extent_delta' in P.columns:
        re_=np.where(P.extent_delta>db,'up',np.where(P.extent_delta<-db,'down','same'))
        agree=(re_==P.extent_dir.values).mean()
        print(f'  extent_dir RE-DERIVED from extent_delta at deadband {db}: agreement {agree:.4f}'
              f' -> {"REPRODUCES" if agree>0.999 else "MISMATCH"}')
        print(f'  extent_delta = extent_variant - extent_parent ? max abs err '
              f'{np.abs((P.extent_variant-P.extent_parent)-P.extent_delta).max():.3e}')
    # ---- gates actually enforced
    g=st.get('gates',{})
    print(f'  stamped gates: passed={g.get("passed")} n_pairs={g.get("n_pairs")} '
          f'dup={g.get("duplicates")} parent_ov={g.get("parent_overlap")} '
          f'variant_ov={g.get("variant_overlap")} chem_bad={g.get("chem_bad_frac")}')
    if 'dmw' in P.columns:
        tol=st.get('mw_tol'); lo,hi=st.get('tc_lo'),st.get('tc_hi')
        print(f'  RE-CHECK dMW max {P.dmw.max():.3f} vs tol {tol} -> '
              f'{"OK" if tol is None or P.dmw.max()<=tol+1e-6 else "VIOLATED"}')
        print(f'  RE-CHECK TC range [{P.tc.min():.3f},{P.tc.max():.3f}] vs band [{lo},{hi}] -> '
              f'{"OK" if lo is None or (P.tc.min()>=lo-1e-9 and P.tc.max()<hi+1e-9) else "VIOLATED"}')
    # ---- warhead retained + parseable (full, not sampled)
    bad=sum(1 for a,b in zip(P.parent,P.variant)
            if (Chem.MolFromSmiles(a) is None or Chem.MolFromSmiles(b) is None
                or not Chem.MolFromSmiles(b).HasSubstructMatch(ACR)))
    print(f'  FULL chemistry recheck (not sampled): {bad}/{len(P)} bad = {100*bad/len(P):.3f}%')
    d=P.drop_duplicates(['parent','variant'])
    print(f'  exact duplicate (parent,variant) rows: {len(P)-len(d)}')
