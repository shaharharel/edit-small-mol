import pandas as pd, numpy as np, os, glob, sys
P='/Users/shaharharel/Documents/github/edit-small-mol/paper/reproducibility/metrics/planar_2d/'
print(f"{'cohort':<15}{'n_both':>8}{'corr':>9}{'exact1e-6':>11}{'exact1e-3':>11}{'MAE':>9}{'median|err|':>12}{'msg_agree':>10}")
rows=[]
for f in sorted(glob.glob('/tmp/qa2/mine_*_retry1.csv')):
    c=os.path.basename(f)[5:-len('_retry1.csv')]
    mine=pd.read_csv(f); st=pd.read_csv(P+c+'.csv')
    d=st.merge(mine,on='idx')
    both=d.planar_dev_deg.notna()&d.my_planar.notna()
    x=d.loc[both,'planar_dev_deg'].astype(float).values; y=d.loc[both,'my_planar'].astype(float).values
    e=np.abs(x-y)
    # msg mapping
    mp={'ok':'ok','no_acrylamide':'no_acrylamide','smi_parse_fail':'parse_fail','unparseable':'parse_fail','embed_fail':'embed_fail'}
    agree=(d.msg.map(mp)==d.my_msg).mean()
    print(f'{c:<15}{both.sum():>8}{np.corrcoef(x,y)[0,1]:>9.4f}{(e<=1e-6).mean()*100:>10.1f}%{(e<=1e-3).mean()*100:>10.1f}%{e.mean():>9.3f}{np.median(e):>12.4f}{agree*100:>9.1f}%')
    rows.append((c,x,y,d))
print()
print('COHORT AGGREGATE reproduction (stored vs mine, on rows where BOTH are ok):')
print(f"{'cohort':<15}{'stored_mean':>12}{'mine_mean':>11}{'d':>9}{'stored_med':>12}{'mine_med':>10}{'d':>9}")
for c,x,y,d in rows:
    print(f'{c:<15}{x.mean():>12.4f}{y.mean():>11.4f}{y.mean()-x.mean():>+9.4f}{np.median(x):>12.4f}{np.median(y):>10.4f}{np.median(y)-np.median(x):>+9.4f}')
print()
print('FULL-COLUMN aggregate (each on its own ok set, as reported in papers):')
for c,x,y,d in rows:
    s=d.planar_dev_deg.dropna().astype(float); m=d.my_planar.dropna().astype(float)
    print(f'  {c:<15} stored n={len(s):>5} mean={s.mean():.4f} med={s.median():.4f} | mine n={len(m):>5} mean={m.mean():.4f} med={m.median():.4f}')
print()
print('msg cross-tab (stored x mine):')
for c,x,y,d in rows:
    print(' ',c); print(pd.crosstab(d.msg,d.my_msg).to_string())
