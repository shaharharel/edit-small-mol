import json, numpy as np
np.random.seed(99)
D='/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer/results/gap_epoch/'
FILES=['conv_ep2','conv_ep11','ckpt_A_role_strat_ep2','ckpt_A_role_strat_s2_ep2','ckpt_A_role_strat_s3_ep2']
S={'EDIT_WARHEAD':'W','EDIT_LINKER':'L','EDIT_SCAFFOLD':'S','EDIT_DECORATION':'D'}
B=20000
print(f"{'ckpt':<26} {'RAW W-D':>26} {'COLMATCH W-D':>26} {'CENTERED W-D':>26}")
for f in FILES:
    d=json.load(open(D+f+'.json'))
    L=np.array([r['loss'] for r in d['rows']],float)
    y=np.array([d['r2i'][r['role_v1']] for r in d['rows']],int)
    idx={S[r]:i for i,r in enumerate(d['roles'])}
    iW,iD=idx['W'],idx['D']
    mu=np.array([L[y!=j][:,j].mean() for j in range(4)]); Lc=L-mu[None,:]
    out=[]
    for name,M,cols in [('raw',L,None),('cm',L,[j for j in range(4) if j not in (iW,iD)]),('ct',Lc,None)]:
        cW=cols if cols else [j for j in range(4) if j!=iW]
        cD=cols if cols else [j for j in range(4) if j!=iD]
        ga=M[y==iW][:,cW].mean(1)-M[y==iW][:,iW]
        gb=M[y==iD][:,cD].mean(1)-M[y==iD][:,iD]
        bs=ga[np.random.randint(0,len(ga),(B,len(ga)))].mean(1)-gb[np.random.randint(0,len(gb),(B,len(gb)))].mean(1)
        lo,hi=np.percentile(bs,[2.5,97.5]); m=ga.mean()-gb.mean()
        sig='**' if (lo>0 or hi<0) else 'ns'
        out.append(f'{m:+.4f}[{lo:+.4f},{hi:+.4f}]{sig}')
    print(f'{f:<26} {out[0]:>26} {out[1]:>26} {out[2]:>26}')
