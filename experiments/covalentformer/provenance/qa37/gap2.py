import json, numpy as np
np.random.seed(20260915)
D='/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer/results/gap_epoch/'
FILES=['conv_ep2','conv_ep11','ckpt_A_role_strat_ep2','ckpt_A_role_strat_s2_ep2','ckpt_A_role_strat_s3_ep2']
S={'EDIT_WARHEAD':'W','EDIT_LINKER':'L','EDIT_SCAFFOLD':'S','EDIT_DECORATION':'D'}
B=10000
def load(f,rf):
    d=json.load(open(D+f+'.json'))
    L=np.array([r['loss'] for r in d['rows']],float)
    y=np.array([d['r2i'][r[rf]] for r in d['rows']],int)
    return [S[r] for r in d['roles']],L,y
def bm(x):
    n=len(x); bs=x[np.random.randint(0,n,(B,n))].mean(1)
    return x.mean(),*np.percentile(bs,[2.5,97.5])
def bdiff(a,b):
    ba=a[np.random.randint(0,len(a),(B,len(a)))].mean(1)
    bb=b[np.random.randint(0,len(b),(B,len(b)))].mean(1)
    d=ba-bb; return a.mean()-b.mean(),*np.percentile(d,[2.5,97.5])

for rf in ['role_v1','role_v2']:
  print('#'*110); print('TRUE ROLE FIELD:',rf); print('#'*110)
  raw_orders=[]; cm_res={}
  for f in FILES:
    roles,L,y=load(f,rf); idx={r:i for i,r in enumerate(roles)}
    print('\n=====',f)
    raw={}
    for r,i in idx.items():
        Lr=L[y==i]; w=[j for j in range(4) if j!=i]
        raw[r]=bm(Lr[:,w].mean(1)-Lr[:,i])
    o=sorted(raw,key=lambda r:-raw[r][0]); raw_orders.append((f,''.join(o)))
    print('  RAW:      '+'  '.join(f'{r}={raw[r][0]:.4f}[{raw[r][1]:.4f},{raw[r][2]:.4f}]' for r in o))
    print('  RAW order:',' > '.join(o))
    # raw pair separation
    sep_raw=min(raw['W'][0],raw['D'][0])-max(raw['S'][0],raw['L'][0])
    # CI on that specific worst-case contrast, column-UNmatched
    lo_r=min([raw['W'],raw['D']],key=lambda t:t[0]); hi_r=max([raw['S'],raw['L']],key=lambda t:t[0])
    ilo=idx[[k for k in raw if raw[k]==lo_r][0]]; ihi=idx[[k for k in raw if raw[k]==hi_r][0]]
    ga=L[y==ilo][:,[j for j in range(4) if j!=ilo]].mean(1)-L[y==ilo][:,ilo]
    gb=L[y==ihi][:,[j for j in range(4) if j!=ihi]].mean(1)-L[y==ihi][:,ihi]
    m,lo,hi=bdiff(ga,gb)
    print(f'  RAW pair-sep (worst cross contrast): {m:+.4f} [{lo:+.4f},{hi:+.4f}]  excl0={lo>0}')
    # COLUMN-MATCHED pairwise contrasts
    print('  COLUMN-MATCHED pairwise contrasts (comparators = the 2 tokens in neither role):')
    cm={}
    for a,b in [('W','D'),('W','S'),('W','L'),('D','S'),('D','L'),('S','L')]:
        ia,ib=idx[a],idx[b]; cols=[j for j in range(4) if j not in (ia,ib)]
        ga=L[y==ia][:,cols].mean(1)-L[y==ia][:,ia]
        gb=L[y==ib][:,cols].mean(1)-L[y==ib][:,ib]
        m,lo,hi=bdiff(ga,gb); cm[(a,b)]=(m,lo,hi)
        sig='  **' if (lo>0 or hi<0) else '  ns'
        print(f'    {a} - {b}: {m:+.4f} [{lo:+.4f},{hi:+.4f}]{sig}')
    cm_res[f]=cm
    # column-matched total order via win counts
    wins={r:0 for r in 'WDSL'}
    for (a,b),(m,lo,hi) in cm.items():
        if m>0: wins[a]+=1
        else: wins[b]+=1
    print('  CM win-count order:',' > '.join(sorted(wins,key=lambda r:-wins[r])),dict(wins))
    cross=[('W','S'),('W','L'),('D','S'),('D','L')]
    ok=all(cm[p][0]>0 and cm[p][1]>0 for p in cross)
    print(f'  CM pair-sep {{W,D}}>{{S,L}} all 4 cross contrasts >0 with CI excl 0: {ok}')
  print('\n  RAW orderings across files:'); [print('   ',a,b) for a,b in raw_orders]
