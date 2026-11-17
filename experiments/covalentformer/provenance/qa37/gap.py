import json, glob, numpy as np, os, itertools
np.random.seed(20260915)
D='/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer/results/gap_epoch/'
FILES=['conv_ep2','conv_ep11','ckpt_A_role_strat_ep2','ckpt_A_role_strat_s2_ep2','ckpt_A_role_strat_s3_ep2']
SHORT={'EDIT_WARHEAD':'WARHEAD','EDIT_LINKER':'LINKER','EDIT_SCAFFOLD':'SCAFFOLD','EDIT_DECORATION':'DECORATION'}
B=4000

def load(f, rolefield='role_v2'):
    d=json.load(open(D+f+'.json'))
    roles=d['roles']; r2i=d['r2i']
    L=np.array([r['loss'] for r in d['rows']],dtype=float)  # n x 4
    y=np.array([r2i[r[rolefield]] for r in d['rows']],dtype=int)
    return roles,L,y

def boot_mean(x,B=B):
    n=len(x); idx=np.random.randint(0,n,(B,n))
    bs=x[idx].mean(1)
    return np.percentile(bs,[2.5,97.5])

def raw_gap(L,y,r):
    m=(y==r); Lr=L[m]
    wrong=[j for j in range(4) if j!=r]
    return Lr[:,wrong].mean(1)-Lr[:,r]

def colmatched(L,y,a,b):
    """comparator cols = the two not in {a,b}; returns per-row gap arrays for role a and role b"""
    cols=[j for j in range(4) if j not in (a,b)]
    ga=L[y==a][:,cols].mean(1)-L[y==a][:,a]
    gb=L[y==b][:,cols].mean(1)-L[y==b][:,b]
    return ga,gb

def boot_diff(ga,gb,B=B):
    na,nb=len(ga),len(gb)
    ia=np.random.randint(0,na,(B,na)); ib=np.random.randint(0,nb,(B,nb))
    bs=ga[ia].mean(1)-gb[ib].mean(1)
    return np.percentile(bs,[2.5,97.5])

for rolefield in ['role_v2','role_v2_from','role_v1']:
    print('='*100); print('TRUE-ROLE FIELD =',rolefield); print('='*100)
    orderings=[]
    for f in FILES:
        roles,L,y=load(f,rolefield)
        print('\n---',f,'--- n=',len(y))
        # RAW per-role levels
        stats={}
        for r in range(4):
            g=raw_gap(L,y,r); lo,hi=boot_mean(g)
            stats[r]=(g.mean(),lo,hi,len(g))
        order=sorted(range(4),key=lambda r:-stats[r][0])
        print('  RAW per-role GAP (mean [95%CI], n):')
        for r in order:
            m,lo,hi,n=stats[r]
            print(f'    {SHORT[roles[r]]:<11} {m:+.4f}  [{lo:+.4f},{hi:+.4f}]  n={n}')
        ostr=' > '.join(SHORT[roles[r]] for r in order)
        print('  RAW ordering:',ostr)
        orderings.append((f,ostr,stats,roles,L,y))
    print()
