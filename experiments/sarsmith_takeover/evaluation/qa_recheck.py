from scaffold_qa import *
import multiprocessing as mp
a=pd.read_json(qa/'attempts.jsonl',lines=True)
old=pd.read_json(F.parent/'Full520/queries.jsonl',lines=True)
new=pd.read_json(F/'query_metrics.jsonl',lines=True)
def by(d):return d[d.K.eq(20)&d.model.isin(['M3','M5'])].set_index(['model','query']).verified_local
diff=by(new)-by(old)
def replay(t):
 o.edit.MCS_TIMEOUT_S=45
 return o.edit.verify(t.s,t.x,t.canonical)['verdict']
if __name__=='__main__':
 b=a[a.model.isin(['M3','M5'])].copy()
 b['recheck']=b.local
 c=b[b.local=='MCS_TIMEOUT']
 with mp.get_context('fork').Pool(4) as pool:b.loc[c.index,'recheck']=pool.map(replay,[__import__('types').SimpleNamespace(**d) for d in c.to_dict('records')])
 b['conflict']=(b.recheck=='VERIFIED_POSITIVE')&(b.global_check=='CONTRADICTED_UNAMBIGUOUS')
 b['supported_local']=(b.recheck=='VERIFIED_POSITIVE')&~b.conflict
 b['accepted']=b.y.ne('')|(b.canonical==b.x)
 b.to_json(qa/'reviewed.jsonl',orient='records',lines=True)
 grp=b.groupby(['model','query'])
 z=pd.concat([by(old),by(new),grp.local.apply(lambda r:sum(r=='VERIFIED_POSITIVE')),grp.recheck.apply(lambda r:sum(r=='VERIFIED_POSITIVE')),grp.local.apply(lambda r:sum(r=='MCS_TIMEOUT')),grp.recheck.apply(lambda r:sum(r=='MCS_TIMEOUT'))],axis=1)
 z.columns=['early','official','fresh','longer','timeouts','still_timeout']
 z.to_csv(qa/'replay.csv');print(z[diff.ne(0)]);print(z.groupby(level=0).sum())
