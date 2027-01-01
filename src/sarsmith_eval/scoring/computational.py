"""Attach attempt-level evidence and reasoning diagnostics to the existing validation scorer."""
from functools import lru_cache
from itertools import combinations
from statistics import mean
from collections import Counter
from rdkit import Chem
from sarsmith_eval.io.evaluation import NATIVE
from sarsmith_eval.molkey import mol_key
from official import met,gen,check,edit,rc,parse_generation,strat
from hit_conditioned_edits import descr
from reasoning_specificity import TOKEN_RE,NEAR_DUPLICATE_THRESHOLDS
from v20_score import embeddings,compare,measure

VERSION='computational-1'


def avg(values):
    ok=[float(v) for v in values if v is not None]
    return mean(ok) if ok else None


@lru_cache(50000)
def changes(parent,y):
    """Added and removed Morgan features are different events. Undefined when no change."""
    before=set(met._fp(parent).GetOnBits())
    after=set(met._fp(y).GetOnBits())
    return (after-before)|{2048+i for i in before-after}


@lru_cache(50000)
def describe(x,y):
    return descr(Chem.MolFromSmiles(x),Chem.MolFromSmiles(y))


@lru_cache(50000)
def check_pair(s,x,y):
    return check.check_one(s,x,y)['verdict'],edit.verify(s,x,y)['verdict']


def attempts(doc,r,sha):
    model=doc['model']
    native=model in NATIVE or model.startswith('Mol2Mol-FT-')
    seen=set()
    for a in doc['attempts']:
        if not native and a.get('raw_text') is not None:
            p=parse_generation(a['raw_text'],allow_tier3=True)
            raw=p.smiles or ''
            route=p.tier
        else:
            raw=a.get('product_smiles_raw') or a.get('smiles') or a.get('product') or ''
            route='provided'
        if not isinstance(raw,str):raise ValueError('product must be a string')
        y=met.accept_generated(raw)
        v=gen.canon(raw) if raw else None
        p=doc['plans'][a['plan_index']] if doc['plans'] else {}
        h,s=p.get('hypothesis') or '',p.get('strategy') or ''
        c,l=check_pair(s,r.parent_key,v) if s and v else (None,None)
        vals=describe(r.parent_key,y.key) if y.ok else {}
        verdict=rc.classify(f'<hypothesis>{h}</hypothesis><strategy>{s}</strategy>',v,r.parent_key)[0] if p and v else None
        row=dict(model=model,query=r.query_id,paper=r.paper_id,sha=sha,checkpoint=doc['checkpoint'],
            attempt_index=a['attempt_index'],attempt_id=a.get('attempt_id'),status=a['status'],
            seed=a.get('seed'),plan_index=a['plan_index'],hypothesis_index=p.get('hypothesis_index'),
            parent=doc['inputs']['X'],objective=doc['inputs']['G'],hypothesis=h,strategy=s,
            smiles=raw,canonical=y.key,valid=y.ok,parseable=mol_key(raw).ok,invalid_reason=y.reason,
            truncated=a.get('hit_token_limit'),extraction_route=route,
            parent_copy=y.ok and y.key==r.parent_key,duplicate=y.ok and y.key in seen,
            structural_verdict=c,local_verdict=l,classification=verdict,
            supported=l=='VERIFIED_POSITIVE',contradicted=c=='CONTRADICTED_UNAMBIGUOUS',
            checker_timeout=l=='MCS_TIMEOUT',**vals)
        row['conflict']=row['supported'] and row['contradicted']
        row.update({f'hit_{label}':int(y.key in getattr(r,label)) if getattr(r,label) else None
                    for label in 'DESP'})
        if y.ok:seen.add(y.key)
        yield row


def plans(doc,ref,targets,encoder):
    if not doc['plans']:return [],{},{}
    obj=doc['inputs']['G']
    texts={p[field] for p in doc['plans'] for field in ('hypothesis','strategy') if p[field]}
    texts.update(x for pair in targets for x in pair)
    texts.add(obj)
    vec=embeddings(sorted(texts),encoder) if encoder and texts!={''} else {}
    alignment=compare(doc,targets,vec=vec) if vec and targets else {}
    rows=[]
    for i,p in enumerate(doc['plans']):
        h,s=p['hypothesis'],p['strategy']
        a=dict(alignment.get(i,{}))
        if a:
            if not obj:a['s_goal']=None
            idx=max(range(len(targets)),key=lambda j:float(vec[h]@vec[targets[j][0]])+
                    float(vec[s]@vec[targets[j][1]]))
            a['matched_reference_index']=idx
        found,blocked=check.claims_in(s)
        rows.append(dict(model=doc['model'],query=ref.query_id,paper=ref.paper_id,
            plan_index=i,source_index=p['source_index'],hypothesis_index=p['hypothesis_index'],
            hypothesis=h,strategy=s,complete=bool(h and s),claims=found,blockers=blocked,
            operation=bool(rc.EDIT_VERB.search(s)),generic_word=bool(rc.GENERIC.search(s)),
            hypothesis_goal=float(vec[h]@vec[obj]) if vec and h and obj else None,**a))
    return rows,alignment,vec


def repetition(items,vec):
    tokens=[set(TOKEN_RE.findall(t.lower())) for t in items]
    lexical=[len(x&y)/len(x|y) for x,y in combinations(tokens,2) if x and y]
    semantic=[float(vec[x]@vec[y]) for x,y in combinations(items,2)] if vec else []
    return dict(distinct=len(set(items)),nonempty=len(items),pairs=len(lexical),
        jaccard=avg(lexical),semantic_cosine=avg(semantic),
        **{'near_'+str(int(t*100)):avg(x>=t for x in lexical) for t in NEAR_DUPLICATE_THRESHOLDS})


def reasoning(prefix,selected,vec):
    result={}
    for f,idx in [('hypothesis','hypothesis_index'),('strategy','plan_index')]:
        units={p[idx]:p[f] for p in selected}
        texts=[v for v in units.values() if v.strip()]
        result.update({'R3_'+f+'_'+k:v for k,v in repetition(texts,vec).items()})
        result['R1_'+f+'_draws']=len(units)
        result['R1_'+f+'_presence']=len(texts)/len(units)
    result.update(R1_plan_n=len(selected),R1_distinct_complete_plans=len({(p['hypothesis'],p['strategy']) for p in selected if p['complete']}),R1_complete=avg(p['complete'] for p in selected),
        R1_operations=avg(p['operation'] for p in selected),R1_generic_word=avg(p['generic_word'] for p in selected),
        R1_claims=avg(bool(p['claims']) for p in selected),
        R1_generic_only=avg(p['generic_word'] and not p['operation'] for p in selected),
        R2_annotated_matches=sum('matched_reference_index' in p for p in selected))
    for col in ('h_ref_in_pair','s_ref_in_pair','pair_similarity','hs_similarity','hypothesis_goal','s_goal'):
        result['R2_'+col]=avg(p.get(col) for p in selected)
    for name in ('supported','contradicted','conflict','checker_timeout'):
        result['R4_'+name]=sum(a[name] for a in prefix)
    result['R4_settled']=sum(a['structural_verdict'] in ('CONSISTENT_NOT_ESTABLISHED','CONTRADICTED_UNAMBIGUOUS') for a in prefix)
    result['R4_missing']=sum(not a['structural_verdict'] for a in prefix)
    result['R4_abstain']=len(prefix)-result['R4_settled']-result['R4_missing']
    result['R4_coverage']=result['R4_settled']/len(prefix)
    result['R4_local_assessed']=sum(a['local_verdict'] in ('VERIFIED_POSITIVE','NOT_LOCALISED','VERIFIED_FEATURE_POSITION_UNVERIFIED') for a in prefix)
    result['R4_attempt_n']=len(prefix)
    result['R4_local_supported_only']=result['R4_supported']-result['R4_conflict']
    result['R4_contradiction_only']=result['R4_contradicted']-result['R4_conflict']
    result['R4_local_verdicts']=dict(Counter(a['local_verdict'] or 'NO_INPUT' for a in prefix))
    result['R4_classification']=dict(Counter(a['classification'] or 'NO_INPUT' for a in prefix))
    if 1<len(selected)<len(prefix):
        pairs={True:[],False:[]}
        for x,y in combinations(prefix,2):
            if x['canonical'] and y['canonical']:
                a,b=[changes(t['parent'],t['canonical']) for t in (x,y)]
                if a and b:pairs[x['plan_index']==y['plan_index']].append(len(a&b)/len(a|b))
        for same,key in [(True,'within'),(False,'between')]:
            result['R5_edit_'+key]=avg(pairs[same])
            result['R5_edit_n_'+key]=len(pairs[same])
        if all(pairs.values()):result['R5_edit_delta']=avg(pairs[True])-avg(pairs[False])
    return result


def evaluate(doc,r,sha,ks,encoder=None,training=None,existing=None):
    """Reuse frozen prefix scores where possible and retain row-level scientific evidence."""
    a=list(attempts(doc,r,sha))
    targets=list(dict.fromkeys((p['H'],p['S']) for p in r.plans if p.get('H') and p.get('S')))
    p,align,vec=plans(doc,r,targets,encoder)
    for plan in p:
        ys=[row for row in a if row['plan_index']==plan['plan_index']]
        plan.update(products=len(ys),valid_products=sum(row['valid'] for row in ys),
                    recovered=any(row['hit_D'] for row in ys))
    if existing is None:
        data=dict(k=ks,round2=bool(doc.get('calls')),agreement=align,products=[v['smiles'] for v in a],
                  diagnostics=[(v['structural_verdict'],v['local_verdict']) for v in a])
        existing=list(measure(doc,r,targets,prepared=data,training=training))
    out=[]
    for row in existing:
        k=row['K']
        if k not in ks:continue
        prefix=a[:k]
        if len(prefix)!=k or row['model']!=doc['model'] or row['query']!=r.query_id or row['paper']!=r.paper_id:
            raise ValueError('mismatched prefix')
        used={v['canonical']:v for v in prefix if v['valid'] and not v['parent_copy']}
        if set(row['recovered_D'])!=set(used)&r.D or sum(v['valid'] for v in prefix)!=round(k*row['valid']):
            raise ValueError(f"{doc['model']}/{r.query_id}: molecular replay disagreement")
        row.update(sha=sha,reference_counts={f:len(getattr(r,f)) for f in 'DESP'},
            missing_slots=sum(v['status']=='missing' for v in prefix),
            parseable_rate=avg(v['parseable'] for v in prefix),
            max_tan_failed=not bool(used),uniqueness=(len(used)/(k-row['chemistry_failures']) if k>row['chemistry_failures'] else None),
            mmp_like=avg(t['mmp_like'] for t in used.values()),scaffold_retention=avg(t['scaffold_retained'] for t in used.values()),
            parent_tanimoto=avg(t.get('tanimoto') for t in prefix),mean_delta_mw=avg(t['d_mw'] for t in used.values()))
        if r.S:
            row.update(hit_S=int(bool(set(used)&r.S)),recall_S=len(set(used)&r.S)/len(r.S))
        else:row.update(hit_S=None,recall_S=None)
        if training is not None:
            row['training_novelty']=avg(y not in training for y in used)
        if any(v['status']=='unknown' for v in prefix):row.update(strict_schema=None,compliant_fraction=None)
        row['truncation_observed']=sum(v['truncated'] is not None for v in prefix)
        if not doc.get('calls') and row['truncation_observed']!=k:row['truncated']=None
        if p:
            selected=[p[i] for i in sorted({v['plan_index'] for v in prefix})]
            row.update(reasoning(prefix,selected,vec))
            if len(selected)>1 and row.get('within_plan') is not None and row.get('between_plan') is not None:
                row['R5_molecular_delta']=row['within_plan']-row['between_plan']
        out.append(row)
    return dict(queries=out,attempts=a,plans=p)
