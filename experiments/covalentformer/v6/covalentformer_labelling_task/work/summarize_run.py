#!/usr/bin/env python3
import collections,concurrent.futures,json,re,statistics,subprocess
from pathlib import Path
import run_intent as r

def category(text):
    rules=[('missing_citations',('no contacts_cited',)),('coverage',('missing pair','unexpected pair','pair_id','duplicate')),('analogue_echo',('analogue_smiles',)),('distance_mismatch',('distance', 'matches no row')),('missing_atom_row',('no atom row','no row','not in atom table')),('site_or_fate',('site_of_change','fate ')),('uncertain_row',('uncertain',)),('intent',('intent_',)),('caps',('words','sentences')),('schema',('missing required','missing field'))]
    for name,needles in rules:
        if any(s in text.lower() for s in needles):return name
    return 'other'

def audit(job):
    b,role,path=job
    result=subprocess.run([r.PYTHON,str(r.ROOT/'tools/check_contacts_against_evidence.py'),'--file',str(path),'--batch',b],capture_output=True,text=True)
    log=r.WORK/'final_audit'/f'{path.stem}_contacts.log';log.write_text(result.stdout+result.stderr)
    errors=[line.strip()[2:] for line in result.stdout.splitlines() if line.strip().startswith('! ')]
    ids=re.findall(r'^(P\d{6})\s+FAIL',result.stdout,re.M)
    return {'batch':b,'reviewer':role,'exit_code':result.returncode,'pairs_flagged':len(ids),'categories':dict(collections.Counter(category(x) for x in errors)),'messages':errors,'log':str(log.relative_to(r.ROOT))}

def main():
    r.preserve();(r.WORK/'final_audit').mkdir(exist_ok=True)
    metrics=[];agreements=[];jobs=[]
    residue=re.compile(r'\b[A-Z]{2,3}\d+\b')
    for b,ids in r.MAN.items():
        allrows={}
        for role in (*r.LETTERS,'chair'):
            path=r.target(b,role);data=r.validate(path,b,role);allrows[role]=data;jobs.append((b,role,path))
            fates=collections.Counter(c['fate'] for row in data.values() for c in row['contacts_cited']);sources=collections.Counter(row['intent_source'] for row in data.values());verdicts=collections.Counter(row.get('verdict') for row in data.values() if role=='chair')
            metrics.append({'batch':b,'reviewer':role,'pairs':len(data),'intent_source':dict(sources),'intent_inferred_rate':sources['inferred']/len(data),'fates':dict(fates),'retained_citation_rate':fates['retained']/max(sum(fates.values()),1),'no_number_in_prose':sum(not re.search(r'\d',row['reasoning']) for row in data.values()),'verdicts':dict(verdicts),'direction_conflicts':sum(row['direction_conflict'] for row in data.values())})
        a,bb=(allrows[x] for x in r.LETTERS)
        same=shared=sourceagree=anchor=0
        for pid in ids:
            same+=set(residue.findall(a[pid].get('intent_target') or ''))==set(residue.findall(bb[pid].get('intent_target') or ''))
            shared+=bool(set(residue.findall(a[pid]['reasoning']))&set(residue.findall(bb[pid]['reasoning'])))
            sourceagree+=a[pid]['intent_source']==bb[pid]['intent_source']
            anchor+=bool({c['partner'].split('.')[0] for c in a[pid]['contacts_cited']}&{c['partner'].split('.')[0] for c in bb[pid]['contacts_cited']})
        agreements.append({'batch':b,'pairs':len(ids),'same_intent_target_residue_set':same,'shared_prose_residue':shared,'same_intent_source':sourceagree,'shared_anchor_residue':anchor})
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:audits=list(pool.map(audit,jobs))
    pooled={}
    for role in (*r.LETTERS,'chair','all'):
        rows=[x for x in metrics if role=='all' or x['reviewer']==role];n=sum(x['pairs'] for x in rows);sources=collections.Counter();fates=collections.Counter();verdicts=collections.Counter()
        for x in rows:sources.update(x['intent_source']);fates.update(x['fates']);verdicts.update(x['verdicts'])
        pooled[role]={'pairs':n,'intent_source':dict(sources),'fates':dict(fates),'verdicts':dict(verdicts),'intent_inferred_rate':sources['inferred']/n,'retained_citation_rate':fates['retained']/max(sum(fates.values()),1),'no_number_in_prose':sum(x['no_number_in_prose'] for x in rows),'direction_conflicts':sum(x['direction_conflicts'] for x in rows)}
    spreads={}
    for name in ('intent_inferred_rate','retained_citation_rate'):
        vals=[pooled[x][name] for x in (*r.LETTERS,'chair')];spreads[name]={'min':min(vals),'max':max(vals),'spread':max(vals)-min(vals)}
    result={'created_at':r.now(),'scope':r.schema.scope(r.MAN),'model':r.MODEL,'per_batch_reviewer':metrics,'per_reviewer_and_pooled':pooled,'reviewer_spreads':spreads,'raw_labeller_agreement_per_batch':agreements,'contact_checks_per_file':audits,'contact_check_categories_pooled':dict(sum((collections.Counter(x['categories']) for x in audits),collections.Counter())),'contact_check_files_with_findings':sum(x['exit_code']!=0 for x in audits),'inputs_and_outputs_preserved':True}
    (r.WORK/'final_report.json').write_text(json.dumps(result,indent=2))
    r.preserve();print(json.dumps({'chair_verdicts':pooled['chair']['verdicts'],'contact_files_flagged':result['contact_check_files_with_findings'],'contact_categories':result['contact_check_categories_pooled']}))
if __name__=='__main__':main()
