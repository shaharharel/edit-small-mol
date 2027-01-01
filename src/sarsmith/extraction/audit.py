"""Read-only external-cohort reconciliation. No coordinator imports or side effects."""
from collections import Counter
from .config import BUNDLE, HERE, read, require, sha, frozen

def inspect_b03(b):
    hist=frozen('history.json.gz')
    for name in ['ASSIGNMENT_MANIFEST.json','SELECTED_MANIFEST.json','EXCLUDED_DOIS.csv']:
        require(sha(b/name)==hist['sources'][name],'assignment or holdout changed: '+name)
    m=read(b/'SELECTED_MANIFEST.json')['papers']
    reserve=read(HERE/'reservations.json')
    require(sha(b/'REPLACEMENTS.json')==reserve['source_sha256'],'replacement ledger drift')
    for doi in reserve['quarantined']:m.pop(doi)
    for doi,r in reserve['additional'].items():m[doi]={'chembl_doc_id':r['doc'][4:]}
    seen=set()
    decisions=Counter()
    elevated=[]
    for p in sorted((b/'build').glob('*/tasks_final/doc_*.json')):
        t=read(p)
        doi=t['doi']
        require(doi not in seen and str(t['doc_id'])==m[doi]['chembl_doc_id'],'task identity conflict')
        seen.add(doi)
        choices=t['table_selection']['decisions']
        decisions.update(s['decision'] for s in choices)
        if any(s['decision'].startswith('kept') and s['classification_original']=='collapsed' for s in choices):
            elevated.append(doi)
    workspaces=sorted((b/'workspaces').glob('b03_*'))
    for w in workspaces:
        for f in ['RULES.md','CLARIFICATIONS.md','DISPATCH_BRIEF.md','check_my_submission.py']:
            require(sha(w/('tools' if f.endswith('py') else 'instructions')/f)==sha(BUNDLE/f),'workspace drift')
        require(sha(w/'START_HERE_EXTRACTOR.md')==sha(HERE/'START_HERE_EXTRACTOR.md'),'starter changed')
    return dict(selected=len(m),prepared=len(seen),missing=sorted(set(m)-seen),verified_workspaces=len(workspaces),
                table_decisions=decisions,collapsed_retained=len(elevated),affected_dois=elevated,
                script_hashes={p.name:sha(p) for p in sorted((b/'tools').iterdir()) if p.suffix in ('.py','.sh')})

if __name__=='__main__':
    import sys,json
    from pathlib import Path
    print(json.dumps(inspect_b03(Path(sys.argv[1])),indent=2))
