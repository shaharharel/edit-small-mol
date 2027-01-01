import csv,random,re,sqlite3
from collections import defaultdict
from .config import HERE,DB,Path,require,read,frozen,sha

def normalize(s):
    return re.sub(r'^(?:doi:\s*|https?://(?:dx\.)?doi.org/)','',s.strip().lower()).strip()

def identity(db,doi,index):
    rows=index.get(doi,[])
    require(len(rows)==1,'missing or ambiguous DOI: '+doi)
    doc=rows[0][0]
    n=db.execute('select count(distinct compound_key) from compound_records where doc_id=?',(doc,)).fetchone()[0]
    require(8<=n<=600,'outside compound range: '+doi)
    return 'doc_'+str(doc),n

def exclusions(root):
    h=frozen('history.json.gz')
    dois=set(h['exclude'])
    docs=set()
    pdfs=set()
    for doc,r in h['publications'].items():
        if all(a['batch']=='B03' for a in r['readings']):continue
        docs.add(doc)
        dois.add(r['doi'])
        pdfs.update(a.get('pdf') for a in r['readings'])
    # The aborted draw never became a production cohort. Keep known unreadable PDFs excluded.
    dois.update(read(HERE/'reservations.json')['quarantined'])
    for r in frozen('pool.json.gz'):
        if r['normalized_doi'] in dois:pdfs.add(r['sha256'])
    for p in sorted(root.glob('B*/manifest.json')):
        for doc,r in read(p)['papers'].items():
            docs.add(doc)
            dois.add(r['doi'])
            pdfs.add(r['sha256'])
    return dois,docs,pdfs

def stratified(groups,n,rng):
    require(n>0 and n<=sum(map(len,groups.values())),'insufficient eligible papers')
    bins=[sorted(groups[q]) for q in sorted(groups)]
    for b in bins:rng.shuffle(b)
    out=[]
    while len(out)<n:
        for b in bins:
            if b:out.append(b.pop())
            if len(out)==n:break
    return out

def select(a):
    rng=random.Random(a.seed)
    blocked,docs,hashes=exclusions(a.root)
    candidates={}
    groups=defaultdict(list)
    if a.sample is not None:
        for r in frozen('pool.json.gz'):
            doi=r['normalized_doi']
            pid='doc_'+r['chembl_doc_id']
            path=a.pdf_root/r['wave']/r['filename']
            if doi in blocked or pid in docs or r['sha256'] in hashes or not path.is_file():continue
            if doi in candidates:continue
            q=int(r['quintile'])
            candidates[doi]=(path,q,r['sha256'])
            groups[q].append(doi)
        chosen=stratified(groups,a.sample,rng)
    else:
        require(a.papers is not None,'supply --sample or --papers')
        if a.papers.is_dir():
            rows=[dict(pdf=str(p)) for p in sorted(a.papers.glob('*.pdf'))]
        elif a.papers.suffix.lower()=='.pdf':rows=[dict(pdf=str(a.papers.resolve()))]
        else:
            with a.papers.open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        pool={r['normalized_doi']:r for r in frozen('pool.json.gz')}
        for r in rows:
            doi=normalize(r.get('doi',''))
            if r.get('pdf'):path=a.papers.parent/r['pdf']
            else:
                require(doi in pool,'PDF required: '+doi)
                path=a.pdf_root/pool[doi]['wave']/pool[doi]['filename']
            doi=doi or normalize(path.stem.split('__')[0].replace('_','/',1))
            require(doi not in candidates and doi not in blocked,'duplicate or excluded: '+doi)
            candidates[doi]=(path,int(pool.get(doi,{}).get('quintile',0)),None)
        chosen=sorted(candidates)
    require(chosen,'empty selection')
    db=sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True)
    require(db.execute("select 1 from version where name='ChEMBL_36'").fetchone(),'wrong ChEMBL')
    index=defaultdict(list)
    for pid,doi in db.execute('select doc_id,lower(doi) from docs where doi is not null'):
        index[doi].append((pid,))
    papers={}
    bins=defaultdict(list)
    for doi in chosen:
        path,q,expected=candidates[doi]
        path=path.resolve(strict=True)
        require(path.suffix.lower()=='.pdf' and path.stem.split('__')[0].replace('_','/',1).lower()==doi,'PDF DOI filename mismatch: '+doi)
        doc,n=identity(db,doi,index)
        h=sha(path)
        require(not expected or h==expected,'source PDF drift')
        require(h not in hashes and doc not in docs,'duplicate document or PDF')
        hashes.add(h)
        docs.add(doc)
        papers[doc]=dict(doi=doi,pdf=str(path),sha256=h,quintile=q,compounds=n)
        bins[q].append(doc)
    count=round(len(papers)*a.duplicate_rate)
    twice=stratified(bins,count,rng) if count else []
    primary=list(papers)
    rng.shuffle(primary)
    sessions={}
    for group in (primary,twice):
        for i in range(0,len(group),5):
            sessions[f'{a.batch.lower()}_{len(sessions):04}']=group[i:i+5]
    return dict(papers=papers,sessions=sessions,duplicates=twice,seed=a.seed,
                eligible_by_stratum={str(k):len(v) for k,v in groups.items()},reader=a.reader,model=a.model)
