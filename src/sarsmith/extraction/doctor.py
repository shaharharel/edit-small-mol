"""Offline installation and inventory check. No reader calls or storage mutations."""
import shutil,sqlite3,sys
from .config import DB,HERE,NAME,frozen,read,verify,sha
from .registry import exclusions

def doctor(a):
    import fitz,rdkit
    pin=verify()
    config=read(HERE/'protocol.json')
    db=sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True)
    chembl=db.execute("select count(*) from version where name='ChEMBL_36'").fetchone()[0]==1
    pool=frozen('pool.json.gz')
    history=frozen('history.json.gz')
    dois,ids,hashes=exclusions(a.root)
    eligible=[r for r in pool if r['normalized_doi'] not in dois and 'doc_'+r['chembl_doc_id'] not in ids and r['sha256'] not in hashes]
    paths=[a.pdf_root/r['wave']/r['filename'] for r in eligible]
    missing=[str(p) for p in paths if not p.is_file()]
    free=shutil.disk_usage(next(x for x in (a.root,*a.root.parents) if x.exists())).free
    need=3*sum(p.stat().st_size for p in paths if p.is_file())
    from .config import reader_runtime
    backend=reader_runtime(a.reader)
    versions=fitz.VersionBind==config['PyMuPDF'] and rdkit.__version__==config['rdkit']
    return dict(protocol=NAME,pin=pin,python=sys.version.split()[0],chembl=str(DB),chembl36=chembl,
                versions_match=versions,backend=backend,credentials='not probed',inventory=len(pool),
                exclusions=len(history['exclude']),remaining=len(eligible),missing=len(missing),
                missing_examples=missing[:3],free_GiB=round(free/2**30,2),reserve_GiB=round(need/2**30,2),
                ok=bool(backend and versions and not missing and chembl and free>need))
