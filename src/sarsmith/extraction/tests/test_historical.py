"""Use the supplied 20 paper panel. No worker launch or paid calls."""
import ast,shutil,sys,subprocess
import pytest
from sarsmith.extraction.historical import stage,reconcile,SOURCE
from sarsmith.extraction.config import Path,read,sha,write
from sarsmith.extraction.preparation import hashes

def test_archived_sessions(tmp_path,monkeypatch,request):
    r=Path.home()/'Documents/SARsmith/scientific-replay'
    if not (r/'history20/work/progress.json').exists() or sys.platform!='darwin':
        pytest.skip('macOS controlled archive not installed')
    panel=read(r/'supplied-ordered/panel.json')
    b=tmp_path.resolve()/'B99'
    m=dict(reader='gpt',batch='B99',attempts=3,model='gpt-6.1-terra',workers=4,sessions={})
    for i,(name,item) in enumerate(panel.items()):
        sid=f'b99_{i:04}'
        m['sessions'][sid]=item['docs']
        src=next((r/'supplied').glob('*/tasks/'+item['docs'][0]+'.json')).parent.parent
        ws=b/'readers'/sid
        shutil.copytree(src,ws,ignore=shutil.ignore_patterns('reports','ASSIGNMENT.md'))
        write(b/'inputs'/(sid+'.json'),hashes(ws))
    write(b/'manifest.json',m);write(b/'key.json',{})
    write(b/'ready.json',dict(key=sha(b/'key.json'),manifest=sha(b/'manifest.json'),inputs=hashes(b/'inputs')))
    # Never install real credentials into the fixture.
    home=b/'fixture-home';write(home/'.codex/auth.json',{})
    monkeypatch.setenv('HOME',str(home))
    import tempfile
    directory=tempfile.TemporaryDirectory(prefix='sarsmith-gpt.',dir='/private/tmp')
    request.addfinalizer(directory.cleanup)
    private=Path(directory.name)
    private.chmod(0o700)
    import sarsmith.extraction.historical as h
    monkeypatch.setattr(h.tempfile,'mkdtemp',lambda **kw:str(private))
    admin=stage(b,m)
    assert stage(b,m)==admin
    def functions(path):
        return {x.name:ast.dump(x) for x in ast.parse(path.read_text()).body if isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef)) and x.name!='main'}
    assert functions(admin/'production.py')==functions(SOURCE/'production.py')
    for name in panel:
        src=r/'history20/work/results'/name
        shutil.copytree(src,b/'gpt3k/work/results'/name)
    original=dict(m,sessions={k:v['docs'] for k,v in panel.items()})
    for k,sid in zip(panel,m['sessions']):
        (b/'readers'/sid).rename(b/'readers'/k)
    assert reconcile(b,original)==[]
    assert len(list((b/'checks').glob('*/*.json')))==20
