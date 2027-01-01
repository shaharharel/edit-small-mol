"""Offline fresh-process acceptance on the native 20-paper outputs, with no agent calls."""
import os,sys,shutil,json,subprocess
from pathlib import Path
import pytest
from sarsmith.extraction.config import ROOT,write,read,sha,verify,HERE
from sarsmith.extraction.preparation import hashes

def test_full_panel(tmp_path):
    dest=Path(os.environ.get('SARSMITH_PANEL',Path.home()/'Documents/SARsmith/replay20-v93'))
    if not (dest/'consistency.csv').is_file():pytest.skip('20-paper reader artifacts not installed')
    panel=read(dest/'panel.json')
    root=tmp_path.resolve()
    b=root/'B99'
    m=dict(read(dest/'historical/manifest.json'),batch='B99',native=True,workers=4,lease_seconds=3600,
           duplicates=[],attempts=3,pin=verify(),operations=sha(HERE/'operations.json'),model='gpt-6.1-terra')
    write(b/'manifest.json',m)
    shutil.copyfile(dest/'historical/key.json',b/'key.json')
    for sid in panel:
        ws=b/'readers'/sid
        shutil.copytree(dest/'historical/readers'/sid,ws,ignore=shutil.ignore_patterns('answers'))
        (ws/'answers').mkdir()
        write(b/'inputs'/(sid+'.json'),hashes(ws))
    write(b/'ready.json',dict(key=sha(b/'key.json'),manifest=sha(b/'manifest.json'),inputs=hashes(b/'inputs')))
    def run(action,*args):
        r=subprocess.run([sys.executable,'-m','sarsmith.extraction',action,'--batch','B99','--root',str(root),*args],
                         cwd=root,env={**os.environ,'PYTHONPATH':str(ROOT/'src')},capture_output=True,text=True)
        assert r.returncode==0,r.stderr
        return json.loads(r.stdout.splitlines()[-1])
    assert 'ignore-user-config' in run('launch')['command']
    for i,(sid,entry) in enumerate(panel.items()):
        key=['--owner',f'agent{i}']
        claim=run('claim',*key)
        ws=Path(claim['workspace'])
        assert not list((ws/'answers').iterdir())
        assert not (ws/'key.json').exists()
        assert sorted(p.stem for p in (ws/'tasks').glob('*.json'))==entry['docs']
        token=claim['token']
        key+=['--assignment',token]
        assert run('resume')['active']==1
        run('heartbeat',*key)
        for doc in entry['docs']:
            for suffix in ['.json','.meta.json']:
                fn=doc+suffix
                shutil.copyfile(dest/entry['workspace']/'answers'/fn,ws/'answers'/fn)
            shutil.copytree(dest/entry['workspace']/'reports'/doc,ws/'reports'/doc,dirs_exist_ok=True)
            write(b/'ledger'/token/(doc+'.json'),read(dest/'ledger'/sid/(doc+'.json')))
        assert run('validate',*key)==run('complete',*key)
    failed=sum(1 for p in dest.glob('ledger/*/doc_*.json') if read(p)['status']!='passed')
    assert run('status')['status'].get('invalid',0)==failed
    assert run('resume')['remaining']==failed
    run('merge','--accepted-only')
    old=sha(b/'release/receipt.json')
    run('merge','--accepted-only')
    assert old==sha(b/'release/receipt.json')
    assert read(b/'release/receipt.json')['counts']['papers']==20-failed
