"""Official SARsmith-12K v1 benchmark. Historical panels are replay-only."""
import hashlib,json,os
from pathlib import Path
import pandas as pd
from .historical_assignment import load_historical, HISTORICAL_SHA256
EXPECTED={'train':(9398,921,2372),'validation':(1124,112,308),'test':(1967,190,520)}
VERSION='SARsmith-12K-v1'
MANIFEST='3a1c0c2fb6ce2681de8bc475befbbf5579888ee7a42b138a63bda414726f4f64'
FIELDS='paper_id episode_uid pair_uid engine prompt_group_M2 plan_group parent_hash objective_hash product_hash hypothesis_hash strategy_hash'.split()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def freeze(data,out):
    out.mkdir(mode=0o700,parents=True,exist_ok=True)
    hist=load_historical(str(data/'covf_v93_panels_historical/SPLIT_ASSIGNMENT.json'))
    src=data/'covf_v93_panels_uncapped/pair_level/manifest.csv'
    if digest(src)!=MANIFEST:raise ValueError('Changed pair manifest')
    x=pd.read_csv(src,usecols=FIELDS+['population_proxy_filtered'],dtype=str,keep_default_na=False)
    x=x[(x.population_proxy_filtered=='True') & ~x.filter(regex='_hash$').isin(['','None','e3b0c44298fc1c14']).any(axis=1)].copy()
    x['split']=x.paper_id.map(hist['assignment'])
    if len(x)!=12489 or not x.pair_uid.is_unique or x.prompt_group_M2.nunique()!=3200:raise ValueError('Dataset drift')
    meta=dict(version=VERSION,manifest=MANIFEST,assignment=HISTORICAL_SHA256,partitions={})
    for key,expected in EXPECTED.items():
        y=x[x.split==key].sort_values(['prompt_group_M2','product_hash','pair_uid'])
        if (len(y),y.paper_id.nunique(),y.prompt_group_M2.nunique())!=expected:raise ValueError(key)
        path=out/(key+'_manifest.csv')
        body=y[['split',*FIELDS]].to_csv(index=False).encode()
        if path.exists():
            if path.read_bytes()!=body:raise ValueError('Existing partition differs')
        else:
            with os.fdopen(os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),'wb') as f:f.write(body)
        meta['partitions'][key]=dict(records=expected[0],papers=expected[1],queries=expected[2],sha256=digest(path))
    return meta

def validate_campaign(cfg):
    if (cfg['version']!=VERSION or cfg['generation_split']!='test' or cfg['budget']!=20
        or cfg['prefixes']!=[1,2,5,10,20] or cfg['assignment']!=HISTORICAL_SHA256):
        raise ValueError('Invalid benchmark configuration')
    if 'arms' in cfg:
        names = set('frequent random Mol2Mol DrugAssist ChemDFM-direct ChemDFM-reasoning Qwen3-8B MolOptAgent-7B M1 M3 M5'.split())
        if len(cfg['arms']) != 11 or {a['model'] for a in cfg['arms']} != names:
            raise ValueError('Invalid official roster')
        for arm in cfg['arms']:
            if arm['scorecards'] != official_populations(arm['model']) or arm['attempts'] != 10400:
                raise ValueError('Invalid evaluation population or budget')
    if cfg['inference_enabled']:raise PermissionError('Test generation sealed pending protocol and model freeze')
    return True


def official_populations(method):
    return ['Test-Full'] + (['Test-Clean'] if method == 'Mol2Mol' else [])


def validate_comparison(left, right):
    if left != 'Test-Full' or right != 'Test-Full':
        raise ValueError('Official paired comparisons require Test-Full on both sides')


def validate_method_release(cfg,method,evidence):
    """Global inference stays disabled. Allow only an individually frozen sealed run."""
    validate_campaign(cfg)
    if cfg.get('protocol')!='frozen' or not all(cfg.get(k) for k in
            ['integrity_review_passed','exposure_verified','code_hashes','mask_sha256']):
        raise PermissionError('Incomplete release checks')
    if not all(digest(Path(p))==sha for p,sha in cfg['code_hashes'].items()):
        raise PermissionError('Implementation changed after freeze')
    official={'M0-Y':'ChemDFM-direct','M0-HSY':'ChemDFM-reasoning'}.get(method,method)
    matches=[a for a in cfg['arms'] if a['model']==official]
    if len(matches)!=1 or not evidence.get('qualified') or evidence.get('model')!=method:
        raise PermissionError('Missing individual qualification')
    if not evidence.get('sealed') or not evidence.get('identity'):
        raise PermissionError('Unsealed or unidentified checkpoint')
    if method in ('M1','M3','M5') and not evidence.get('selection_locked'):
        raise PermissionError('Final checkpoint selection required')
    return True
