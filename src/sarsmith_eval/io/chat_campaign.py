"""Read verified, completed validation queries from the two single-turn GPU arms."""
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re

from sarsmith_eval.baselines.lm.backends import attempt_seed
from sarsmith_eval.io.evaluation import encode, key, sha

PANEL='232fcc0ddcdf349d5c680719c7bf01de0f9e16b202f2e1a2a5a6c7e5c1c5ba3e'


@dataclass(frozen=True)
class Run:
    model: str
    method: str
    release: str
    folder: str
    checkpoint: str
    gate: str
    driver: str


RUNS=(
    Run('Qwen3-8B','qwen3','qwen-v4','qwen-k20-v4',
        'b968826d9c46dd6066d109eabc6255188de91218',
        'dfa9265f07c5c64b8fa8e29a03d958451c38351775169f9f9039654639c43dea',
        '350c988f7c8376999e2098a9dc955e316604580b0917d00efe35cfb3ca87c3dd'),
    Run('MolOptAgent-7B','molopt_single_turn','chat-v3','molopt-k20-v3',
        '9873d2660155212f6a31042466a53b21cca5eeeb',
        '97fd3fb2eedfdef1ef0393e1df238244daa73a9cf6ef19b688d83e039d2f565a',
        'bcc129cd12d57514c53d379fb6664c9b68572a4317d32f70d1e1b7bdd95774cd'),
)


def grouped(folder,refs):
    groups=defaultdict(dict)
    for path in folder.glob('*.json'):
        hit=re.fullmatch(r'([a-f0-9]{32})-(0|[1-9]|1[0-9])\.json',path.name)
        if not hit or hit[1] not in refs:
            raise ValueError(f'Unexpected validation attempt {path}')
        groups[hit[1]][int(hit[2])]=path
    return groups


def assemble(run,q,files,ref):
    attempts=[]
    hashes=[]
    seconds=0
    first=None
    for i in range(20):
        raw=files[i].read_bytes()
        hashes.append(sha(raw))
        d=json.loads(raw)
        m,r=d['metadata'],d['result']
        seed=attempt_seed(q,run.method,20261222,i)
        identity=(m['method'],m['checkpoint'],m['gate'],m['driver'],m['validation'],
                  m['query_id'],m['attempt'],m['seed'])
        if identity!=(run.method,run.checkpoint,run.gate,run.driver,PANEL,q,i,seed):
            raise ValueError(f'Invalid validation identity {run.model}/{q}/{i}')
        if r['error'] or len(m['ids'])!=r['n_prompt_tokens']:
            raise ValueError(f'Incomplete generation {q}/{i}')
        inputs=(m['X'],m['G'],m['prompt'],m['ids'])
        if first is None:
            first=inputs
            if (key(m['X'])!=ref.parent_key or m['G']!=ref.objective or
                any(s not in m['prompt'] for s in inputs[:2])):
                raise ValueError(f'Unexpected validation conditioning {q}')
        elif inputs!=first:
            raise ValueError(f'Changed conditioning {q}/{i}')
        dec=m['decoding']
        if not (dec['do_sample'] and dec['temperature']==.7 and dec['top_p']==.8 and dec['top_k']==20
                and dec['max_new_tokens']==(2304 if len(m['X'])>256 else 768)
                and dec['repetition_penalty']==(1.0 if run.method=='qwen3' else 1.05)
                and m['soft_suffix']==(run.method=='qwen3' or len(m['X'])>256)):
            raise ValueError(f'Decoding changed {q}/{i}')
        # Strict two-line formatting is independent of chemical parseability.
        text=r['text']
        strict=re.fullmatch(r'STRATEGY:[ \t]+\S[^\n]*\nPRODUCT:[ \t]+\S+',text.strip())
        attempts.append(dict(query_id=q,attempt_index=i,attempt_id=f'{run.model}-{q}-{i}',
            seed=seed,status='ok' if strict else 'malformed',raw_text=text,
            strategy=d['parsed']['strategy'] or '',prompt=m['prompt'],
            hit_token_limit=r['hit_token_limit'],n_new_tokens=r['n_new_tokens']))
        seconds+=r['runtime_s']
    doc=dict(model=run.model,query_id=q,checkpoint=run.checkpoint,seconds=seconds,
             inputs=dict(X=first[0],G=first[1]),attempts=attempts)
    return doc,sha(encode([hashes,doc]))


def chat_campaign(base,refs):
    for run in RUNS:
        folder=Path(base)/'baselines-validation'/'chat-raw'/run.folder
        for q,files in sorted(grouped(folder,refs).items()):
            if len(files)!=20:
                continue
            d,h=assemble(run,q,files,refs[q])
            yield run.model,q,d,h,None,run.folder
