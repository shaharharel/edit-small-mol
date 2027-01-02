"""Run the shared SARsmith evaluation stack without generating candidates."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
from itertools import chain
import os
from pathlib import Path
import subprocess
import time
import json
from collections import defaultdict

from sarsmith_eval.io.evaluation import (
    METHODS, NATIVE, VALIDATION_SHA, campaign, flat, key, references,
    normalize, encode, sha, reference_dict,
)

ROOT=Path(__file__).resolve().parents[2]
LEGACY=ROOT/'experiments/sarsmith_takeover/evaluation'
ROUND=ROOT/'experiments/sarsmith_round2'
ENCODER=Path.home()/'Documents/SARsmith/ScientificQA/encoder'


def fingerprint(paths):
    return sha(encode({str(p):sha(p.read_bytes()) for p in paths}))


def parse_ks(value):
    nums=sorted(set(int(k) for k in value.split(',')))
    if not nums or nums[0]<=0:raise argparse.ArgumentTypeError('positive prefixes required')
    return nums


def parser():
    cmd=argparse.ArgumentParser(description=__doc__,prog='sarsmith evaluate')
    source=cmd.add_mutually_exclusive_group(required=True)
    source.add_argument('--predictions',type=Path,nargs='+',help='one or more ordered JSONL files')
    source.add_argument('--campaign',type=Path,help='verified wave1 directory, validation only')
    cmd.add_argument('--references',required=True,type=Path)
    cmd.add_argument('--output',required=True,type=Path)
    cmd.add_argument('--k',type=parse_ks,default=parse_ks('1,2,5,10,20'))
    cmd.add_argument('--training',type=Path,help='train-only SMILES, one per line')
    cmd.add_argument('--encoder',type=Path,help='local frozen MiniLM folder (defaults to ScientificQA/encoder)')
    cmd.add_argument('--reasoning-judge',choices=['codex'])
    cmd.add_argument('--watch',type=int,help='refresh interval in seconds')
    cmd.add_argument('--threads',type=int,default=2,choices=range(1,17))
    cmd.add_argument('--cross-paper',action='store_true',
                     help='also run quadratic legacy cross-publication diagnostics on all draws')
    cmd.add_argument('--compute-only',action='store_true',help='defer report rendering')
    return cmd


def assemble(args):
    import torch,rdkit
    import sarsmith_eval.scoring.computational as core
    import official,v20_score,reasoning_specificity,hit_conditioned_edits
    from sarsmith_eval import molkey
    from sarsmith_eval.scoring import metrics,maxtan
    from sarsmith_eval.baselines.lm import parsing
    torch.set_num_threads(args.threads)
    out=args.output
    cache=out/'.cache'
    cache.mkdir(exist_ok=True)
    refs=references(args.references)
    panel=sha(args.references.read_bytes())
    if args.campaign and panel!=VALIDATION_SHA:
        raise ValueError('Campaign replay requires the unchanged exported validation panel')
    if args.reasoning_judge and panel!=VALIDATION_SHA:
        raise ValueError('Only the 308-query validation panel is approved for the bounded pilot')
    encoder=args.encoder or (ENCODER if ENCODER.exists() else None)
    if encoder and not (encoder/'model.safetensors').exists():
        raise ValueError('Missing local semantic encoder')
    code=fingerprint([Path(m.__file__) for m in [core,official,v20_score,reasoning_specificity,
        hit_conditioned_edits,core.gen,core.edit,core.strat,core.check,core.rc,
        molkey,metrics,maxtan,parsing]]+[ROOT/'src/sarsmith_eval/io/evaluation.py'])
    pin=fingerprint(sorted(f for f in encoder.iterdir() if f.is_file())) if encoder else None
    train={key(t.strip()) for t in args.training.read_text().splitlines() if t.strip()} if args.training else None
    if train is not None and not train:raise ValueError('empty training SMILES')
    config=dict(version=core.VERSION,k=args.k,reference_sha256=panel,references=len(refs),
                papers=len({r.paper_id for r in refs.values()}),code=code,
                semantic_encoder=str(encoder) if encoder else None,encoder_sha256=pin,
                rdkit=rdkit.__version__,torch=str(torch.__version__),threads=args.threads,
                standardization=molkey.STANDARDIZATION_VERSION,
                training_sha256=sha(args.training.read_bytes()) if train is not None else None)
    run_hash=sha(encode(config))
    manifest=dict(config,campaign=str(args.campaign) if args.campaign else None,
                  inputs={str(p):sha(p.read_bytes()) for p in args.predictions or []},
                  methods={},warnings=[],git=subprocess.run(['git','-C',str(ROOT),'rev-parse','HEAD'],
                  capture_output=True,text=True).stdout.strip())
    if not encoder:manifest['warnings'].append('Semantic similarity unavailable: no local encoder')
    if args.campaign:
        manifest['warnings']+=['A2 failed the full truncation gate. Preserve warning with all A2 results.',
                              'suffix-v7 is a sensitivity arm. Partial populations remain exploratory.']
        from sarsmith_eval.io.chat_campaign import RUNS, chat_campaign
        methods=METHODS+list(NATIVE)+['Mol2Mol-FT-12K','Mol2Mol-FT-Extended']+[r.model for r in RUNS]
        for m in methods:
            manifest['methods'][m]=dict(queries=0,attempts=0,eligible=256 if m.startswith('Mol2Mol') else len(refs))
    seen=set()
    data=(chain(campaign(args.campaign,refs),chat_campaign(args.campaign,refs))
          if args.campaign else flat(args.predictions))
    current=None
    acc=defaultdict(int)
    paths={k:out/('.'+k+'.tmp') for k in ('queries','attempts','plans','references','inventory')}
    from contextlib import ExitStack
    with ExitStack() as stack:
        streams={k:stack.enter_context(p.open('wb')) for k,p in paths.items()}
        for r in refs.values():streams['references'].write(encode(reference_dict(r))+b'\n')
        for m,q,d,h,old,protocol in data:
            if q not in refs or (m,q) in seen:raise ValueError(f'duplicate or unmatched query {m}/{q}')
            seen.add((m,q))
            if m!=current:
                print(time.ctime(),m,dict(acc),flush=True)
                current=m
            info=manifest['methods'].setdefault(m,dict(queries=0,attempts=0,eligible=len(refs)))
            if info.get('checkpoint',d.get('checkpoint'))!=d.get('checkpoint'):
                raise ValueError(f'Mixed checkpoints within {m}')
            if args.campaign and len(d['attempts'])!=20:raise ValueError('campaign stream not K=20')
            ck=sha(encode([run_hash,m,q,h,protocol]))
            f=cache/(ck+'.json')
            if f.exists():
                bundle=json.loads(f.read_bytes())
                acc['cached']+=1
            else:
                doc=normalize(m,q,d,refs[q])
                historical=None
                if old and set(args.k)<={1,2,5,10,20} and args.encoder is None and encoder:
                    historical=json.loads(old.read_bytes())
                    if [x['K'] for x in historical]!=[1,2,5,10,20] or any(
                        x['checkpoint']!=d['checkpoint'] for x in historical):
                        raise ValueError(f'invalid prior score {m}/{q}')
                    acc['legacy_scores']+=1
                bundle=core.evaluate(doc,refs[q],h,args.k,encoder,train,historical)
                temp=f.with_suffix('.tmp')
                temp.write_bytes(encode(bundle))
                temp.replace(f)
                acc['computed']+=1
            for name,rows in bundle.items():
                for row in rows:
                    row['protocol']=protocol
                    streams[name].write(encode(row)+b'\n')
            info.update(queries=info['queries']+1,attempts=info['attempts']+len(bundle['attempts']),
                        protocol=protocol,checkpoint=d.get('checkpoint'))
            streams['inventory'].write(encode(dict(model=m,query=q,sha=h,cache=ck,score_source=str(old) if old else None))+b'\n')
            if len(seen)%100==0:print(time.ctime(),len(seen),dict(acc),flush=True)
        if not seen:raise ValueError('no prediction streams')
    manifest['cache']=dict(acc)
    unchanged=all((out/(k+'.jsonl')).exists() and
        (out/(k+'.jsonl')).stat().st_size==p.stat().st_size for k,p in paths.items()) and (
        out/'inventory.jsonl').read_bytes()==paths['inventory'].read_bytes()
    for k,p in paths.items():p.replace(out/(k+'.jsonl'))
    tmp=out/'.manifest.tmp'
    tmp.write_bytes(encode(manifest))
    tmp.replace(out/'manifest.json')
    if args.reasoning_judge:
        from sarsmith_eval.report import judge
        judge.run(out)
    if not args.compute_only and (not unchanged or not args.watch or not (out/'.rendered').exists()):
        from sarsmith_eval.report import unified
        unified.build(out)
        (out/'.rendered').write_text(run_hash)
    if args.cross_paper:
        from sarsmith_eval.report import secondary
        secondary.build(out)
    print(time.ctime(),len(seen),'query streams',dict(acc),flush=True)


def main():
    args=parser().parse_args()
    if args.watch and (args.watch<60 or args.reasoning_judge):
        raise ValueError('watch interval must be >=60 seconds and excludes judge dispatch')
    for path in [args.references,args.training,*(args.predictions or [])]:
        if path and path.resolve().parent==args.output.resolve():
            raise ValueError('Keep input files outside the results directory')
    args.output.mkdir(exist_ok=True,parents=True)
    with (args.output/'.evaluate.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            if not args.watch:raise
            print(time.ctime(),'Existing evaluation has the lock, waiting for initial snapshot',flush=True)
            fcntl.flock(lock,fcntl.LOCK_EX)
        while True:
            try:
                assemble(args)
            except Exception:
                if not args.watch:raise
                import traceback
                traceback.print_exc()
            if not args.watch:break
            time.sleep(args.watch)


if __name__=='__main__':main()
