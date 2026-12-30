import json,time,torch,dataclasses
from pathlib import Path
from sarsmith_eval.adapters.sequence_based import Mol2MolAdapter
from sarsmith_eval.generation.interface import GenerationQuery,Mode
from sarsmith_eval.scoring.metrics import AttemptStream,score_query
torch.set_num_threads(3)
a=Mol2MolAdapter()
assert a.verify_prior()['matches']
a.load()
root=Path.home()/'Documents/SARsmith/final'
dest=root/'validation/Mol2Mol'
dest.mkdir(parents=True,exist_ok=True)
for line in (root/'validation_inputs.jsonl').open():
 x=json.loads(line)
 q=GenerationQuery(x['query_id'],Mode.A,x['parent_smiles'])
 path=dest/(q.query_id+'.json')
 if path.exists():
  assert len(json.loads(path.read_text())['attempts'])==20
  continue
 start=time.monotonic()
 attempts=[dataclasses.asdict(r) for r in a.run(q,k=20,seed=20261222,condition_id='direct')]
 assert len(attempts)==20
 scores=score_query(AttemptStream(q.query_id,q.parent_smiles,[r.get('product_smiles_raw') or '' for r in attempts]),{},20)
 tmp=path.with_suffix('.tmp')
 tmp.write_text(json.dumps(dict(checkpoint=a.checkpoint_id,attempts=attempts,seconds=time.monotonic()-start,valid=scores.n_valid)))
 tmp.replace(path)
 print('slots',len(attempts),'valid',scores.n_valid,'seconds',round(time.monotonic()-start,2),flush=True)
