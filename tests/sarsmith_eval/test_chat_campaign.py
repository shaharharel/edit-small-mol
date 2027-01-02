import json
from types import SimpleNamespace
import pytest

from sarsmith_eval.io.chat_campaign import RUNS, PANEL, chat_campaign, attempt_seed


@pytest.mark.parametrize("run", RUNS)
def test_chat_completion_and_receipt(tmp_path,run):
    q="a"*32
    ref={q:SimpleNamespace(parent_key='CCO',objective='soluble')}
    folder=tmp_path/'baselines-validation/chat-raw'/run.folder
    folder.mkdir(parents=True)
    for i in range(20):
        m=dict(method=run.method,checkpoint=run.checkpoint,gate=run.gate,driver=run.driver,
               query_id=q,attempt=i,validation=PANEL,seed=attempt_seed(q,run.method,20261222,i),
               X='CCO',G='soluble',prompt="CCO soluble",ids=[3],soft_suffix=run.method=='qwen3',
               decoding=dict(do_sample=True,temperature=.7,top_p=.8,top_k=20,max_new_tokens=768,
                             repetition_penalty=1.0 if run.method=='qwen3' else 1.05))
        d=dict(metadata=m,parsed=dict(strategy="shorten"),result=dict(
            text="STRATEGY: shorten\nPRODUCT: CNO",runtime_s=1,error="",hit_token_limit=False,
            n_prompt_tokens=1,n_new_tokens=3))
        p=folder/f'{q}-{i}.json'
        p.write_text(json.dumps(d))
        if i==18:
            assert not list(chat_campaign(tmp_path,ref))
    [(name,query,doc,*_)]=list(chat_campaign(tmp_path,ref))
    assert (name,query,doc["seconds"])==(run.model,q,20)
    assert [a['attempt_index'] for a in doc['attempts']]==list(range(20))
    for k in ('gate','driver','checkpoint','query_id','seed'):
        p.write_text(json.dumps(dict(d,metadata=dict(m,**{k:'wrong'}))))
        with pytest.raises(ValueError,match='Invalid validation identity'):
            list(chat_campaign(tmp_path,ref))
