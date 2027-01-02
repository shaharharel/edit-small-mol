"""Exact generated-only penalty shared with expand19.py, no runtime campaign imports."""
from transformers import LogitsProcessorList
class SuffixPenalty:
    """Soft penalty for repeated motif runs. Generated tokens only, no stop overrides."""
    def __init__(self,prompt_length):
        self.start=prompt_length
        self.counts={}

    def __call__(self,input_ids,scores):
        assert input_ids.size(0)==1
        tokens=input_ids[0,self.start:]
        if len(tokens)<25:return scores
        tail=tokens[-25:].tolist()
        key=tuple(tail[:-1])
        row=self.counts.setdefault(key,{})
        row[tail[-1]]=row.get(tail[-1],0)+1
        for token,count in self.counts.get(tuple(tail[1:]),{}).items():
            if count>=3:scores[0,token]-=min(8.,2.*(count-2))
        return scores

def wrap(model):
    original=model.generate
    def generate(**kwargs):
        assert 'logits_processor' not in kwargs
        proc=SuffixPenalty(kwargs['input_ids'].size(1))
        return original(logits_processor=LogitsProcessorList([proc]),**kwargs)
    model.generate=generate
    return original

