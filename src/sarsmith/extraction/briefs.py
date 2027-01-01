"""Use exact recovered worker text. Substitute operational variables only."""
from .config import HERE,sha,require
import ast,re

def claude(workspace):
    p=HERE/'frozen/WORKER_PROMPT_MATURED_longest.txt'
    require(sha(p)=='a3f76793426d13a4402f73a1f9593337f90cd9fec4d6410ea3d8cebc00bbb8de','worker prompt drift')
    text,count=re.subn(rb'(?m)^WORKSPACE: .+$',lambda _:b'WORKSPACE: '+str(workspace).encode(),p.read_bytes())
    require(count==1,'workspace placeholder')
    return text

def gpt(doc,i,num,previous):
    text=(HERE/'frozen/gpt_prompt.txt').read_text()
    s=text.split('f"""',1)[1].split('"""',1)[0].format(doc=doc,i=i,num=num)
    if previous:
        s+=ast.literal_eval(text.split('if previous:prompt+=',1)[1].split('+previous',1)[0])+previous
    return s
