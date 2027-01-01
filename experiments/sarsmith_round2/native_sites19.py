"""Conservative, post-hoc structural witnesses. No labels enter training."""
import re
from functools import lru_cache
from rdkit import Chem

@lru_cache(None)
def mol(s):return Chem.MolFromSmiles(s)

def anchored(parent,a,b,kind):
    # Require the entire retained parent fragment, a single possible attachment
    # and no changes elsewhere. Stereochemistry and bond orders must match.
    q=Chem.MolFromSmarts('[c]-[O;X2]-[#6]' if kind=='oxygen' else '[c]-[C;X3](=[O])-[O;X2]-[#6]')
    x=mol(parent)
    sites={(m[0],m[1]) for m in x.GetSubstructMatches(q)}
    if len(sites)!=1:return
    i,j=sites.pop()
    if x.GetBondBetweenAtoms(i,j).IsInRing():return
    cut=Chem.RWMol(x)
    cut.RemoveBond(i,j)
    sets=Chem.GetMolFrags(cut)
    if len(sets)!=2:return
    keep=next(set(frag) for frag in sets if i in frag)
    attach=sorted(keep).index(i)
    for k in reversed(range(x.GetNumAtoms())):
        if k not in keep:cut.RemoveAtom(k)
    core=cut.GetMol()
    Chem.SanitizeMol(core)
    def label(s):
        product=mol(s)
        options=set()
        for mapping in product.GetSubstructMatches(core,uniquify=False,useChirality=True):
            external=[(idx,n.GetIdx()) for idx,atom in enumerate(mapping) for n in product.GetAtomWithIdx(atom).GetNeighbors() if n.GetIdx() not in mapping]
            if len(external)!=1 or external[0][0]!=attach:continue
            atom=external[0][1]
            if kind=='ester':
                if any(m[:2]==(mapping[attach],atom) for m in product.GetSubstructMatches(q)):options.add('ester')
                elif not product.HasSubstructMatch(q):options.add('removed')
            else:
                if any(m[:2]==(mapping[attach],atom) for m in product.GetSubstructMatches(q)):options.add('oxygen')
                elif product.GetAtomWithIdx(atom).GetAtomicNum()==6:options.add('direct carbon')
        return next(iter(options)) if len(options)==1 else None
    return label(a),label(b)

def witness(a,b):
    if 'directly rather than through an oxygen' in a.s:target='direct carbon'
    elif 'through an oxygen link' in a.s:target='oxygen'
    elif re.search(r'do away with the hydrolysable ester .*altogether',a.s):target='removed'
    else:return ''
    modes=anchored(a.x,a.y,b.y,'ester' if target=='removed' else 'oxygen')
    if modes and modes[0]==target and modes[1] and modes[1]!=target:
        return f'Accept for local edit only. The intact parent core has one matching attachment. A shows {target}, B shows {modes[1]}. No activity or full-plan correctness is inferred.'
    return ''
