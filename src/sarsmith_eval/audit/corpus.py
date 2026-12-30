"""Independent forward and reverse pair flags for a published MMP corpus.

The older mutually exclusive classification hides the reverse match when
both are present. Test-Clean v1 requires absence in both directions at D/E/P.
"""
from collections import Counter
from ..baselines.mine_transforms import single_cut_edits

def exposure_flags(parent, product, pairs, molecules):
    return dict(forward=(parent,product) in pairs, reverse=(product,parent) in pairs,
                parent_seen=parent in molecules, product_seen=product in molecules,
                both_seen=parent in molecules and product in molecules)

def audit_universes(refs,pairs,molecules,index,edits):
    report={}
    excluded=set()
    for level in 'DEP':
        totals=Counter();queries=Counter()
        for q,r in refs.items():
            p=r.parent_key
            seen=set()
            for y in getattr(r,level):
                tags=exposure_flags(p,y,pairs,molecules)
                labels=single_cut_edits(index[p],index[y])
                tags.update(edit_eligible=bool(labels),edit_seen=bool(labels & edits),
                            either=tags['forward'] or tags['reverse'])
                totals['pairs']+=1
                for tag,v in tags.items():
                    totals[tag]+=int(v)
                    if v:seen.add(tag)
            queries.update(seen)
            if 'either' in seen:excluded.add(q)
        report[level]=dict(pairs=dict(totals),queries={k:queries[k] for k in totals if k!='pairs'})
    return report,set(refs)-excluded
