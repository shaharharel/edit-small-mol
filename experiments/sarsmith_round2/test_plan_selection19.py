import pytest
from intervene19 import permute

def test_whole_bank_assignment():
    plan=lambda q:dict(H=q,S='strategy',ok=True,other=[[q,i,True] for i in range(9)])
    rows=[dict(query=q,paper_id=q//2,X=q,Y='label',plans={'A5':plan(q),'A6':plan(q)}) for q in range(6)]
    rows.append(dict(rows[0],Y='another'))
    result=permute(rows)
    assert sorted(r['donor_query'] for r in result[:-1])==list(range(6))
    assert result[0]['donor_query']==result[-1]['donor_query']
    for x in result:
        d=x['donor_query']
        assert x['paper_id']!=d//2
        for arm in ('A5','A6'):
            assert [h for h,s,ok in x['plans'][arm]['other']]==[d]*10
    assert [x['donor_query'] for x in result]==[x['donor_query'] for x in permute([dict(y,Y=None) for y in rows])]
    with pytest.raises(ValueError):permute(rows[:2])
