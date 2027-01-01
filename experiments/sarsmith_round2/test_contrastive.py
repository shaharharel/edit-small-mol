import torch,pytest
from sarsmith_model.jepa_contrast19 import Bank,contrast

def test_bank():
    rows=[dict(pair_uid=str(i),paper_id=str(i),canonX=str(i),canonY='Y'+str(i),partition='train',eligible=True,G=str(i),H='',S=str(i)) for i in range(20)]
    rows[1].update({k:rows[0][k] for k in ('G','H','S','canonX')})
    cache=lambda r:torch.tensor([1.,float(r['pair_uid'])])
    bank=Bank(rows,cache,8)
    v,n=bank.candidates(rows[0],cache(rows[0]),0)
    assert n==2 and v.size(0)==10 and v.unique(dim=0).size(0)==10
    pred=torch.tensor([.1,1.],requires_grad=True)
    loss,s=contrast(pred,v,n)
    torch.testing.assert_close(loss,-torch.log((s/.1).softmax(0)[:n].sum()),atol=1e-6,rtol=1e-6)
    loss.backward()
    assert pred.grad.norm()>0
    val=dict(rows[0],partition='validation')
    torch.testing.assert_close(bank.candidates(val,cache(val),1)[0],bank.candidates(val,cache(val),2)[0])
    with pytest.raises(ValueError):Bank([val],cache,1)
