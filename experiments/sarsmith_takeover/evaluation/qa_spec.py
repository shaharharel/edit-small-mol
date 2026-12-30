import meeting_extra as e
from scaffold_qa import qa
import itertools
if __name__=='__main__':
 e.panel=e.qs;e.P=e.F/'sealed'
 with e.mp.get_context('fork').Pool(2) as pool:
  results=[]
  for row in pool.imap_unordered(e.textmetrics,itertools.product(['M3','M5'],['hypothesis','strategy'],[1,2,5,10])):
   print(row['model'],row['field'],row['K'],flush=True);results.append(row)
   if row['K']==10:results.append(dict(row,K=20))
   e.pd.DataFrame(results).to_csv(qa/'specificity.csv',index=False)
