"""Publish suite results with historical sheets preserved."""
from book import *
import pickle,statistics
from openpyxl.formatting.rule import DataBarRule
from openpyxl.worksheet.table import Table,TableStyleInfo
from openpyxl.styles import PatternFill
def read(n):
 with (M/(n+'.pkl')).open('rb') as f:return pickle.load(f)
g,y,chem,ci,st,fa=read('comparison')
pl,ex,util,eg,info=read('plans')
_,_,src=read('suite')
orig=w.sheetnames.copy()
for name in ['E2Dev','Paired and sensitivity']:w[name].title='Legacy '+name
orig=w.sheetnames.copy()
def page(name,data):
 sheet(name,[['SARsmith   /   '+name,'12K v1     •     Historical replay     /     28 December 2026']]+data,[34,115])
 s=w[name]
 for i in range(2,s.max_row+1):
  for cell in s[i]:
   cell.font=Font(name='Calibri',size=11,bold=cell.column==1,color='143B52')
   cell.fill=PatternFill('solid',fgColor=('E6F2F0' if i%2 else 'F2F6FA'))
   cell.alignment=Alignment(vertical='center',wrap_text=True)
  s.row_dimensions[i].height=49
 s.auto_filter.ref=None
page('Executive',[
['Scope','109,240 generation attempts across nine arms. E2Dev contains 381 queries from 124 papers. M2 covers the same 256 queries as the paired analyses. All K values are ordered prefixes.'],
['How to read','Start with Main 381 and Shared 256. D, E and P are counts of queries with a direct, episode or paper hit. Use permissive rows for chemical recovery and contract rows for end-to-end compliance.'],
['Direct recovery at 10','Mol2Mol recovered 42 queries, M3 recovered 19 and M1 recovered 15. Among 256 paired queries M2 recovered 13, M3 recovered 12 and M1 recovered 7.'],
['Sensitivity to exposure','Removing published training pairs from the reference sets leaves 360 queries. M3 recovered 19 and Mol2Mol 17. The paired difference of +0.56 percentage points has a 95% interval of −3.85 to +4.79.'],
['Reasoning','M3 versus M1 gained 4 direct hits across 381 queries. The 95% interval includes zero. M3 recovered fewer papers’ targets by query (45 vs 47). Autonomous reasoning benefit remains uncertain.'],
['Format matters','The frozen reasoning model went from 4 direct hits under contract parsing to 18 with candidate recovery. M3 had 19 under either policy. A contract advantage alone cannot establish stronger chemistry.'],
['Breadth','At 50 attempts Mol2Mol recovered 69 direct, 92 episode and 152 paper targets by query. No K=50 claims are made for K=10 methods.'],
['Plan dependence','On 256 queries M3 has 1,280 plans and 2,560 attempts. Mean product similarity was 0.472 within plans versus 0.441 across plans. Operation wording had 11/715 versus 9/565 plan hits. These are descriptive associations.'],
['Benchmark decision','Historical development panels are retired from new generation. SARsmith-12K v1 preserves historical publication assignments. Test generation remains locked. Validation supports training diagnostics and selection.'],
['Navigation','Exposure gives direct-reference filtering. Paired intervals contains the publication bootstrap. Legacy sheets retain old extraction and reference policies. See Definitions and Limits before pooling any rows.']])
page('Definitions',[
['Population','E2Dev uses canonical parent plus exact objective. There are 1,379 query–reference pairs. The official 308 validation queries come from a different filter. See Waterfall.'],
['Model identities','M0-Y and M0-HSY are frozen ChemDFM-v2.0-14B b3b1d2143bb3. M1 uses step 27, M2 step 54 and M3 uses both planner and molecule adapters at step 54. These predate optimization.'],
['Other baselines','Mol2Mol uses REINVENT4 mol2mol_mmp.prior. DrugAssist uses blazerye/DrugAssist-7B 83337f83d30c. Frequent and random edits are distinct native rule streams.'],
['Units','Direct D is query-specific. E uses the full historical episode union, P the eligible resolved paper set after quarantine. Parent copies are excluded. Counts can overlap. Distinct counts deduplicate molecules globally. Recall pools query–target pairs.'],
['Policy v1.1','Contract follows native parser acceptance. Permissive uses the same parse_generation tier 3 allowance across LM streams. DrugAssist retains its sole-candidate output. Native baselines have no language contract. Each raw attempt counts once.'],
['Change from archive','The old M0-Y permissive file missed 702 parser-recoverable outputs. Legacy sheets preserve it. M0-HSY uses full traces. Aggregate E now keeps the full episode universe even on subsets. Old reference filters are archived separately.'],
['Chemical identity','Historical recovery allows RDKit-parseable products, including disconnected outputs. Connected columns apply the suite’s single-component gate. Parsed and Connected are separate rates. ParserOK combines output format and chemistry.'],
['MaxTan','Mean best unique connected non-parent product vs any direct reference. Failures score zero. Parent is the mean parent-to-reference maximum. PairedGain averages differences only on Measured queries. Legacy parent_rel_maxtan is product-to-parent.'],
['Scaffolds','Historical stereo-preserving Murcko scaffolds include ring-free empty scaffolds. Novel requires a reference scaffold different from parent. Eligible counts those queries. Fingerprints use chiral Morgan radius 2, 2048 bits.'],
['Quality','Distinct sums unique non-parent yields within queries. Yield divides that sum by attempts. Duplicates uses valid connected attempts. Diversity averages defined query values. Chemical descriptor columns average within-query medians.'],
['Strata','Each direct reference enters its own similarity, size, multiplicity and scaffold strata. Queries can enter several. MMP-like uses similarity ≥0.6, absolute heavy-atom change ≤5 and retained scaffold. Edit profile preserves the separate historical ≤8 heuristic.'],
['Exposure','Strict 337 drops any exposed query. Reference-filtered 360 removes exposed direct targets only. Paired versions contain 227 and 242 queries. Exposure is overlap with the published MMP corpus. The actual prior membership is unverified.'],
['Uncertainty','Arm minus comparator in percentage points. Resample publications 10,000 times with replacement, seed 20261227, preserving query weights and pairing. Intervals are pointwise and exploratory. No multiplicity adjustment.'],
['Reasoning units','M3 counts query and plan index. Other arms deduplicate extracted H and S text jointly within query. HSY10 uses the first ten attempts. HSY uses all 50. Unique H and S count query–text combinations. R100 intersects available IDs.'],
['Text indicators','op denotes strategy edit verbs. claim denotes a structural marker. objective, hs, href and sref are mean token-set Jaccards against the goal, between H and S, or against the panel annotation. Tokens have ≥4 characters after filtering. No semantic judgment is implied.'],
['Execution','Contract products only. Structural classifier uses extracted strategy. Local verification checks a claimed added feature using an MCS. Undecidable, unresolved, absent and timeouts remain separate. A described edit does not prove execution.'],
['Utility','Per-unit hit means any contract product recovered a direct reference. Binary overlap indicators mean positive lexical overlap. Attempts within plans are dependent. Product clustering uses all valid within-query pairs including copies.']])
def core(pop):
 return [dict(**a,**{k:b[k] for k in ('Parsed','Yield')}) for a,b in zip(g,y) if a['Panel']==pop and a['K']==10]
for name,pop in [('Main 381','full_381'),('Shared 256','shared_256')]:records(name,core(pop))
records('Recovery curves',[z for z in g if z['Panel'] in ('full_381','shared_256')])
records('Chemical recovery',chem)
records('Generation quality',y)
records('Reasoning quality',pl)
for a in ex:
 for key in ['CONTRADICTED_UNAMBIGUOUS','NOT_DECIDABLE','local VERIFIED_POSITIVE','NOT_SETTLED','CONSISTENT_NOT_ESTABLISHED']:
  a.setdefault(key,0)
 for key,l in [('Contradiction rate','CONTRADICTED_UNAMBIGUOUS'),('Undecidable rate','NOT_DECIDABLE')]:a[key]=a[l]/a['products'] if a['products'] else None
records('Execution',ex)
sheet('Reasoning utility',[['Arm','Panel','Indicator','Present','Units','Hit units','Hit fraction','Queries']]+util)
records('Exposure',[a for a in g if a['Panel'].startswith(('strict','ref_filtered'))])
records('Sensitivity',[a for a in g if a['Panel'] in ('reasoning_100','small_molecule_353')])
sheet('Paired intervals',[['Panel','Arm','Comparator','Policy','K','Target','Queries','Papers','Arm hits','Base hits','Only arm','Only base','Delta pp','Low pp','High pp']]+[r[:-3]+[v*100 for v in r[-3:]] for r in ci])
sheet('Strata',[['Panel','Arm','Policy','K','Stratum','Eligible','Hits','Rate']]+st)
sheet('Failure states',[['Panel','Arm','K','Native status','Count','Attempts']]+fa)
sheet('Examples',[['Arm','Outcome','E2 key','Slot','Parent','Product','Reference','Hypothesis','Strategy','Objective','Checker','Local']]+eg,[15,20,26,10,48,48,48,52,52,44,32,32])
if (M/'edit_summaries.json').exists():sheet('Edit profile',[['Panel','Arm','K','Subset','Query × Y','Parent Tan','Heavy Δ','MW Δ','Retained','MMP ≤8']]+load(M/'edit_summaries.json'))
page('Limits',[
['Series','No verified series IDs. Paper recovery uses a broader universe. Curated membership is required for Series Hit and recall.'],
['Interventions','Teacher-forced monitor loss and intervention manifests do not provide paired generated products. Correct, shuffled, empty and reference-conditioned generation comparisons require matched predictions.'],
['Human judgments','No paid judges were used. Semantic diversity, mechanistic plausibility, true goal relevance, H–S coherence and unsupported claims beyond the lexicon require calibrated review.'],
['Execution scope','Feature localization covers only supported additions. It cannot verify full execution or position in general. Raw M3 attempts omit the truncation flag. Empty cells indicate absent measurements.'],
['Missing runs','M2 shards 08–11 are absent. No extrapolation to 381. The first 256 queries are a shard intersection, with no guarantee of random selection.'],
['Interpretation','No pose or binding assays, validated biological activity, verified transformation labels or complete checkpoint training membership are available. Structural indicators and MMP-like strata cannot substitute for those endpoints.'],
['Examples','Illustrative first qualifying cases. For misses the displayed direct reference is the first canonical string in sorted order. It need not be the only correct design.'],
['Training scope','M5-H uses 18,945 expanded rows with 2,977 distinct hypotheses. Training monitor results and teacher-forced product losses are separate from these historical generation results.']])
sheet('Attempt provenance',[['Stream','Queries','K','Attempts','SHA256','Prediction source']]+src,[28,14,12,15,70,105])
config=load(Path('configs/sarsmith12k_v1.json'))
from workbook_extra import extend
extend(records,sheet,page)
records('Test preparation',[{k:v for k,v in arm.items() if k!='decode'} for arm in config['arms']])
sheet('Official splits',[['Partition','Records','Papers','Queries','Manifest SHA256']]+[[k,*d.values()] for k,d in config['partitions'].items()],[18,16,16,16,70])
w._sheets=[s for s in w if s.title not in orig]+[s for s in w if s.title in orig]
for s in w:
 if s.title in orig or s.title in ('Executive','Definitions','Limits','Technical notes','Sealed audit','Control definitions','Exposure definitions'):continue
 s.freeze_panes='D2';s.sheet_view.zoomScale=85
 s.sheet_properties.tabColor='057B76'
 for j,col in enumerate(s.columns,1):
  key=str(col[0].value);letter=get_column_letter(j)
  if s.title not in ('Examples','Attempt provenance','Official splits'):
   s.column_dimensions[letter].width=min(68,max(12,len(key)+3,max(len(c.value) if isinstance(c.value,str) else 0 for c in col[:400])+2))
  for c in col[1:]:
   if c.row%2==0:c.fill=PatternFill('solid',fgColor='EAF3F6')
   if isinstance(c.value,float):
    c.number_format='0.00%' if key.endswith(('rate','recall')) or key in ['Rate','Parsed','Connected','Yield','ParserOK','Truncated','Copies','Duplicates','Hit fraction','complete','op','claim'] else '0.000'
   if s.title=='Examples':
    c.alignment=Alignment(wrap_text=True,vertical='top');s.row_dimensions[c.row].height=145
  if key in ('D rate','E rate','P rate','Yield') and s.max_row>1:
   s.conditional_formatting.add(f'{letter}2:{letter}{s.max_row}',DataBarRule(start_type='num',start_value=0,end_type='max',color='76C5BF'))
w.active=0
out=R/'SARsmith_Retrospective_v1.1.xlsx'
pending=R/'review_pending.xlsx'
w.save(pending)
z=load_workbook(pending,read_only=True)
assert z['Main 381'].max_row==13 and z['Shared 256'].max_row==15
for s in z:
 assert all(c.data_type!='f' for row in s for c in row)
print(out,len(z.sheetnames),len(ci),len(eg))
z.close()
pending.replace(out)
