from register import *
def extend(records,sheet,page):
 def read(s):return json.loads((M/s).read_text())
 tiers,trunc,identity,budgets=read('policy_audit.json')
 records('Extraction',tiers)
 sheet('Token audit',[['Arm','Shard','N','K','Attempted','Truncated','Cut invalid','Cut plans','Abort flag','Token limit','Checkpoint IDs','SHA256']]+trunc)
 sheet('Model identifiers',[['Arm','File','Attempts','Method','Checkpoint','SHA256']]+identity)
 sheet('Compute',[['Arm','Historical attempts','Mean seconds','Median seconds','K20 GPU hours']]+budgets)
 sheet('Transformation',[['Panel','Stream','K','Eligible queries','Hit queries','Recovered labels','Target labels','Distinct recovered']]+read('transforms.json'))
 records('Field specificity',read('text_metrics.json'))
 page('Technical notes',[
 ['Truncation gate','The 1% historical cap warning fired for 11/12 M1, 7/8 M2 and 11/12 M3 shards. All are budget-sensitive retrospective observations. M3 cut 278 products including 277 unparseable, and zero plans. No historical reruns.'],
 ['Format and attribution','FormatMarker counts a closed product block for ChemDFM or a PRODUCT marker for DrugAssist. ProductBlock uses the legacy XML attribution instrument. Unmarked and marker-only answers can be correct without an XML block. OnlyReasoning isolates hits located solely in reasoning.'],
 ['Policy bridge','A raw-output check found 702 extra parser-accepted M0-Y slots across K=50. Exact direct hits stayed 17 at K=10 and 37 at K=50. Extraction and generation quality give attempt denominators separately.'],
 ['Single-cut v1.1','RDKit single-cut MMP fragmentation with a larger conserved core, retaining stereo. A hit shares a directional side-chain replacement with at least one reference. It may occur at a different site. Salts, implicit hydrogen edits, ties and unresolved edits have no label.'],
 ['Field specificity v1.1','One text per attempted generation unit, including repetitions. Extract H and S separately for all three methods. Within, SamePaper and CrossPaper are median token Jaccards. NearestPaper is the fraction whose lexical nearest neighbor includes the same paper.'],
 ['Controls','The ≥0.5 Jaccard rate per 10,000 pairs is length matched to the historical hypothesis band for both fields as sensitivity only. Interpret cross-paper rates only where ControlOK is true. ChemistryDelta is the within-paper vocabulary difference across parent similarity halves.'],
 ['Compute assumptions','Linear serial extrapolation of mean raw-trace runtime to 10,400 calls on the original hardware. Excludes startup, backfill, sharding overhead and any increase in output limits. No timing substitution for other models.'],
 ['Trials','The historical panels are closed for generation. Test-Full and Test-Clean reuse a single K=20 stream for every arm. Ten M3 plans with two products each is a draft allocation. M4 is conditional. No official inference is enabled.']])
 f=R/'SARsmith-12K-v1/exposure_totals.json'
 if f.exists():
  e=json.loads(f.read_text())
  records('Test exposure',[dict(Level=l,Unit=u,**z) for l,v in e['universe'].items() for u,z in v.items()])
  page('Sealed audit',[
    ['Test-Full',str(e['full'])+' queries across 190 publications. No generated products or test scores.'],
    ['Test-Clean',str(e['clean'])+' shared queries after excluding either direction at any of D, E or P. The full panel is generated only once after approval.'],
    ['Reference universes','Complete direct pairs, broader episode and publication sets of resolved non-null products excluding quarantined rows and the parent. A prompt group may cover more than one episode within a paper.'],
    ['Interpretation','Counts by query overlap across exposure flags. A forward match and a reverse match can coexist. Edit and molecule overlaps are diagnostic only. Published corpus overlap does not prove checkpoint membership.'],
    ['Corpus','Zenodo 6319821, data/MMP/train.csv. Archive MD5 '+e['archive_md5']+'. All 1,379 E2Dev direct pair flags reproduced.'],
    ['Manifest digest',e['mask_sha256']]])
 nulls=[];errors=[];goals=[]
 for pop in ['full','shared']:
  d=read('control_shuffled_query_control_'+pop+'.json')
  for k,v in d['arms'].items():
   for axis,res in v['axes'].items():
    nulls.append(dict(Panel=pop,Stream=k,N=v['n_queries'],Axis=axis,**{a:b for a,b in res.items() if type(b) in (int,float)}))
  d=read('control_objective_conditioning_'+pop+'.json')
  for k,v in d['arms'].items():
   for axis,res in v['spread'].items():goals.append([pop,k,d['n_common'],axis,res,d['null_arm'],v.get('ratio_to_null',{}).get(axis)])
  d=read('control_chemical_error_analysis_'+pop+'.json')
  for k,v in d['arms'].items():
   z=dict(Panel=pop,Stream=k)
   for a,b in v.items():
    if type(b) is dict:z.update({'Deviation '+n:j for n,j in b.items()})
    else:
     try:z[a]=float(b)
     except (TypeError,ValueError):z[a]=b
   errors.append(z)
 records('Shuffled query',nulls)
 records('Chemical errors',errors)
 sheet('Goal conditioning',[['Panel','Arm','Matched','Axis','Category spread','Goal-blind null','Ratio']]+goals)
 r,t=read('maxtan_extra.json')
 sheet('Similarity and novelty',[['Panel','Arm','K','N','With yield','Novel vs fit v3','Nonexact FP=1','MaxTan','Parent','Macro gain','Below parent','All missed','All miss gain']]+r)
 sheet('Paired similarity',[['Panel','Arm','Comparator','N','Both measured','Arm failed','Base failed','Arm mean','Base mean']]+t)
 page('Control definitions',[
 ['Shuffled query','At K=10, compare the median absolute difference between generated and literature edit descriptors for the real parent against 20 derangements. This tests query association. It does not test shuffled reasoning.'],
 ['Goal conditioning','K=10 permissive or native streams. Compare the range of category medians on the intersection with outputs from all arms. The frequent-rule null measures spread from parent mix alone. Small categories with fewer than five usable queries are omitted.'],
 ['Chemical errors','K=10, the original chemical_error_analysis definitions on valid non-parent attempts. Deviation fields compare with literature. These summaries describe edit size and type.'],
 ['Similarity and novelty','Score silent queries as zero for macro gains. The paired sheet restricts to two nonempty outputs at K=10. All missed means no connected exact direct recovery by any supported stream at the given K.'],
 ['Training novelty','Mean fraction of distinct non-parent products absent from the shared historical fit_only_v3 product list, conditional on yield. This diagnostic does not assert that all methods trained on that list.']])
 f=R/'SARsmith-12K-v1/published_edits.json'
 if f.exists():
  sheet('Published MMP labels',[['Level','Pairs','Label eligible','Published edit','Eligible queries','Exposed queries','Corpus labels']]+json.loads(f.read_text()))
  page('Exposure definitions',[
   ['Published MMP labels','The published Transformation column supplies 528,156 directional edit labels. Apply canonical single-cut side-chain replacement and allow attachment to hydrogen. Count a match when any eligible label occurs in that column.'],
   ['Test exposure','The separate edit_seen column compares single-cut indices rebuilt symmetrically from corpus and reference structures. This stricter diagnostic excludes hydrogen replacements. Unassignable edits remain outside the eligible denominator.'],
   ['Molecule overlap','parent_seen and product_seen report presence anywhere on either side of a published pair. both_seen requires both molecules but does not require a pair match. Neither molecule nor edit diagnostics change the proposed common exclusion mask.'],
   ['Dataset source','https://zenodo.org/records/6319821   •   Published data archive, version 2. No model weights were downloaded or evaluated.']])
