"""Separate recomputation from raw strings, with an exact discrete bootstrap check."""
from pathlib import Path
import json,hashlib,collections,math
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/parcel_learning_v12';PRIVATE=ROOT/'private/sdek_experiment_v12'
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def levenshtein(s,t):
 d=np.zeros((len(s)+1,len(t)+1),dtype=int)
 d[:,0]=np.arange(len(s)+1);d[0,:]=np.arange(len(t)+1)
 for i in range(1,len(s)+1):
  for j in range(1,len(t)+1):d[i,j]=min(d[i-1,j]+1,d[i,j-1]+1,d[i-1,j-1]+int(s[i-1]!=t[j-1]))
 return int(d[-1,-1])
def main():
 r=load(OUT/'results.json');p=load(OUT/'protocol.json');raw=load(PRIVATE/'predictions.json');a=load(PRIVATE/'annotations_frozen.json')
 assert digest(OUT/'protocol.json')==r['protocol_sha256']==raw['protocol_sha256']
 assert digest(PRIVATE/'predictions.json')==r['raw_predictions_sha256']
 assert digest(PRIVATE/'annotations_frozen.json')==r['annotations_sha256']==p['annotations_sha256']
 assert len(a['rows'])==25 and len({x['split_group'] for x in a['rows']})==24
 assert all(digest(ROOT/x['image'])==x['source_sha256'] and digest(ROOT/x['crop'])==x['crop_sha256'] for x in a['rows'])
 expected={x['id']:x for x in a['rows']};vectors={}
 for condition,summary in r['summaries'].items():
  condition_vectors=[]
  for fit in summary['fits']:
   selected={x['id']:x for x in raw['predictions'] if x['condition']==condition and x['seed']==fit['seed']}
   assert set(selected)==set(expected)
   pairs=[(expected[i]['text'],selected[i]['predicted']) for i in sorted(expected)]
   successes=sum(s==t for s,t in pairs)
   errors=sum(levenshtein(s,t) for s,t in pairs)
   assert successes==fit['exact_correct'] and errors==fit['character_errors']
   assert sum(len(s) for s,_ in pairs)==fit['target_characters']==100
   unit=[]
   for group in sorted(p['folds']):
    vals=[float(selected[i]['predicted']==expected[i]['text']) for i in expected if expected[i]['split_group']==group]
    unit.append(sum(vals)/len(vals))
   assert math.isclose(sum(unit)/len(unit),fit['group_macro_exact_match'],abs_tol=1e-12)
   condition_vectors.append(unit)
  vectors[condition]=np.mean(condition_vectors,axis=0)
  assert math.isclose(float(vectors[condition].mean()),summary['primary_mean'],abs_tol=1e-12)
 exact_checks={}
 for comparator in ['pretrained','real_aug']:
  diff=vectors['real_plus_synthetic']-vectors[comparator]
  values=np.rint(diff*6).astype(int)
  assert np.max(np.abs(values-diff*6))<1e-9
  low=int(values.min());high=int(values.max())
  one=np.array([(values==v).mean() for v in range(low,high+1)])
  distribution=np.array([1.0])
  for _ in range(24):distribution=np.convolve(distribution,one)
  assert abs(distribution.sum()-1)<1e-10
  support=(24*low+np.arange(len(distribution)))/(24*6)
  cdf=np.cumsum(distribution)
  interval=[float(support[min(np.searchsorted(cdf,q),len(support)-1)]) for q in [.025,.975]]
  original=r['contrasts']['real_plus_synthetic_minus_'+comparator]
  assert abs(float(diff.mean())-original['primary_difference'])<1e-12
  deviations=[abs(x-y) for x,y in zip(interval,original['paired_group_bootstrap_95'])]
  assert max(deviations)<=2/(24*6)+1e-12
  exact_checks[comparator]={'exact_discrete_bootstrap_95':interval,'monte_carlo_95':original['paired_group_bootstrap_95'],'maximum_endpoint_difference':max(deviations)}
 for rec in raw['training_records']:
  assert digest(OUT/'models'/f"{rec['condition']}_fold{rec['fold']}_seed{rec['seed']}.pt")==rec['model_sha256']
  assert set(rec['train_ids']).isdisjoint(rec['test_ids'])
  assert {expected[i]['split_group'] for i in rec['train_ids']}.isdisjoint({expected[i]['split_group'] for i in rec['test_ids']})
 result={'status':'PASS','result_sha256':digest(OUT/'results.json'),'independent_code_sha256':digest(__file__),
  'prediction_rows_checked':len(raw['predictions']),'checkpoint_hashes_checked':len(raw['training_records']),
  'source_and_crop_hashes_checked':50,'split_units':24,'exact_bootstrap_checks':exact_checks,
  'scope':'Computational verification from the same collected data; not independent human annotation, an external trial or population generalization.'}
 (OUT/'independent_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
