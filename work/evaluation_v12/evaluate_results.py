from pathlib import Path
import json,hashlib,collections
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/parcel_learning_v12';PRIVATE=ROOT/'private/sdek_experiment_v12'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def edit(a,b):
 row=list(range(len(b)+1))
 for i,ca in enumerate(a,1):
  nxt=[i]
  for j,cb in enumerate(b,1):nxt.append(min(nxt[-1]+1,row[j]+1,row[j-1]+(ca!=cb)))
  row=nxt
 return row[-1]
def main():
 assert not (OUT/'results.json').exists(),'Completed results are frozen'
 p=read(OUT/'protocol.json');raw=read(PRIVATE/'predictions.json');ann=read(PRIVATE/'annotations_frozen.json')
 assert raw['protocol_sha256']==sha(OUT/'protocol.json')
 rows=raw['predictions'];assert len(rows)==175 and len(raw['training_records'])==18
 units=sorted(p['folds']);seeds=p['seeds'];conditions=['pretrained','real_aug','real_plus_synthetic']
 ids={r['id'] for r in ann['rows']};gt={r['id']:r for r in ann['rows']}
 cube={};summaries={}
 for cond in conditions:
  fits=[];matrix=[]
  for seed in ([None] if cond=='pretrained' else seeds):
   current=[r for r in rows if r['condition']==cond and r['seed']==seed]
   assert len(current)==25 and {r['id'] for r in current}==ids
   assert all(r['expected']==gt[r['id']]['text'] and r['group']==gt[r['id']]['split_group'] and r['fold']==p['folds'][r['group']] for r in current)
   group_scores=[np.mean([r['expected']==r['predicted'] for r in current if r['group']==g]) for g in units]
   exact=sum(r['expected']==r['predicted'] for r in current);errors=sum(edit(r['expected'],r['predicted']) for r in current)
   fits.append({'seed':seed,'images':25,'exact_correct':exact,'image_exact_match':exact/25,'character_errors':errors,'target_characters':100,'cer':errors/100,'group_macro_exact_match':float(np.mean(group_scores))})
   matrix.append(group_scores)
  arr=np.asarray(matrix);cube[cond]=np.repeat(arr,3,axis=0) if cond=='pretrained' else arr
  summaries[cond]={'primary_mean':float(arr.mean()),'image_exact_match_mean':float(np.mean([r['image_exact_match'] for r in fits])),
   'cer_mean':float(np.mean([r['cer'] for r in fits])),'seed_min':float(min(r['group_macro_exact_match'] for r in fits)),
   'seed_max':float(max(r['group_macro_exact_match'] for r in fits)),'fits':fits}
 # Verify fold isolation, equal anchor exposures and provenance of every optimization batch.
 for fold in range(3):
  for seed in seeds:
   pair=[]
   for cond in conditions[1:]:
    record=next(r for r in raw['training_records'] if r['condition']==cond and r['seed']==seed and r['fold']==fold)
    assert not {gt[x]['split_group'] for x in record['train_ids']}&{gt[x]['split_group'] for x in record['test_ids']}
    assert record['steps']==150 and record['batch']==8
    trace=read(PRIVATE/f'{cond}_fold{fold}_seed{seed}_trace.json')
    assert all(set(r['anchor_ids'])<=set(record['train_ids']) for r in trace['batches'])
    if cond=='real_aug':assert all(set(r['extra_ids'])<=set(record['train_ids']) for r in trace['batches'])
    else:assert all(set(r['extra_ids'])<=set(p['synthetic_eligible_ids']) for r in trace['batches'])
    pair.append(record)
   assert pair[0]['anchor_trace_sha256']==pair[1]['anchor_trace_sha256']
 contrasts={}
 for b in ['pretrained','real_aug']:
  delta=cube['real_plus_synthetic']-cube[b];group_delta=delta.mean(axis=0)
  rng=np.random.default_rng(20261130);samples=rng.integers(0,len(units),size=(10000,len(units)))
  boot=group_delta[samples].mean(axis=1);interval=np.quantile(boot,[.025,.975]).tolist()
  contrasts['real_plus_synthetic_minus_'+b]={'primary_difference':float(group_delta.mean()),'paired_group_bootstrap_95':interval,
   'per_seed_difference':delta.mean(axis=1).tolist(),'groups_improved':int((group_delta>0).sum()),'groups_regressed':int((group_delta<0).sum()),'groups_tied':int((group_delta==0).sum())}
 success=all(v['primary_difference']>0 and v['paired_group_bootstrap_95'][0]>0 for v in contrasts.values()) and all(x>=0 for x in contrasts['real_plus_synthetic_minus_real_aug']['per_seed_difference'])
 result={'scope':p['scope'],'real_images':25,'provisional_parcels':25,'split_units':24,'local_training_fits':18,'training_seeds':seeds,
  'software':raw['software'],'trainable_parameters':raw['trainable_parameters'],'total_parameters':raw['total_parameters'],
  'summaries':summaries,'contrasts':contrasts,'predeclared_success_rule_met':success,
  'conclusion':'Exploratory benefit meets the predeclared rule in this narrowly scoped sample; independent replication still needed.' if success else 'The predeclared rule for established benefit was not met. Report condition-level results and uncertainty without claiming proven transfer.',
  'protocol_sha256':sha(OUT/'protocol.json'),'raw_predictions_sha256':sha(PRIVATE/'predictions.json'),
  'annotations_sha256':sha(PRIVATE/'annotations_frozen.json'),'evaluation_code_sha256':sha(__file__),'limits':p['limits']}
 (OUT/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
