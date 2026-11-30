from pathlib import Path
import json,hashlib
import numpy as np
from measure_ocr import norm,distance
HERE=Path(__file__).resolve().parent;OUT=HERE.parents[1]/'outputs/parcel_optical_v11'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=read(OUT/'word_ocr_protocol.json');m=read(OUT/'word_roi_manifest.json');t=read(OUT/'word_ocr_trace.json')
assert t['phase']=='FIXED_LOCAL_OCR_COMPLETED' and t['rows']==120 and t['output_sha256']==sha(OUT/'word_ocr_raw_results.jsonl')
assert t['protocol_sha256']==sha(OUT/'word_ocr_protocol.json')
raw=[json.loads(s) for s in (OUT/'word_ocr_raw_results.jsonl').read_text(encoding='utf-8').splitlines() if s]
assert len(raw)==len({r['id'] for r in raw})==120
expected={r['family']:r['expected'] for r in m['records']};pred=[]
for r in raw:
 a=norm(expected[r['family']]);b=norm(r['text']);edit=distance(a,b)
 pred.append({'family':r['family'],'condition':r['condition'],'expected':expected[r['family']],'prediction_raw':r['text'],'prediction_normalized':b,
  'exact':a==b,'edits':edit,'reference_characters':len(a),'cer':edit/len(a),'confidence':r['confidence']})
summary=[]
for c in p['conditions']:
 rr=[r for r in pred if r['condition']==c];assert len(rr)==30
 summary.append({'condition':c,'n':30,'correct':sum(r['exact'] for r in rr),'exact_match':sum(r['exact'] for r in rr)/30,'edits':sum(r['edits'] for r in rr),
  'reference_characters':sum(r['reference_characters'] for r in rr),'micro_cer':sum(r['edits'] for r in rr)/sum(r['reference_characters'] for r in rr)})
families=[r['family'] for r in m['records']];allpred=pred+read(OUT/'mesh_ocr_metrics.json')['field_predictions'];lookup={(r['family'],r['condition']):r['exact'] for r in allpred}
rng=np.random.default_rng(2026111113);draws=rng.integers(0,30,(10000,30));comparisons=[]
for a,b in [('word_high_mesh','word_native_mesh'),('word_high_mesh','word_upsampled_mesh'),('word_high_mesh','highfield_mesh')]:
 aa=np.array([lookup[f,a] for f in families]);bb=np.array([lookup[f,b] for f in families]);d=aa.astype(int)-bb.astype(int)
 comparisons.append({'comparison':a+' - '+b,'both_correct':int((aa&bb).sum()),'corrected':int((aa&~bb).sum()),'regressed':int((~aa&bb).sum()),'both_wrong':int((~aa&~bb).sum()),
  'exact_match_difference':float(d.mean()),'paired_bootstrap_percentile95':np.quantile(d[draws].mean(1),[.025,.975]).tolist()})
result={'scope':p['scope'],'post_hoc':True,'field_summary':summary,'paired_comparisons':comparisons,'field_predictions':pred,'raw_ocr_sha256':sha(OUT/'word_ocr_raw_results.jsonl'),
 'protocol_sha256':sha(OUT/'word_ocr_protocol.json'),'roi_manifest_sha256':sha(OUT/'word_roi_manifest.json'),'code_sha256':sha(__file__),
 'model_training_performed':False,'human_legibility_measured':False,'limits':p['limitations']}
(OUT/'word_ocr_metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'field_summary':summary,'paired_comparisons':comparisons}))
