"""Post-hoc crop repair diagnostic; no original results are overwritten."""
from pathlib import Path
import json,hashlib
import numpy as np
from measure_ocr import norm,distance
HERE=Path(__file__).resolve().parent;OUT=HERE.parents[1]/'outputs/parcel_optical_v11'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
protocol=read(OUT/'mesh_ocr_protocol.json');manifest=read(OUT/'mesh_control_manifest.json');trace=read(OUT/'mesh_ocr_trace.json')
assert trace['phase']=='FIXED_LOCAL_OCR_COMPLETED' and trace['rows']==90
assert trace['protocol_sha256']==sha(OUT/'mesh_ocr_protocol.json') and trace['output_sha256']==sha(OUT/'mesh_ocr_raw_results.jsonl')
raw=[json.loads(s) for s in (OUT/'mesh_ocr_raw_results.jsonl').read_text(encoding='utf-8').splitlines() if s]
assert len(raw)==len({r['id'] for r in raw})==90
expected={r['family']:r['expected'] for r in manifest['records']};pred=[]
for r in raw:
 ref=norm(expected[r['family']]);p=norm(r['text']);edit=distance(ref,p)
 pred.append({'family':r['family'],'condition':r['condition'],'expected':expected[r['family']],'prediction_raw':r['text'],'prediction_normalized':p,
  'exact':p==ref,'edits':edit,'reference_characters':len(ref),'cer':edit/len(ref),'confidence':r['confidence']})
summary=[]
for c in protocol['field_conditions']:
 rows=[r for r in pred if r['condition']==c];assert len(rows)==30
 summary.append({'condition':c,'n':30,'correct':sum(r['exact'] for r in rows),'exact_match':sum(r['exact'] for r in rows)/30,
  'edits':sum(r['edits'] for r in rows),'reference_characters':sum(r['reference_characters'] for r in rows),
  'micro_cer':sum(r['edits'] for r in rows)/sum(r['reference_characters'] for r in rows),'macro_cer':float(np.mean([r['cer'] for r in rows]))})
first=read(OUT/'ocr_metrics.json');allpred=pred+first['field_predictions'];lookup={(r['family'],r['condition']):r['exact'] for r in allpred}
families=[r['family'] for r in manifest['records']];rng=np.random.default_rng(2026111112);draws=rng.integers(0,30,(10000,30));comparisons=[]
for a,b in [('originalfield_mesh','originalfield'),('highfield_mesh','highfield'),('highfield_mesh','originalfield_mesh'),('highfield_mesh','upsampled_controlfield_mesh'),('highfield_mesh','originalfield')]:
 aa=np.array([lookup[f,a] for f in families]);bb=np.array([lookup[f,b] for f in families]);delta=aa.astype(int)-bb.astype(int)
 comparisons.append({'comparison':a+' - '+b,'both_correct':int((aa&bb).sum()),'corrected':int((aa&~bb).sum()),'regressed':int((~aa&bb).sum()),'both_wrong':int((~aa&~bb).sum()),
  'exact_match_difference':float(delta.mean()),'paired_bootstrap_percentile95':np.quantile(delta[draws].mean(1),[.025,.975]).tolist()})
result={'scope':protocol['scope'],'post_hoc':True,'field_summary':summary,'paired_comparisons':comparisons,'field_predictions':pred,
 'raw_ocr_sha256':sha(OUT/'mesh_ocr_raw_results.jsonl'),'protocol_sha256':sha(OUT/'mesh_ocr_protocol.json'),
 'parent_metrics_sha256':sha(OUT/'ocr_metrics.json'),'mesh_manifest_sha256':sha(OUT/'mesh_control_manifest.json'),'code_sha256':sha(__file__),
 'human_legibility_measured':False,'model_training_performed':False,
 'interpretation':['Compared with homography, mesh extraction corrects curvature, texture normalization and pixel-center alignment together.',
  'Mesh-high versus mesh-upsample uses the same sampling grid and isolates fresh raster detail versus interpolation on these cases.',
  'Exact ground-truth geometry is used. This is not learned rectification of real photos or proof of downstream learning benefit.']}
(OUT/'mesh_ocr_metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'field_summary':summary,'paired_comparisons':comparisons},ensure_ascii=False))
