"""Score fixed OCR predictions. No model changes, threshold tuning or training."""
from pathlib import Path
from collections import defaultdict,Counter
import json,hashlib,unicodedata,csv,sys
import numpy as np
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1];OUT=PROJECT/'outputs/parcel_optical_v11'
sys.path.insert(0,str(PROJECT/'work/evaluation/deps'));import cv2
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(x):return ''.join(unicodedata.normalize('NFKC',x).upper().split())
def distance(a,b):
 prev=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  row=[i]
  for j,y in enumerate(b,1):row.append(min(row[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
  prev=row
 return prev[-1]
def words(tsv):
 if not tsv:return []
 out=[]
 rows=tsv.splitlines();names=['level','page_num','block_num','par_num','line_num','word_num','left','top','width','height','conf','text']
 # Tesseract.js7 omits the TSV header; also accept a conventional header.
 # TSV text may itself start with a quote; CSV quoting would consume later rows.
 reader=[dict(zip(names,line.split('\t',11))) for line in rows if line and not line.startswith('level\t')]
 for r in reader:
  if r.get('level')=='5' and r.get('text','').strip():
   out.append({'text':r['text'],'left':int(r['left']),'top':int(r['top']),'width':int(r['width']),'height':int(r['height']),'confidence':float(r['conf'])})
 return out
def main():
 protocol=read(OUT/'ocr_protocol.json');manifest=read(OUT/'render_manifest.json');jobs=read(OUT/'ocr_jobs.json');trace=read(OUT/'ocr_trace.json')
 assert trace['phase']=='FIXED_LOCAL_OCR_COMPLETED' and trace['rows']==180
 assert trace['protocol_sha256']==sha(OUT/'ocr_protocol.json') and trace['output_sha256']==sha(OUT/'ocr_raw_results.jsonl')
 raw=[json.loads(s) for s in (OUT/'ocr_raw_results.jsonl').read_text(encoding='utf-8').splitlines() if s]
 assert len(raw)==len({r['id'] for r in raw})==180
 assert {r['id'] for r in raw}=={r['id'] for r in jobs['jobs']}
 by={(r['family'],r['condition']):r for r in raw};per=[];full=[]
 for source in manifest['records']:
  family=source['family'];expected=norm(source['expected'])
  for condition in protocol['field_conditions']:
   row=by[family,condition];pred=norm(row['text']);edit=distance(expected,pred)
   per.append({'family':family,'condition':condition,'expected':source['expected'],'prediction_raw':row['text'],
    'prediction_normalized':pred,'exact':pred==expected,'edit_distance':edit,'reference_characters':len(expected),'cer':edit/len(expected),'confidence':row['confidence']})
  for condition in protocol['full_conditions']:
   row=by[family,condition];ww=words(row.get('tsv'))
   quad=np.float32(source['native_field_quad'] if condition=='originalfull' else source['high_field_quad'])
   matches=[w for w in ww if norm(w['text'])==expected]
   target=[w for w in matches if cv2.pointPolygonTest(quad,(w['left']+w['width']/2,w['top']+w['height']/2),False)>=0]
   full.append({'family':family,'condition':condition,'expected':source['expected'],'expected_city_anywhere_exact_token':bool(matches),
    'expected_city_in_target_region_exact_token':bool(target),'words_count':len(ww),'matched_words':matches})
 summary=[]
 for condition in protocol['field_conditions']:
  rr=[r for r in per if r['condition']==condition]
  summary.append({'condition':condition,'n':len(rr),'correct':sum(r['exact'] for r in rr),'exact_match':sum(r['exact'] for r in rr)/len(rr),
   'edits':sum(r['edit_distance'] for r in rr),'reference_characters':sum(r['reference_characters'] for r in rr),
   'micro_cer':sum(r['edit_distance'] for r in rr)/sum(r['reference_characters'] for r in rr),'macro_cer':float(np.mean([r['cer'] for r in rr]))})
 full_summary=[]
 for condition in protocol['full_conditions']:
  rr=[r for r in full if r['condition']==condition]
  full_summary.append({'condition':condition,'n':len(rr),'city_found_anywhere':sum(r['expected_city_anywhere_exact_token'] for r in rr),
   'city_found_in_target':sum(r['expected_city_in_target_region_exact_token'] for r in rr)})
 order=[r['family'] for r in manifest['records']];exact={(r['family'],r['condition']):r['exact'] for r in per};rng=np.random.default_rng(2026111111);draws=rng.integers(0,30,(10000,30));paired=[]
 for control in ['originalfield','upsampled_controlfield']:
  a=np.array([exact[f,'highfield'] for f in order]);b=np.array([exact[f,control] for f in order]);diff=a.astype(int)-b.astype(int)
  paired.append({'comparison':'highfield - '+control,'n':30,'both_correct':int((a&b).sum()),'corrected':int((a&~b).sum()),'regressed':int((~a&b).sum()),'both_wrong':int((~a&~b).sum()),
   'exact_match_difference':float(diff.mean()),'paired_bootstrap_percentile95':np.quantile(diff[draws].mean(1),[.025,.975]).tolist()})
 category=Counter()
 for family in order:
  s,n,h=[exact[family,c] for c in ['sourcefield','originalfield','highfield']]
  if not s:category['source_not_read_by_this_model']+=1
  elif not n and h:category['source_ok_native_fail_high_recovers']+=1
  elif not n and not h:category['source_ok_both_renders_fail']+=1
  elif n and not h:category['source_native_ok_high_regresses']+=1
  else:category['all_three_exact']+=1
 out={'scope':protocol['scope'],'fixed_model':protocol['engine'],'field_summary':summary,'full_frame_auxiliary':full_summary,'paired_comparisons':paired,
  'diagnostic_categories':dict(category),'field_predictions':per,'full_predictions':full,'no_finetuning':True,'human_legibility_measured':False,
  'protocol_sha256':sha(OUT/'ocr_protocol.json'),'render_manifest_sha256':sha(OUT/'render_manifest.json'),'raw_ocr_sha256':sha(OUT/'ocr_raw_results.jsonl'),
  'code_sha256':sha(__file__),'limits':protocol['interpretation'],
  'metric_parser_version':2,'correction_note':'Fixed headerless Tesseract.js7 TSV parsing. Original v1 auxiliary0counts invalid and preserved separately. Raw OCR and four primary field metrics unchanged; no OCR rerun.'}
 (OUT/'ocr_metrics.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps({k:v for k,v in out.items() if k in ['field_summary','full_frame_auxiliary','paired_comparisons','diagnostic_categories']},ensure_ascii=False))
if __name__=='__main__':main()
