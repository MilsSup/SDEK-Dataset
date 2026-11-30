"""Last exploratory diagnostic: fixed font-metadata word ROI, not OCR-selected."""
from pathlib import Path
import json,hashlib,datetime
from PIL import Image,ImageOps
HERE=Path(__file__).resolve().parent;OUT=HERE.parents[1]/'outputs/parcel_optical_v11'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
base=read(OUT/'ocr_protocol.json');m=read(OUT/'word_roi_manifest.json')
conditions=['word_source','word_native_mesh','word_upsampled_mesh','word_high_mesh']
p={'version':'11-wordroi-posthoc-1','frozen_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'scope':'Final post-hoc optical diagnostic on SAME30 syntheticTRAIN cases. Oracle word bounding boxes from originalfontlayout, not real automatic localization.',
 'reason':'Inspect whether empty field area and field-frame artifacts impair a line recognizer. Fixed word-inkbbox plus8sourcepixelmargin, no OCR-selected box or margin sweep.',
 'model_manifest_sha256':base['model_manifest_sha256'],'engine':base['engine'],'initial_config':base['initial_config'],'parameters':base['parameters'],
 'parent_metrics_sha256':sha(OUT/'mesh_ocr_metrics.json'),'word_roi_manifest_sha256':sha(OUT/'word_roi_manifest.json'),
 'conditions':conditions,'preprocessing':'No resize; same crop coordinates for allfourconditions ofeachcase. As before,2pxinset,grayscale,12pxwhitepadding,PSM7. Eachjobengine-reset.',
 'metrics':base['metrics'],'no_finetuning':True,'expected_text_in_jobs':False,
 'limitations':['Bounding boxes derive from known syntheticfontlayout; not predicted onreal images.',
  'OCRonlyseesrenderedpixels within crop; correctcity isnot an input. Sourcefontmetadata implieswordextent, so this is an oracle opticalupperbound.',
  'Post-hoc diagnostic, no model training or independent test, no humanlegibility certification.']}
pp=OUT/'word_ocr_protocol.json'
if pp.exists():
 old=read(pp);p['frozen_utc']=old['frozen_utc'];assert p==old
else:save(pp,p)
assert m['records_count']==30 and m['image_count']==120 and m['ocr_or_models_called']==0 and m['new_renders']==0
jobs=[];folder=OUT/'word_ocr_inputs';folder.mkdir(exist_ok=True)
for r in m['records']:
 for c in conditions:
  key=c+'_path';source=OUT/r[key];assert sha(source)==r['sha256'][key]
  im=Image.open(source).convert('L');assert min(im.size)>4
  im=ImageOps.expand(im.crop((2,2,im.width-2,im.height-2)),border=12,fill=255)
  dest=folder/(r['family']+'_'+c+'.png');im.save(dest)
  jobs.append({'id':r['family']+'_'+c,'family':r['family'],'condition':c,'image':str(dest.resolve()),'sha256':sha(dest),'psm':7,'width':im.width,'height':im.height})
save(OUT/'word_ocr_jobs.json',{'protocol_sha256':sha(pp),'word_roi_manifest_sha256':sha(OUT/'word_roi_manifest.json'),'jobs':jobs})
runner=(HERE/'run_ocr.cjs').read_text(encoding='utf-8')
for a,b in [('ocr_jobs.json','word_ocr_jobs.json'),('ocr_raw_results.jsonl','word_ocr_raw_results.jsonl'),('ocr_protocol.json','word_ocr_protocol.json'),('ocr_trace.json','word_ocr_trace.json')]:runner=runner.replace(a,b)
(HERE/'run_word_ocr.cjs').write_text(runner,encoding='utf-8')
print(json.dumps({'phase':'POSTHOC_WORDROI_PROTOCOL_FROZEN_BEFORE_WORD_OCR','jobs':len(jobs),'protocol_sha256':sha(pp)}))
