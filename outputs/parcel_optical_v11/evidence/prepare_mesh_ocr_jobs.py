"""Explicit post-hoc geometry-crop control; keep first experiment untouched."""
from pathlib import Path
import json,hashlib,datetime
from PIL import Image,ImageOps
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1];OUT=PROJECT/'outputs/parcel_optical_v11'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
base=read(OUT/'ocr_protocol.json');m=read(OUT/'mesh_control_manifest.json')
protocol={'version':'11-mesh-posthoc-1','frozen_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'scope':'Post-hoc diagnostic correction of oracle field extraction on the SAME30 known synthetic TRAIN scenes; no new holdout/model training.',
 'reason':'After first fixed OCR run, investigator inspected curved homography crops and found clipped glyphs/neighbor text. Four corners do not describe nonlinear deformed field. Correct extraction by exact existing mesh UV projection.',
 'discovery_examples':['train_t00_s11_e000','train_t05_s06_e000','train_t04_s03_e000'],
 'parent_protocol_sha256':sha(OUT/'ocr_protocol.json'),'parent_metrics_sha256':sha(OUT/'ocr_metrics.json'),
 'mesh_manifest_sha256':sha(OUT/'mesh_control_manifest.json'),'model_manifest_sha256':base['model_manifest_sha256'],
 'engine':base['engine'],'initial_config':base['initial_config'],'parameters':base['parameters'],
 'field_conditions':['originalfield_mesh','upsampled_controlfield_mesh','highfield_mesh'],
 'preprocessing':'Identical to primary fields:685x76,remove2pxframe,grayscale,whitepad12;PSM7. No parameter/dictionary change. Engine reset each image.',
 'source_pixels':'Remap ONLY from frozen rendered native/high/naively upsampled pixels, using ground-truth curved surface and camera. Source label coordinates define grid; source label RGB never copied.',
 'metrics':base['metrics'],'expected_text_in_jobs':False,'no_finetuning':True,
 'limits':['This control uses exact synthetic geometry; it is not an automatic real-photo rectifier.',
  'This is a post-hoc repair on training examples, not independent evidence of training or real-world generalization.',
  'OCR success/failure remains machine evidence, not invented human legibility review.']}
pp=OUT/'mesh_ocr_protocol.json'
if pp.exists():
 old=read(pp);protocol['frozen_utc']=old['frozen_utc'];assert old==protocol
else:save(pp,protocol)
assert m['records_count']==30 and m['new_renders']==0 and m['ocr_or_model_calls']==0 and not m['source_label_rgb_copied']
jobs=[];folder=OUT/'mesh_ocr_inputs';folder.mkdir(exist_ok=True)
for r in m['records']:
 for c in protocol['field_conditions']:
  key=c+'_path';source=OUT/r[key];assert sha(source)==r['sha256'][key]
  im=Image.open(source).convert('L');assert im.size==(685,76)
  im=ImageOps.expand(im.crop((2,2,683,74)),border=12,fill=255)
  dest=folder/(r['family']+'_'+c+'.png');im.save(dest)
  jobs.append({'id':r['family']+'_'+c,'family':r['family'],'condition':c,'image':str(dest.resolve()),'sha256':sha(dest),'psm':7,'width':im.width,'height':im.height})
assert len(jobs)==90
save(OUT/'mesh_ocr_jobs.json',{'protocol_sha256':sha(pp),'mesh_manifest_sha256':sha(OUT/'mesh_control_manifest.json'),'jobs':jobs})
# Freeze an explicit separate runner; original run_ocr.cjs and results remain intact.
runner=(HERE/'run_ocr.cjs').read_text(encoding='utf-8')
for before,after in [('ocr_jobs.json','mesh_ocr_jobs.json'),('ocr_raw_results.jsonl','mesh_ocr_raw_results.jsonl'),('ocr_protocol.json','mesh_ocr_protocol.json'),('ocr_trace.json','mesh_ocr_trace.json')]:runner=runner.replace(before,after)
(HERE/'run_mesh_ocr.cjs').write_text(runner,encoding='utf-8')
print(json.dumps({'phase':'POSTHOC_MESH_PROTOCOL_FROZEN_BEFORE_MESH_OCR','jobs':90,'protocol_sha256':sha(pp),'runner_sha256':sha(HERE/'run_mesh_ocr.cjs')}))
