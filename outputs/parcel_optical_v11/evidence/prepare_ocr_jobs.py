"""Freeze a diagnostic plan, then prepare identical OCR inputs; no recognition."""
from pathlib import Path
import argparse,json,hashlib,datetime
from PIL import Image,ImageOps,ImageDraw,ImageFont
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1];OUT=PROJECT/'outputs/parcel_optical_v11'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def freeze():
 p={'version':'optical-diagnostic-11-1','frozen_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
  'scope':'30 already known synthetic v04 TRAIN match families. Optical diagnostic, not model training or independent real-world validation.',
  'selection_sha256':sha(OUT/'selection.json'),'selection_rule':read(OUT/'selection.json')['selection_rule'],
  'engine':'Tesseract.js7.0.0, local WASM, official rus tessdata_fast pinned commit and SHA from model manifest. No language/city whitelist or prompt.',
  'model_manifest_sha256':sha(HERE/'ocr_model/manifest.json'),
  'initial_config':{'load_system_dawg':'0','load_freq_dawg':'0','load_number_dawg':'0','load_punc_dawg':'0','classify_enable_learning':'0','tessedit_enable_doc_dict':'0'},
  'parameters':{'preserve_interword_spaces':'1','user_defined_dpi':'300'},
  'field_conditions':['sourcefield','originalfield','upsampled_controlfield','highfield'],
  'field_pipeline':'All four oracle fields685x76. Remove2px border each side; grayscale;12px white padding. No threshold/search/sharpen/dictionary or expected text supplied to OCR. Fixed PSM7(single line).',
  'high_control':'Fresh3x raster with camera/geometry/text/light preserved; identical canonical field size. LANCZOS3x interpolation of old full frame is a separate control, not new detail.',
  'full_conditions':['originalfull','highfull'],
  'full_pipeline':'Grayscale, original resolution/orientation0degrees, PSM11(sparse). No oracle crop supplied. Auxiliary expected-city token recall and target-region recall, not whole-page CER or pure localization ability.',
  'metrics':'Field normalized exactmatch and CER (sum Levenshtein / sum reference characters); macroCER retained. Normalize UnicodeNFKC,uppercase,remove whitespace only; preserve punctuation/Latin-vs-Cyrillic errors.',
  'reset_policy':'Reinitialize the fixed OCR engine for every image, disabling adaptation/document dictionaries;2localworkers. Prevent source recognition contaminating later native crops.',
  'no_parameter_search':True,'human_legibility_claim':False,'no_finetuning':True,'paid_api_calls':0,
  'interpretation':['Source failure means this OCR baseline cannot read that clean field; do not call all rendered failures a generator error.',
   'Fresh-highfield versus oldfield at equal OCR input size diagnoses recoverable optical detail; also compare the upsample control.',
   'Full-frame failure may involve size/orientation/segmentation; no isolated localization conclusion.',
   'OCR mismatch does not establish human unreadability. Unknown remains unknown; no automatic refusal.'],
  'paired_uncertainty':'10000 paired bootstrap resamples of30familycases,seed2026111111; differences in exactmatch for highfield-originalfield and highfield-upsampled_controlfield. Small synthetic diagnostic only.'}
 path=OUT/'ocr_protocol.json'
 if path.exists():
  old=read(path);p['frozen_utc']=old['frozen_utc'];assert old==p
 else:save(path,p)
 print(json.dumps({'phase':'OCR_PROTOCOL_FROZEN','sha256':sha(path)}))
 return p

def prepare():
 p=freeze();m=read(OUT/'render_manifest.json');records=m['records'];assert len(records)==30
 folder=OUT/'ocr_inputs';folder.mkdir(exist_ok=True);jobs=[]
 for r in records:
  for condition in p['field_conditions']+p['full_conditions']:
   key=condition+'_path';source=OUT/r[key]
   declared=r['sha256'].get(key,r.get('originalfull_sha256') if key=='originalfull_path' else None)
   assert declared is not None and sha(source)==declared,(r['family'],condition)
   im=Image.open(source).convert('L')
   if condition in p['field_conditions']:
    assert im.size==(685,76);im=ImageOps.expand(im.crop((2,2,683,74)),border=12,fill=255);psm=7
   else:psm=11
   dest=folder/(r['family']+'_'+condition+'.png');im.save(dest)
   jobs.append({'id':r['family']+'_'+condition,'family':r['family'],'condition':condition,'image':str(dest.resolve()),
     'sha256':sha(dest),'psm':psm,'width':im.width,'height':im.height})
 # No expected/latent value is included in the OCR job queue.
 assert len(jobs)==180 and all('expected' not in x for x in jobs)
 save(OUT/'ocr_jobs.json',{'protocol_sha256':sha(OUT/'ocr_protocol.json'),'render_manifest_sha256':sha(OUT/'render_manifest.json'),'jobs':jobs})
 print(json.dumps({'jobs':len(jobs),'expected_text_in_jobs':False,'path':str(OUT/'ocr_jobs.json')}))

def fixture():
 path=HERE/'ocr_fixture.png';im=Image.new('RGB',(700,100),'white');d=ImageDraw.Draw(im)
 d.text((20,15),'ДИАГНОСТИКА',font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',48),fill='black');im.save(path)
 save(HERE/'fixture_jobs.json',{'jobs':[{'id':'fixture','family':'not_dataset','condition':'fixture','image':str(path),'sha256':sha(path),'psm':7}]})
 print(str(path))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('phase',choices=['freeze','prepare','fixture']);args=a.parse_args()
 if args.phase=='freeze':freeze()
 elif args.phase=='prepare':prepare()
 else:fixture()
