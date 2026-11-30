"""Freeze 30 v04 train families and re-rasterize identical geometry at 3x.

No OCR/model execution. Old source data are never modified.
"""
from pathlib import Path
import argparse,copy,hashlib,json,os,sys,time,datetime
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1]
SOURCE=PROJECT/'outputs/hybrid_logistics_dataset_v04'
OUT=PROJECT/'outputs/parcel_optical_v11'
sys.path.insert(0,str(PROJECT/'work/hybrid_dataset'))
sys.path.insert(0,str(PROJECT/'work/evaluation/deps'))
import generate_damaged as render
import cv2
cv2.setNumThreads(1)
NATIVE=(768,640);SCALE=3;HIGH=(2304,1920);FIELD=[18,145,702,220]

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def relative(p):return Path(os.path.relpath(Path(p).resolve(),OUT.resolve())).as_posix()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def freeze():
 OUT.mkdir(parents=True,exist_ok=True)
 rows=[json.loads(s) for s in (SOURCE/'train.jsonl').read_text(encoding='utf-8').splitlines() if s]
 eligible={r['meta']['scene_id']:r for r in rows if r['meta']['task']=='read_destination' and r['meta']['state']=='match' and r['meta']['split']=='train'}
 selected=[]
 for family in sorted(eligible,key=lambda x:hashlib.sha256(x.encode()).hexdigest())[:30]:
  r=eligible[family];scene=SOURCE/'scenes'/(family+'.json');label=SOURCE/r['meta']['label_image'];image=SOURCE/r['inputs']['image']
  selected.append({'family':family,'rank_sha256':hashlib.sha256(family.encode()).hexdigest(),'expected':r['meta']['world_destination'],
    'scene_path':relative(scene),'scene_sha256':sha(scene),'source_label_path':relative(label),'source_label_sha256':sha(label),
    'originalfull_path':relative(image),'originalfull_sha256':sha(image),'field_quad_native':r['meta']['target_polygon'],
    'original_image_id':r['meta']['image_id'],'source_split':'train','target_visibility_fraction':r['meta']['target_visibility_fraction']})
 assert len(selected)==len({r['family'] for r in selected})==30
 selection={'frozen_utc':now(),'selection_rule':'Exactly30 unique v04 train read_destination/match scene IDs, sorted by SHA256(sceneID), first30. No image readability, OCR output or previous per-image result used.',
  'source_train_sha256':sha(SOURCE/'train.jsonl'),'renderer_sha256':sha(PROJECT/'work/hybrid_dataset/generate_damaged.py'),
  'native_size':list(NATIVE),'rerender_size':list(HIGH),'scale':SCALE,'change':'Only pixel dimensions and focal length in pixels scale by3. Label texture/physical dimensions, lighting, meshes, and camera worldposition are preserved.',
  'field_rectification':'Both existing-native and newly-rasterized high fields are oracle-warped to the same685x76 canonical source-field rectangle. It enlarges native samples and does not recover lost detail.',
  'full_background_limit':'Procedural random background grain is regenerated at the new pixel grid with same seed. Worldgeometry/material/source text and normalized background gradient remain; random per-pixel grain and fixed-pixel shadow blur are not scale-identical physical optics.',
  'selected':selected,'ocr_scores_consulted':False,'paid_api_calls':0}
 path=OUT/'selection.json'
 if path.exists():
  old=read(path);selection['frozen_utc']=old['frozen_utc'];assert selection==old,'Frozen selection drift'
 else:dump(path,selection)
 return selection

def rectify(im,q):
 H=cv2.getPerspectiveTransform(np.float32(q),np.float32([[0,0],[684,0],[684,75],[0,75]]))
 return Image.fromarray(cv2.warpPerspective(np.asarray(im.convert('RGB')),H,(685,76),flags=cv2.INTER_LINEAR))

def nativecrop(im,q):
 q=np.asarray(q,float);left,top=np.floor(q.min(0)-3).astype(int);right,bottom=np.ceil(q.max(0)+4).astype(int)
 box=(max(0,left),max(0,top),min(im.width,right),min(im.height,bottom));assert box[2]>box[0] and box[3]>box[1]
 return im.crop(box),list(map(int,box))

def one(row,smoke=False):
 t=time.perf_counter();family=row['family'];folder=OUT/'cases'/family;folder.mkdir(parents=True,exist_ok=True)
 original=Image.open(OUT/row['originalfull_path']).convert('RGB');label=Image.open(OUT/row['source_label_path']).convert('RGB')
 scene=read(OUT/row['scene_path']);scene['_dataset_root']=SOURCE
 card=Image.open(SOURCE/scene['cardboard_asset']).convert('RGB')
 render.SIZE=NATIVE
 native,qnative,_,native_mask,native_visible=render.render_fast(scene,label,FIELD,card,'match')
 assert np.max(np.abs(qnative-np.asarray(row['field_quad_native'])))<.002,(family,'Native projection does not reproduce source')
 native_equal=np.array_equal(np.asarray(original),np.asarray(native))
 # Compare identity before introducing the resolution intervention.
 assert native_equal,(family,'Native renderer no longer byte-reproduces original')
 camera=scene['camera'][:];high_scene=copy.deepcopy({k:v for k,v in scene.items() if k!='_render_cache'})
 high_scene['focal_px']=scene['focal_px']*SCALE
 render.SIZE=HIGH
 ht=time.perf_counter();high,qhigh,_,high_mask,high_visible=render.render_fast(high_scene,label,FIELD,card,'match')
 high_seconds=time.perf_counter()-ht
 assert np.allclose(high_scene['camera'],camera,rtol=0,atol=1e-10),(family,'Camera changed')
 qerror=float(np.max(np.abs(qhigh-qnative*SCALE)));assert qerror<1e-7,(family,qerror)
 assert np.array_equal(np.asarray(high_scene['light_direction']),np.asarray(scene['light_direction']))
 paths={'sourcefield_path':folder/'source_field.png','originalfield_path':folder/'original_field_oracle.png',
  'original_nativecrop_path':folder/'original_native_crop.png','highfull_path':folder/'high_full.png',
  'highfield_path':folder/'high_field_oracle.png','high_nativecrop_path':folder/'high_native_crop.png',
  'high_field_mask_path':folder/'high_field_mask.png','upsampled_controlfield_path':folder/'upsampled_control_field_oracle.png'}
 label.crop((18,145,703,221)).save(paths['sourcefield_path'])
 rectify(original,qnative).save(paths['originalfield_path']);crop,bb=nativecrop(original,qnative);crop.save(paths['original_nativecrop_path'])
 high.save(paths['highfull_path'],compress_level=2)
 rectify(high,qhigh).save(paths['highfield_path']);hc,hb=nativecrop(high,qhigh);hc.save(paths['high_nativecrop_path'])
 high_mask.save(paths['high_field_mask_path'])
 # A diagnostic interpolation control, never labelled a fresh high-res render.
 upsampled=original.resize(HIGH,Image.Resampling.LANCZOS)
 rectify(upsampled,qnative*SCALE).save(paths['upsampled_controlfield_path'])
 record={**row,**{k:relative(p) for k,p in paths.items()},'sha256':{k:sha(p) for k,p in paths.items()},
  'native_field_quad':qnative.tolist(),'high_field_quad':qhigh.tolist(),'native_crop_xyxy':bb,'high_crop_xyxy':hb,
  'native_rerender_byte_matches_original':native_equal,'high_quad_max_abs_error_from_3x_native':qerror,
  'native_camera_world':camera,'high_camera_world':high_scene['camera'],'native_focal_px':scene['focal_px'],'high_focal_px':high_scene['focal_px'],
  'native_size':list(NATIVE),'high_size':list(HIGH),'source_label_size':list(label.size),'oracle_rectified_field_size':[685,76],
  'native_geometric_visibility_fraction':float((np.asarray(native_visible)>0).sum()/max((np.asarray(native_mask)>0).sum(),1)),
  'high_geometric_visibility_fraction':float((np.asarray(high_visible)>0).sum()/max((np.asarray(high_mask)>0).sum(),1)),
  'high_render_seconds':round(high_seconds,3),'total_seconds':round(time.perf_counter()-t,3),
  'annotation_status':'latent expected text for OCRdiagnostics only; not human-certified legibility'}
 dump(folder/'record.json',record);return record

def main():
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['freeze','smoke','all']);a=p.parse_args();selection=freeze()
 print(json.dumps({'phase':'SELECTION_FROZEN','selected':30,'selection_sha256':sha(OUT/'selection.json'),'test_used':False}),flush=True)
 if a.phase=='freeze':return
 rows=selection['selected'][:1] if a.phase=='smoke' else selection['selected'];records=[]
 for i,row in enumerate(rows):
  rp=OUT/'cases'/row['family']/'record.json'
  if rp.exists():
   record=read(rp)
   for key,h in record['sha256'].items():assert sha(OUT/record[key])==h
   if 'upsampled_controlfield_path' not in record:
    p=rp.parent/'upsampled_control_field_oracle.png'
    original=Image.open(OUT/record['originalfull_path']).convert('RGB')
    rectify(original.resize(HIGH,Image.Resampling.LANCZOS),np.asarray(record['native_field_quad'])*SCALE).save(p)
    record['upsampled_controlfield_path']=relative(p);record['sha256']['upsampled_controlfield_path']=sha(p);dump(rp,record)
  else:record=one(row,a.phase=='smoke')
  records.append(record);print(json.dumps({'completed':i+1,'of':len(rows),'family':row['family'],'high_seconds':record['high_render_seconds'],'native_byte_identity':record['native_rerender_byte_matches_original'],'quad_error':record['high_quad_max_abs_error_from_3x_native']}),flush=True)
 manifest={'created_utc':now(),'phase':a.phase,'selection_sha256':sha(OUT/'selection.json'),'selected_count':30,'records_count':len(records),'records':records,
  'scope':'Same v04 train scenes freshly rerasterized at3x, no OCRscores/learning, not real-photo validation.','renderer_sha256':sha(PROJECT/'work/hybrid_dataset/generate_damaged.py'),'code_sha256':sha(__file__),
  'background_limit':selection['full_background_limit'],'upsampling_control':'Existing native raster resized3x with LANCZOS then oracle-rectified to same685x76. It is not a fresh render.',
  'all_native_byte_identity':all(r['native_rerender_byte_matches_original'] for r in records),'all_camera_projection_checks_passed':True}
 dump(OUT/('smoke_manifest.json' if a.phase=='smoke' else 'render_manifest.json'),manifest)
 print(json.dumps({'status':'PASS','records':len(records),'manifest':str(OUT/('smoke_manifest.json' if a.phase=='smoke' else 'render_manifest.json'))}),flush=True)
if __name__=='__main__':main()
