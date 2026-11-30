"""Reusable exact-geometry FIELD export for a new safe-generator release.

Fixed field bounds, never a latent-city-dependent word width. Reads rendered
pixels only. It does not promote pending answers or alter the source release.
"""
from pathlib import Path
import argparse,json,hashlib,sys
import numpy as np
from PIL import Image
from prepare_mesh_control import mesh_world,project,cv2
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 source=a.dataset.resolve();dest=a.out.resolve()
 if dest.exists():raise FileExistsError('Use a fresh field-export directory')
 metrics=read(source/'metrics.json');assert metrics['version']=='safe-logistics-v11'
 before=sha(source/'manifest.json');dest.mkdir(parents=True);checks={c['scene_id']:c for c in metrics['projection_checks']}
 yy,xx=np.mgrid[145:221,18:703].astype(float);uv=np.stack([xx/719,yy/469],axis=-1);records=[];grids={}
 for split in ['train','validation','test']:
  for line in (source/(split+'.jsonl')).read_text(encoding='utf-8').splitlines():
   row=json.loads(line)
   if row['meta']['task']!='read_destination':continue
   sid=row['meta']['scene_id'];image=source/row['inputs']['image'];assert sha(image)==row['meta']['image_sha256']
   if sid not in grids:
    scene=read(source/'scenes'/(sid+'.json'));c=checks[sid];world,_,_=mesh_world(scene,uv)
    xy=project(world,c['native_camera'],c['actual_focal_px'],metrics['image_resolution'],scene)-.5
    grids[sid]=xy.astype(np.float32)
   grid=grids[sid];rgb=np.asarray(Image.open(image).convert('RGB'))
   field=cv2.remap(rgb,grid[:,:,0],grid[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(255,255,255))
   assert field.shape==(76,685,3)
   target=dest/(row['meta']['image_id']+'_field.png');Image.fromarray(field).save(target)
   records.append({'id':row['id'],'family':sid,'source_image_sha256':sha(image),'image':target.name,'sha256':sha(target),
    'field_bounds_fixed_source_pixels':[18,145,702,220],'field_size':[685,76],
    'answer':row['outputs']['answer'],'field_status':row['field_status'],'split':split,
    'oracle_geometry':True,'legibility_promoted':False})
 assert sha(source/'manifest.json')==before
 report={'version':'safe-field-export-v11','source_dataset':str(source),'source_manifest_sha256':before,
  'records':records,'count':len(records),'source_dataset_modified':False,'source_label_rgb_copied':False,
  'latent_word_extent_used':False,'fixed_full_field_bounds':True,'ocr_calls':0,'legibility_promotions':0,
  'limits':['Exact known synthetic geometry, not automatic real-image field detection.','Full field is exported at fixed bounds for allstates; no hidden-word-width cue.',
   'Pending readable answers stay null; no claim of complete balanced training data.']}
 (dest/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps({'status':'PASS','fields':len(records),'fixed_bounds':True,'source_unchanged':True}))
if __name__=='__main__':main()
