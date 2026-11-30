"""Prepare free parcel-reuse scenes; no image-generation API is involved."""
from pathlib import Path
import argparse,json,hashlib,math,shutil,sys
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
import generate_damaged as base
import damage_geometry as damage
import parcel_structure_v05 as structure
import parcel_labels_v05 as labels

PROFILES=['multilabel_overlap','relabel_old_residue','label_torn_edge','label_field_rip',
          'label_scuffed','label_creased','heavy_retape','all_mixed']

def dump(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def cardboard(seed):
 rng=np.random.default_rng(seed);w,h=768,512
 fine=rng.normal(0,2.5,(h,w));coarse=Image.fromarray(np.clip(128+rng.normal(0,16,(h//16,w//16)),0,255).astype('uint8')).resize((w,h),Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(7))
 grain=fine+(np.asarray(coarse,float)-128)*.3
 rgb=np.clip(np.array([166,130,86])[None,None,:]+grain[:,:,None],0,255).astype('uint8');im=Image.fromarray(rgb);d=ImageDraw.Draw(im)
 for _ in range(650):
  x=int(rng.integers(w));y=int(rng.integers(h));length=int(rng.integers(1,12));tone=tuple(int(v) for v in np.array([166,130,86])+rng.integers(-18,13))
  d.line((x,y,x+length,y+int(rng.integers(-2,3))),fill=tone,width=1)
 return im

def fit_camera(scene,width=960,height=800):
 face=scene['label_surface'];w,d,h=scene['dimensions'];scale=max(w,d,h)/3.6
 vec=np.array({'top':[5.1,-6.0,6.2],'front':[4.0,-7.5,3.8],'right':[7.5,-4.2,4.0]}[face])*scale
 center=np.array([0,0,h*.49]);camera=center+vec;focal=1300.
 verts=np.concatenate([np.asarray(m['vertices'],float) for m in structure.build_structure(scene)])
 for _ in range(15):
  fwd=base.norm(center-camera);right=base.norm(np.cross(fwd,[0,0,1]));up=np.cross(right,fwd);p=verts-camera;depth=p@fwd
  q=np.column_stack([focal*(p@right)/depth,focal*(p@up)/depth]);ratio=float(np.max(abs(q)/np.array([width*.43,height*.43])))
  if ratio<=1 and np.all(depth>0):break
  camera=center+(camera-center)*max(ratio*1.025,1.05)
 assert ratio<=1 and np.all(depth>0)
 scene['camera']=camera.tolist();scene['camera_target']=center.tolist();scene['focal_px']=focal;scene['image_resolution']=[width,height]

def prepare(out,count):
 if count<1:raise ValueError('Positive count required')
 if (out/'specifications.json').exists():raise FileExistsError('Use a new output folder for another release')
 for name in ['assets','scenes','labels','damage_textures']: (out/name).mkdir(parents=True,exist_ok=True)
 sources={}
 for split in ['train','validation','test']:
  file=out/'assets'/f'own_cardboard_{split}_v05.png';cardboard(base.seed_for('v05cardboard'+split)).save(file);sources[split]=file
 scenarios=[]
 for p,profile in enumerate(PROFILES):
  for v in range(count):
   # Six variants per profile: four train, one validation, one test. Source
   # families never change split when selecting a different render quality.
   split='validation' if v%6==4 else 'test' if v%6==5 else 'train'
   sid=f'{split}_v05_p{p:02d}_v{v:02d}';seed=base.seed_for(sid);rng=np.random.default_rng(seed)
   # Extending --per-profile must not change earlier scene/light recipes.
   scene=base.make_scene(p%8,p*6+v,0)
   for key in ['label_geometry','label_uv','label_size_mm']:scene.pop(key,None)
   dimensions=[float(rng.uniform(3.2,4.6)),float(rng.uniform(2.5,3.6)),float(rng.uniform(1.8,2.9))]
   surface=['top','front','right'][v%3]
   scene.update(scene_id=sid,seed=seed,split=split,epoch=0 if split=='train' else None,
       template_id=p+{'train':0,'validation':8,'test':16}[split],dimensions=dimensions,
       box_size_mm=[q*100 for q in dimensions],label_surface=surface,
       render_version='parcel-reuse-0.5',manifest_city=base.CITIES[(p+v)%len(base.CITIES)],
       other_city=base.CITIES[(p+v+1)%len(base.CITIES)],shipment_id=f'V05{p:02d}{v:04d}',
       current_city=base.CITIES[(p+v+(1 if v%3==1 else 0))%len(base.CITIES)],
       tape_profile=['clear_cross','patchwork','overwrap'][(p+v)%3],tape_seed=seed+311,
       tape_density=[4,6,8][(p+v)%3],cardboard_asset=sources[split].relative_to(out).as_posix(),
       real_photo=False,synthetic=True)
   # Tear locations are chosen on the same camera-facing side that will be
   # used by the final fitted camera, rather than the inherited V0.4 view.
   scene['camera']={'top':[5.,-6.,7.],'front':[4.,-8.,4.],'right':[8.,-4.,4.]}[surface]
   # Keep dents moderate so the added flap/paper topology remains inspectable.
   deformation=['clean_control','corner_crush','side_dent','lid_dent','edge_buckle','mixed_damage'][(p+v)%6]
   scene['damage']=damage.make_damage(scene,deformation,[.25,.45,.60][v%3])
   variant=structure.VARIANTS[(p+v)%len(structure.VARIANTS)]
   scene['structure']=structure.make_structure_spec(scene,variant)
   textures={}
   for face in ['top','front','back','left','right','bottom']:
    im=damage.apply_wear(Image.open(sources[split]).convert('RGB'),scene,face)
    file=out/'damage_textures'/f'{sid}_{face}.jpg';im.save(file,quality=90);textures[face]=file.relative_to(out).as_posix()
   scene['damage_face_textures']=textures
   fit_camera(scene)
   scene['label_stack']=labels.make_label_stack(scene,profile,out)
   dump(out/'scenes'/f'{sid}.json',scene);scenarios.append({'scene_id':sid,'profile':profile,'structure_variant':variant,'split':split,'label_surface':surface})
   print(f'PREPARED {len(scenarios)} {sid} {profile} {variant}',flush=True)
 manifest={'version':'parcel-reuse-0.5','scene_count':len(scenarios),'label_profiles':PROFILES,
   'scenes':scenarios,'api_calls':0,'scope':'Scene recipes and source labels, not model recognition results.',
   'textures':[{'path':p.relative_to(out).as_posix(),'sha256':sha(p),'license':'Own procedural texture'} for p in sources.values()]}
 dump(out/'specifications.json',manifest)
 for name in ['prepare_parcel_v05.py','parcel_structure_v05.py','parcel_labels_v05.py','damage_geometry.py','generate_damaged.py',
              'render_parcel_v05.py','validate_parcel_v05.py','build_viewer_v05.py']:
  source=Path(__file__).with_name(name)
  if source.exists() and source.resolve()!=(out/name).resolve():shutil.copy2(source,out/name)
 print(json.dumps({'prepared_scenes':len(scenarios),'output':str(out)},ensure_ascii=False))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--per-profile',type=int,default=6);a=p.parse_args();sys.stdout.reconfigure(encoding='utf-8');prepare(a.out.resolve(),a.per_profile)
