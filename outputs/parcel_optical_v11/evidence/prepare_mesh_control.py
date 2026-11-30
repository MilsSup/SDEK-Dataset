"""Exploratory oracle geometry-aware sampling of existing v11 rendered pixels.

No new renderer output, no source-label RGB copying, no OCR or model inference.
Frozen v11 files remain unchanged. The control uses exact known 12x12 face mesh.
"""
from pathlib import Path
import hashlib,json,sys,time,datetime
import numpy as np
from PIL import Image,ImageDraw,ImageFont
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1]
OUT=PROJECT/'outputs/parcel_optical_v11';DEST=OUT/'mesh_control'
sys.path.insert(0,str(PROJECT/'work/hybrid_dataset'))
sys.path.insert(0,str(PROJECT/'work/evaluation/deps'))
import damage_geometry as damage
import cv2
cv2.setNumThreads(1)
W,H=685,76

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(x):return x/np.linalg.norm(x)
def coeff_for(scene):
 face=scene['label_surface'];points=damage.face_base_points(scene,face,np.array([[0,0],[1,0],[0,1]],float))
 g=scene['label_geometry'];origin=np.asarray(g['origin_world']);du=np.asarray(g['u_axis_world']);dv=np.asarray(g['v_axis_world']);pw,ph=np.asarray(g['size_mm'])/100
 return np.array([[np.dot(points[0]-origin,du)/pw,np.dot(points[1]-points[0],du)/pw,np.dot(points[2]-points[0],du)/pw],
                  [np.dot(points[0]-origin,dv)/ph,np.dot(points[1]-points[0],dv)/ph,np.dot(points[2]-points[0],dv)/ph]])

def mesh_world(scene,paper_uv):
 c=coeff_for(scene);flat=np.asarray(paper_uv,float).reshape(-1,2)
 uv=np.linalg.solve(c[:,1:],(flat-c[:,0]).T).T
 # The entire requested label field must lie on the selected exterior face.
 assert uv.min()>=-1e-7 and uv.max()<=1+1e-7,(scene['scene_id'],uv.min(),uv.max())
 vertices,_,_=damage.face_grid(scene,scene['label_surface'],resolution=12)
 uv=np.clip(uv,0,1)*12;i=np.minimum(11,np.floor(uv[:,0]).astype(int));j=np.minimum(11,np.floor(uv[:,1]).astype(int))
 a=uv[:,0]-i;b=uv[:,1]-j;k=j*13+i
 upper=b>=a
 world=np.empty((len(flat),3),float)
 world[upper]=(1-b[upper,None])*vertices[k[upper]]+(b-a)[upper,None]*vertices[k[upper]+13]+a[upper,None]*vertices[k[upper]+14]
 lower=~upper
 world[lower]=(1-a[lower,None])*vertices[k[lower]]+b[lower,None]*vertices[k[lower]+14]+(a-b)[lower,None]*vertices[k[lower]+1]
 return world.reshape(np.asarray(paper_uv).shape[:-1]+(3,)),uv.reshape(np.asarray(paper_uv).shape),c

def project(world,camera,focal,size,scene):
 camera=np.asarray(camera,float);center=np.array([0,0,scene['dimensions'][2]*.47]);fwd=norm(center-camera);right=norm(np.cross(fwd,[0,0,1]));up=np.cross(right,fwd)
 relative=np.asarray(world,float)-camera;z=relative@fwd;assert np.all(z>0)
 return np.stack([size[0]/2+focal*(relative@right)/z,size[1]/2-focal*(relative@up)/z],axis=-1)

def run():
 assert not (OUT/'mesh_control_manifest.json').exists(),'Existing exploratory manifest is frozen; use a new control name.'
 frozen=OUT/'render_manifest.json';original_hash=sha(frozen);m=read(frozen);selection=read(OUT/'selection.json')
 assert m['records_count']==30 and [r['family'] for r in m['records']]==[r['family'] for r in selection['selected']]
 DEST.mkdir(exist_ok=True);records=[];t=time.perf_counter()
 xx,yy=np.meshgrid(np.arange(18,703,dtype=float),np.arange(145,221,dtype=float));assert xx.shape==(H,W)
 uv=np.stack([xx/719,yy/469],axis=-1)
 for r in m['records']:
  scene=read(OUT/r['scene_path']);family=r['family'];folder=DEST/family;folder.mkdir(exist_ok=True)
  world,face_uv,c=mesh_world(scene,uv)
  native_projected=project(world,r['native_camera_world'],r['native_focal_px'],r['native_size'],scene)
  high_projected=project(world,r['high_camera_world'],r['high_focal_px'],r['high_size'],scene)
  scaled_error=float(np.max(np.abs(high_projected-native_projected*3)));assert scaled_error<1e-7
  # Independently reproduce the legacy annotation convention (field/720,470)
  # before using texture-pixel normalization719,469 for actual bitmap sampling.
  corners=np.array([[18/720,145/470],[702/720,145/470],[702/720,220/470],[18/720,220/470]])
  cw,_,_=mesh_world(scene,corners);legacy=project(cw,r['native_camera_world'],r['native_focal_px'],r['native_size'],scene)
  legacy_error=float(np.max(np.abs(legacy-np.asarray(r['native_field_quad']))));assert legacy_error<1e-7
  # triangle_draw evaluates pixels at array_index+0.5. OpenCV samples at integer
  # array indices, so subtract0.5 after screen projection, at each raster size.
  map_native=(native_projected-.5).astype(np.float32);map_high=(high_projected-.5).astype(np.float32)
  assert map_native[:,:,0].min()>=0 and map_native[:,:,1].min()>=0 and map_native[:,:,0].max()<768 and map_native[:,:,1].max()<640
  assert map_high[:,:,0].min()>=0 and map_high[:,:,1].min()>=0 and map_high[:,:,0].max()<2304 and map_high[:,:,1].max()<1920
  original_path=OUT/r['originalfull_path'];high_path=OUT/r['highfull_path'];assert sha(original_path)==r['originalfull_sha256'] and sha(high_path)==r['sha256']['highfull_path']
  native=np.asarray(Image.open(original_path).convert('RGB'));high=np.asarray(Image.open(high_path).convert('RGB'))
  # Interpolation-only control uses the same high-size sampling grid.
  upsampled=np.asarray(Image.fromarray(native).resize((2304,1920),Image.Resampling.LANCZOS))
  paths={}
  for key,image,grid in [('originalfield_mesh_path',native,map_native),('highfield_mesh_path',high,map_high),('upsampled_controlfield_mesh_path',upsampled,map_high)]:
   sample=cv2.remap(image,grid[:,:,0],grid[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(255,255,255));assert sample.shape==(76,685,3)
   p=folder/(key.removesuffix('_path')+'.png');Image.fromarray(sample).save(p);paths[key]=p.relative_to(OUT).as_posix()
  gridpath=folder/'sampling_grids.npz';np.savez_compressed(gridpath,map_native=map_native,map_high=map_high,
   native_screen_projection=native_projected.astype(np.float32),high_screen_projection=high_projected.astype(np.float32),source_label_xy=np.stack([xx,yy],axis=-1).astype(np.float32))
  record={'family':family,'expected':r['expected'],**paths,'sha256':{k:sha(OUT/p) for k,p in paths.items()},
   'sampling_grid_path':gridpath.relative_to(OUT).as_posix(),'sampling_grid_sha256':sha(gridpath),
   'field_size':[685,76],'source_label_x_range':[18,702],'source_label_y_range':[145,220],'texture_normalization':[719,469],
   'face_mesh_resolution':12,'face_uv_minmax':[face_uv.reshape(-1,2).min(0).tolist(),face_uv.reshape(-1,2).max(0).tolist()],
   'native_screen_grid_minmax':[native_projected.reshape(-1,2).min(0).tolist(),native_projected.reshape(-1,2).max(0).tolist()],
   'high_screen_grid_minmax':[high_projected.reshape(-1,2).min(0).tolist(),high_projected.reshape(-1,2).max(0).tolist()],
   'max_high_screen_error_from3xnative':scaled_error,'max_legacy_corner_reproduction_error':legacy_error,
   'coeff':c.tolist(),'source_native_sha256':sha(original_path),'source_high_sha256':sha(high_path),
   'originalfield_homography_path':r['originalfield_path'],'highfield_homography_path':r['highfield_path']}
  save(folder/'record.json',record);records.append(record)
  print(json.dumps({'completed':len(records),'of':30,'family':family,'projection_error':scaled_error,'legacy_corner_error':legacy_error}),flush=True)
 assert sha(frozen)==original_hash,'Frozen v11 render manifest was changed'
 output={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'Exploratory post-v11 oracle mesh-aware field sampling; not a modification of frozen v11 results or automatic real-image rectification.',
  'method':'For each source-label pixel(18..702,145..220), divide by719,469; invert affine paper-to-face coeff; select same12x12 face-grid triangle and interpolate3Dpoint; project using saved native/high camera and focal; cv2.remap existing rendered pixels at projectionminus0.5.',
  'records_count':30,'new_fields':90,'records':records,'source_render_manifest_sha256':original_hash,'selection_sha256':sha(OUT/'selection.json'),
  'code_sha256':sha(__file__),'geometry_code_sha256':sha(PROJECT/'work/hybrid_dataset/damage_geometry.py'),
  'new_renders':0,'ocr_or_model_calls':0,'source_label_rgb_copied':False,'frozen_v11_manifest_unchanged':True,
  'limits':['Exact synthetic geometry is an oracle, not available automatically on real photos.',
   'The control corrects geometry-dependent field sampling; it does not change text, lighting or original rendered pixels.',
   'Occlusion/blur remains in the source raster; remapping cannot restore information absent from that raster.']}
 save(OUT/'mesh_control_manifest.json',output)
 # Fixed-first3 preview; do not inspect or select by OCR results.
 sheet=Image.new('RGB',(1450,1050),(238,241,243));draw=ImageDraw.Draw(sheet);font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
 draw.text((15,10),'Exploratory control | first3 selectedcases | H vs exactmesh, high raster',font=font,fill='black')
 for i,r in enumerate(records[:3]):
  y=55+i*320;draw.text((15,y),r['family']+' | latent city: '+r['expected'],font=font,fill='black')
  for x,dy,p,label in [(15,40,r['originalfield_homography_path'],'Native H crop'),(745,40,r['originalfield_mesh_path'],'Native mesh crop'),
                        (15,175,r['highfield_homography_path'],'High H crop'),(745,175,r['highfield_mesh_path'],'High mesh crop')]:
   draw.text((x,y+dy),label,font=font,fill='black');sheet.paste(Image.open(OUT/p).convert('RGB'),(x,y+dy+25))
 sheet.save(OUT/'mesh_control_comparison.png')
 print(json.dumps({'status':'PASS','records':30,'new_fields':90,'seconds':round(time.perf_counter()-t,3),'manifest':str(OUT/'mesh_control_manifest.json')}),flush=True)
if __name__=='__main__':run()
