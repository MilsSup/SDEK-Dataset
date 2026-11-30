"""New digit-field adapter around the frozen renderer. No old release is modified."""
from pathlib import Path
import json,sys,hashlib,copy,time
import numpy as np
from PIL import Image,ImageFont,ImageDraw
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/parcel_learning_v12/synthetic_v3'
sys.path.insert(0,str(ROOT/'work/evaluation_v11'))
from generate_safe import load_core,configure_scaled_renderer

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rectify(im,quad):
 q=np.asarray(quad,float);w=max(np.linalg.norm(q[1]-q[0]),np.linalg.norm(q[2]-q[3]));h=max(np.linalg.norm(q[3]-q[0]),np.linalg.norm(q[2]-q[1]))
 size=(max(8,round(w)),max(8,round(h)))
 return im.transform(size,Image.Transform.QUAD,tuple(q[[0,3,2,1]].ravel()),Image.Resampling.BICUBIC)
def main():
 assert not OUT.exists(),'Use a new release path rather than overwriting'
 OUT.mkdir(parents=True);(OUT/'crops').mkdir();(OUT/'examples').mkdir();(OUT/'labels').mkdir()
 g=load_core();core_sha=sha(ROOT/'work/hybrid_dataset/generate_damaged.py');configure_scaled_renderer(g,3)
 manifest=json.loads((ROOT/'outputs/parcel_optical_v11/render_manifest.json').read_text(encoding='utf-8'))
 # Fixed source order from the old, hash-selected TRAIN scenes, no filtering by OCR score.
 sources=manifest['records'][:8]
 rng=np.random.default_rng(20261130);tokens=[f'{v:04d}' for v in rng.choice(10000,64,replace=False)]
 rows=[];started=time.perf_counter()
 fonts=['arialbd.ttf','arialbi.ttf','tahomabd.ttf','calibrib.ttf']
 for j,src in enumerate(sources):
  scene=copy.deepcopy(json.loads((ROOT/'outputs/parcel_optical_v11'/src['scene_path']).read_text(encoding='utf-8')))
  scene['_dataset_root']=ROOT/'outputs/hybrid_logistics_dataset_v04'
  scene['native_focal_px']=scene['focal_px'];scene['focal_px']*=3
  original_id=scene['scene_id']
  for k in range(16):
   token=tokens[(j*16+k)%len(tokens)];sid=f'digits_{j:02d}_{k:02d}';scene['scene_id']=sid;scene['manifest_city']=token
   font_path=Path('C:/Windows/Fonts')/fonts[(j+k)%len(fonts)];target_font=ImageFont.truetype(str(font_path),56)
   old_font=g.font
   g.font=lambda split,n,old=old_font,tf=target_font:tf if n==48 else old(split,n)
   try:label,*_=g.create_label('train',scene,'match',OUT)
   finally:g.font=old_font
   glyph=target_font.getbbox(token);field=[30+glyph[0]-7,153+glyph[1]-7,30+glyph[2]+7,153+glyph[3]+7]
   assert field[0]>=18 and field[1]>=145 and field[2]<=702 and field[3]<=220
   im,quad,_,full,visible=g.render_fast(scene,label,field,None,'match')
   f=np.asarray(full)>0;v=np.asarray(visible)>0
   fraction=float(v.sum()/max(1,f.sum()))
   crop=rectify(im,quad);path=OUT/'crops'/f'{sid}.png';crop.save(path)
   if k==0: im.save(OUT/'examples'/f'{sid}.png')
   rows.append({'id':sid,'text':token,'crop':path.relative_to(OUT).as_posix(),'crop_size':list(crop.size),'crop_sha256':sha(path),
    'source_scene':original_id,'source_scene_sha256':src['scene_sha256'],'font':font_path.name,'font_sha256':sha(font_path),
    'source_font_size':56,'source_field_xyxy':field,'quad':np.asarray(quad).tolist(),'visibility_fraction':fraction,
    'render_scale':3,'optical_review':'pending_assistant_visual_review','eligible_geometry':fraction>=.995})
   if (len(rows)%8)==0:
    print(json.dumps({'generated':len(rows),'target':128,'elapsed_seconds':round(time.perf_counter()-started,1)}),flush=True)
  scene.pop('_render_cache',None)
 assert sha(ROOT/'work/hybrid_dataset/generate_damaged.py')==core_sha
 (OUT/'manifest.json').write_text(json.dumps({'scope':'4-digit label crops from new high-resolution renders; not the old city task or automatic detection',
   'code_sha256':sha(__file__),'frozen_core_sha256':core_sha,'token_seed':20261130,'token_count':64,'tokens':tokens,
   'source_scene_count':8,'rows':rows,'model_calls':0,'real_training_pixels_used':0,'seconds':time.perf_counter()-started},ensure_ascii=False,indent=2),encoding='utf-8')
 for start in range(0,len(rows),32):
  page=Image.new('RGB',(1024,8*110),'#e8ecea');dr=ImageDraw.Draw(page);font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
  for i,r in enumerate(rows[start:start+32]):
   x=(i%4)*256;y=(i//4)*110
   dr.text((x+4,y+2),r['id']+' '+r['text'],font=font,fill='black')
   crop=Image.open(OUT/r['crop']);crop.thumbnail((240,72));page.paste(crop,(x+4,y+30))
  page.save(OUT/f'review_{start//32+1}.png')
 print('DONE',len(rows),flush=True)
if __name__=='__main__':main()
