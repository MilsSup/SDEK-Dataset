"""Final post-hoc oracle-word ROI control; crop existing pixels only.

Fixed source-font metadata bbox +8source pixels. No OCR, no resize, no rerender.
"""
from pathlib import Path
import json,hashlib,datetime
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/parcel_optical_v11'
DEST=OUT/'word_roi';FONT=Path('C:/Windows/Fonts/arial.ttf');MARGIN=8
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
assert not (OUT/'word_roi_manifest.json').exists(),'Existing diagnostic is frozen'
native_manifest=OUT/'render_manifest.json';mesh_manifest=OUT/'mesh_control_manifest.json'
native_sha=sha(native_manifest);mesh_sha=sha(mesh_manifest)
n=read(native_manifest);mesh=read(mesh_manifest);by={r['family']:r for r in n['records']}
assert len(mesh['records'])==30 and [r['family'] for r in mesh['records']]==[r['family'] for r in n['records']]
DEST.mkdir(exist_ok=True);font=ImageFont.truetype(str(FONT),48);records=[]
for r in mesh['records']:
 family=r['family'];nr=by[family];assert nr['source_split']=='train' and nr['expected']==r['expected']
 glyph=font.getbbox(r['expected']);ink=(30+glyph[0],153+glyph[1],30+glyph[2],153+glyph[3])
 expanded=(ink[0]-MARGIN,ink[1]-MARGIN,ink[2]+MARGIN,ink[3]+MARGIN)
 relative=(expanded[0]-18,expanded[1]-145,expanded[2]-18,expanded[3]-145)
 box=(max(0,relative[0]),max(0,relative[1]),min(685,relative[2]),min(76,relative[3]))
 assert box[2]>box[0] and box[3]>box[1]
 inputs={'word_source_path':nr['sourcefield_path'],'word_native_mesh_path':r['originalfield_mesh_path'],
         'word_upsampled_mesh_path':r['upsampled_controlfield_mesh_path'],'word_high_mesh_path':r['highfield_mesh_path']}
 folder=DEST/family;folder.mkdir(exist_ok=True);paths={};hashes={};input_hashes={}
 for key,p in inputs.items():
  input_path=OUT/p
  with Image.open(input_path) as image:
   assert image.size==(685,76);im=image.convert('RGB').crop(box)
   assert im.size==(box[2]-box[0],box[3]-box[1])
   target=folder/(key.removesuffix('_path')+'.png');im.save(target)
   # Read-back pixel equality proves this control only crops saved field pixels.
   with Image.open(target) as check:assert list(check.getdata())==list(im.getdata())
  paths[key]=target.relative_to(OUT).as_posix();hashes[key]=sha(target);input_hashes[key]=sha(input_path)
 records.append({'family':family,'expected':r['expected'],**paths,'sha256':hashes,
  'source_field_paths':inputs,'source_field_sha256':input_hashes,'source_font':'Arial regular','source_font_size':48,
  'font_ink_bbox_relative_to_draw_origin':list(glyph),'draw_origin_source_label_xy':[30,153],
  'ink_bbox_source_label_xyxy':list(ink),'fixed_margin_source_pixels':MARGIN,
  'expanded_bbox_source_label_xyxy':list(expanded),'field_origin_source_label_xy':[18,145],
  'word_bbox_in_685x76_field_before_clip':list(relative),'word_bbox_in_685x76_field_xyxy':list(box),
  'crop_size':[box[2]-box[0],box[3]-box[1]],'bbox_was_clipped':box!=relative})
assert len(records)==30
assert sha(native_manifest)==native_sha and sha(mesh_manifest)==mesh_sha
result={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'scope':'Final post-hoc oracle source-font word-region diagnostic, not automatic real-image field localization or independent validation.',
 'method':'Arial48 getbbox(expected city), draworigin30,153; expand fixed8sourcepixels; subtract fieldorigin18,145; clip685x76; crop identical metadata bbox from four existing field PNGs. No image resizing or text regeneration.',
 'records_count':30,'image_count':120,'conditions':['source','native_mesh','upsampled_mesh','high_mesh'],'records':records,
 'font_file_sha256':sha(FONT),'source_render_manifest_sha256':native_sha,'source_mesh_manifest_sha256':mesh_sha,
 'code_sha256':sha(__file__),'fixed_margin':MARGIN,'ocr_or_models_called':0,'new_renders':0,'resizes':0,
 'all_outputs_readback_pixel_equal_to_input_crop':True,'frozen_input_manifests_unchanged':True,
 'limits':['Word bbox depends on known synthetic text/font and is unavailable automatically for real unknown text.',
  'This post-hoc crop control tests nuisance borders/whitespace and sampling, not learning benefit.',
  'A fixed8pixel source margin was chosen before OCR of this control and not tuned against scores.']}
save(OUT/'word_roi_manifest.json',result)
# First three cases, fixed selection order, at native crop scale (no resizing).
sheet=Image.new('RGB',(1450,800),(236,240,242));draw=ImageDraw.Draw(sheet);head=ImageFont.truetype(str(FONT),19);small=ImageFont.truetype(str(FONT),16)
draw.text((15,10),'Final oracle-word control | first3 selectedcases | fixed8px source margin',font=head,fill='black')
columns=[('word_source_path','Source'),('word_native_mesh_path','Native mesh'),('word_upsampled_mesh_path','Upsampled mesh'),('word_high_mesh_path','Fresh high mesh')]
for i,r in enumerate(records[:3]):
 y=70+i*235;draw.text((15,y),r['family']+' | latent city: '+r['expected']+' | crop '+str(r['crop_size']),font=head,fill='black')
 for j,(key,title) in enumerate(columns):
  x=15+j*355;draw.text((x,y+42),title,font=small,fill='black')
  image=Image.open(OUT/r[key]).convert('RGB');sheet.paste(image,(x,y+72))
sheet.save(OUT/'word_roi_comparison.png')
print(json.dumps({'status':'PASS','records':30,'images':120,'manifest':str(OUT/'word_roi_manifest.json'),
 'manifest_sha256':sha(OUT/'word_roi_manifest.json'),'fixed_margin':MARGIN,'clipped_cases':sum(r['bbox_was_clipped'] for r in records),'ocr_calls':0,'new_renders':0,'resizes':0},ensure_ascii=False))
