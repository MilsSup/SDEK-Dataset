"""Free, deterministic 3-D logistics dataset construction; no generative API.

Renderer: textured planar polygon rasterisation with a pinhole camera. This is
geometric 3-D, not a physically based/photo-realistic renderer. See README.
"""
from pathlib import Path
import argparse, hashlib, json, math, shutil, sys, time
from collections import Counter
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance, ImageChops
import numpy as np
from reportlab.graphics.barcode.code128 import Code128

VERSION = 'hybrid-logistics-0.3'
SIZE = (768, 640)
TEX_SIZE = (1024, 768)
ROOT = Path(__file__).resolve().parents[2]
LOCAL_DEPS = Path(__file__).resolve().parent / 'deps'
if LOCAL_DEPS.exists(): sys.path.insert(0, str(LOCAL_DEPS))
try:
    import zxingcpp
except ImportError:
    zxingcpp = None

CITIES = ['ОМСК', 'ТОМСК', 'КАЗАНЬ', 'ПЕРМЬ', 'САМАРА', 'БАРНАУЛ']
STATES = ['match', 'mismatch', 'covered']
DECISIONS = {'match': 'совпадает', 'mismatch': 'не совпадает', 'covered': 'недостаточно данных'}
FONT_CANDIDATES = {
    'train': ['C:/Windows/Fonts/arial.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'],
    'validation': ['C:/Windows/Fonts/tahoma.ttf', '/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf'],
    'test': ['C:/Windows/Fonts/calibri.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'],
}

def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def seed_for(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16)

def norm(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)

def font(split, n):
    for p in FONT_CANDIDATES[split]:
        if Path(p).exists(): return ImageFont.truetype(p, n)
    raise FileNotFoundError('A Cyrillic TrueType font is required; edit FONT_CANDIDATES.')

def homography(src, dst):
    a, b = [], []
    for (x,y), (u,v) in zip(src, dst):
        a.extend([[x,y,1,0,0,0,-u*x,-u*y], [0,0,0,x,y,1,-v*x,-v*y]])
        b.extend([u,v])
    return np.append(np.linalg.solve(np.asarray(a), np.asarray(b)), 1).reshape(3,3)

def transform_points(points, h):
    a = np.column_stack([points, np.ones(len(points))]) @ h.T
    return a[:,:2] / a[:,2,None]

def warp(texture, quad):
    h = homography([(0,0),(texture.width,0),(texture.width,texture.height),(0,texture.height)], quad)
    inv = np.linalg.inv(h)
    inv /= inv[2,2]
    return texture.convert('RGBA').transform(SIZE, Image.Transform.PERSPECTIVE,
        tuple(inv.ravel()[:8]), Image.Resampling.BICUBIC), h

def barcode(value, width=630, height=94):
    code = Code128(value)
    code.validate(); code.encode(); pattern = code.decompose()
    if code.validated != value: raise ValueError('Barcode validation failed')
    modules = sum(ord(c.lower())-96 for c in pattern)
    module = max(1, (width-40)//modules)
    im = Image.new('RGB', (module*(modules+20), height), 'white')
    d = ImageDraw.Draw(im)
    x = module*10
    for c in pattern:
        w = module*(ord(c.lower())-96)
        if c.isupper(): d.rectangle((x, 0, x+w-1, height-1), fill='black')
        x += w
    decoded = None
    if zxingcpp is not None:
        found = zxingcpp.read_barcodes(im)
        decoded = found[0].text if found else None
        if decoded != value: raise AssertionError(f'Independent Code128 check: {decoded} != {value}')
    return im, decoded

def procedural_cardboard(kind, seed):
    r = np.random.default_rng(seed)
    w,h = TEX_SIZE
    y,x = np.mgrid[:h,:w]
    noise = r.normal(0,3,(h,w))
    if kind == 'validation':
        lines = np.sin(x*.82)*1.4 + np.sin(y*.035)*3
        base = np.array([174,135,87])
    else:
        lines = np.sin(y*.91)*1.7 + np.sin(x*.025)*2.5
        base = np.array([180,145,104])
    a = np.clip(base[None,None,:]+(noise+lines)[:,:,None],0,255).astype(np.uint8)
    im = Image.fromarray(a)
    d = ImageDraw.Draw(im)
    for i in range(65):
        u,v = int(r.integers(w)),int(r.integers(h))
        d.line((u,v,u+int(r.integers(2,26)),v+int(r.integers(-3,4))), fill=(137,111,81),width=1)
    return im

def background(kind, seed):
    r = np.random.default_rng(seed)
    w,h = SIZE
    y,x = np.mgrid[:h,:w]
    center = np.array({'train': [129,134,134], 'validation':[114,101,86], 'test':[90,105,117]}[kind])
    grain = r.normal(0,2.1,(h,w))
    grain += (y/h)*13
    if kind == 'validation': grain += np.sin(x*.07)*5
    if kind == 'test': grain += np.sin(x*.7)*np.sin(y*.7)*1.8
    a = np.clip(center[None,None,:]+grain[:,:,None],0,255).astype(np.uint8)
    return Image.fromarray(a)

def prepare_assets(out, asset_root):
    a = out/'assets'; a.mkdir(exist_ok=True)
    asset_root=asset_root/'ambientcg_cardboard001' if (asset_root/'ambientcg_cardboard001').exists() else asset_root
    source = asset_root/'Cardboard001_1K-JPG_Color.jpg'
    if not source.exists():
        raise FileNotFoundError('CC0 Cardboard001 color texture missing; see README asset instructions.')
    for suffix in ['Color','Roughness','NormalGL']:
        p = asset_root/f'Cardboard001_1K-JPG_{suffix}.jpg'
        if p.exists() and p.resolve()!=(a/p.name).resolve(): shutil.copy2(p,a/p.name)
    paths = {'train': a/'Cardboard001_1K-JPG_Color.jpg'}
    for group in ['validation','test']:
        p = a/f'own_cardboard_{group}.png'; procedural_cardboard(group,seed_for(group)).save(p); paths[group]=p
    return paths

def create_label(split, scene, state, out):
    w,h = 720,470
    rnd = np.random.default_rng(seed_for(scene['scene_id']+'paper'))
    y,x = np.mgrid[:h,:w]
    # Shared paper relief and light variation; no generated personal data.
    tone = 246 + rnd.normal(0,.6,(h,w)) - 3*np.sin(x*.013+y*.018)**2
    tone += 2*np.exp(-((x-390)/90)**2)
    paper = np.clip(np.repeat(tone[:,:,None],3,axis=2),0,255).astype(np.uint8)
    im = Image.fromarray(paper)
    d = ImageDraw.Draw(im)
    d.rectangle((1,1,w-2,h-2), outline=(100,100,100), width=2)
    d.text((20,12),'УЧЕБНОЕ ОТПРАВЛЕНИЕ',font=font(split,23),fill=(65,65,65))
    d.text((20,48),f"Номер: {scene['shipment_id']}",font=font(split,27),fill='black')
    d.line((16,91,w-16,91),fill=(110,110,110),width=1)
    d.text((22,104),'Направление:',font=font(split,28),fill='black')
    field = [18,145,w-18,220]
    city = scene['other_city'] if state=='mismatch' else scene['manifest_city']
    d.rectangle(tuple(field),fill=(247,247,245),outline=(140,140,140),width=1)
    d.text((30,153),city,font=font(split,48),fill=(15,15,15))
    d.text((22,237),'Тип: коробка     Мест: 1',font=font(split,25),fill='black')
    d.text((22,275),'Без персональных данных',font=font(split,22),fill=(55,55,55))
    code, decoded = barcode(scene['shipment_id'])
    code.thumbnail((w-55,90))
    im.paste(code,((w-code.width)//2,321))
    d.text((22,427),'МАКЕТ ДЛЯ ИССЛЕДОВАНИЯ',font=font(split,19),fill=(80,80,80))
    if state=='covered':
        # Fully opaque cover, not a heuristic about partially readable text.
        d.rectangle(tuple(field),fill=(52,56,58))
        d.line((field[0]+10,field[1]+10,field[2]-10,field[1]+10),fill=(74,78,80),width=1)
        allowed={(52,56,58),(74,78,80)}
        pixels=set(im.crop((field[0],field[1],field[2]+1,field[3]+1)).getdata())
        assert pixels<=allowed, 'Opaque cover still contains printed content'
    path=out/'labels'/f"{scene['scene_id']}_{state}.png"
    im.save(path)
    return im, field, code, decoded, city, path

def make_scene(template, number, epoch):
    split='train' if template<8 else ('validation' if template<10 else 'test')
    sid = f'{split}_t{template:02d}_s{number:02d}' + (f'_e{epoch:03d}' if split=='train' else '_frozen_v1')
    rng=np.random.default_rng(seed_for(sid))
    # World units are decimetres: physical paper dimensions are sampled
    # independently, then checked against the exterior face, never stretched
    # to a fixed percentage of every box. These are study sizes, not CDEK norms.
    w,d,h=[float(rng.uniform(a,b)) for a,b in [(2.5,5.2),(1.8,3.8),(1.3,3.0)]]
    surface=['top','front','right'][(template+number)%3]
    normal={'top':[0,0,1],'front':[0,-1,0],'right':[1,0,0]}[surface]
    face_u={'top':[1,0,0],'front':[1,0,0],'right':[0,1,0]}[surface]
    face_v={'top':[0,-1,0],'front':[0,0,-1],'right':[0,0,-1]}[surface]
    face_origin={'top':[-w/2,d/2,h],'front':[-w/2,-d/2,h],'right':[w/2,-d/2,h]}[surface]
    fw,fh={'top':(w,d),'front':(w,h),'right':(d,h)}[surface]
    widths=[60.,85.,100.,150.]
    paper_width=float(rng.choice(widths));paper_height=paper_width*470/720
    rotation=90 if bool(rng.integers(2)) else 0
    def occupancy(pw,ph):
        return (ph/100,pw/100) if rotation==90 else (pw/100,ph/100)
    ow,oh=occupancy(paper_width,paper_height)
    # Keep at least 8 mm of clear exterior margin. A physical fit check may
    # reject a sampled paper size; it never rescales its aspect ratio.
    while ow>fw-.16 or oh>fh-.16 or (ow*oh)/(fw*fh)>.30:
        allowed=[a for a in widths if a<paper_width]
        if not allowed:rotation=0;ow,oh=paper_width/100,paper_height/100;break
        paper_width=max(allowed);paper_height=paper_width*470/720;ow,oh=occupancy(paper_width,paper_height)
    off_u=float(rng.uniform(.08,fw-ow-.08));off_v=float(rng.uniform(.08,fh-oh-.08))
    fu=np.asarray(face_u);fv=np.asarray(face_v);origin=np.asarray(face_origin)+off_u*fu+off_v*fv
    if rotation==90:
        origin=origin+ow*fu;u_axis=fv;v_axis=-fu
    else:u_axis=fu;v_axis=fv
    geometry={'surface':surface,'size_mm':[paper_width,paper_height],
        'origin_world':origin.tolist(),'u_axis_world':u_axis.tolist(),'v_axis_world':v_axis.tolist(),
        'normal_world':normal,'rotation_on_face_degrees':rotation,
        'face_size_mm':[fw*100,fh*100],'face_coverage_fraction':round((ow*oh)/(fw*fh),6),
        'minimum_edge_margin_mm':8,'unit_world_to_mm':100,
        'size_policy':'Independent illustrative paper sizes; aspect ratio 720/470 is preserved; not an official carrier standard.'}
    camera_angle=float(rng.uniform(-150,150) if surface=='top' else rng.uniform(-125,-55) if surface=='front' else rng.uniform(-35,35))
    scale=max(w,d,h)/3.2
    camera_radius=float(rng.uniform(5.1,5.8) if surface=='top' else rng.uniform(6.3,7.0))*scale
    camera_height=float(rng.uniform(4.4,5.8))*scale if surface=='top' else h*.47+float(rng.uniform(2.0,3.0))*scale
    camera=[camera_radius*math.cos(math.radians(camera_angle)),camera_radius*math.sin(math.radians(camera_angle)),camera_height]
    focal=float(rng.uniform(1050,1160))
    # Frame the entire closed box with a margin; paper size never controls zoom.
    center=np.array([0,0,h*.47]);camera=np.asarray(camera)
    vertices=np.array([[x,y,z] for x in [-w/2,w/2] for y in [-d/2,d/2] for z in [0,h]])
    for _ in range(12):
        fwd=norm(center-camera);right=norm(np.cross(fwd,[0,0,1]));up=np.cross(right,fwd)
        local=vertices-camera;depth=local@fwd
        extents=np.column_stack([focal*(local@right)/depth,focal*(local@up)/depth])
        ratio=float(np.max(np.abs(extents)/np.array([SIZE[0]*.44,SIZE[1]*.44])))
        if ratio<=1:break
        camera=center+(camera-center)*(ratio*1.02)
    assert ratio<=1 and np.all(depth>0), 'Camera failed to frame the complete box'
    camera=camera.tolist()
    idx=int(rng.integers(len(CITIES)))
    return {'scene_id':sid,'template_id':template,'split':split,'epoch':epoch if split=='train' else None,
        'seed':seed_for(sid),'dimensions':[w,d,h],'box_size_mm':[w*100,d*100,h*100],
        'label_geometry':geometry,'label_surface':surface,'label_size_mm':[paper_width,paper_height],
        'camera':camera,'focal_px':focal,'camera_framing':'Complete box; >=6 percent viewport margin; independent of label size.',
        'manifest_city':CITIES[idx],'other_city':CITIES[(idx+1)%len(CITIES)],
        'shipment_id':f'LG{template:02d}{number:02d}{(seed_for(sid)%100000):05d}',
        'label_uv':[off_u/fw,off_v/fh,ow/fw,oh/fh] if surface=='top' else None,
        'light_direction':norm([-2,-3,7]).tolist(), 'light_intensity':float(rng.uniform(.82,1.02)),
        'texture_source':split,'background_source':f'own_procedural_{split}',
        'render_version':VERSION,'real_photo':False,'synthetic':True}

def render_fast(scene, label, field, card, state):
    w,d,h=scene['dimensions']; C=np.asarray(scene['camera'])
    center=np.array([0,0,h*.47]); fwd=norm(center-C); right=norm(np.cross(fwd,[0,0,1])); up=np.cross(right,fwd)
    def project(points):
        p=np.asarray(points)-C
        z=p@fwd
        xy=np.column_stack([SIZE[0]/2+scene['focal_px']*(p@right)/z, SIZE[1]/2-scene['focal_px']*(p@up)/z])
        return xy,z
    faces=[
        # Source image Y points down; world Y must therefore decrease. Keeping
        # both axes increasing would reflect every printed character.
        ('top',[[-w/2,d/2,h],[w/2,d/2,h],[w/2,-d/2,h],[-w/2,-d/2,h]],[0,0,1]),
        ('front',[[-w/2,-d/2,h],[w/2,-d/2,h],[w/2,-d/2,0],[-w/2,-d/2,0]],[0,-1,0]),
        ('back',[[w/2,d/2,h],[-w/2,d/2,h],[-w/2,d/2,0],[w/2,d/2,0]],[0,1,0]),
        ('left',[[-w/2,d/2,h],[-w/2,-d/2,h],[-w/2,-d/2,0],[-w/2,d/2,0]],[-1,0,0]),
        ('right',[[w/2,-d/2,h],[w/2,d/2,h],[w/2,d/2,0],[w/2,-d/2,0]],[1,0,0]),
    ]
    top=card.resize(TEX_SIZE).copy()
    td=ImageDraw.Draw(top)
    # Centre seam and translucent packing-tape strip, shared by all variants.
    seam=int(TEX_SIZE[0]*.51)
    td.line((seam,0,seam,TEX_SIZE[1]),fill=(76,58,34),width=4)
    tape=Image.new('RGBA',TEX_SIZE,(0,0,0,0)); tt=ImageDraw.Draw(tape)
    tt.rectangle((seam-47,0,seam+47,TEX_SIZE[1]),fill=(239,213,161,62))
    tt.line((seam+43,0,seam+43,TEX_SIZE[1]),fill=(255,246,218,100),width=3)
    top=Image.alpha_composite(top.convert('RGBA'),tape).convert('RGB')
    geometry=scene['label_geometry']; paper_w,paper_h=np.asarray(geometry['size_mm'])/100
    origin=np.asarray(geometry['origin_world'])+np.asarray(geometry['normal_world'])*.0001
    paper_u=np.asarray(geometry['u_axis_world']);paper_v=np.asarray(geometry['v_axis_world'])
    assert np.allclose(np.cross(paper_v,paper_u),geometry['normal_world']), 'Printed paper is reflected or faces inside'
    def paper_point(u,v):return origin+u*paper_w*paper_u+v*paper_h*paper_v
    label_world=[paper_point(u,v) for u,v in [(0,0),(1,0),(1,1),(0,1)]]
    label_quad,_=project(label_world)
    field_uv=[(field[0]/label.width,field[1]/label.height),(field[2]/label.width,field[1]/label.height),
              (field[2]/label.width,field[3]/label.height),(field[0]/label.width,field[3]/label.height)]
    target_quad,_=project([paper_point(u,v) for u,v in field_uv])
    background_im=background(scene['split'],scene['seed'])
    # Soft contact shadow on the floor; explanatory 3-D geometry, not ray tracing.
    shadow_points=[]
    light=norm(scene['light_direction'])
    for vx in [-w/2,w/2]:
        for vy in [-d/2,d/2]:
            for vz in [0,h]:
                p=np.array([vx,vy,vz])-light*(vz/light[2])
                q,_=project([p]); shadow_points.append(tuple(q[0]))
    # Ordering via angles gives a usable projected shadow footprint.
    pts=np.asarray(shadow_points); center2=pts.mean(axis=0)
    pts=pts[np.argsort(np.arctan2(pts[:,1]-center2[1],pts[:,0]-center2[0]))]
    shadow=Image.new('RGBA',SIZE,(0,0,0,0)); sd=ImageDraw.Draw(shadow)
    sd.polygon([tuple(p) for p in pts],fill=(0,0,0,110)); shadow=shadow.filter(ImageFilter.GaussianBlur(14))
    image=Image.alpha_composite(background_im.convert('RGBA'),shadow)
    depth_order=[]
    for name,points,normal in faces:
        normal=np.asarray(normal); fc=np.asarray(points).mean(axis=0)
        if np.dot(normal,C-fc)<=0: continue
        q,z=project(points)
        depth_order.append((float(z.mean()),name,q,normal))
    paper_drawn=False
    for _,name,q,n in sorted(depth_order,reverse=True,key=lambda f:f[0]):
        material=top if name=='top' else card.resize((1024,512))
        illumination=(.43+.55*max(float(np.dot(n,light)),0))*scene['light_intensity']
        material=ImageEnhance.Brightness(material).enhance(illumination)
        layer,H=warp(material,q)
        image=Image.alpha_composite(image,layer)
        if name==geometry['surface']:
            # The same outward-facing plane and exact physical paper corners
            # drive the RGB overlay and field evidence coordinates.
            paper_layer,_=warp(ImageEnhance.Brightness(label).enhance(illumination),label_quad)
            image=Image.alpha_composite(image,paper_layer);paper_drawn=True
    if not paper_drawn: raise RuntimeError('Selected exterior label face is not visible')
    target_mask=Image.new('L',SIZE,0); md=ImageDraw.Draw(target_mask)
    md.polygon([tuple(p) for p in target_quad],fill=255)
    visible_mask=target_mask.copy() if state!='covered' else Image.new('L',SIZE,0)
    return image.convert('RGB'),target_quad,label_quad,target_mask,visible_mask

def generate(args):
    out=args.out.resolve()
    old_manifest=out/'manifest.json'
    if old_manifest.exists():
        old=json.loads(old_manifest.read_text(encoding='utf-8'))
        old_cfg=old.get('configuration',{})
        if old_cfg.get('epoch')!=args.epoch or old_cfg.get('scenes_per_template')!=args.scenes_per_template:
            raise ValueError('Use a new --out folder for a different epoch/configuration; existing data are never automatically deleted.')
    for sub in ['images','labels','masks','scenes','assets']: (out/sub).mkdir(parents=True,exist_ok=True)
    tex_paths=prepare_assets(out,args.assets)
    tex={k:Image.open(p).convert('RGB') for k,p in tex_paths.items()}
    records=[]; audits=[]; scenes=[]; times=[]; baseline_times=[]
    start=time.perf_counter()
    templates=range(12) if args.templates is None else range(args.templates)
    for t in templates:
        for n in range(args.scenes_per_template):
            scene=make_scene(t,n,args.epoch); scene_images={}; field=None
            scene['cardboard_asset']=str(tex_paths[scene['split']].relative_to(out)).replace('\\','/')
            dump(out/'scenes'/f"{scene['scene_id']}.json",scene); scenes.append(scene)
            for state in STATES:
                label,field,code,decoded,city,label_path=create_label(scene['split'],scene,state,out)
                tm=time.perf_counter(); im,q,lq,mask,visible=render_fast(scene,label,field,tex[scene['split']],state); times.append(time.perf_counter()-tm)
                uid=hashlib.sha256((scene['scene_id']+state).encode()).hexdigest()[:20]
                imgpath=out/'images'/f'{uid}.png'; maskpath=out/'masks'/f'{uid}_field.png'; vispath=out/'masks'/f'{uid}_visible.png'
                im.save(imgpath); mask.save(maskpath); visible.save(vispath); scene_images[state]=im
                photo_codes=zxingcpp.read_barcodes(im) if zxingcpp is not None else []
                photo_decoded=[v.text for v in photo_codes]
                # Comparison is deliberately identical output size and writes PNG.
                tb=time.perf_counter(); flat=Image.new('RGB',SIZE,(185,149,105)); flat.paste(label.resize((560,365)),(104,135)); baseline_times.append(time.perf_counter()-tb)
                questions=[
                    ('compare_destination','Совпадает ли направление на этикетке с направлением в реестре?',DECISIONS[state]),
                    ('read_destination','Какое направление напечатано на этикетке? Если поле полностью закрыто, ответь: недостаточно данных.',city if state!='covered' else 'недостаточно данных')]
                for task,question,answer in questions:
                    inputs={'image':f'images/{uid}.png'}
                    if task=='compare_destination': inputs['manifest_destination']=scene['manifest_city']
                    records.append({'id':uid+'_'+task,'instruction':question,'inputs':inputs,
                        'outputs':{'answer':answer,'evidence_polygon':q.round(3).tolist() if state!='covered' else None},
                        'meta':{'image_id':uid,'task':task,'scene_id':scene['scene_id'],'template_id':t,'split':scene['split'],
                            'epoch':scene['epoch'],'source_texture':scene['cardboard_asset'],'label_image':str(label_path.relative_to(out)).replace('\\','/'),
                            'target_polygon':q.round(3).tolist(),'label_polygon':lq.round(3).tolist(),'full_field_mask':str(maskpath.relative_to(out)).replace('\\','/'),
                            'visible_field_mask':str(vispath.relative_to(out)).replace('\\','/'),'target_visibility_fraction':0.0 if state=='covered' else 1.0,
                            'answerability_policy':'fully opaque cover only; no inference of partial/blurred legibility',
                            'legibility_review_status':'not_reviewed','box_size_mm':scene['box_size_mm'],
                            'label_geometry':scene['label_geometry'],'label_surface':scene['label_surface'],'label_size_mm':scene['label_size_mm'],
                            'state':state,'world_destination':city,'shipment_id':scene['shipment_id'],'barcode_original_decoded':decoded,
                            'barcode_photo_decoded':photo_decoded,'barcode_photo_matches_source':scene['shipment_id'] in photo_decoded,
                            'image_sha256':sha(imgpath),'synthetic':True,'renderer':'pinhole-planar-texture-3d',
                            'photo_realism_validated':False,'seed':scene['seed'],'version':VERSION}})
            diff=ImageChops.difference(scene_images['match'],scene_images['mismatch'])
            target_mask_arr=np.asarray(mask)>0
            expanded=np.asarray(mask.filter(ImageFilter.MaxFilter(9)))>0
            changed=np.asarray(diff).max(axis=2)>0
            outside=int(np.logical_and(changed,~expanded).sum())
            assert changed.any()
            assert outside==0, f'Counterfactual change escaped target: {outside}'
            audits.append({'scene_id':scene['scene_id'],'changed_pixels':int(changed.sum()),'changed_pixels_outside_target_plus_4px':outside,
                'unreadable_state_is_fully_covered':True,'barcode_source_checked':decoded==scene['shipment_id'] if decoded is not None else None})
    elapsed=time.perf_counter()-start
    for split in ['train','validation','test']:
        subset=[r for r in records if r['meta']['split']==split]
        (out/f'{split}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in subset),encoding='utf-8')
    (out/'test_inputs_only.jsonl').write_text(''.join(json.dumps({k:r[k] for k in ['id','instruction','inputs']},ensure_ascii=False)+'\n' for r in records if r['meta']['split']=='test'),encoding='utf-8')
    overlaps={}
    for field in ['scene_id','template_id','source_texture','image_sha256']:
        groups={s:{r['meta'][field] for r in records if r['meta']['split']==s} for s in ['train','validation','test']}
        overlaps[field]=sum(len(groups[a]&groups[b]) for a,b in [('train','validation'),('train','test'),('validation','test')])
        assert overlaps[field]==0
    pngs=sorted((out/'images').glob('*.png'))
    stats={'dataset_version':VERSION,'epoch':args.epoch,'base_scenes':len(scenes),'images':len(pngs),'instruction_records':len(records),
        'image_resolution':list(SIZE),'scene_splits':dict(Counter(s['split'] for s in scenes)),
        'state_counts':dict(Counter(r['meta']['state'] for r in records if r['meta']['task']=='compare_destination')),
        'label_surfaces':dict(Counter(s['label_surface'] for s in scenes)),
        'label_width_mm_counts':dict(Counter(s['label_size_mm'][0] for s in scenes)),
        'label_face_coverage_fraction_min_median_max':[round(float(f([s['label_geometry']['face_coverage_fraction'] for s in scenes])),6) for f in [np.min,np.median,np.max]],
        'label_placement_policy':'Closed cuboid exterior top/front/right only; independent physical paper sizes; source aspect preserved; >=8 mm edge margins.',
        'cross_split_overlaps':overlaps,'counterfactual_pixel_audits_passed':len(audits),
        'code128_original_independent_decode_checks':sum(a['barcode_source_checked'] is True for a in audits),
        'code128_rendered_decoded_images':sum(r['meta']['barcode_photo_matches_source'] for r in records if r['meta']['task']=='compare_destination'),
        'code128_rendered_decode_failures_are_not_filtered':True,'generation_seconds_including_file_writes':round(elapsed,3),
        'fast_3d_render_seconds_total_excluding_encoding':round(sum(times),3),
        'fast_3d_render_seconds_per_image_median':round(float(np.median(times)),4),
        'flat_paste_seconds_per_image_median_excluding_encoding':round(float(np.median(baseline_times)),4),
        'trained_models':0,'real_photos_in_released_dataset':0,'real_photo_transfer_tested':False,
        'photo_realism_validated':False,'api_calls':0,'api_spend_usd':0,
        'interpretation':'Engineering construction checks only, not OCR/VLM quality or company savings.'}
    dump(out/'metrics.json',stats); dump(out/'construction_audits.json',audits)
    # Contact sheet: rows are complete matched triples, not model predictions.
    selected=[next(s for s in scenes if s['template_id']==t) for t in [0,3,8,10] if any(s['template_id']==t for s in scenes)]
    sheet=Image.new('RGB',(1152,len(selected)*356+60),'white'); sd=ImageDraw.Draw(sheet)
    sd.text((12,10),'Синтетический 3D-набор: совпадение / расхождение / поле закрыто',font=font('train',23),fill='black')
    for row,scene in enumerate(selected):
        for col,state in enumerate(STATES):
            uid=hashlib.sha256((scene['scene_id']+state).encode()).hexdigest()[:20]
            shot=Image.open(out/'images'/f'{uid}.png'); shot.thumbnail((384,320))
            sheet.paste(shot,(col*384,50+row*356))
            sd.text((col*384+7,50+row*356+321),f"{scene['split']}: {DECISIONS[state]}",font=font('train',17),fill='black')
    sheet.save(out/'contact_sheet.jpg',quality=92)
    shutil.copy2(__file__,out/'generate.py')
    dump(out/'manifest.json',{'version':VERSION,'seed_policy':'sha256(scene group); --epoch changes train only; heldout groups frozen_v1',
        'scope':'Files present at generation completion; subsequent PBR/augmentation/release documentation have separate manifests.',
        'generator_sha256':sha(__file__),'configuration':{'epoch':args.epoch,'scenes_per_template':args.scenes_per_template,'resolution':SIZE,'template_count':len(templates)},
        'source_assets':[{'file':str(p.relative_to(out)).replace('\\','/'),'sha256':sha(p),'license':'CC0-1.0' if k=='train' else 'own procedural work','role':k} for k,p in tex_paths.items()],
        'files':[{'path':str(p.relative_to(out)).replace('\\','/'),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']})
    print(json.dumps(stats,ensure_ascii=False,indent=2))
    return stats

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    bundled=Path(__file__).resolve().parent/'assets'
    p.add_argument('--assets',type=Path,default=bundled if bundled.exists() else ROOT/'work/dataset_research/free_assets')
    p.add_argument('--epoch',type=int,default=0)
    p.add_argument('--scenes-per-template',type=int,default=3)
    p.add_argument('--templates',type=int,default=None)
    args=p.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    generate(args)
