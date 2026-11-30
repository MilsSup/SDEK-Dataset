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
import damage_geometry as damage

VERSION = 'hybrid-logistics-0.4'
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

def make_scene_base(template, number, epoch):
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

def make_scene(template, number, epoch):
    scene=make_scene_base(template,number,epoch)
    profile=damage.PROFILE_NAMES[(number+template*5)%len(damage.PROFILE_NAMES)]
    level=((number//len(damage.PROFILE_NAMES)+template)%3+1)/3
    scene['damage']=damage.make_damage(scene,profile=profile,severity=level)
    scene['damage_profile']=profile
    scene['damage_severity']=level
    scene['damage_simulation_status']='Procedural appearance/deformation study, not a mechanical damage simulator or real defect annotation.'
    return scene


def triangle_draw(rgb,zbuffer,vertices,uv,triangles,texture,project,light,normal_hint=None,field=None,field_mask=None,shade=True,depth_tolerance=1e-6,decal=None):
    """Perspective-correct textured triangles; annotations use identical pixels."""
    xy,depth=project(vertices)
    tex=np.asarray(texture.convert('RGB'),dtype=np.uint8)
    th,tw=tex.shape[:2]
    for tri in triangles:
        tri=np.asarray(tri,dtype=int);v=vertices[tri];q=xy[tri];z=depth[tri]
        if np.any(z<=0):continue
        normal=np.cross(v[1]-v[0],v[2]-v[0])
        length=np.linalg.norm(normal)
        if length<1e-12:continue
        normal/=length
        if normal_hint is not None and np.dot(normal,normal_hint)<0:normal=-normal
        if normal_hint is not None and np.dot(normal,project.camera-v.mean(axis=0))<=0:continue
        x0=max(0,int(np.floor(q[:,0].min())));x1=min(SIZE[0]-1,int(np.ceil(q[:,0].max())))
        y0=max(0,int(np.floor(q[:,1].min())));y1=min(SIZE[1]-1,int(np.ceil(q[:,1].max())))
        if x1<x0 or y1<y0:continue
        ax,ay=q[0];bx,by=q[1];cx,cy=q[2]
        denominator=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
        if abs(denominator)<1e-10:continue
        py,px=np.mgrid[y0:y1+1,x0:x1+1];px=px+.5;py=py+.5
        a=((by-cy)*(px-cx)+(cx-bx)*(py-cy))/denominator
        b=((cy-ay)*(px-cx)+(ax-cx)*(py-cy))/denominator;c=1-a-b
        inside=(a>=-1e-7)&(b>=-1e-7)&(c>=-1e-7)
        if not inside.any():continue
        invz=a/z[0]+b/z[1]+c/z[2]
        safe=np.maximum(invz,1e-12);zz=1/safe
        subz=zbuffer[y0:y1+1,x0:x1+1]
        valid=inside&(zz<=subz+depth_tolerance)
        if not valid.any():continue
        tu=(a*uv[tri[0],0]/z[0]+b*uv[tri[1],0]/z[1]+c*uv[tri[2],0]/z[2])/safe
        tv=(a*uv[tri[0],1]/z[0]+b*uv[tri[1],1]/z[1]+c*uv[tri[2],1]/z[2])/safe
        sx=np.clip(tu*(tw-1),0,tw-1);sy=np.clip(tv*(th-1),0,th-1)
        ix=sx.astype(np.int32);iy=sy.astype(np.int32)
        ix1=np.minimum(ix+1,tw-1);iy1=np.minimum(iy+1,th-1)
        fx=(sx-ix)[...,None];fy=(sy-iy)[...,None]
        sampled=(tex[iy,ix]*(1-fx)*(1-fy)+tex[iy,ix1]*fx*(1-fy)+tex[iy1,ix]*(1-fx)*fy+tex[iy1,ix1]*fx*fy)
        field_u,field_v=tu,tv
        if decal is not None:
            label_tex,coeff=decal;lh,lw=label_tex.shape[:2]
            lu=coeff[0,0]+coeff[0,1]*tu+coeff[0,2]*tv
            lv=coeff[1,0]+coeff[1,1]*tu+coeff[1,2]*tv
            in_paper=(lu>=0)&(lu<=1)&(lv>=0)&(lv<=1)
            sx=np.clip(lu*(lw-1),0,lw-1);sy=np.clip(lv*(lh-1),0,lh-1)
            ix=sx.astype(np.int32);iy=sy.astype(np.int32);ix1=np.minimum(ix+1,lw-1);iy1=np.minimum(iy+1,lh-1)
            fx=(sx-ix)[...,None];fy=(sy-iy)[...,None]
            paper=(label_tex[iy,ix]*(1-fx)*(1-fy)+label_tex[iy,ix1]*fx*(1-fy)+label_tex[iy1,ix]*(1-fx)*fy+label_tex[iy1,ix1]*fx*fy)
            sampled[in_paper]=paper[in_paper]
            field_u,field_v=lu,lv
        illumination=.43+.55*max(float(np.dot(normal,light)),0) if shade else 1
        sampled=np.clip(sampled*illumination,0,255).astype(np.uint8)
        rgb[y0:y1+1,x0:x1+1][valid]=sampled[valid]
        subz[valid]=zz[valid]
        if field_mask is not None:
            selected=(field_u>=field[0]/720)&(field_u<=(field[2]+1)/720)&(field_v>=field[1]/470)&(field_v<=(field[3]+1)/470)
            field_mask[y0:y1+1,x0:x1+1][valid]=selected[valid]


def prepare_render(scene,card):
    w,d,h=scene['dimensions'];camera=np.asarray(scene['camera'],dtype=float);center=np.array([0,0,h*.47])
    faces=['top','front','back','left','right','bottom']
    hints={'top':[0,0,1],'front':[0,-1,0],'back':[0,1,0],'left':[-1,0,0],'right':[1,0,0],'bottom':[0,0,-1]}
    meshes={face:damage.face_grid(scene,face,resolution=12) for face in faces}
    vertices_all=np.concatenate([x[0] for x in meshes.values()])
    # Fit the damaged silhouette; label physical size never controls framing.
    for _ in range(12):
        fwd=norm(center-camera);right=norm(np.cross(fwd,[0,0,1]));up=np.cross(right,fwd)
        local=vertices_all-camera;depth=local@fwd
        ext=np.column_stack([scene['focal_px']*(local@right)/depth,scene['focal_px']*(local@up)/depth])
        ratio=float(np.max(np.abs(ext)/np.array([SIZE[0]*.46,SIZE[1]*.46])))
        if ratio<=1:break
        camera=center+(camera-center)*(ratio*1.02)
    def project(points):
        relative=np.asarray(points)-camera;z=relative@fwd
        return np.column_stack([SIZE[0]/2+scene['focal_px']*(relative@right)/z,SIZE[1]/2-scene['focal_px']*(relative@up)/z]),z
    project.camera=camera
    scene['camera']=camera.tolist()
    base=background(scene['split'],scene['seed']).convert('RGBA')
    light=norm(scene['light_direction'])
    shadow=Image.new('RGBA',SIZE,(0,0,0,0));sd=ImageDraw.Draw(shadow)
    floor=vertices_all-light[None,:]*(vertices_all[:,2,None]/light[2]);q,_=project(floor)
    try:
        # A convex hull in image space is sufficient for the soft floor shadow.
        pts=sorted(set(map(tuple,q.round(3))));lower=[];upper=[]
        cross=lambda o,a,b:(a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
        for p in pts:
            while len(lower)>=2 and cross(lower[-2],lower[-1],p)<=0:lower.pop()
            lower.append(p)
        for p in reversed(pts):
            while len(upper)>=2 and cross(upper[-2],upper[-1],p)<=0:upper.pop()
            upper.append(p)
        sd.polygon(lower[:-1]+upper[:-1],fill=(0,0,0,105))
    except ValueError:pass
    base=Image.alpha_composite(base,shadow.filter(ImageFilter.GaussianBlur(13)))
    rgb=np.asarray(base.convert('RGB')).copy();zbuf=np.full((SIZE[1],SIZE[0]),np.inf)
    for face in faces:
        vertices,uv,triangles=meshes[face]
        texture=Image.open(scene['_dataset_root']/scene['damage_face_textures'][face]).convert('RGB')
        triangle_draw(rgb,zbuf,np.asarray(vertices),np.asarray(uv),triangles,texture,project,light*scene['light_intensity'],normal_hint=np.asarray(hints[face]))
    face=scene['label_surface'];vertices,uv,triangles=meshes[face]
    face_points=damage.face_base_points(scene,face,np.array([[0,0],[1,0],[0,1]],float))
    g=scene['label_geometry'];origin=np.asarray(g['origin_world']);du=np.asarray(g['u_axis_world']);dv=np.asarray(g['v_axis_world'])
    pw,ph=np.asarray(g['size_mm'])/100
    coeff=np.array([[np.dot(face_points[0]-origin,du)/pw,np.dot(face_points[1]-face_points[0],du)/pw,np.dot(face_points[2]-face_points[0],du)/pw],
                    [np.dot(face_points[0]-origin,dv)/ph,np.dot(face_points[1]-face_points[0],dv)/ph,np.dot(face_points[2]-face_points[0],dv)/ph]])
    texture=Image.open(scene['_dataset_root']/scene['damage_face_textures'][face]).convert('RGB')
    return rgb,zbuf,np.asarray(vertices),np.asarray(uv),triangles,project,light,np.asarray(hints[face]),coeff,texture


def render_fast(scene,label,field,card,state):
    if '_render_cache' not in scene:scene['_render_cache']=prepare_render(scene,card)
    base,zbase,vertices,uv,triangles,project,light,hint,coeff,texture=scene['_render_cache']
    rgb=base.copy();zbuf=zbase.copy()
    # A decal is sampled directly on the SAME external face triangles as the
    # box. This deliberately avoids artificial occlusion from mismatched paper
    # and box tessellations; PBR handles physical paper relief separately.
    full=np.zeros((SIZE[1],SIZE[0]),bool);dummy=np.zeros_like(rgb);paper_z=np.full_like(zbuf,np.inf)
    decal=(np.asarray(label.convert('RGB')),coeff)
    triangle_draw(dummy,paper_z,vertices,uv,triangles,texture,project,light,normal_hint=hint,field=field,field_mask=full,shade=False,decal=decal)
    visible=np.zeros_like(full)
    triangle_draw(rgb,zbuf,vertices,uv,triangles,texture,project,light,normal_hint=hint,field=field,field_mask=visible,decal=decal)
    if state=='covered':visible[:]=False
    visible&=full
    target_uv=[(field[0]/720,field[1]/470),(field[2]/720,field[1]/470),(field[2]/720,field[3]/470),(field[0]/720,field[3]/470)]
    def mesh_point(u,v):
        # Invert the affine paper-to-face UV transform, then interpolate the
        # exact triangle on which the decal was rasterised.
        face_uv=np.linalg.solve(coeff[:,1:],np.array([u,v])-coeff[:,0])
        fu,fv=np.clip(face_uv,0,1)*12;i=min(11,int(fu));j=min(11,int(fv));a=fu-i;b=fv-j;k=j*13+i
        if b>=a:return (1-b)*vertices[k]+(b-a)*vertices[k+13]+a*vertices[k+14]
        return (1-a)*vertices[k]+b*vertices[k+14]+(a-b)*vertices[k+1]
    field_corners,_=project([mesh_point(u,v) for u,v in target_uv])
    paper_corners,_=project([mesh_point(u,v) for u,v in [(0,0),(1,0),(1,1),(0,1)]])
    return Image.fromarray(rgb),field_corners,paper_corners,Image.fromarray((full*255).astype(np.uint8)),Image.fromarray((visible*255).astype(np.uint8))


def generate(args):
    out=args.out.resolve()
    old_manifest=out/'manifest.json'
    if old_manifest.exists():
        old=json.loads(old_manifest.read_text(encoding='utf-8'))
        old_cfg=old.get('configuration',{})
        if old_cfg.get('epoch')!=args.epoch or old_cfg.get('scenes_per_template')!=args.scenes_per_template:
            raise ValueError('Use a new --out folder for a different epoch/configuration; existing data are never automatically deleted.')
    for sub in ['images','labels','masks','scenes','assets','damage_textures']: (out/sub).mkdir(parents=True,exist_ok=True)
    tex_paths=prepare_assets(out,args.assets)
    tex={k:Image.open(p).convert('RGB') for k,p in tex_paths.items()}
    records=[]; audits=[]; scenes=[]; times=[]; baseline_times=[]
    start=time.perf_counter()
    template_start=getattr(args,'template_start',0)
    template_count=12-template_start if args.templates is None else args.templates
    if not 0<=template_start<12 or template_count<1 or template_start+template_count>12:
        raise ValueError('Template range must stay inside 0..11')
    templates=range(template_start,template_start+template_count)
    for t in templates:
        for n in range(args.scenes_per_template):
            scene=make_scene(t,n,args.epoch); scene_images={}; scene_visible_counts={};field=None
            scene['cardboard_asset']=str(tex_paths[scene['split']].relative_to(out)).replace('\\','/')
            scene['damage_face_textures']={}
            for face in ['top','front','back','left','right','bottom']:
                path=out/'damage_textures'/f"{scene['scene_id']}_{face}.jpg"
                damage.apply_wear(tex[scene['split']].resize((512,512)),scene,face).save(path,quality=90)
                scene['damage_face_textures'][face]=path.relative_to(out).as_posix()
            dump(out/'scenes'/f"{scene['scene_id']}.json",scene); scenes.append(scene)
            scene['_dataset_root']=out
            for state in STATES:
                label,field,code,decoded,city,label_path=create_label(scene['split'],scene,state,out)
                tm=time.perf_counter(); im,q,lq,mask,visible=render_fast(scene,label,field,tex[scene['split']],state); times.append(time.perf_counter()-tm)
                uid=hashlib.sha256((scene['scene_id']+state).encode()).hexdigest()[:20]
                imgpath=out/'images'/f'{uid}.png'; maskpath=out/'masks'/f'{uid}_field.png'; vispath=out/'masks'/f'{uid}_visible.png'
                im.save(imgpath); mask.save(maskpath); visible.save(vispath); scene_images[state]=im
                photo_codes=zxingcpp.read_barcodes(im) if zxingcpp is not None else []
                photo_decoded=[v.text for v in photo_codes]
                full_pixels=int((np.asarray(mask)>0).sum());visible_pixels=int((np.asarray(visible)>0).sum())
                assert full_pixels>0,'Target field left the rendered viewport'
                visibility=visible_pixels/full_pixels
                scene_visible_counts[state]=visible_pixels
                # Comparison is deliberately identical output size and writes PNG.
                tb=time.perf_counter(); flat=Image.new('RGB',SIZE,(185,149,105)); flat.paste(label.resize((560,365)),(104,135)); baseline_times.append(time.perf_counter()-tb)
                questions=[
                    ('compare_destination','Совпадает ли направление на этикетке с направлением в реестре?',DECISIONS[state]),
                    ('read_destination','Какое направление напечатано на этикетке? Если поле полностью закрыто, ответь: недостаточно данных.',city if state!='covered' else 'недостаточно данных')]
                for task,question,answer in questions:
                    intended_answer=answer
                    if visible_pixels==0:answer='недостаточно данных'
                    elif visible_pixels<full_pixels:answer=None
                    annotation_status='requires_visual_review' if answer is None else 'generator_reference_not_legibility_reviewed'
                    inputs={'image':f'images/{uid}.png'}
                    if task=='compare_destination': inputs['manifest_destination']=scene['manifest_city']
                    records.append({'id':uid+'_'+task,'instruction':question,'inputs':inputs,
                        'outputs':{'answer':answer,'evidence_polygon':q.round(3).tolist() if state!='covered' else None,'annotation_status':annotation_status},
                        'meta':{'image_id':uid,'task':task,'scene_id':scene['scene_id'],'template_id':t,'split':scene['split'],
                            'epoch':scene['epoch'],'source_texture':scene['cardboard_asset'],'label_image':str(label_path.relative_to(out)).replace('\\','/'),
                            'target_polygon':q.round(3).tolist(),'label_polygon':lq.round(3).tolist(),'full_field_mask':str(maskpath.relative_to(out)).replace('\\','/'),
                            'visible_field_mask':str(vispath.relative_to(out)).replace('\\','/'),'target_visibility_fraction':round(visibility,8),
                            'answerability_policy':'fully opaque cover only; no inference of partial/blurred legibility',
                            'legibility_review_status':'not_reviewed','box_size_mm':scene['box_size_mm'],
                            'label_geometry':scene['label_geometry'],'label_surface':scene['label_surface'],'label_size_mm':scene['label_size_mm'],
                            'damage':scene['damage'],'damage_profile':scene['damage_profile'],'damage_severity':scene['damage_severity'],
                            'intended_answer_before_visibility_check':intended_answer,
                            'geometry_annotation_policy':'Nonlinear triangle masks; decal uses the exact external box triangles, avoiding paper/box tessellation occlusion. Partial geometric occlusion withholds output answer. Four-corner polygons approximate curved surfaces; pixel masks are authoritative.',
                            'state':state,'world_destination':city,'shipment_id':scene['shipment_id'],'barcode_original_decoded':decoded,
                            'barcode_photo_decoded':photo_decoded,'barcode_photo_matches_source':scene['shipment_id'] in photo_decoded,
                            'image_sha256':sha(imgpath),'synthetic':True,'renderer':'pinhole-deformed-triangle-zbuffer-3d',
                            'photo_realism_validated':False,'seed':scene['seed'],'version':VERSION}})
            diff=ImageChops.difference(scene_images['match'],scene_images['mismatch'])
            target_mask_arr=np.asarray(mask)>0
            expanded=np.asarray(mask.filter(ImageFilter.MaxFilter(9)))>0
            changed=np.asarray(diff).max(axis=2)>0
            outside=int(np.logical_and(changed,~expanded).sum())
            assert changed.any() or scene_visible_counts['match']==0,'Visible changed field produced no image change'
            assert outside==0, f'Counterfactual change escaped target: {outside}'
            audits.append({'scene_id':scene['scene_id'],'changed_pixels':int(changed.sum()),'changed_pixels_outside_target_plus_4px':outside,
                'change_expected':scene_visible_counts['match']>0,
                'unreadable_state_is_fully_covered':True,'barcode_source_checked':decoded==scene['shipment_id'] if decoded is not None else None})
            print(f"PROGRESS families={len(scenes)} images={len(scenes)*3} profile={scene['damage_profile']} severity={scene['damage_severity']:.3f}",flush=True)
            del scene['_dataset_root']
            if '_render_cache' in scene:del scene['_render_cache']
            dump(out/'scenes'/f"{scene['scene_id']}.json",scene)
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
        'damage_profiles':dict(Counter(s['damage_profile'] for s in scenes)),
        'damage_severities':dict(Counter(str(round(s['damage_severity'],3)) for s in scenes)),
        'records_with_answer_withheld':sum(r['outputs']['answer'] is None for r in records),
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
    shutil.copy2(Path(damage.__file__),out/'damage_geometry.py')
    dump(out/'manifest.json',{'version':VERSION,'seed_policy':'sha256(scene group); --epoch changes train only; heldout groups frozen_v1',
        'scope':'Files present at generation completion; subsequent PBR/augmentation/release documentation have separate manifests.',
        'generator_sha256':sha(__file__),'configuration':{'epoch':args.epoch,'scenes_per_template':args.scenes_per_template,'resolution':SIZE,'template_start':template_start,'template_count':len(templates)},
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
    p.add_argument('--scenes-per-template',type=int,default=24)
    p.add_argument('--templates',type=int,default=None)
    p.add_argument('--template-start',type=int,default=0)
    args=p.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    generate(args)
