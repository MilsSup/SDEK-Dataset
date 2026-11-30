"""Exact, fictional layered shipping labels for the v0.5 parcel scenes.

The layout and Code128 construction extend create_label/barcode in generate.py.
This module prepares bitmaps and provenance with Pillow/numpy; it does not infer
legibility or recognise which label is current. The question names a printed
ACT identifier explicitly. All paths in the returned specification are relative
to the supplied output dataset directory.
"""
from __future__ import annotations
from pathlib import Path
import argparse,hashlib,json,math
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageFilter

PROFILES=['multilabel_overlap','relabel_old_residue','label_torn_edge',
          'label_field_rip','label_scuffed','label_creased','heavy_retape','all_mixed']
SIZE=(720,470)
FIELD_RECT=(20,145,700,225)
ANCHOR_RECT=(18,14,702,97)
CITIES=['ОМСК','ТОМСК','БАРНАУЛ','КАЗАНЬ','ПЕРМЬ','САМАРА']

def _seed(value):return int(hashlib.sha256(str(value).encode('utf-8')).hexdigest()[:12],16)

def _font(size,bold=False):
    names=['C:/Windows/Fonts/arialbd.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'] if bold else ['C:/Windows/Fonts/arial.ttf','C:/Windows/Fonts/tahoma.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']
    for name in names:
        if Path(name).is_file():return ImageFont.truetype(name,size)
    raise FileNotFoundError('A Cyrillic TrueType font is required')

def _fit_font(text,size,width,bold=False):
    for n in range(size,11,-1):
        f=_font(n,bold)
        if f.getbbox(text)[2]<=width:return f
    return _font(12,bold)

def _barcode(value,width=630,height=85):
    # Reuses the exact source encoder when this module is beside generate.py.
    try:
        from generate import barcode
        return barcode(value,width,height)[0]
    except ImportError:
        from reportlab.graphics.barcode.code128 import Code128
        c=Code128(value);c.validate();c.encode();pattern=c.decompose()
        modules=sum(ord(s.lower())-96 for s in pattern);unit=max(1,(width-40)//modules)
        im=Image.new('RGB',(unit*(modules+20),height),'white');d=ImageDraw.Draw(im);x=unit*10
        for s in pattern:
            n=unit*(ord(s.lower())-96)
            if s.isupper():d.rectangle((x,0,x+n-1,height-1),fill='black')
            x+=n
        return im

def _paper(seed,color):
    rng=np.random.default_rng(seed);h,w=SIZE[1],SIZE[0]
    noise=rng.normal(0,.8,(h,w,1))
    a=np.clip(np.asarray(color)[None,None,:]+noise,0,255).astype(np.uint8)
    return Image.fromarray(a,'RGB').convert('RGBA')

def _mask(rect,size=SIZE):
    im=Image.new('L',size,0);ImageDraw.Draw(im).rectangle(rect,fill=255);return im

def _shipping(identifier,city,seed,old=False):
    im=_paper(seed,(225,221,203) if old else (247,247,243));d=ImageDraw.Draw(im)
    color=(104,90,64) if old else (21,98,80)
    d.rounded_rectangle(ANCHOR_RECT,radius=7,fill=(*color,255))
    d.text((30,22),identifier,font=_fit_font(identifier,62,650,True),fill='white')
    d.text((24,108),'Направление отправления',font=_font(24),fill=(48,48,44))
    d.rectangle(FIELD_RECT,fill=(246,245,239),outline=(90,90,84),width=2)
    d.text((34,151),city,font=_fit_font(city,59,650,True),fill=(12,12,12))
    d.line((20,242,700,242),fill=(115,115,105),width=1)
    d.text((25,253),'УЧЕБНЫЙ МАКЕТ · Без персональных данных',font=_font(22),fill=(50,50,45))
    d.text((25,290),'Место 1 из 1   Коробка   Приёмка / сортировка',font=_font(22),fill=(50,50,45))
    code=_barcode(identifier);code.thumbnail((650,83));im.paste(code,((720-code.width)//2,332))
    d.text((25,432),'Исходные данные вымышлены',font=_font(20),fill=(74,74,64))
    return im

def _jagged_polygon(rng,rect,steps=24,jitter=10):
    x0,y0,x1,y1=rect;points=[]
    for t in np.linspace(0,1,steps):points.append((x0+(x1-x0)*t,y0+float(rng.uniform(-jitter,jitter))))
    for t in np.linspace(0,1,steps):points.append((x1+float(rng.uniform(-jitter,jitter)),y0+(y1-y0)*t))
    for t in np.linspace(1,0,steps):points.append((x0+(x1-x0)*t,y1+float(rng.uniform(-jitter,jitter))))
    for t in np.linspace(1,0,steps):points.append((x0+float(rng.uniform(-jitter,jitter)),y0+(y1-y0)*t))
    return points

def _damage_current(im,profile,rng):
    alpha=Image.new('L',SIZE,255);a=ImageDraw.Draw(alpha);text_damage=Image.new('L',SIZE,0)
    d=ImageDraw.Draw(im);td=ImageDraw.Draw(text_damage)
    if profile in {'label_torn_edge','all_mixed'}:
        # A real transparent missing edge; protected ACT header remains intact.
        a.polygon(_jagged_polygon(rng,(500,390,760,500),jitter=11),fill=0)
        a.polygon([(0,375),(18,390),(9,410),(36,425),(20,446),(55,470),(0,470)],fill=0)
    if profile in {'label_field_rip','all_mixed'}:
        # Strip removed through the field. White/black source rectangle is
        # deliberately not substituted with a guessed city after this change.
        points=[]
        for x in range(110,640,16):points.append((x,173+float(rng.uniform(-9,9))))
        for x in range(624,94,-16):points.append((x,204+float(rng.uniform(-8,8))))
        a.polygon(points,fill=0);td.polygon(points,fill=255)
    if profile in {'label_scuffed','all_mixed'}:
        for i in range(48):
            x=int(rng.integers(50,660));y=int(rng.integers(151,220));ww=int(rng.integers(7,55));hh=int(rng.integers(2,10))
            d.ellipse((x,y,x+ww,y+hh),fill=(238,236,224,255));td.ellipse((x,y,x+ww,y+hh),fill=255)
        for i in range(15):
            x=int(rng.integers(70,640));y=int(rng.integers(240,450));d.line((x,y,x+int(rng.integers(-25,50)),y+int(rng.integers(3,22))),fill=(185,179,157),width=2)
    if profile in {'label_creased','all_mixed'}:
        # Texture is the optical supplement; the renderer also receives the
        # physical crease/corner-lift parameters below.
        crease=Image.new('RGBA',SIZE,(0,0,0,0));cd=ImageDraw.Draw(crease)
        for x in range(720):
            y=int(280+.18*(x-360));cd.line((x,y,x,y+5),fill=(65,60,50,55));cd.line((x,y+6,x,y+9),fill=(255,255,255,105))
        im=Image.alpha_composite(im,crease)
    # Avoid antialiasing missing material into the ACT identifier.
    protected=np.asarray(alpha.crop(ANCHOR_RECT))
    assert protected.min()==255,'The target identifier was accidentally torn'
    im.putalpha(alpha)
    return im,alpha,text_damage

def _residue(seed):
    rng=np.random.default_rng(seed);im=Image.new('RGBA',SIZE,(226,216,182,0));d=ImageDraw.Draw(im)
    outer=_jagged_polygon(rng,(6,6,714,464),steps=42,jitter=8)
    d.polygon(outer,fill=(225,216,186,185))
    # Only irregular fragments remain; their transparency is geometric alpha.
    middle=_jagged_polygon(rng,(80,68,650,405),steps=36,jitter=20)
    d.polygon(middle,fill=(225,216,186,0))
    for i in range(20):
        x=int(rng.integers(5,680));y=int(rng.integers(5,435))
        d.polygon([(x,y),(x+25,y+3),(x+int(rng.integers(7,28)),y+24),(x-3,y+13)],fill=(239,231,202,170))
    return im

def _service(kind,identifier,seed):
    if kind=='routing':
        im=Image.new('RGBA',(480,250),(244,242,227,255));d=ImageDraw.Draw(im)
        d.text((20,12),identifier,font=_font(34,True),fill=(20,20,20))
        d.text((20,65),'СОРТИРОВКА',font=_font(25),fill=(35,35,35));code=_barcode(identifier,430,85);code.thumbnail((430,85));im.paste(code,((480-code.width)//2,120))
        d.text((20,219),'Учебная наклейка',font=_font(18),fill=(65,65,55));return im
    im=Image.new('RGBA',(480,360),(240,242,231,255));d=ImageDraw.Draw(im)
    d.rectangle((0,0,480,72),fill=(26,113,84));d.text((27,10),'ХРУПКОЕ',font=_font(47,True),fill='white')
    d.polygon([(155,103),(325,103),(304,183),(275,214),(240,224),(205,214),(176,183)],fill=(35,35,35))
    d.rectangle((232,215,248,286),fill=(35,35,35));d.rectangle((195,282,285,294),fill=(35,35,35))
    d.text((25,314),'ВЕРХ  ↑   Беречь от ударов',font=_font(24),fill=(25,80,60));return im

def _face_size_mm(scene,face):
    w,d,h=map(float,scene.get('box_size_mm',[v*100 for v in scene['dimensions']]))
    return {'top':(w,d),'front':(w,h),'right':(d,h),'back':(w,h),'left':(d,h)}[face]

def _patch_present(scene,face,uv,size_mm):
    if 'structure' not in scene:return True
    from parcel_structure_v05 import is_surface_present
    fw,fh=_face_size_mm(scene,face);u,v=uv;ww,hh=size_mm
    # Include a modest border beyond paper. This is a geometric check of the
    # supplied structural surface, not a guarantee of visual readability.
    us=np.linspace(max(0,u-.006),min(1,u+ww/fw+.006),11)
    vs=np.linspace(max(0,v-.006),min(1,v+hh/fh+.006),11)
    uu,vv=np.meshgrid(us,vs)
    return bool(np.asarray(is_surface_present(scene,face,uu,vv)).all())

def _valid_uv(scene,face,size_mm,preferred):
    fw,fh=_face_size_mm(scene,face);ww,hh=size_mm
    if ww/fw>.95 or hh/fh>.94:return None
    if face=='top':
        left=preferred[0]<.5
        lo=.028 if left else .535;hi=(.475 if left else .972)-ww/fw
        if hi<lo:return None
    else:lo=.028;hi=.972-ww/fw
    vlo=.035;vhi=.96-hh/fh
    if vhi<vlo:return None
    options=[preferred]
    options += [[float(x),float(y)] for y in np.linspace(vlo,vhi,5) for x in np.linspace(lo,hi,4)]
    for uv in options:
        u,v=uv
        if lo-1e-8<=u<=hi+1e-8 and vlo-1e-8<=v<=vhi+1e-8 and _patch_present(scene,face,uv,size_mm):return [float(u),float(v)]
    return None

def make_label_stack(scene,profile,out):
    """Prepare actual RGBA layer textures plus source-space observability masks.

    ``scene`` requires scene_id and dimensions (world units: 100 mm). Optional
    current_city/label_city specifies the printed target value independently of
    manifest_city. Layers use face-local UV origins and physical source sizes.
    """
    if profile not in PROFILES:raise ValueError('Unknown label-stack profile: '+str(profile))
    out=Path(out).resolve();sid=str(scene['scene_id']);safe=''.join(c if c.isalnum() or c in '_-' else '_' for c in sid)
    folder=out/'label_stacks'/safe;folder.mkdir(parents=True,exist_ok=True)
    seed=_seed(sid+'|labels-v05');rng=np.random.default_rng(seed)
    target=scene.get('target_label_id',f'ACT-{seed%100000:05d}')
    city=scene.get('label_city',scene.get('current_city',scene.get('manifest_city','ОМСК')))
    if city not in CITIES:CITIES_FOR_OLD=[c for c in CITIES if c!=city]
    else:CITIES_FOR_OLD=[c for c in CITIES if c!=city]
    old_city=CITIES_FOR_OLD[int(rng.integers(len(CITIES_FOR_OLD)))]
    requested_face=scene.get('label_surface','front')
    if requested_face not in {'top','front','right'}:raise ValueError('Main label must use an exterior top/front/right face')
    # Source width is independent of box size, subject only to a physical fit.
    desired=float(scene.get('v05_label_width_mm',110.))
    for face in dict.fromkeys([requested_face,'top','front','right']):
        fw,fh=_face_size_mm(scene,face);limit=fw*.38 if face=='top' else fw*.64
        current_w=min(desired,limit,(fh*.58)*720/470);current_h=current_w*470/720
        preferred=[.045,.25] if face=='top' else [.13,.26]
        preferred[1]=min(preferred[1],.94-current_h/fh)
        origin=_valid_uv(scene,face,[current_w,current_h],preferred)
        if origin is not None:break
    assert origin is not None and current_w>=35,'No supported exterior patch for the current label'
    layers=[]
    def rel(p):return p.relative_to(out).as_posix()
    def save_layer(identifier,role,image,size_mm,uv,z,baseface=face,curl=None,printed_fields=None,extra=None):
        valid=_valid_uv(scene,baseface,size_mm,uv)
        if valid is None:
            # Small service labels can move to another exterior patch. The
            # main layer was already explicitly checked above.
            for fallback_face in dict.fromkeys(['top',face,'front','right']):
                preferred=[.6,.12] if fallback_face=='top' else [.68,.08]
                valid=_valid_uv(scene,fallback_face,size_mm,preferred)
                if valid is not None:baseface=fallback_face;break
        if valid is None:raise ValueError('No exterior surface for layer '+identifier)
        uv=valid
        tag=f'{len(layers):02d}_{role}';path=folder/f'{tag}.png';image.save(path)
        alpha=folder/f'{tag}_alpha.png';image.getchannel('A').save(alpha)
        row={'id':identifier,'role':role,'texture_rgba':rel(path),'alpha_mask':rel(alpha),
          'baseface':baseface,'face_uv_origin':[float(x) for x in uv],'size_mm':[float(x) for x in size_mm],
          'image_size':list(image.size),'rotation_degrees':0,'z_order':z,
          'curl':curl or {'corner':[1,1],'lift_mm':0.0},'printed_fields':printed_fields or {},
          'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        if extra:row.update(extra)
        layers.append(row);return row
    if profile in {'relabel_old_residue','label_torn_edge','heavy_retape','all_mixed'}:
        residue_w=min(current_w*1.17,fw*.43 if face=='top' else fw*.74);residue_h=residue_w*470/720
        save_layer(f'RES-{seed%10000:04d}','residue',_residue(seed),[residue_w,residue_h],[max(.015,origin[0]-.012),max(.03,origin[1]-.03)],0)
    count_old=2 if profile in {'multilabel_overlap','all_mixed','heavy_retape'} else 1
    for i in range(count_old):
        old_id=f'OLD-{(seed+i*473)%100000:05d}';im=_shipping(old_id,old_city,seed+i+20,True)
        ow=min(current_w*(1.10 if i==0 else .83),fw*.42 if face=='top' else fw*.70)
        oh=ow*470/720;uv=[max(.012,origin[0]-.012+i*.045),max(.018,origin[1]-.045+i*.06)]
        uv[1]=min(uv[1],.96-oh/fh)
        save_layer(old_id,'old',im,[ow,oh],uv,1+i,printed_fields={'identifier':old_id,'city':old_city,'fictional':True})
    current=_shipping(target,city,seed,False);current,alpha,ink_damage=_damage_current(current,profile,rng)
    full=_mask(FIELD_RECT);field=np.asarray(full)>0;intact=Image.fromarray(np.where(field,np.asarray(alpha),0).astype(np.uint8))
    anchor=_mask(ANCHOR_RECT);field_full=folder/'target_field_full.png';full.save(field_full)
    field_intact=folder/'target_field_intact.png';intact.save(field_intact)
    anchor_path=folder/'target_anchor.png';anchor.save(anchor_path)
    ink_path=folder/'target_text_damage.png';ink_damage.save(ink_path)
    fraction=float((np.asarray(intact)>127).sum()/field.sum())
    field_ink_damaged=bool(np.logical_and(np.asarray(ink_damage)>0,field).any())
    needs_review=fraction<1 or field_ink_damaged or profile=='label_creased'
    lift=3.5 if profile in {'label_creased','all_mixed'} else 1.8 if profile=='label_torn_edge' else .25
    current_layer=save_layer(target,'current',current,[current_w,current_h],origin,4,
       curl={'corner':[1,1],'lift_mm':lift,'crease_strength_mm':1.2 if profile in {'label_creased','all_mixed'} else 0.,'crease_angle_degrees':20.},
       printed_fields={'identifier':target,'city':city,'fictional':True},extra={'field_rect_px':list(FIELD_RECT),'anchor_rect_px':list(ANCHOR_RECT),
       'field_full_mask':rel(field_full),'field_intact_mask':rel(field_intact),'anchor_mask':rel(anchor_path),'text_damage_mask':rel(ink_path),
       'damage_profile':profile,'field_paper_intact_fraction':round(fraction,8)})
    # Secondary labels use another exterior patch; top placement stays on the
    # right flap, so no paper is put on a nominally empty middle gap.
    service_face=face
    sw,sh=_face_size_mm(scene,service_face)
    route_w=min(62.,sw*.24);route_h=route_w*250/480
    uv_route=[.64,.08] if face=='top' else [.70,.06]
    uv_route[0]=min(uv_route[0],.97-route_w/sw)
    route_id=f'R-{seed%10000:04d}'
    save_layer(route_id,'routing',_service('routing',route_id,seed),[route_w,route_h],uv_route,2,service_face,
               printed_fields={'identifier':route_id,'fictional':True})
    fragile_w=min(73.,sw*.26);fragile_h=fragile_w*360/480
    uv_fragile=[.62,.58] if face=='top' else [.70,.62]
    uv_fragile[0]=min(uv_fragile[0],.97-fragile_w/sw);uv_fragile[1]=min(uv_fragile[1],.96-fragile_h/sh)
    save_layer(f'F-{seed%10000:04d}','fragile',_service('fragile','',seed),[fragile_w,fragile_h],uv_fragile,3,service_face,
               printed_fields={'notice':'ХРУПКОЕ / ВЕРХ','fictional':True})
    for layer in layers:
        ww,hh=_face_size_mm(scene,layer['baseface']);u,v=layer['face_uv_origin'];lw,lh=layer['size_mm']
        assert u>=0 and v>=0 and u+lw/ww<=1+1e-6 and v+lh/hh<=1+1e-6,'Layer exceeds exterior face'
        if layer['baseface']=='top':
            assert (u+lw/ww<.49 or u>.51),'Top label crosses the central flap gap'
    tape_count=16 if profile=='all_mixed' else 12 if profile=='heavy_retape' else 5 if profile in {'relabel_old_residue','multilabel_overlap'} else 4
    stack={'schema':'parcel-label-stack-v05','scene_id':sid,'profile':profile,'layers':layers,
       'target_label_id':target,'target_layer_id':target,'requested_label_surface':requested_face,'actual_label_surface':face,
       'annotation':{'target_label_id':target,'source_city':city,'reference_registry_city':scene.get('manifest_city'),
          'read_city_question':f'Какое направление напечатано на этикетке {target}? Если недостаточно видимой информации, укажи это.',
          'compare_question':f'Совпадает ли направление на этикетке {target} с направлением в реестре?',
          'answer_policy':'requires_visual_review' if needs_review else 'generator_reference_not_legibility_reviewed',
          'source_answer':city,'field_paper_intact_fraction':round(fraction,8),'field_ink_damaged':field_ink_damaged,
          'anchor_source_intact':True,'legibility_reviewed':False,
          'caution':'The ACT identifier must also remain visible after scene occlusion; source pixels alone do not establish final-image answerability.'},
       'tape_recipe':{'count':tape_count,'cross_wraps':4 if tape_count>=12 else 2,'opaque_fraction':.42 if tape_count>=12 else .2,
          'over_label':profile in {'heavy_retape','all_mixed'},'protect_target_anchor_from_opaque_tape':True,
          'generic_print':'УПАКОВАНО / ОСТОРОЖНО','carrier_branding':False},
       'paid_generation_calls':0,'uses_real_personal_data':False}
    (folder/'stack.json').write_text(json.dumps(stack,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return stack

def _demo(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[]
    for i,profile in enumerate(PROFILES):
        scene={'scene_id':f'labels_demo_{i:02d}','dimensions':[4.,3.,2.5],'box_size_mm':[400,300,250],
           'label_surface':'top' if i%2==0 else 'front','manifest_city':'ОМСК','current_city':'БАРНАУЛ','v05_label_width_mm':125}
        rows.append(make_label_stack(scene,profile,out))
    sheet=Image.new('RGB',(1440,4*340),'#e2e0d8');d=ImageDraw.Draw(sheet)
    for i,stack in enumerate(rows):
        cur=next(x for x in stack['layers'] if x['role']=='current');im=Image.open(out/cur['texture_rgba']);im.thumbnail((700,300));x=(i%2)*720+10;y=(i//2)*340+30
        sheet.paste(im,(x,y),im);d.text((x,y-25),stack['profile'],font=_font(22),fill='black')
    sheet.save(out/'label_profiles_preview.jpg',quality=93)
    (out/'demo_stacks.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'profiles':len(rows),'out':str(out),'paid_calls':0}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--demo-out',type=Path,required=True);a=p.parse_args();_demo(a.demo_out)
