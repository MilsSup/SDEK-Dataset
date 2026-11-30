"""Nine deliberately fixed scale examples; not train/dev/test or a benchmark."""
from pathlib import Path
import importlib.util,json,copy,hashlib,sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('generator_v03',Path(__file__).with_name('generate.py'))
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
OUT=ROOT/'work/hybrid_dataset/geometry_scale_demo'
for sub in ['images','labels','scenes','masks']:(OUT/sub).mkdir(parents=True,exist_ok=True)
card=Image.open(ROOT/'outputs/hybrid_logistics_dataset/assets/Cardboard001_1K-JPG_Color.jpg').convert('RGB')
records=[]
box=np.array([4.,3.,2.])
for row,surface in enumerate(['top','front','right']):
    w,d,h=box
    base=g.make_scene(row,0,0)
    base.update(dimensions=box.tolist(),box_size_mm=(box*100).tolist(),split='train',
        label_surface=surface,manifest_city='БАРНАУЛ',other_city='ОМСК',focal_px=1080.,
        scene_usage='demo_only_not_in_train_dev_or_test',manual_scenario=True,
        camera={'top':[6.,-7.,8.],'front':[6.,-9.,4.],'right':[9.,-6.,4.]}[surface])
    center=np.array([0,0,h*.47]);camera=np.asarray(base['camera'])
    vertices=np.array([[x,y,z] for x in [-w/2,w/2] for y in [-d/2,d/2] for z in [0,h]])
    for _ in range(12):
        fwd=g.norm(center-camera);right=g.norm(np.cross(fwd,[0,0,1]));up=np.cross(right,fwd)
        local=vertices-camera;depth=local@fwd
        ext=np.column_stack([base['focal_px']*(local@right)/depth,base['focal_px']*(local@up)/depth])
        ratio=float(np.max(np.abs(ext)/np.array([g.SIZE[0]*.44,g.SIZE[1]*.44])))
        if ratio<=1:break
        camera=center+(camera-center)*(ratio*1.02)
    base['camera']=camera.tolist()
    fw,fh={'top':(w,d),'front':(w,h),'right':(d,h)}[surface]
    fu=np.array({'top':[1,0,0],'front':[1,0,0],'right':[0,1,0]}[surface])
    fv=np.array({'top':[0,-1,0],'front':[0,0,-1],'right':[0,0,-1]}[surface])
    normal=np.array({'top':[0,0,1],'front':[0,-1,0],'right':[1,0,0]}[surface])
    faceorigin=np.array({'top':[-w/2,d/2,h],'front':[-w/2,-d/2,h],'right':[w/2,-d/2,h]}[surface])
    for col,width in enumerate([60.,100.,150.]):
        scene=copy.deepcopy(base);height=width*470/720;pw,ph=width/100,height/100
        offsetu=(fw-pw)/2;offsetv=(fh-ph)/2
        origin=faceorigin+fu*offsetu+fv*offsetv
        geometry={'surface':surface,'size_mm':[width,height],'origin_world':origin.tolist(),
            'u_axis_world':fu.tolist(),'v_axis_world':fv.tolist(),'normal_world':normal.tolist(),
            'rotation_on_face_degrees':0,'face_size_mm':[fw*100,fh*100],
            'face_coverage_fraction':round(pw*ph/(fw*fh),6),'minimum_edge_margin_mm':8,
            'unit_world_to_mm':100,'size_policy':'Fixed study illustration, not an official carrier standard.'}
        scene.update(scene_id=f'demo_{surface}_{int(width):03d}mm',label_geometry=geometry,
            label_size_mm=[width,height],label_uv=None,
            shipment_id=f'LGDEMO{row}{col}',seed=g.seed_for(f'demo_{surface}_{int(width):03d}mm'))
        label,field,_,_,city,label_path=g.create_label('train',scene,'match',OUT)
        image,q,lq,mask,visible=g.render_fast(scene,label,field,card,'match')
        filename=f"{scene['scene_id']}.png";image.save(OUT/'images'/filename)
        mask.save(OUT/'masks'/filename);g.dump(OUT/'scenes'/f"{scene['scene_id']}.json",scene)
        records.append({'id':scene['scene_id'],'image':'images/'+filename,'scene':'scenes/'+scene['scene_id']+'.json',
            'usage':'demo_only','manual_scenario':True,'not_in_train_dev_test':True,
            'box_size_mm':[400,300,200],'label_size_mm':[width,height],'label_surface':surface,
            'legibility_review_status':'not_reviewed','image_sha256':g.sha(OUT/'images'/filename)})

font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',21)
title=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',28)
sheet=Image.new('RGB',(1800,1710),'white');draw=ImageDraw.Draw(sheet)
draw.text((18,12),'Одна коробка 400 × 300 × 200 мм: размер этикетки меняется независимо',font=title,fill='black')
ru={'top':'Верхняя грань','front':'Передняя грань','right':'Правая грань'}
for i,r in enumerate(records):
    x=(i%3)*600;y=(i//3)*550+55
    im=Image.open(OUT/r['image']);im.thumbnail((600,500));sheet.paste(im,(x,y))
    ww,hh=r['label_size_mm']
    draw.text((x+12,y+503),f"{ru[r['label_surface']]} · Этикетка {ww:.0f} × {hh:.1f} мм",font=font,fill='black')
    draw.text((x+12,y+529),'Коробка 400 × 300 × 200 мм · demo_only',font=font,fill='#555555')
sheet.save(OUT/'scale_comparison.jpg',quality=94)
g.dump(OUT/'demo_records.json',records)
(OUT/'README.md').write_text('''# Демонстрация независимого масштаба этикетки

Одна учебная коробка 400 × 300 × 200 мм, три внешние грани, три физических
размера бумаги: 60 × 39,17; 100 × 65,28; 150 × 97,92 мм. Это иллюстративные
размеры, не утверждение о стандартах СДЭК. Пропорции исходной этикетки 720:470
сохранены без растяжения. На каждой грани камера одинакова для всех трёх размеров.

Все девять сцен помечены demo_only. Они не входят в train, validation, test,
основные 108 изображений и статистику качества генератора. Читаемость людьми и
OCR не проверена. Это контролируемая иллюстрация масштаба и внешнего размещения.
''',encoding='utf-8')
print(json.dumps({'demo_images':len(records),'gallery':str(OUT/'scale_comparison.jpg'),'not_in_main_dataset':True},ensure_ascii=False))
