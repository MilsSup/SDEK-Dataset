"""Cheap 2-D branch; candidates are held out from labelled train until reviewed."""
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter, ImageDraw, ImageFont
import argparse,json,hashlib,io,time

p=argparse.ArgumentParser(); p.add_argument('--dataset',type=Path,required=True); args=p.parse_args()
root=args.dataset.resolve(); out=root/'augmentation_candidates'; out.mkdir(exist_ok=True)
rows=[json.loads(v) for v in (root/'train.jsonl').read_text(encoding='utf-8').splitlines()]
selected=[r for r in rows if r['meta']['task']=='read_destination' and r['meta']['state']=='match'][:3]
records=[]; started=time.perf_counter()
for row in selected:
    source=Image.open(root/row['inputs']['image']).convert('RGB')
    for name in ['dark','jpeg','blur']:
        t=time.perf_counter()
        if name=='dark': result=ImageEnhance.Brightness(source).enhance(.58)
        elif name=='jpeg':
            b=io.BytesIO(); source.save(b,format='JPEG',quality=22); b.seek(0); result=Image.open(b).convert('RGB')
        else: result=source.filter(ImageFilter.GaussianBlur(1.7))
        target=out/f"{row['meta']['image_id']}_{name}.png"; result.save(target)
        records.append({'id':target.stem,'image':target.name,'source_image':row['inputs']['image'],'scene_id':row['meta']['scene_id'],
            'split':'train_candidate_only','operation':name,'annotation_status':'pending_independent_legibility_review',
            'outputs_withheld':True,'reason':'Known source string does not prove readability after degradation.',
            'processing_seconds_including_png':round(time.perf_counter()-t,5),'sha256':hashlib.sha256(target.read_bytes()).hexdigest()})
(out/'candidates.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf-8')
(out/'metrics.json').write_text(json.dumps({'candidate_images':len(records),'included_in_train':0,'elapsed_seconds':round(time.perf_counter()-started,4),
    'annotation_policy':'No answers assigned until independent reading review. No automatic readability threshold.'},ensure_ascii=False,indent=2),encoding='utf-8')
f=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',22)
sheet=Image.new('RGB',(1152,len(selected)*350+50),'white');d=ImageDraw.Draw(sheet)
d.text((10,10),'Дешёвые 2D-вариации: кандидаты, читаемость ещё не проверена',font=f,fill='black')
for i,r in enumerate(records):
    im=Image.open(out/r['image']); im.thumbnail((384,320)); x=(i%3)*384;y=(i//3)*350+45
    sheet.paste(im,(x,y)); d.text((x+7,y+320),r['operation']+' — требует проверки',font=f,fill='black')
sheet.save(out/'contact_sheet.jpg',quality=90)
print(json.dumps({'candidates':len(records),'train_inclusions':0,'elapsed_seconds':round(time.perf_counter()-started,4)}))
