from pathlib import Path
import json,re
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[2];DEST=ROOT/'private/sdek_experiment_v12'
DEST.mkdir(exist_ok=True);(DEST/'review').mkdir(exist_ok=True)
mapping={r['photo_id']:r['project_sources'][0] for r in json.loads((ROOT/'private/sdek_20261130/project_sources.json').read_text(encoding='utf-8'))['mapping']}
groups=json.loads((ROOT/'private/sdek_20261130/grouping_provisional.json').read_text(encoding='utf-8'))['groups']
chosen={
 'P01':('B01',(.36,.28,.76,.51)), 'P02':('B06',(.06,.33,.41,.64)),
 'P03':('B05',(.40,.47,.85,.76)), 'P04':('B07',(.25,.18,.88,.65)),
 'P05':('A08',(.38,.42,.74,.81)), 'P06':('A09',(.24,.29,.70,.94)),
 'P07':('A10',(.20,.31,.76,.79)), 'P09':('A12',(.43,.28,.85,.76)),
 'P10':('A13',(.16,.25,.86,.77)), 'P11':('A15',(.34,.25,.72,.76)),
 'P12':('A16',(.02,.15,.75,.85)), 'P14':('A18',(.28,.09,.77,.58)),
 'P15':('A19',(.24,.25,.87,.76)), 'P16':('A21',(.24,.25,.94,.71)),
 'P17':('A22',(.34,.28,1.0,.78)), 'P18':('A23',(.46,.30,.75,.63)),
 'P19':('A25',(.23,.13,.86,.80)), 'P20':('A26',(.18,.25,.90,.86)),
 'P21':('A27',(.33,.27,.89,.79)), 'P22':('A28',(.24,.26,.81,.69)),
 'P23':('A29',(.58,.23,.90,.65)), 'P25':('B08',(.48,.34,.73,.64)),
 'P26':('B14',(.48,.35,.87,.68)), 'P27':('B24',(.38,.28,.78,.63)),
 'P28':('B25',(.28,.34,.82,.76)),
}
rows=[]
for group,(photo,b) in chosen.items():
 path=ROOT/mapping[photo];im=Image.open(path).convert('RGB');w,h=im.size
 box=tuple(round(v*k) for v,k in zip(b,[w,h,w,h]));crop=im.crop(box)
 factor=min(800/crop.width,850/crop.height)
 crop=crop.resize((round(crop.width*factor),round(crop.height*factor)))
 plain=crop.copy();dr=ImageDraw.Draw(crop);font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',14)
 for x in range(0,crop.width,100):dr.line((x,0,x,crop.height),fill=(255,100,100),width=1);dr.text((x+2,2),str(x),fill='red',font=font)
 for y in range(0,crop.height,100):dr.line((0,y,crop.width,y),fill=(255,100,100),width=1);dr.text((2,y+2),str(y),fill='red',font=font)
 crop.save(DEST/'review'/f'{group}_{photo}.jpg',quality=94)
 plain.save(DEST/'review'/f'{group}_{photo}_plain.png')
 desc=next(g['description'] for g in groups if g['id']==group)
 match=re.search(r'код (\d{4})',desc)
 rows.append({'group':group,'photo_id':photo,'image':mapping[photo],'context_box_original':box,'preview_size':list(crop.size),'scale':factor,'candidate_text_from_prior_grouping':match[1] if match else None,'status':'pending_frame_visual_review'})
(DEST/'review_index.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
print(len(rows))
