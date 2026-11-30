from pathlib import Path
import argparse,json
from PIL import Image,ImageDraw,ImageFont
from build_viewer_v05 import PROFILES

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);a=p.parse_args();root=a.dataset
 rows=json.loads((root/'renders/records.json').read_text(encoding='utf-8'));font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',24);small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
 cw,ch=480,455;sheet=Image.new('RGB',(cw*4,ch*2+55),'white');d=ImageDraw.Draw(sheet);d.text((14,12),'Новая конструкция: клапаны, надрывы, этикетки и скотч',font=font,fill='#17323a');chosen=[]
 for i,(profile,title) in enumerate(PROFILES.items()):
  pool=[r for r in rows if r['label_profile']==profile]
  # Include visible construction damage while retaining the named paper case.
  r=next((r for r in pool if r['structure']['variant'] in ['retaped_tear','corner_tear','lifted_corner']),pool[0]);chosen.append(r)
  im=Image.open(root/'renders'/r['image']).convert('RGB');im.thumbnail((cw,400));x=(i%4)*cw;y=(i//4)*ch+55;sheet.paste(im,(x+(cw-im.width)//2,y))
  d.text((x+10,y+401),title,font=font,fill='#17323a');d.text((x+10,y+430),f"{r['label_layers']} слоёв бумаги · щель {r['structure']['major_flap_gap_mm']:.1f} мм",font=small,fill='#52656c')
 sheet.save(root/'examples_v05.jpg',quality=93)
 detail=Image.new('RGB',(1560,530),'white');dd=ImageDraw.Draw(detail);dd.text((14,10),'Фрагменты исходных рендеров: надрывы и следы переклейки',font=font,fill='#17323a')
 for i,profile in enumerate(['relabel_old_residue','label_field_rip','all_mixed']):
  r=next(r for r in chosen if r['label_profile']==profile);im=Image.open(root/'renders'/r['image']).convert('RGB')
  full=Image.open(root/'renders'/r['mask_files']['full']).convert('L');anchor=Image.open(root/'renders'/r['mask_files']['anchor_full']).convert('L')
  import numpy as np
  mask=(np.asarray(full)>128)|(np.asarray(anchor)>128);yy,xx=np.where(mask);x0,x1=int(xx.min()),int(xx.max());y0,y1=int(yy.min()),int(yy.max())
  pad=max(45,int((x1-x0)*.45));box=(max(0,x0-pad),max(0,y0-pad),min(im.width,x1+pad),min(im.height,y1+pad*2))
  crop=im.crop(box);crop.thumbnail((500,430));scale=min(500/crop.width,430/crop.height);crop=crop.resize((round(crop.width*scale),round(crop.height*scale)),Image.Resampling.LANCZOS)
  x=i*520;detail.paste(crop,(x+(520-crop.width)//2,55));dd.text((x+10,490),PROFILES[profile],font=font,fill='#17323a')
 detail.save(root/'details_v05.jpg',quality=93)
 (root/'gallery_sources.json').write_text(json.dumps({'scope':'Display crops and thumbnails; not additional dataset observations.','scene_ids':[r['scene_id'] for r in chosen]},ensure_ascii=False,indent=2),encoding='utf-8')
 print('8 overview cases and 3 display crops saved')

if __name__=='__main__':main()
