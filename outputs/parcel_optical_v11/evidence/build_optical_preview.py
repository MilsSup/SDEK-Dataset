"""Fixed-first-three case image comparison; no OCR scores consulted."""
from pathlib import Path
import json
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/parcel_optical_v11'
selection=json.loads((OUT/'selection.json').read_text(encoding='utf-8'))
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',19)
small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
sheet=Image.new('RGB',(1450,1050),(236,240,242));d=ImageDraw.Draw(sheet)
d.text((15,12),'Same30 frozen scenes | first3 SHA-selected cases | no OCR-score selection',font=font,fill='black')
for i,selected in enumerate(selection['selected'][:3]):
 r=json.loads((OUT/'cases'/selected['family']/'record.json').read_text(encoding='utf-8'));y=55+i*330
 d.text((15,y),r['family']+' | latent city: '+r['expected'],font=font,fill='black')
 for key,x,dy,label in [('sourcefield_path',15,40,'Source field'),('originalfield_path',745,40,'Existing native render (oracle rectified)'),
                        ('upsampled_controlfield_path',15,175,'Native raster LANCZOS3x control'),('highfield_path',745,175,'Fresh3x raster (same camera/text/geometry)')]:
  d.text((x,y+dy),label,font=small,fill='black')
  im=Image.open(OUT/r[key]).convert('RGB');assert im.size==(685,76);sheet.paste(im,(x,y+dy+25))
sheet.save(OUT/'render_comparison.png')
print(str(OUT/'render_comparison.png'))
