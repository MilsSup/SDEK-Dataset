"""Frame-level assistant visual annotations, made before any real-image model predictions."""
from pathlib import Path
import json,hashlib,sys,time
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'private/sdek_experiment_v12'
sys.path.insert(0,str(Path(__file__).resolve().parent))
from generate_codes import rectify
quads={
 'P01':[(180,134),(259,72),(297,112),(213,175)],
 'P02':[(464,177),(623,178),(620,242),(460,243)],
 'P03':[(550,269),(645,335),(615,368),(522,300)],
 'P04':[(289,633),(35,630),(38,548),(287,549)],
 'P05':[(442,174),(666,229),(654,296),(444,240)],
 'P06':[(244,311),(355,298),(361,368),(243,382)],
 'P07':[(392,118),(565,101),(579,170),(401,181)],
 'P09':[(414,342),(419,479),(374,476),(371,349)],
 'P10':[(259,128),(376,98),(390,145),(278,179)],
 'P11':[(248,221),(356,199),(360,250),(250,278)],
 'P12':[(237,220),(308,111),(348,150),(273,259)],
 'P14':[(250,181),(342,168),(344,219),(248,230)],
 'P15':[(524,126),(729,110),(740,210),(532,221)],
 'P16':[(415,246),(662,164),(716,272),(442,351)],
 'P17':[(544,281),(664,390),(635,419),(520,312)],
 'P18':[(352,420),(179,447),(165,328),(346,307)],
 'P19':[(357,71),(519,90),(513,153),(352,130)],
 'P20':[(306,111),(450,93),(468,146),(323,167)],
 'P21':[(466,139),(628,159),(628,207),(460,185)],
 'P22':[(557,329),(536,411),(494,406),(517,319)],
 'P23':[(337,297),(339,225),(381,228),(379,300)],
 'P25':[(303,309),(357,322),(359,351),(307,341)],
 'P26':[(436,256),(618,245),(617,307),(431,321)],
 'P27':[(549,182),(549,281),(495,280),(491,182)],
 'P28':[(554,269),(556,393),(508,394),(506,271)],
}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
rows=[];(OUT/'real_crops').mkdir(exist_ok=True)
index=json.loads((OUT/'review_index.json').read_text(encoding='utf-8'))
for r in index:
 q=np.asarray(quads[r['group']],float)
 q=q.mean(axis=0)+(q-q.mean(axis=0))*1.08
 q=q/r['scale']+np.asarray(r['context_box_original'][:2])
 image=ROOT/r['image'];im=Image.open(image).convert('RGB');crop=rectify(im,q)
 target=OUT/'real_crops'/f"{r['group']}_{r['photo_id']}.png";crop.save(target)
 rows.append({'id':r['group']+'_'+r['photo_id'],'physical_group_provisional':r['group'],
 'split_group':'LINK_5775' if r['group'] in {'P03','P26'} else r['group'],
 'photo_id':r['photo_id'],'image':r['image'],'source_sha256':sha(image),'quad_original_xy':q.tolist(),
 'text':r['candidate_text_from_prior_grouping'],'crop':target.relative_to(ROOT).as_posix(),
 'crop_sha256':sha(target),'crop_size':list(crop.size),'annotation':'assistant_visual_transcription_of_current_frame',
 'optical_review':'assistant_visual_review_pending_expanded_crop','model_predictions_used_for_annotation':False})
result={'scope':'Reading a manually located, manually oriented 4-digit suffix in one selected frame per physical parcel; not full-label reading or automatic detection',
 'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'rows':rows,'model_predictions_seen':0,
 'physical_grouping':'provisional assistant grouping; distinct parcels with suffix 5775 linked conservatively',
 'selection':'One high-resolution frame with a fully visible large four-digit suffix per provisional parcel. A21 used because A20 shows a different portion of the label. Excludes P08/P13/P24 because no comparable large suffix field was selected.',
 'source_grouping_sha256':sha(ROOT/'private/sdek_20261130/grouping_provisional.json'),
 'limits':['All original photos were previously inspected for task selection.','Annotation and grouping have not received independent human review.','This selected subset cannot establish whole-photo OCR or office operational benefit.']}
(OUT/'annotations_draft.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
page=Image.new('RGB',(1280,7*135),'#e8ecea');dr=ImageDraw.Draw(page);font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',20)
for i,r in enumerate(rows):
 x=(i%4)*320;y=(i//4)*135;dr.text((x+5,y+2),r['id']+' '+str(r['text']),font=font,fill='black')
 c=Image.open(ROOT/r['crop']);c.thumbnail((302,98));page.paste(c,(x+5,y+32))
page.save(OUT/'real_crop_review.png')
print(len(rows))
