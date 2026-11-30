"""Conservative v11 instruction-answer policy; never edits frozen datasets.

Latent truth, visibility, legibility and answerability are separate. OCR is an
observation, not proof that a person could/could not read a final image.
"""
from pathlib import Path
from collections import Counter
from copy import deepcopy
import argparse,datetime,hashlib,json,re,unicodedata
from PIL import Image

HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1]
SOURCE=PROJECT/'outputs/hybrid_logistics_dataset_v04'
OUTPUT=PROJECT/'outputs/parcel_optical_v11'
VERSION='visual-answer-policy-1.1'
REFUSAL='недостаточно данных'
INSTRUCTIONS={
 'read_destination':'Какое направление напечатано на этикетке? Если поле закрыто или текст нельзя прочитать, ответь: недостаточно данных.',
 'compare_destination':'Совпадает ли направление на этикетке с направлением в реестре? Если направление на этикетке закрыто или его нельзя прочитать, ответь: недостаточно данных.'}
INPUT_KEYS={'read_destination':{'image'},'compare_destination':{'image','manifest_destination'}}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def dump(path,data):Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def norm(text):return ' '.join(unicodedata.normalize('NFKC',text).upper().split())
def normalize_review(review,row):
    """Validate supplied review metadata. Tests must not be passed as real reviews."""
    if review is None:return None
    required={'image_id','image_sha256','reviewer','reviewed_utc','legibility'}
    if not required<=set(review):raise ValueError('Review lacks required provenance fields')
    if review['image_id']!=row['meta']['image_id'] or review['image_sha256']!=row['meta']['image_sha256']:
        raise ValueError('Review image identity/hash does not match the row')
    if not isinstance(review['reviewer'],str) or not review['reviewer'].strip():raise ValueError('Reviewer must be explicit')
    stamp=datetime.datetime.fromisoformat(review['reviewed_utc'].replace('Z','+00:00'))
    if stamp.utcoffset() is None:raise ValueError('Review timestamp must have timezone')
    if review['legibility'] not in {'readable','unreadable','unknown'}:raise ValueError('Invalid legibility')
    if review['legibility']=='readable' and not str(review.get('transcription','')).strip():
        raise ValueError('Readable review requires explicit transcription')
    return deepcopy(review)

def cover_proof(row,root=SOURCE):
    """Verify the exact v04 source cover and matching final-image identity.

    This is construction evidence for this known renderer only. It is NOT a
    generic test for darkness, blur or a parcel photo being unreadable.
    """
    if row['meta'].get('state')!='covered':return {'verified':False,'kind':'not_a_covered_construction'}
    if row['meta'].get('version')!='hybrid-logistics-0.4' or row['meta'].get('renderer')!='pinhole-deformed-triangle-zbuffer-3d':
        return {'verified':False,'kind':'unsupported_renderer_construction'}
    label=root/row['meta']['label_image'];image=root/row['inputs']['image']
    with Image.open(label) as im:
        assert im.size==(720,470),'Unexpected source label specification'
        pixels=set(im.convert('RGB').crop((18,145,703,221)).getdata())
    allowed={(52,56,58),(74,78,80)}
    verified=bool(pixels) and pixels<=allowed and sha(image)==row['meta']['image_sha256']
    return {'verified':verified,'kind':'v04_known_fully_opaque_source_field',
     'source_label_sha256':sha(label),'final_image_sha256_verified':sha(image)==row['meta']['image_sha256'],
     'source_field_rectangle_inclusive':[18,145,702,220],
     'basis':'Known v04 city occurs only in this replaced source field; full opaque colour replacement, state covered and final image identity verified. No inference from OCR failure.'}

def apply_policy(row,proof=None,review=None,ocr_observations=None):
    result=deepcopy(row);meta=result['meta'];task=meta.get('task');latent=meta.get('world_destination')
    prior_answer=result.get('outputs',{}).get('answer');proof=proof or {'verified':False}
    review=normalize_review(review,row)
    fraction=meta.get('target_visibility_fraction')
    valid_fraction=isinstance(fraction,(int,float)) and 0<=fraction<=1
    geometric_state=('unknown' if not valid_fraction else 'fully_occluded' if fraction==0 else 'fully_visible' if fraction==1 else 'partially_visible')
    status={'geometric_visibility':{'fraction':fraction,'state':geometric_state},
     'legibility':'unknown','legibility_basis':'not_reviewed','answerability':'unknown',
     'training_eligible':False,'reason_codes':[],
     'evidence':{'opaque_cover':deepcopy(proof),'human_review':review,'ocr_observations':deepcopy(ocr_observations or [])}}
    answer=None;evidence_polygon=None
    scope_ok=task in INPUT_KEYS and set(result.get('inputs',{}))==INPUT_KEYS[task] and isinstance(latent,str) and bool(latent)
    # Explicit target text in a reading question is a potential answer leak.
    # Comparison has a supplied registry city by design, but still needs visual evidence.
    leaked_read=task=='read_destination' and isinstance(latent,str) and norm(latent) in norm(result.get('instruction',''))
    if not scope_ok or leaked_read:
        status.update(answerability='unsupported_scope',legibility_basis='scope_not_established')
        status['reason_codes'].append('unsupported_inputs_or_possible_read_answer_leak')
    elif not valid_fraction:
        status['reason_codes'].append('invalid_geometric_visibility')
    elif meta.get('state')=='covered' and fraction==0 and proof.get('verified'):
        status.update(legibility='unreadable',legibility_basis='verified_complete_opaque_cover',answerability='insufficient_visual_evidence',training_eligible=True)
        status['reason_codes'].append('target_field_constructively_removed')
        answer=REFUSAL
        if review and review['legibility']=='readable':
            status.update(answerability='annotation_conflict',training_eligible=False)
            status['reason_codes'].append('readable_review_conflicts_with_verified_cover');answer=None
    elif meta.get('state')=='covered' or fraction==0:
        status.update(answerability='annotation_conflict')
        status['reason_codes'].append('covered_state_visibility_or_proof_inconsistent')
    elif review is None or review['legibility']=='unknown':
        status['reason_codes'].append('optical_legibility_not_established')
        if review:status['legibility_basis']='human_review_inconclusive'
    elif review['legibility']=='unreadable':
        status.update(legibility='unreadable',legibility_basis='explicit_human_review',answerability='insufficient_visual_evidence',training_eligible=True)
        status['reason_codes'].append('human_confirmed_unreadable');answer=REFUSAL
    else:
        status.update(legibility='readable',legibility_basis='explicit_human_transcription')
        if norm(review['transcription'])!=norm(latent):
            status.update(answerability='annotation_conflict')
            status['reason_codes'].append('transcription_disagrees_with_latent_value')
        else:
            status.update(answerability='answerable',training_eligible=True)
            status['reason_codes'].append('human_transcription_agrees_with_latent_value')
            answer=latent if task=='read_destination' else ('совпадает' if norm(review['transcription'])==norm(result['inputs']['manifest_destination']) else 'не совпадает')
            evidence_polygon=meta.get('target_polygon')
    if task in INSTRUCTIONS:result['instruction']=INSTRUCTIONS[task]
    result['outputs']={'answer':answer,'evidence_polygon':evidence_polygon,'annotation_status':status['answerability']}
    result['field_status']=status
    meta['source_answerability_policy']=meta.get('answerability_policy')
    meta['source_legibility_review_status']=meta.get('legibility_review_status')
    meta['answerability_policy']='Separate latent truth, geometric visibility and optical legibility; unknown answers withheld. OCR observations do not certify legibility.'
    meta['legibility_review_status']=status['legibility_basis']
    meta.update(latent_value=latent,previous_unverified_answer=prior_answer,answer_policy_version=VERSION,
     policy_scope='Use inputs/instruction/qualified outputs only for learning. Never feed meta.latent_value or previous_unverified_answer to the model.',
     source_instruction=row.get('instruction'),source_annotation_status=row.get('outputs',{}).get('annotation_status'))
    return result

def load_reviews(path):
    if path is None:return {}
    value=read(path);reviews=value['reviews']
    if not isinstance(reviews,list):raise ValueError('reviews must be a list')
    indexed={}
    for r in reviews:
        key=r['image_id']
        if key in indexed:raise ValueError('Duplicate image review')
        indexed[key]=r
    return indexed

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=SOURCE);p.add_argument('--output',type=Path,default=OUTPUT)
    p.add_argument('--reviews',type=Path);p.add_argument('--ocr-evidence',type=Path);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    destination=args.output/'corrected_annotations.jsonl'
    if destination.exists():raise FileExistsError('Frozen output exists. Use another output directory for a reviewed revision.')
    reviews=load_reviews(args.reviews);ocr={} if args.ocr_evidence is None else read(args.ocr_evidence).get('by_image_id',{})
    corrected=[];source_hashes={};seen_images=set();proof_cache={};image_hash_cache={};counts=Counter();split_counts=Counter()
    for split in ['train','validation','test']:
        path=args.source/(split+'.jsonl');source_hashes[str(path)]=sha(path)
        for line in path.read_text(encoding='utf-8').splitlines():
            if not line:continue
            row=json.loads(line);key=row['meta']['image_id'];seen_images.add(key)
            if key not in image_hash_cache:image_hash_cache[key]=sha(args.source/row['inputs']['image'])
            assert image_hash_cache[key]==row['meta']['image_sha256'],'Final image identity does not match source annotation'
            if key not in proof_cache:proof_cache[key]=cover_proof(row,args.source)
            changed=apply_policy(row,proof_cache[key],reviews.get(key),ocr.get(key,[]));corrected.append(changed)
            counts[changed['field_status']['answerability']]+=1
            split_counts[split,changed['field_status']['answerability']]+=1
    if set(reviews)-seen_images:raise ValueError('Review IDs do not exist in source')
    with destination.open('w',encoding='utf-8') as f:
        for row in corrected:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    for path,h in source_hashes.items():assert sha(path)==h,'Frozen input changed'
    report={'version':VERSION,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
     'scope':'Annotation correction only; no OCR inference, human review fabrication, model fitting or old dataset mutation.',
     'source_rows':len(corrected),'source_unique_images':len(seen_images),'answerability_counts':dict(counts),
     'by_split':{f'{a}:{b}':n for (a,b),n in split_counts.items()},
     'human_review_images_supplied':len(reviews),'ocr_evidence_images_supplied':len(ocr),
     'concrete_text_answers':sum(r['field_status']['answerability']=='answerable' for r in corrected),
     'refusal_answers':sum(r['outputs']['answer']==REFUSAL for r in corrected),
     'null_unknown_or_conflicting_answers':sum(r['outputs']['answer'] is None for r in corrected),
     'source_unverified_concrete_answers_withheld':sum(r['meta']['state']!='covered' and r['outputs']['answer'] is None for r in corrected),
     'release_readiness':'NOT_A_COMPLETE_TRAINING_SET: without readable reviews, eligible examples are only verified occlusion refusals. Do not train an always-refuse model from this subset.',
     'checks':{'old_annotation_files_sha256_unchanged':True,'unknown_not_mapped_to_refusal':all(r['outputs']['answer'] is None for r in corrected if r['field_status']['answerability']=='unknown'),
      'ocr_does_not_determine_legibility':True,'all864_final_image_hashes_verified':len(image_hash_cache)==864,'source_opaque_covers_pixel_checked':sum(p.get('verified',False) for p in proof_cache.values())},
     'source_sha256':source_hashes,'output_sha256':sha(destination),'policy_code_sha256':sha(__file__),
     'known_renderer_code_sha256':sha(PROJECT/'work/hybrid_dataset/generate_damaged.py'),
     'reviews_source_sha256':None if args.reviews is None else sha(args.reviews),
     'ocr_source_sha256':None if args.ocr_evidence is None else sha(args.ocr_evidence)}
    dump(args.output/'answer_policy_report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['source_sha256','by_split']},ensure_ascii=False))

if __name__=='__main__':main()
