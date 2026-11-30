"""Safe entry to fresh high-resolution renders plus conservative annotations.

Runs the unedited v04 renderer in memory. Pixel resolution/focal are scaled
together; the native framing/world camera/geometry/content/light are retained.
The renderer's latent-reference annotations are archived, never exposed as
qualified instruction answers. No OCR output promotes a label automatically.
"""
from pathlib import Path
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace
import argparse,hashlib,importlib.util,json,sys,shutil,time
import numpy as np
from PIL import Image,ImageDraw,ImageFont

HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1]
sys.path.insert(0,str(PROJECT/'work/evaluation_v11'))
from answer_policy import apply_policy,cover_proof,VERSION as POLICY_VERSION
NATIVE=(768,640)
CORE=PROJECT/'work/hybrid_dataset/generate_damaged.py'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def load_core():
    sys.path.insert(0,str(CORE.parent))
    spec=importlib.util.spec_from_file_location('v04_frozen_reference',CORE)
    g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g);return g

def native_damaged_camera(g,scene):
    """Same pure camera fit as v04.prepare_render, without raster work."""
    camera=np.array(scene['camera'],float);h=scene['dimensions'][2];center=np.array([0,0,h*.47])
    vertices=np.concatenate([g.damage.face_grid(scene,face,resolution=12)[0] for face in ['top','front','back','left','right','bottom']])
    focal=scene['native_focal_px']
    for _ in range(12):
        fwd=g.norm(center-camera);right=g.norm(np.cross(fwd,[0,0,1]));up=np.cross(right,fwd)
        local=vertices-camera;depth=local@fwd
        ext=np.column_stack([focal*(local@right)/depth,focal*(local@up)/depth])
        ratio=float(np.max(np.abs(ext)/np.array([NATIVE[0]*.46,NATIVE[1]*.46])))
        if ratio<=1:break
        camera=center+(camera-center)*(ratio*1.02)
    return camera,vertices,center

def configure_scaled_renderer(g,scale):
    native_make=g.make_scene;original_prepare=g.prepare_render
    high=(NATIVE[0]*scale,NATIVE[1]*scale);checks=[]
    def make_scene(template,number,epoch):
        # v04.make_scene_base itself uses SIZE while fitting the initial camera.
        # Build that native world-camera first, then scale ONLY focal and canvas.
        g.SIZE=NATIVE
        try:scene=native_make(template,number,epoch)
        finally:g.SIZE=high
        scene['native_focal_px']=scene['focal_px'];scene['focal_px']*=scale
        scene['render_scale']=scale
        return scene
    def prepare(scene,card):
        camera,vertices,center=native_damaged_camera(g,scene)
        scene['camera']=camera.tolist()
        cache=original_prepare(scene,card)
        assert np.allclose(scene['camera'],camera,rtol=0,atol=1e-9),'High-resolution prepare changed native world camera'
        fwd=g.norm(center-camera);right=g.norm(np.cross(fwd,[0,0,1]));up=np.cross(right,fwd)
        local=vertices-camera;z=local@fwd
        native=np.column_stack([NATIVE[0]/2+scene['native_focal_px']*(local@right)/z,
          NATIVE[1]/2-scene['native_focal_px']*(local@up)/z])
        actual,_=cache[5](vertices);error=float(np.abs(actual-native*scale).max())
        assert error<1e-7,'Projection does not equal scale times native projection'
        check={'scene_id':scene['scene_id'],'scale':scale,'native_size':list(NATIVE),'actual_size':list(high),
          'world_camera_unchanged_from_native_fit':True,'native_focal_px':scene['native_focal_px'],'actual_focal_px':scene['focal_px'],
          'max_scaled_projection_error_px':error,'native_camera':camera.tolist()}
        checks.append(check);scene['resolution_control']=check
        return cache
    g.SIZE=high;g.make_scene=make_scene;g.prepare_render=prepare
    return checks

def correct_new_annotations(out):
    raw=out/'raw_reference';raw.mkdir()
    refs={};all_rows=[];proofs={};counts=Counter();source_hashes={}
    for split in ['train','validation','test']:
        original=out/(split+'.jsonl');source_hashes[split]=sha(original)
        archived=raw/original.name;original.replace(archived)
        rows=[json.loads(s) for s in archived.read_text(encoding='utf-8').splitlines() if s]
        corrected=[]
        for row in rows:
            key=row['meta']['image_id']
            if key not in proofs:proofs[key]=cover_proof(row,out)
            q=apply_policy(row,proof=proofs[key]);q['meta']['raw_reference']=archived.relative_to(out).as_posix()
            corrected.append(q);all_rows.append(q);counts[q['field_status']['answerability']]+=1
        original.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in corrected),encoding='utf-8')
        refs[split]=len(corrected)
    for name in ['test_inputs_only.jsonl','metrics.json','manifest.json','contact_sheet.jpg']:
        path=out/name
        if path.exists():path.replace(raw/name)
    (out/'test_inputs_only.jsonl').write_text(''.join(json.dumps({k:r[k] for k in ['id','instruction','inputs']},ensure_ascii=False)+'\n' for r in all_rows if r['meta']['split']=='test'),encoding='utf-8')
    # The v04 preview printed latent answers. Its reference copy is archived;
    # the public preview must display only the corrected policy's actual status.
    by_scene={}
    for row in all_rows:
        if row['meta']['task']=='read_destination':by_scene.setdefault(row['meta']['scene_id'],{})[row['meta']['state']]=row
    chosen=[by_scene[key] for key in sorted(by_scene)[:4]]
    sheet=Image.new('RGB',(1152,65+len(chosen)*365),'white');draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',20)
    draw.text((12,12),'v11: fresh raster; optical readability remains unreviewed',font=font,fill='black')
    for j,states in enumerate(chosen):
        for i,state in enumerate(['match','mismatch','covered']):
            row=states[state];im=Image.open(out/row['inputs']['image']).convert('RGB');im.thumbnail((384,320))
            x,y=i*384,60+j*365;sheet.paste(im,(x,y))
            label=f"{state}: answer=null (unknown)" if row['outputs']['answer'] is None else f"{state}: verified refusal"
            draw.text((x+7,y+323),label,font=font,fill='black')
    sheet.save(out/'contact_sheet.jpg',quality=92)
    # The copied v04 generate.py would silently create unsafe latent labels.
    # Retain its exact bytes only under a clearly reference-only name.
    (out/'generate.py').replace(out/'reference_core.py')
    shutil.copy2(Path(__file__),out/'generate.py')
    shutil.copy2(HERE/'answer_policy.py',out/'answer_policy.py')
    report={'answer_policy_version':POLICY_VERSION,'instruction_records':len(all_rows),'by_split':refs,
      'answerability_counts':dict(counts),'human_review_records':0,'ocr_legibility_promotions':0,
      'unknown_answers_null':all(r['outputs']['answer'] is None for r in all_rows if r['field_status']['answerability']=='unknown'),
      'covered_refusal_images_constructively_verified':sum(p.get('verified',False) for p in proofs.values()),
      'raw_reference_annotation_sha256':source_hashes,
      'release_readiness':'NOT_A_COMPLETE_BALANCED_TRAINING_SET: visible fields remain unknown; eligible automatic examples are verified covered refusals only.',
      'safe_entrypoint':'generate.py runs v11 safe adapter within the original project; reference_core.py is frozen source for provenance only, not the advertised entrypoint.'}
    save(out/'annotation_policy_report.json',report)
    return report,all_rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--assets',type=Path,default=PROJECT/'outputs/hybrid_logistics_dataset_v04/assets')
    p.add_argument('--render-scale','--scale',type=int,default=3)
    p.add_argument('--templates',type=int,default=1);p.add_argument('--template-start',type=int,default=0)
    p.add_argument('--scenes-per-template',type=int,default=1);p.add_argument('--epoch',type=int,default=11)
    args=p.parse_args();out=args.out.resolve()
    if out.exists():raise FileExistsError('Safe adapter requires a fresh, nonexistent --out directory')
    if not 1<=args.render_scale<=4:raise ValueError('Render scale must be1..4')
    frozen_sha=sha(CORE);started=time.perf_counter();g=load_core();checks=configure_scaled_renderer(g,args.render_scale)
    native_stats=g.generate(SimpleNamespace(out=out,assets=args.assets,epoch=args.epoch,templates=args.templates,
      template_start=args.template_start,scenes_per_template=args.scenes_per_template))
    report,rows=correct_new_annotations(out)
    frames=[]
    for path in sorted((out/'images').glob('*.png')):
        with Image.open(path) as im:assert im.size==(768*args.render_scale,640*args.render_scale)
        frames.append({'path':path.relative_to(out).as_posix(),'sha256':sha(path)})
    assert sha(CORE)==frozen_sha,'Frozen original renderer changed'
    metrics={'version':'safe-logistics-v11','actual_native_raster_render':True,'interpolation_of_previous_rgb':False,
      'source_resolution':list(NATIVE),'image_resolution':[x*args.render_scale for x in NATIVE],
      'base_scenes':len(checks),'images':len(frames),'instruction_records':len(rows),'projection_checks':checks,
      'answerability_counts':report['answerability_counts'],'fully_covered_refusal_proof':report['covered_refusal_images_constructively_verified'],
      'api_calls':0,'trained_models':0,'ocr_claims':False,'source_renderer_sha256_unchanged':frozen_sha,
      'safe_adapter_sha256':sha(__file__),'answer_policy_sha256':sha(HERE/'answer_policy.py'),
      'seconds':round(time.perf_counter()-started,3),'release_readiness':report['release_readiness'],
      'scope_limits':['World camera/geometry/content/light parameters preserved under canvas/focal scaling. Screen-space background noise is newly sampled at the new raster resolution.',
        'Higher resolution does not certify human readability; visible text answers remain withheld.',
        'This is synthetic engineering construction, not OCR/VLM training benefit or photorealism proof.']}
    save(out/'metrics.json',metrics)
    (out/'README.md').write_text('# Безопасный генератор v11\n\nНовый реальный raster render с пропорциональными SIZE и focal_px; не увеличение старых PNG.\n\n'+
      'train/validation/test.jsonl исправлены: оптическая читаемость неизвестна — answer=null; только конструктивно полностью закрытое поле получает отказ. OCR и человек не вымышлены. Это ещё не полный сбалансированный учебный набор.\n\n'+
      'raw_reference/ содержит непроверенные внутренние аннотации v04 для аудита, не для обучения. reference_core.py — исходный renderer, не безопасная точка входа. generate.py — безопасный адаптер v11; работает внутри исходного проекта.\n\n'+
      'Пример из корня проекта:\n\n```powershell\npython work/evaluation_v11/generate_safe.py --out outputs/new_safe_run --templates 1 --scenes-per-template 1 --epoch 11 --render-scale 3\n```\n\n'+
      'Старые выпуски не изменяются.\n',encoding='utf-8')
    # Fresh manifest reflects corrected layout; old pre-policy manifest remains reference-only.
    save(out/'manifest.json',{'version':'safe-logistics-v11','configuration':vars(args)|{'out':str(out),'assets':str(args.assets)},
      'files':[{'path':p.relative_to(out).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json'],
      'metrics_sha256':sha(out/'metrics.json'),'safe_entrypoint':'generate.py','not_complete_training_set':True})
    print(json.dumps(metrics,ensure_ascii=False))

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    main()
