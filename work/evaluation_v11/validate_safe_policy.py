"""Artifact and boundary validation of v11 policy/safe render; no fit or OCR."""
from pathlib import Path
from collections import Counter
import json,hashlib,subprocess,sys
from PIL import Image
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1]
OUT=PROJECT/'outputs/parcel_optical_v11';SMOKE=PROJECT/'outputs/parcel_safe_v11_smoke_v2'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(p):return [json.loads(s) for s in Path(p).read_text(encoding='utf-8').splitlines() if s]
report=read(OUT/'answer_policy_report.json');ann=rows(OUT/'corrected_annotations.jsonl')
assert len(ann)==1728 and sha(OUT/'corrected_annotations.jsonl')==report['output_sha256']
assert report['policy_code_sha256']==sha(HERE/'answer_policy.py')
for path,h in report['source_sha256'].items():assert sha(path)==h
counts=Counter(r['field_status']['answerability'] for r in ann)
assert counts=={'unknown':1152,'insufficient_visual_evidence':576}
for r in ann:
    status=r['field_status']
    if status['answerability']=='unknown':assert r['outputs']['answer'] is None and not status['training_eligible'] and status['legibility']=='unknown'
    else:assert r['outputs']['answer']=='недостаточно данных' and status['legibility_basis']=='verified_complete_opaque_cover' and status['evidence']['opaque_cover']['verified']
    assert status['evidence']['human_review'] is None and status['evidence']['ocr_observations']==[]
    assert r['meta']['answerability_policy']!='fully opaque cover only; no inference of partial/blurred legibility'
manifest=read(SMOKE/'manifest.json');metric=read(SMOKE/'metrics.json')
for f in manifest['files']:assert sha(SMOKE/f['path'])==f['sha256'],f['path']
assert sha(SMOKE/'generate.py')==sha(HERE/'generate_safe.py')==metric['safe_adapter_sha256']
assert sha(SMOKE/'reference_core.py')==sha(PROJECT/'work/hybrid_dataset/generate_damaged.py')==metric['source_renderer_sha256_unchanged']
assert sha(SMOKE/'answer_policy.py')==sha(HERE/'answer_policy.py')
smoke_rows=[]
for split in ['train','validation','test']:smoke_rows+=rows(SMOKE/(split+'.jsonl'))
assert len(smoke_rows)==6
assert Counter(r['field_status']['answerability'] for r in smoke_rows)=={'unknown':4,'insufficient_visual_evidence':2}
images=list((SMOKE/'images').glob('*.png'));assert len(images)==3
for p in images:
    with Image.open(p) as im:assert im.size==(2304,1920)
for c in metric['projection_checks']:
    assert c['world_camera_unchanged_from_native_fit'] and c['max_scaled_projection_error_px']<1e-7
    assert abs(c['actual_focal_px']/c['native_focal_px']-3)<1e-12
before_manifest=sha(SMOKE/'manifest.json')
collision=subprocess.run([sys.executable,str(HERE/'generate_safe.py'),'--out',str(SMOKE)],capture_output=True,text=True)
assert collision.returncode!=0 and 'FileExistsError' in collision.stderr and sha(SMOKE/'manifest.json')==before_manifest
tests=subprocess.run([sys.executable,str(HERE/'test_answer_policy.py')],capture_output=True,text=True)
assert tests.returncode==0 and 'Ran 18 tests' in tests.stderr and 'OK' in tests.stderr
result={'status':'PASS','policy_rows':len(ann),'policy_counts':dict(counts),'human_reviews_fabricated':0,
 'ocr_observations_used_to_promote_answers':0,'old_annotation_hashes_unchanged':True,
 'all_smoke_manifest_hashes_verified':True,'safe_public_entrypoint_hash_verified':True,
 'unsafe_legacy_preview_archived':(SMOKE/'raw_reference/contact_sheet.jpg').exists(),
 'real_3x_raster_smoke_images':3,'image_size':[2304,1920],'smoke_counts':{'unknown':4,'verified_covered_refusal':2},
 'max_scaled_projection_error_px':max(c['max_scaled_projection_error_px'] for c in metric['projection_checks']),
 'fresh_output_collision_rejected_without_mutation':True,'boundary_unit_tests_passed':18,
 'checks_scope':'Policy/artifact checks, not OCR legibility or training benefit.',
 'smoke_manifest_sha256':sha(SMOKE/'manifest.json'),'policy_report_sha256':sha(OUT/'answer_policy_report.json')}
(OUT/'answer_policy_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result,ensure_ascii=False))
