from pathlib import Path
import json,hashlib,zipfile,shutil

ROOT=Path(__file__).resolve().parents[2];DATA=ROOT/'outputs/parcel_reuse_v05'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
audit=json.loads((DATA/'engineering_readback_v05.json').read_text(encoding='utf-8'))
assert audit.get('passed',audit.get('engineering_audit_passed',False)),audit.keys()
ui=json.loads((DATA/'viewer_ui_validation.json').read_text(encoding='utf-8'));assert ui['passed']
rows=json.loads((DATA/'renders/records.json').read_text(encoding='utf-8'));assert len(rows)==48
items=json.loads((DATA/'viewer_items.json').read_text(encoding='utf-8'));assert len(items)==48
for r in items:assert (DATA/r['image']).is_file()
for split in ['train','validation','test']:
 for line in (DATA/f'{split}.jsonl').read_text(encoding='utf-8').splitlines():
  r=json.loads(line);assert (DATA/r['inputs']['image']).is_file();assert (DATA/r['outputs']['evidence_mask']).is_file()
  assert r['meta']['target_label_id'] in r['instruction']
for name in ['gallery_parcel_v05.py','package_parcel_v05.py']:
 shutil.copy2(Path(__file__).with_name(name),DATA/name)
manifest=DATA/'release_manifest.json'
files=sorted(p for p in DATA.rglob('*') if p.is_file() and p!=manifest and not any(part in {'__pycache__','node_modules'} or part.startswith('.') for part in p.relative_to(DATA).parts) and p.suffix not in {'.pyc','.blend1'})
entries=[{'path':p.relative_to(DATA).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in files]
manifest.write_text(json.dumps({'version':'parcel-reuse-0.5','images':48,'instruction_records':96,'paid_api_calls':0,'uses_user_photos':False,'blender_binary_included':False,'files':entries},ensure_ascii=False,indent=2),encoding='utf-8')
archive=ROOT/'outputs/Коробки этикетки скотч и надрывы v05.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
 for p in files+[manifest]:z.write(p,p.relative_to(DATA.parent).as_posix())
with zipfile.ZipFile(archive) as z:
 assert not z.testzip()
 for e in entries:assert hashlib.sha256(z.read(DATA.name+'/'+e['path'])).hexdigest()==e['sha256']
digest=sha(archive);(ROOT/'outputs/Упаковка v05 SHA256.txt').write_text(digest+'  '+archive.name+'\n',encoding='utf-8')
print(json.dumps({'archive':str(archive),'mb':round(archive.stat().st_size/1024**2,1),'images':48,'files':len(files)+1,'sha256':digest},ensure_ascii=False))
