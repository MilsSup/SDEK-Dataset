from pathlib import Path
import urllib.request,json,hashlib,zipfile,ast,time,sys
HERE=Path(__file__).resolve().parent
OUT=HERE/'pretrained'
OUT.mkdir(parents=True,exist_ok=True)
def fetch(url,path):
    if path.exists(): return
    req=urllib.request.Request(url,headers={'User-Agent':'SDEK-local-research/1.0'})
    with urllib.request.urlopen(req,timeout=45) as r, path.open('wb') as f:
        while data:=r.read(1024*1024):f.write(data)
    print(path.name,path.stat().st_size,flush=True)
base='https://raw.githubusercontent.com/JaidedAI/EasyOCR/master/'
for remote,local in [('easyocr/config.py','config.py'),('easyocr/model/modules.py','modules.py'),('easyocr/model/vgg_model.py','vgg_model.py'),('LICENSE','LICENSE')]:
    fetch(base+remote,OUT/local)
tree=ast.parse((OUT/'config.py').read_text(encoding='utf-8'))
models=next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='recognition_models' for t in n.targets))
def item(node,key):return next(v for k,v in zip(node.keys,node.values) if ast.literal_eval(k)==key)
model=ast.literal_eval(item(item(models,'gen2'),'english_g2'))
fetch(model['url'],OUT/'english_g2.zip')
with zipfile.ZipFile(OUT/'english_g2.zip') as z:
    data=z.read('english_g2.pth')
assert hashlib.md5(data).hexdigest()==model['md5sum'],'Official model MD5 mismatch'
(OUT/'english_g2.pth').write_bytes(data)
manifest={'source':'JaidedAI/EasyOCR official repository and release v1.3','model':model,'fetched_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
 'files':{p.name:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in OUT.iterdir() if p.is_file()}}
(OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print('Official MD5 verified; pretrained source frozen',flush=True)
