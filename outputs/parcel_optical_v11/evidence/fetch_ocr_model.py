"""Fetch public OCR weights only; no image upload or inference."""
from pathlib import Path
import json,hashlib,urllib.request,datetime
HERE=Path(__file__).resolve().parent;OUT=HERE/'ocr_model';OUT.mkdir(exist_ok=True)
def get(url):
 req=urllib.request.Request(url,headers={'User-Agent':'LocalParcelOpticalDiagnostic/1.0'})
 with urllib.request.urlopen(req,timeout=45) as response:
  b=response.read(32_000_001);assert len(b)<=32_000_000;return b
def sha(b):return hashlib.sha256(b).hexdigest()
commit=json.loads(get('https://api.github.com/repos/tesseract-ocr/tessdata_fast/commits/main'))['sha']
files=[]
for name in ['rus.traineddata','LICENSE']:
 url=f'https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/{commit}/{name}'
 path=OUT/name;data=get(url);path.write_bytes(data);files.append({'name':name,'source':url,'bytes':len(data),'sha256':sha(data)})
m={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source':'https://github.com/tesseract-ocr/tessdata_fast',
 'commit':commit,'language':'rus','type':'fixed pretrained integer LSTM; no finetuning','license':'Apache-2.0','files':files}
(OUT/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'commit':commit,'files':files}))
