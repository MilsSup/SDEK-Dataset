"""Read back geometry control, without OCR/model calls or image generation."""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/parcel_optical_v11'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
m=json.loads((OUT/'mesh_control_manifest.json').read_text(encoding='utf-8'))
assert m['records_count']==30 and len({r['family'] for r in m['records']})==30
assert sha(OUT/'render_manifest.json')==m['source_render_manifest_sha256']
checked=0;gridfiles=0;error=0
for r in m['records']:
 for key,value in r['sha256'].items():
  p=OUT/r[key];assert sha(p)==value
  with Image.open(p) as image:assert image.size==(685,76)
  checked+=1
 p=OUT/r['sampling_grid_path'];assert sha(p)==r['sampling_grid_sha256'];gridfiles+=1
 with np.load(p) as g:
  for key in ['map_native','map_high','native_screen_projection','high_screen_projection','source_label_xy']:assert g[key].shape==(76,685,2)
  assert np.isfinite(g['map_native']).all() and np.isfinite(g['map_high']).all()
  e=float(np.max(np.abs(g['high_screen_projection']-3*g['native_screen_projection'])));assert e<.001;error=max(error,e)
  assert np.max(np.abs(g['map_native']-(g['native_screen_projection']-.5)))<.001
  assert np.max(np.abs(g['map_high']-(g['high_screen_projection']-.5)))<.001
  assert np.array_equal(g['source_label_xy'][0,0],[18,145]) and np.array_equal(g['source_label_xy'][-1,-1],[702,220])
assert checked==90 and gridfiles==30
result={'status':'PASS','new_fields_read_back':checked,'sampling_grid_files_verified':gridfiles,'same30families':True,
 'frozen_render_manifest_unchanged':True,'max_float32_grid_scale_error':error,
 'all_fields_same_size':[685,76],'field_sha256_verified':True,'grid_sha256_verified':True,
 'source_manifest_sha256':sha(OUT/'mesh_control_manifest.json'),'new_renders':0,'ocr_or_models_called':0,
 'limits':'Checks geometry/algebra and file integrity; not optical/human legibility or automatic real-image rectification.'}
(OUT/'mesh_control_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result,ensure_ascii=False))
