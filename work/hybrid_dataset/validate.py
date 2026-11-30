"""Independent readback audit of delivered artifacts, including real decoding."""
from pathlib import Path
import argparse,json,hashlib,sys
from collections import Counter
import numpy as np
from PIL import Image

deps=Path(__file__).resolve().parent/'deps'
if deps.exists():sys.path.insert(0,str(deps))
try:import zxingcpp
except ImportError:zxingcpp=None

def read_rows(root):
    return [json.loads(line) for split in ['train','validation','test'] for line in (root/f'{split}.jsonl').read_text(encoding='utf-8').splitlines()]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def signed_area(q):
    a=np.asarray(q);return float(np.sum(a[:,0]*np.roll(a[:,1],-1)-np.roll(a[:,0],-1)*a[:,1])/2)

def audit(root,other):
    rows=read_rows(root); unique={r['meta']['image_id']:r for r in rows}
    checks=Counter()
    for r in rows:
        assert (root/r['inputs']['image']).exists(); checks['record_files_exist']+=1
        assert digest(root/r['inputs']['image'])==r['meta']['image_sha256']; checks['record_image_hash_matches']+=1
        if r['meta']['task']=='read_destination':
            assert set(r['inputs'])=={'image'};checks['reading_records_without_registry_hint']+=1
        assert signed_area(r['meta']['target_polygon'])>0;checks['projection_orientation_non_mirrored']+=1
        assert 'outputs' not in r['inputs'] and 'meta' not in r['inputs']
        if 'label_geometry' in r['meta']:
            g=r['meta']['label_geometry'];w,d,h=np.asarray(r['meta']['box_size_mm'])/100
            normal={'top':[0,0,1],'front':[0,-1,0],'right':[1,0,0]}[g['surface']]
            assert np.allclose(g['normal_world'],normal)
            assert np.allclose(np.cross(g['v_axis_world'],g['u_axis_world']),normal)
            origin=np.asarray(g['origin_world']);u=np.asarray(g['u_axis_world']);v=np.asarray(g['v_axis_world'])
            pw,ph=np.asarray(g['size_mm'])/100
            corners=np.array([origin+x*pw*u+y*ph*v for x,y in [(0,0),(1,0),(1,1),(0,1)]])
            assert np.all(corners>=np.array([-w/2,-d/2,0])-1e-6)
            assert np.all(corners<=np.array([w/2,d/2,h])+1e-6)
            axis,value={'top':(2,h),'front':(1,-d/2),'right':(0,w/2)}[g['surface']]
            assert np.allclose(corners[:,axis],value)
            assert abs(pw/ph-720/470)<1e-6
            checks['external_surface_physical_fit_and_aspect_ratio']+=1
    orig_pass=0;orig_total=0;rendered_pass=0
    for r in unique.values():
        visible=np.asarray(Image.open(root/r['meta']['visible_field_mask']).convert('L'))>127
        full=np.asarray(Image.open(root/r['meta']['full_field_mask']).convert('L'))>127
        assert full.sum()>0
        assert np.logical_and(visible,~full).sum()==0
        assert visible.sum()==(0 if r['meta']['state']=='covered' else full.sum())
        checks['field_mask_readback_checks']+=1
        if zxingcpp is not None:
            orig_total+=1
            codes=[v.text for v in zxingcpp.read_barcodes(Image.open(root/r['meta']['label_image']))]
            if r['meta']['shipment_id'] in codes:orig_pass+=1
            codes=[v.text for v in zxingcpp.read_barcodes(Image.open(root/r['inputs']['image']))]
            if r['meta']['shipment_id'] in codes:rendered_pass+=1
    if orig_total:assert orig_pass==orig_total
    pbr=[]
    if (root/'pbr/pbr_records.json').exists():
        for r in json.loads((root/'pbr/pbr_records.json').read_text(encoding='utf-8')):
            full=np.asarray(Image.open(root/'pbr'/r['target_mask_files']['full']).convert('L'))>127
            vis=np.asarray(Image.open(root/'pbr'/r['target_mask_files']['visible']).convert('L'))>127
            assert full.sum()>0
            assert np.logical_and(vis,~full).sum()==0
            ratio=float(vis.sum()/full.sum())
            if r['state']=='covered':assert vis.sum()==0, 'Covered PBR field remains visible'
            else:assert np.array_equal(full,vis)
            assert signed_area(r['target_polygon_approx'])>0
            hits=[v.text for v in zxingcpp.read_barcodes(Image.open(root/'pbr'/r['image']))] if zxingcpp else []
            pbr.append({'image':r['image'],'visible_field_fraction':round(ratio,8),'source_geometry_orientation_preserved':True,
                        'decoded_barcodes':hits,'mask_area_pixels':int(full.sum())})
    epoch=None
    if other:
        rows2=read_rows(other)
        a={r['meta']['image_id']:r['meta']['image_sha256'] for r in rows if r['meta']['split']!='train'}
        b={r['meta']['image_id']:r['meta']['image_sha256'] for r in rows2 if r['meta']['split']!='train'}
        assert a==b
        at={r['meta']['image_sha256'] for r in rows if r['meta']['split']=='train'}
        bt={r['meta']['image_sha256'] for r in rows2 if r['meta']['split']=='train'}
        assert not at&bt
        epoch={'heldout_images_compared':len(a),'all_heldout_bytes_identical':True,'train_images_each_epoch':len(at),
            'train_shared_image_hashes':len(at&bt),'other_epoch':str(other.name)}
    return {'engineering_audit_passed':True,'records':len(rows),'unique_images':len(unique),'checks':dict(checks),
        'barcode_decoder':'zxing-cpp' if zxingcpp else 'not installed; decode checks skipped',
        'source_labels_decoded':orig_pass,'source_labels_checked':orig_total,'rendered_images_decoded':rendered_pass,
        'pbr_masks':pbr,'epoch_regeneration':epoch,'real_photo_transfer_tested':False,'legibility_judged_by_people':False}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--other-epoch',type=Path);args=p.parse_args()
    result=audit(args.dataset.resolve(),args.other_epoch.resolve() if args.other_epoch else None)
    (args.dataset/'independent_readback_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8');print(json.dumps(result,ensure_ascii=False,indent=2))
