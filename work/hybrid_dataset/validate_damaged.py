"""Read back damaged-parcel release files, masks, references and decoder output.

No human legibility, OCR model quality, mechanical realism, or company benefit
is inferred from these checks. Geometry checks inspect the supplied scene and
module; they do not establish real-world damage probabilities.
"""
from pathlib import Path
import argparse,hashlib,json,sys,time,importlib.util
from collections import Counter,defaultdict
import numpy as np
from PIL import Image,ImageFilter

deps=Path(__file__).resolve().parent/'deps'
if deps.exists():sys.path.insert(0,str(deps))
try:import zxingcpp
except ImportError:zxingcpp=None

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def json_file(path):return json.loads(path.read_text(encoding='utf-8'))
def rows_file(path):return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]
def binary_mask(path,pbr=False):
    # Blender reads PNG sRGB into linear pixels before applying >0.5. For an
    # 8-bit sRGB channel the equivalent threshold is >=188. Main masks are 0/255.
    a=np.asarray(Image.open(path).convert('RGB'))
    return a.max(axis=2)>=(188 if pbr else 128)
def inside(root,relative):
    p=(root/relative).resolve()
    if not p.is_relative_to(root.resolve()):raise AssertionError('Path escapes release: '+str(relative))
    assert p.is_file(),'Missing file: '+str(relative)
    return p

def physical_label(meta):
    g=meta['label_geometry'];w,d,h=np.asarray(meta['box_size_mm'],float)/100
    width,height=np.asarray(g['size_mm'],float)/100
    assert np.isfinite([w,d,h,width,height]).all() and min(w,d,h,width,height)>0
    assert abs(width/height-720/470)<1e-6
    o=np.asarray(g['origin_world'],float);u=np.asarray(g['u_axis_world'],float);v=np.asarray(g['v_axis_world'],float)
    n=np.asarray(g['normal_world'],float)
    assert np.isfinite(np.concatenate([o,u,v,n])).all()
    assert np.allclose([np.linalg.norm(u),np.linalg.norm(v),np.linalg.norm(n)],1)
    assert np.allclose(np.cross(v,u),n)
    axis,plane,normal={'top':(2,h,[0,0,1]),'front':(1,-d/2,[0,-1,0]),'right':(0,w/2,[1,0,0])}[g['surface']]
    assert np.allclose(n,normal)
    corners=np.array([o+x*width*u+y*height*v for x,y in [(0,0),(1,0),(1,1),(0,1)]])
    assert np.allclose(corners[:,axis],plane)
    assert np.all(corners>=np.array([-w/2,-d/2,0])-1e-7)
    assert np.all(corners<=np.array([w/2,d/2,h])+1e-7)

def visibility_answer(answer,visible,full,state):
    if state=='covered':assert visible==0
    if visible==0:assert answer=='недостаточно данных'
    elif visible<full:assert answer is None,'Partial geometric visibility must withhold the answer'
    else:assert answer is not None

def geometry_sanity(root,scenes):
    path=root/'damage_geometry.py'
    if not path.exists():return {'performed':False,'reason':'No supplied geometry module'}
    spec=importlib.util.spec_from_file_location('release_damage_geometry_readback',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    count=0;minimum_volume=float('inf');moved=0
    for scene in scenes.values():
        edge_counts=Counter();volume=0.;distances=[]
        for face in ['top','front','back','left','right','bottom']:
            vertices,uv,triangles=module.face_grid(scene,face,resolution=4)
            vertices=np.asarray(vertices,float);triangles=np.asarray(triangles,int)
            assert np.isfinite(vertices).all() and vertices[:,2].min()>=-1e-7
            distances.append(np.linalg.norm(vertices-module.face_base_points(scene,face,uv),axis=1).max())
            for tri in triangles:
                xyz=vertices[tri]
                volume+=float(np.dot(xyz[0],np.cross(xyz[1],xyz[2]))/6)
                for a,b in [(0,1),(1,2),(2,0)]:
                    pa=tuple(np.round(xyz[a],9));pb=tuple(np.round(xyz[b],9))
                    assert pa!=pb,'Degenerate supplied mesh edge'
                    edge_counts[tuple(sorted([pa,pb]))]+=1
        assert volume>0,'Supplied closed mesh must have positive outward signed volume'
        assert set(edge_counts.values())=={2},'Supplied six face meshes do not form a closed shared-edge manifold'
        minimum_volume=min(minimum_volume,volume)
        if scene['damage']['effects']['geometry']:
            assert max(distances)>1e-7,'Declared geometric defect did not move sampled vertices'
            moved+=1
        count+=1
    return {'performed':True,'scene_families_checked':count,'geometrically_changed_families':moved,
        'mesh_resolution_for_sanity':4,'all_mesh_edges_shared_twice':True,'minimum_signed_volume_world_units3':round(minimum_volume,7),
        'module_sha256':digest(path),'claim_boundary':'Sanity of the supplied parametric meshes; no self-intersection or mechanical-realism proof.'}

def audit(root,other=None):
    started=time.perf_counter();root=root.resolve();rows=[];checks=Counter();unique={};ids=set();families={};groups=defaultdict(lambda:defaultdict(set))
    for split in ['train','validation','test']:
        for r in rows_file(root/f'{split}.jsonl'):
            assert r['id'] not in ids,'Duplicate instruction ID';ids.add(r['id'])
            m=r['meta'];assert m['split']==split
            assert 'outputs' not in r['inputs'] and 'meta' not in r['inputs']
            if m['task']=='read_destination':
                assert set(r['inputs'])=={'image'};checks['read_inputs_image_only']+=1
            elif m['task']=='compare_destination':assert set(r['inputs'])=={'image','manifest_destination'}
            else:raise AssertionError('Unexpected task')
            for field in ['scene_id','template_id','source_texture','image_sha256']:
                groups[field][split].add(m[field])
            key=r['inputs']['image']
            if key in unique:
                assert unique[key]['meta']['image_sha256']==m['image_sha256']
                assert unique[key]['meta']['scene_id']==m['scene_id']
            else:unique[key]=r
            rows.append(r)
    overlaps={}
    for field,parts in groups.items():
        overlaps[field]=sum(len(parts[a]&parts[b]) for a,b in [('train','validation'),('train','test'),('validation','test')])
        assert overlaps[field]==0,'Cross-split overlap: '+field
    row_by_image=defaultdict(list)
    for r in rows:row_by_image[r['inputs']['image']].append(r)
    source_checked=0;rendered_checked=0;rendered_decoded=0;render_metadata_mismatches=[];full_masks={};image_decodes={};visibility_states=Counter()
    for image,r in unique.items():
        m=r['meta'];p=inside(root,image)
        assert digest(p)==m['image_sha256'];checks['actual_image_hash_matches']+=1
        full=binary_mask(inside(root,m['full_field_mask']));visible=binary_mask(inside(root,m['visible_field_mask']))
        assert full.shape==visible.shape==np.asarray(Image.open(p)).shape[:2]
        full_count=int(full.sum());visible_count=int(visible.sum());assert full_count>0
        assert not np.logical_and(visible,~full).any(),'Visible field escapes full mask'
        assert abs(visible_count/full_count-m['target_visibility_fraction'])<1e-7
        checks['actual_field_masks_and_ratio']+=1
        visibility_states['zero' if visible_count==0 else 'partial' if visible_count<full_count else 'full']+=1
        for task_row in row_by_image[image]:
            visibility_answer(task_row['outputs']['answer'],visible_count,full_count,m['state'])
            if task_row['outputs']['answer'] is None:assert task_row['outputs']['annotation_status']=='requires_visual_review'
            checks['visibility_output_policy']+=1
        assert len(row_by_image[image])==2
        physical_label(m);checks['nominal_external_physical_label_fit']+=1
        for field in ['target_polygon','label_polygon']:
            q=np.asarray(m[field],float);assert q.shape==(4,2) and np.isfinite(q).all()
        source=inside(root,m['label_image'])
        if zxingcpp is not None:
            codes=[x.text for x in zxingcpp.read_barcodes(Image.open(source))]
            assert m['shipment_id'] in codes,'Source Code128 failed independent decode';source_checked+=1
            codes=[x.text for x in zxingcpp.read_barcodes(Image.open(p))]
            rendered_checked+=1;rendered_decoded+=m['shipment_id'] in codes
            if codes!=m.get('barcode_photo_decoded',[]):render_metadata_mismatches.append(image)
            image_decodes[image]=codes
        family=m['scene_id'];families[family]=m
        full_masks.setdefault(family,{})[m['state']]=full
    assert not render_metadata_mismatches,'Rendered barcode metadata differs from independent readback'
    counterfactuals=0
    for family,m in families.items():
        state_rows={r['meta']['state']:r for r in unique.values() if r['meta']['scene_id']==family}
        assert set(state_rows)=={'match','mismatch','covered'}
        assert np.array_equal(full_masks[family]['match'],full_masks[family]['mismatch'])
        assert np.array_equal(full_masks[family]['match'],full_masks[family]['covered'])
        a=np.asarray(Image.open(root/state_rows['match']['inputs']['image']).convert('RGB'))
        b=np.asarray(Image.open(root/state_rows['mismatch']['inputs']['image']).convert('RGB'))
        changed=np.any(a!=b,axis=2)
        mask=Image.fromarray((full_masks[family]['match']*255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9))
        assert not np.logical_and(changed,np.asarray(mask)==0).any(),'Counterfactual changed pixels outside field'
        checks['counterfactual_actual_pixel_readback']+=1;counterfactuals+=1
    scenes={}
    for family,m in families.items():
        scene=json_file(inside(root,f'scenes/{family}.json'))
        assert scene['scene_id']==family and scene['damage']==m['damage']
        assert scene['label_geometry']==m['label_geometry']
        for face,relative in scene.get('damage_face_textures',{}).items():inside(root,relative)
        scenes[family]=scene
    pbr=[]
    if (root/'pbr/pbr_records.json').exists():
        for r in json_file(root/'pbr/pbr_records.json'):
            p=inside(root/'pbr',r['image']);full=binary_mask(inside(root/'pbr',r['target_mask_files']['full']),pbr=True)
            vis=binary_mask(inside(root/'pbr',r['target_mask_files']['visible']),pbr=True)
            assert full.sum()>0;outside=int(np.logical_and(vis,~full).sum())
            assert outside==0,'PBR visible mask exceeds full mask'
            denominator=int(full.sum());numerator=int(vis.sum());ratio=numerator/denominator
            recorded=r['field_visibility']
            assert abs(ratio-recorded['visible_field_fraction'])<1e-7
            visibility_answer(r['expected_answer'],numerator,denominator,r['state'])
            assert r['scene_id'] in families and r['split']==families[r['scene_id']]['split']
            codes=[x.text for x in zxingcpp.read_barcodes(Image.open(p))] if zxingcpp else None
            pbr.append({'image':r['image'],'full_pixels':denominator,'visible_pixels':numerator,'visible_fraction':round(ratio,8),'decoded_barcodes':codes})
    epoch=None
    if other:
        others=[r for s in ['train','validation','test'] for r in rows_file(other/f'{s}.jsonl')]
        old={r['meta']['image_id']:r['meta']['image_sha256'] for r in rows if r['meta']['split']!='train'}
        new={r['meta']['image_id']:r['meta']['image_sha256'] for r in others if r['meta']['split']!='train'}
        assert old==new
        train={r['meta']['image_sha256'] for r in rows if r['meta']['split']=='train'}
        other_train={r['meta']['image_sha256'] for r in others if r['meta']['split']=='train'}
        assert not train&other_train
        epoch={'heldout_images_byte_identity_by_hash':len(old),'train_shared_hashes':0}
    return {'engineering_audit_passed':True,'dataset_version':rows[0]['meta']['version'] if rows else None,
      'instruction_records':len(rows),'unique_image_files':len(unique),'scene_families':len(families),'checks':dict(checks),
      'cross_split_overlaps':overlaps,'visibility_image_counts':dict(visibility_states),
      'barcode_decoder':'zxing-cpp' if zxingcpp else 'not installed; decode checks skipped',
      'source_label_files_decoded':source_checked,'unique_shipment_ids':len({m['shipment_id'] for m in families.values()}),
      'rendered_images_checked':rendered_checked,'rendered_images_decoded':int(rendered_decoded),
      'rendered_decode_metadata_mismatches':render_metadata_mismatches,
      'pbr_mask_threshold':'PNG sRGB max channel >=188, equivalent to Blender linear >0.5','pbr_records_checked':pbr,
      'parametric_mesh_sanity':geometry_sanity(root,scenes),'epoch_comparison':epoch,
      'human_legibility_reviewed':False,'real_photo_transfer_tested':False,'mechanical_simulation_validated':False,
      'claim_boundary':'File, mask, decoder and supplied-mesh engineering readback only; no OCR/VLM training benefit, calibrated damage severity or company savings established.',
      'elapsed_seconds':round(time.perf_counter()-started,3)}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',type=Path,required=True);parser.add_argument('--other-epoch',type=Path)
    args=parser.parse_args();result=audit(args.dataset,args.other_epoch)
    path=args.dataset/'engineering_readback.json';path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8');print(json.dumps(result,ensure_ascii=False,indent=2))
