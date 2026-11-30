"""Read back v0.5 structural parcel sources and rendered RGB/mask files.

This is engineering verification, not human legibility, material mechanics or
proof of an OCR/VLM training benefit. Small antialiased mask-boundary differences
are retained in the report and accepted only inside the stated pixel tolerance.
"""
from pathlib import Path
from collections import Counter
import argparse,json,hashlib,sys,time,importlib.util
import numpy as np
from PIL import Image,ImageFilter

def _json(path):return json.loads(path.read_text(encoding='utf-8'))
def _sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def _inside(root,relative):
    path=(root/relative).resolve()
    assert path.is_relative_to(root.resolve()),'Reference escapes dataset: '+str(relative)
    assert path.is_file(),'Missing referenced file: '+str(relative)
    return path

def _png(path,mode='RGB'):
    with Image.open(path) as im:return np.asarray(im.convert(mode))

def _binary(path,pbr=False):
    a=_png(path,'RGB')
    return a.max(axis=2)>=(188 if pbr else 128)

def _subset(child,parent,tolerance):
    outside=np.logical_and(child,~parent);n=int(outside.sum())
    if n:
        expanded=np.asarray(Image.fromarray((parent*255).astype(np.uint8)).filter(ImageFilter.MaxFilter(2*tolerance+1)))>127
        assert not np.logical_and(child,~expanded).any(),'Mask exceeds permitted antialiased boundary tolerance'
    return n

def _point_in_polygon(x,y,polygon):
    x=np.asarray(x);y=np.asarray(y);inside=np.zeros(np.broadcast(x,y).shape,bool)
    pts=np.asarray(polygon,float)
    for a,b in zip(pts,np.roll(pts,-1,axis=0)):
        intersects=((a[1]>y)!=(b[1]>y)) & (x < (b[0]-a[0])*(y-a[1])/(b[1]-a[1]+1e-20)+a[0])
        inside ^= intersects
    return inside

def _point_in_any_triangle(point,uv,faces):
    if len(faces)==0:return False
    t=np.asarray(uv)[np.asarray(faces,int)];p=np.asarray(point)
    v0=t[:,2]-t[:,0];v1=t[:,1]-t[:,0];v2=p-t[:,0]
    den=v0[:,0]*v1[:,1]-v1[:,0]*v0[:,1]
    valid=np.abs(den)>1e-14
    u=np.zeros(len(t));v=np.zeros(len(t))
    u[valid]=(v2[:,0]*v1[:,1]-v1[:,0]*v2[:,1])[valid]/den[valid]
    v[valid]=(v0[:,0]*v2[:,1]-v2[:,0]*v0[:,1])[valid]/den[valid]
    return bool(np.logical_and.reduce([valid,u>=-1e-9,v>=-1e-9,u+v<=1+1e-9]).any())

def _geometry_probe(root,scenes,module_path=None):
    path=Path(module_path) if module_path else root/'parcel_structure_v05.py'
    if not path.exists():return {'performed':False,'reason':'Structure module is not supplied'}
    sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location('parcel_structure_v05_audit',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    checks=Counter();hole_witnesses=[]
    for scene in scenes.values():
        s=scene['structure'];assert abs(s['cardboard_thickness_mm']-3)<1e-9
        assert s['major_flap_gap_mm']>0 and len(s['major_flap_lifts_mm'])==2
        meshes=module.build_structure(scene,resolution=8,tear_resolution=32)
        outer=[m for m in meshes if m['role'] in {'body_panel','major_flap','inner_flap'}]
        assert len(outer)==9,'Expected 5 body/bottom panels and 4 flaps'
        for m in meshes:
            xyz=np.asarray(m['vertices']);faces=np.asarray(m['faces'],int)
            assert xyz.ndim==2 and xyz.shape[1]==3 and np.isfinite(xyz).all()
            if len(faces):assert faces.ndim==2 and faces.shape[1]==3 and faces.min()>=0 and faces.max()<len(xyz)
        checks['nine_separate_panels_and_thickness']+=1
        # Middle of the declared seam is missing actual major-flap material.
        assert not bool(np.asarray(module.is_surface_present(scene,'top',.5,.5)))
        checks['central_top_gap_is_missing_surface']+=1
        for tear in s.get('tears',[]):
            grid=(np.arange(64)+.5)/64;xx,yy=np.meshgrid(grid,grid)
            inside=_point_in_polygon(xx,yy,tear['polygon_uv']);candidates=np.column_stack([xx[inside],yy[inside]])
            assert len(candidates)>0,'Tear has no interior witness inside the face'
            center=np.asarray(tear['polygon_uv']).mean(axis=0)
            point=candidates[np.argmin(((candidates-center)**2).sum(axis=1))]
            face_meshes=[m for m in meshes if m.get('face')==tear['face'] and m['role'] in {'body_panel','body_panel_inner'}]
            assert face_meshes,'No wall meshes for declared tear'
            assert not any(_point_in_any_triangle(point,m['uv'],m['faces']) for m in face_meshes),'A declared hole is still covered by cardboard triangles'
            hole_witnesses.append({'scene_id':scene['scene_id'],'face':tear['face'],'point_uv':point.tolist(),'outer_and_inner_triangles_absent':True})
            checks['actual_removed_cardboard_hole_witnesses']+=1
    return {'performed':True,'module_sha256':_sha(path),'representative_mesh_resolution':8,'tear_resolution':32,
      'checks':dict(checks),'hole_witnesses':hole_witnesses,
      'claim_boundary':'Low-resolution readback of the supplied construction recipe, including real removed triangles; not a calibrated mechanics test or a proof of absence of all intersections.'}

def audit(dataset,renders,expect=None,tolerance=2,structure_module=None,skip_geometry=False):
    started=time.perf_counter();root=Path(dataset).resolve();render=Path(renders).resolve()
    scenes={p.stem:_json(p) for p in sorted((root/'scenes').glob('*.json'))}
    assert scenes,'No scene specifications'
    source_checks=Counter();profiles=Counter();source_hashes={};targets=[]
    for sid,scene in scenes.items():
        assert scene['scene_id']==sid
        stack=scene['label_stack'];layers=stack['layers'];assert 4<=len(layers)<=6
        identifiers=[x['id'] for x in layers];assert len(set(identifiers))==len(identifiers)
        current=[x for x in layers if x['role']=='current'];assert len(current)==1
        layer=current[0];annotation=stack['annotation'];target=stack['target_label_id']
        assert layer['id']==target==annotation['target_label_id']==layer['printed_fields']['identifier']
        assert target.startswith('ACT-')
        assert target in annotation['read_city_question'] and target in annotation['compare_question']
        assert all(x['printed_fields'].get('city')!=annotation['source_city'] for x in layers if x['role']=='old')
        source_checks['unique_explicitly_named_target_label']+=1
        profiles[stack['profile']]+=1;targets.append(target)
        for x in layers:
            p=_inside(root,x['texture_rgba']);assert _sha(p)==x['source_sha256']
            rgba=_png(p,'RGBA');alpha=_png(_inside(root,x['alpha_mask']),'L')
            assert rgba.shape[:2]==alpha.shape and np.array_equal(rgba[:,:,3],alpha)
            assert tuple(rgba.shape[1::-1])==tuple(x['image_size'])
            assert x['baseface'] in {'top','front','right'}
            assert min(x['size_mm'])>0
            source_hashes[x['texture_rgba']]=_sha(p)
            source_hashes[x['alpha_mask']]=_sha(_inside(root,x['alpha_mask']))
            source_checks['layer_rgba_hash_and_alpha']+=1
        full=_binary(_inside(root,layer['field_full_mask']));intact=_binary(_inside(root,layer['field_intact_mask']))
        alpha=_png(_inside(root,layer['alpha_mask']),'L');anchor=_binary(_inside(root,layer['anchor_mask']))
        assert full.sum()>0 and anchor.sum()>0 and not np.logical_and(intact,~full).any()
        assert np.array_equal(intact,np.logical_and(full,alpha>=128))
        assert alpha[anchor].min()==255,'Source target marker is torn away'
        for mask_key in ['field_full_mask','field_intact_mask','anchor_mask','text_damage_mask']:
            source_hashes[layer[mask_key]]=_sha(_inside(root,layer[mask_key]))
        fraction=float(intact.sum()/full.sum())
        assert abs(fraction-annotation['field_paper_intact_fraction'])<1e-7
        if fraction<1:assert annotation['answer_policy']=='requires_visual_review'
        source_checks['target_source_masks_and_protected_anchor']+=1
        assert abs(scene['structure']['cardboard_thickness_mm']-3)<1e-9
    records=_json(render/'records.json');assert records,'No completed render records'
    record_ids=[r['scene_id'] for r in records];assert len(set(record_ids))==len(record_ids)
    assert set(record_ids)<=set(scenes)
    if expect is not None:
        assert len(records)==expect,f'Expected {expect} render records, got {len(records)}'
        if expect==len(scenes):assert set(record_ids)==set(scenes)
    render_checks=Counter();render_stats=[];render_hashes={};answers=Counter();boundary=[]
    required={'full','intact','visible','anchor_full','anchor_visible'}
    for r in records:
        scene=scenes[r['scene_id']];stack=scene['label_stack'];annotation=stack['annotation']
        assert r['target_label_id']==stack['target_label_id'];assert r['label_profile']==stack['profile']
        assert r['source_city']==annotation['source_city'] and r['manifest_city']==scene['manifest_city']
        assert r['structure']==scene['structure'];assert r['label_layers']==len(stack['layers'])
        image=_inside(render,r['image']);a=_png(image)
        assert list(a.shape[1::-1])==r['resolution'];render_hashes[r['image']]=_sha(image)
        assert set(r['mask_files'])==required
        masks={k:_binary(_inside(render,v),True) for k,v in r['mask_files'].items()}
        for mask in masks.values():assert mask.shape==a.shape[:2]
        full=masks['full'];intact=masks['intact'];vis=masks['visible'];anchor=masks['anchor_full'];av=masks['anchor_visible']
        assert full.sum()>0 and anchor.sum()>0
        strict={'intact_outside_full':_subset(intact,full,tolerance),
          'visible_outside_intact':_subset(vis,intact,tolerance),
          'anchor_visible_outside_full':_subset(av,anchor,tolerance)}
        if any(strict.values()):boundary.append({'scene_id':r['scene_id'],**strict})
        den=int(full.sum());ad=int(anchor.sum())
        actual={'full_field_pixels':den,'intact_field_pixels':int(intact.sum()),'visible_field_pixels':int(vis.sum()),
          'intact_field_fraction':float((intact&full).sum()/den),'visible_field_fraction':float((vis&full).sum()/den),
          'visible_pixels_outside_full':int((vis&~full).sum()),'intact_pixels_outside_full':int((intact&~full).sum()),
          'anchor_full_pixels':ad,'anchor_visible_pixels':int(av.sum()),'anchor_visible_fraction':float((av&anchor).sum()/ad)}
        for key,value in actual.items():
            if isinstance(value,float):assert abs(value-r['field_visibility'][key])<1e-7,(r['scene_id'],key,value,r['field_visibility'][key])
            else:assert value==r['field_visibility'][key]
        expected=r['expected_answer']
        if actual['visible_field_pixels']==0:assert expected=='недостаточно данных'
        elif min(actual['visible_field_fraction'],actual['intact_field_fraction'],actual['anchor_visible_fraction'])<1 or annotation['answer_policy']=='requires_visual_review':
            assert expected is None,'A damaged/occluded target or ACT marker must withhold a definitive answer'
        else:assert expected==('совпадает' if annotation['source_city']==scene['manifest_city'] else 'не совпадает')
        answers['withheld' if expected is None else expected]+=1
        render_stats.append({'scene_id':r['scene_id'],'image_sha256':render_hashes[r['image']],
          'mask_sha256':{key:_sha(_inside(render,path)) for key,path in r['mask_files'].items()},**actual})
        render_checks['five_masks_pixel_readback_and_record_agreement']+=1
        render_checks['target_identifier_and_answer_policy']+=1
    geometry={'performed':False,'reason':'Explicitly skipped'} if skip_geometry else _geometry_probe(root,{sid:scenes[sid] for sid in record_ids},structure_module)
    return {'engineering_audit_passed':True,'scene_specifications_checked':len(scenes),'rendered_images_checked':len(records),
       'source_checks':dict(source_checks),'render_checks':dict(render_checks),'label_profile_counts':dict(profiles),
       'answer_counts':dict(answers),'mask_threshold':'PNG sRGB max channel >=188, matching Blender linear >0.5',
       'subset_boundary_tolerance_pixels':tolerance,'strict_boundary_differences':boundary,
       'source_rgba_sha256':source_hashes,'rendered_image_sha256':render_hashes,
       'render_mask_readback':render_stats,'structural_geometry_probe':geometry,
       'human_legibility_reviewed':False,'photo_realism_validated':False,'mechanical_simulation_validated':False,
       'real_photo_transfer_tested':False,'claim_boundary':'Files, source alpha, masks, target anchoring and supplied geometric recipes only; no human OCR accuracy or model-training benefit established.',
       'elapsed_seconds':round(time.perf_counter()-started,3)}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--renders',type=Path)
    p.add_argument('--expect',type=int);p.add_argument('--out',type=Path);p.add_argument('--mask-tolerance',type=int,default=2)
    p.add_argument('--structure-module',type=Path);p.add_argument('--skip-geometry',action='store_true');args=p.parse_args()
    assert 0<=args.mask_tolerance<=2
    render=args.renders or args.dataset/'render'
    result=audit(args.dataset,render,args.expect,args.mask_tolerance,args.structure_module,args.skip_geometry)
    output=args.out or args.dataset/'engineering_readback_v05.json'
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8');print(json.dumps({k:result[k] for k in ['engineering_audit_passed','scene_specifications_checked','rendered_images_checked','answer_counts','elapsed_seconds']},ensure_ascii=False))
