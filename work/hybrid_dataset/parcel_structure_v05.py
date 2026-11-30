"""Procedural carton panels, real flap gaps and removed cardboard patches.

World units are decimetres (100 mm). This is a controllable construction model,
not a mechanical simulation or carrier packaging specification. Geometry is
returned without a Blender dependency. Exterior face UV follows damage_geometry.
"""
from __future__ import annotations
import hashlib, math
from collections import Counter
import numpy as np
from damage_geometry import deform_points, face_base_points

VARIANTS = ['sealed_seam','uneven_flaps','lifted_corner','side_tear',
            'corner_tear','retaped_tear','heavy_reuse']
_NORMALS={'top':np.array([0.,0,1]),'front':np.array([0.,-1,0]),
          'back':np.array([0.,1,0]),'left':np.array([-1.,0,0]),
          'right':np.array([1.,0,0]),'bottom':np.array([0.,0,-1])}

def _seed(value):return int(hashlib.sha256(str(value).encode()).hexdigest()[:12],16)

def _jagged_polygon(rng,cx,cy,rx,ry,count=13):
    angles=np.linspace(0,2*math.pi,count,endpoint=False)
    radii=rng.uniform(.76,1.22,count)
    return np.column_stack([cx+np.cos(angles)*rx*radii,cy+np.sin(angles)*ry*radii]).tolist()

def make_structure_spec(scene,variant='uneven_flaps'):
    if variant not in VARIANTS:raise ValueError('Unknown carton construction: '+str(variant))
    rng=np.random.default_rng(_seed(str(scene.get('scene_id',scene.get('seed',0)))+'|carton-structure-v05|'+variant))
    w,d,h=map(float,scene['dimensions'])
    cam=np.asarray(scene.get('camera',[5,-6,5]),float)
    loose=variant in {'uneven_flaps','lifted_corner','corner_tear','heavy_reuse'}
    gap=float(rng.uniform(3,6) if variant=='sealed_seam' else rng.uniform(6,12))
    lifts=[float(rng.uniform(2,5)),float(rng.uniform(3,7))]
    if loose:lifts=[float(rng.uniform(5,11)),float(rng.uniform(10,18))]
    if variant=='lifted_corner':lifts=[float(rng.uniform(7,12)),float(rng.uniform(16,24))]
    tears=[]
    visible=[]
    if cam[1]<0:visible.append('front')
    else:visible.append('back')
    if cam[0]>=0:visible.append('right')
    else:visible.append('left')
    if variant in {'side_tear','retaped_tear','heavy_reuse'}:
        face=scene.get('label_surface','front')
        if face not in visible:face=visible[int(rng.integers(2))]
        if face=='top':face=visible[0]
        # Torn-out region is actual missing outer/inner material, not ink.
        cx=float(rng.uniform(.25,.72));cy=float(rng.uniform(.36,.68))
        tears.append({'face':face,'polygon_uv':_jagged_polygon(rng,cx,cy,.12,.15),
                      'kind':'torn_out_patch','label':'procedural missing cardboard'})
    if variant in {'corner_tear','heavy_reuse'}:
        sx=1 if cam[0]>=0 else -1;sy=1 if cam[1]>=0 else -1
        fb='front' if sy<0 else 'back';lr='right' if sx>0 else 'left'
        fb_u=(sx+1)/2 if fb=='front' else (1-sx)/2
        lr_u=(sy+1)/2 if lr=='right' else (1-sy)/2
        for face,u in [(fb,fb_u),(lr,lr_u)]:
            tears.append({'face':face,'polygon_uv':_jagged_polygon(rng,u,.035,.15,.19),
                          'kind':'missing_upper_corner','label':'procedural torn corner'})
    return {'version':'carton-panel-construction-0.5','variant':variant,
      'world_to_mm':100,'cardboard_thickness_mm':3.,'major_flap_gap_mm':gap,
      'major_flap_lifts_mm':lifts,'flap_edge_wave_mm':float(rng.uniform(.8,2.1)),
      'major_flap_end_clearance_mm':1.6,'inner_flap_reach_fraction':.24,
      'lifted_corner_extra_mm':float(rng.uniform(3,8)) if loose else 0.,
      'tears':tears,'seed':_seed(str(scene.get('scene_id',0))+'|'+variant),
      'interpretation':'Separate cardboard panels and explicit openings; no calibrated cardboard mechanics or damage causality.'}

def _spec(scene):
    if 'structure' not in scene:scene['structure']=make_structure_spec(scene)
    return scene['structure']

def _seam_edges(scene,v):
    s=_spec(scene);gap=float(s['major_flap_gap_mm'])/100
    v=np.asarray(v,float)
    wave=float(s['flap_edge_wave_mm'])/100*(.55*np.sin(7*v+1.3)+.45*np.sin(18*v+.7))
    return -gap/2+wave,gap/2+wave

def _inside_polygon(u,v,polygon):
    u,v=np.broadcast_arrays(np.asarray(u,float),np.asarray(v,float));result=np.zeros(u.shape,bool)
    p=np.asarray(polygon,float)
    for (x1,y1),(x2,y2) in zip(p,np.roll(p,-1,axis=0)):
        crossing=((y1>v)!=(y2>v)) & (u<(x2-x1)*(v-y1)/(y2-y1+1e-30)+x1)
        result^=crossing
    return result

def is_surface_present(scene,face,u,v):
    s=_spec(scene);u,v=np.broadcast_arrays(np.asarray(u,float),np.asarray(v,float))
    present=(u>=0)&(u<=1)&(v>=0)&(v<=1)
    if face=='top':
        w,d,_=scene['dimensions'];x=-w/2+u*w;left,right=_seam_edges(scene,v)
        end=float(s['major_flap_end_clearance_mm'])/100/d
        present &= ((x<=left)|(x>=right))&(v>=end)&(v<=1-end)
    for tear in s.get('tears',[]):
        if tear['face']==face:present &= ~_inside_polygon(u,v,tear['polygon_uv'])
    return present

def _outer_base(scene,face,u,v):
    u,v=np.broadcast_arrays(np.asarray(u,float),np.asarray(v,float))
    points=face_base_points(scene,face,np.stack([u,v],axis=-1))
    if face=='top':
        w,d,h=scene['dimensions'];s=_spec(scene);x=points[...,0]
        left_edge,right_edge=_seam_edges(scene,v)
        left=x<((left_edge+right_edge)/2)
        t=np.where(left,(x+w/2)/(left_edge+w/2),(w/2-x)/(w/2-right_edge))
        lifts=np.where(left,float(s['major_flap_lifts_mm'][0]),float(s['major_flap_lifts_mm'][1]))/100
        # Hinged edges remain near the wall; inner edges lift independently.
        points[...,2] += lifts*np.clip(t,0,1)**1.7
        extra=float(s.get('lifted_corner_extra_mm',0))/100
        points[...,2] += extra*np.clip(t,0,1)**2*np.exp(-((v-.08)/.23)**2)
    return points

def surface_normal(scene,face,u,v):
    eps=1e-5;u,v=np.broadcast_arrays(np.asarray(u,float),np.asarray(v,float))
    # Use one-sided differences at physical panel boundaries. Sampling beyond
    # v=1 on a wall would put a derivative probe below the floor even though
    # the actual tape/box point is valid.
    up=np.minimum(1.,u+eps);um=np.maximum(0.,u-eps)
    vp=np.minimum(1.,v+eps);vm=np.maximum(0.,v-eps)
    pu=deform_points(_outer_base(scene,face,up,v),scene)-deform_points(_outer_base(scene,face,um,v),scene)
    pv=deform_points(_outer_base(scene,face,u,vp),scene)-deform_points(_outer_base(scene,face,u,vm),scene)
    n=np.cross(pv,pu);n/=np.linalg.norm(n,axis=-1,keepdims=True)
    return n

def map_surface_point(scene,face,u,v,outward_offset=0,require_present=True):
    if face not in _NORMALS:raise ValueError('Unknown exterior face')
    if not require_present:return raw_surface_point(scene,face,u,v,outward_offset)
    if require_present and not np.all(is_surface_present(scene,face,u,v)):
        raise ValueError('Requested exterior point falls in a real seam gap or torn-out region')
    p=deform_points(_outer_base(scene,face,u,v),scene)
    return p+surface_normal(scene,face,u,v)*float(outward_offset)

def raw_surface_point(scene,face,u,v,outward_offset=0):
    """Nominal exterior support for paper/tape spanning a removed patch.

    At the top seam the support interpolates between the actual flap edges.
    This is a simple bridge surface, not cloth simulation. Normal labels should
    still use map_surface_point with the default require_present=True.
    """
    u,v=np.broadcast_arrays(np.asarray(u,float),np.asarray(v,float))
    base=_outer_base(scene,face,u,v)
    if face=='top':
        w,d,h=scene['dimensions'];x=-w/2+u*w;left,right=_seam_edges(scene,v)
        in_gap=(x>left)&(x<right)
        a=_outer_base(scene,face,(left+w/2)/w,v)
        b=_outer_base(scene,face,(right+w/2)/w,v)
        alpha=np.clip((x-left)/(right-left),0,1)
        bridge=a*(1-alpha[...,None])+b*alpha[...,None]
        base=np.where(in_gap[...,None],bridge,base)
    return deform_points(base,scene)+surface_normal(scene,face,u,v)*float(outward_offset)

def _mesh(name,vertices,faces,uv,material_tag,role,face):
    return {'name':name,'vertices':np.asarray(vertices,float),'faces':np.asarray(faces,np.int32),
            'uv':np.asarray(uv,float),'material_tag':material_tag,'role':role,'face':face}

def _solid_panel(scene,face,uv,name,role,keep_cells=None,flat_inner_flap=False):
    # UV is a structured (n+1,m+1,2) exterior patch.
    s=_spec(scene);nr,nc=uv.shape[:2];flat=uv.reshape(-1,2)
    base=_outer_base(scene,face,flat[:,0],flat[:,1])
    if flat_inner_flap:
        base=face_base_points(scene,face,flat)
        base[:,2]-=float(s['cardboard_thickness_mm'])/100*1.2
    outer=deform_points(base,scene)
    inner=deform_points(base-_NORMALS[face]*(float(s['cardboard_thickness_mm'])/100),scene)
    tris=[]
    for j in range(nr-1):
        for i in range(nc-1):
            if keep_cells is not None and not keep_cells[j,i]:continue
            q=j*nc+i;tris.extend([(q,q+nc,q+nc+1),(q,q+nc+1,q+1)])
    if not tris:return []
    edges=Counter()
    directed={}
    for t in tris:
        for a,b in [(t[0],t[1]),(t[1],t[2]),(t[2],t[0])]:
            key=tuple(sorted((a,b)));edges[key]+=1;directed[key]=(a,b)
    ev=[];ef=[];eu=[]
    for key,count in edges.items():
        if count!=1:continue
        a,b=directed[key];q=len(ev)
        ev.extend([outer[a],inner[a],inner[b],outer[b]])
        ef.extend([(q,q+1,q+2),(q,q+2,q+3)]);length=float(np.linalg.norm(outer[b]-outer[a]))
        eu.extend([(0,0),(0,1),(length*30,1),(length*30,0)])
    return [_mesh(name+' exterior',outer,tris,flat,'cardboard_outer',role,face),
            _mesh(name+' inner liner',inner,[(a,c,b) for a,b,c in tris],flat,'cardboard_inner',role+'_inner',face),
            _mesh(name+' exposed thickness',ev,ef,eu,'cardboard_edge',role+'_rim',face)]

def build_structure(scene,variant=None,resolution=24,tear_resolution=96):
    if variant is not None:scene['structure']=make_structure_spec(scene,variant)
    s=_spec(scene);n=int(resolution)
    if n<4:raise ValueError('Use resolution >=4')
    tear_n=max(n,int(tear_resolution))
    result=[];yy,xx=np.mgrid[0:n+1,0:n+1]
    standard=np.stack([xx/n,yy/n],axis=-1)
    # Four independent slabs and a bottom panel expose actual 3 mm edges.
    for face in ['front','back','left','right','bottom']:
        # Refine only a face containing missing material. A 24-cell wall can
        # leave centimetre-scale stair steps; 96 cells puts the tear boundary
        # near the scale of ragged cardboard fibres in the rendered image.
        face_n=tear_n if any(t['face']==face for t in s['tears']) else n
        fy,fx=np.mgrid[0:face_n+1,0:face_n+1]
        uv=np.stack([fx/face_n,fy/face_n],axis=-1)
        centers=(uv[:-1,:-1]+uv[1:,1:])/2
        keep=np.ones((face_n,face_n),bool)
        for tear in s['tears']:
            if tear['face']==face:keep &= ~_inside_polygon(centers[...,0],centers[...,1],tear['polygon_uv'])
        result += _solid_panel(scene,face,uv,'Wall '+face,'body_panel',keep)
    w,d,h=map(float,scene['dimensions']);end=float(s['major_flap_end_clearance_mm'])/100/d
    # The two major flaps stop on opposite sides of the true open seam.
    for side in ['left','right']:
        uv=standard.copy();v=end+(1-2*end)*uv[...,1];left,right=_seam_edges(scene,v)
        if side=='left':x=-w/2+uv[...,0]*(left+w/2)
        else:x=right+uv[...,0]*(w/2-right)
        uv[...,0]=(x+w/2)/w;uv[...,1]=v
        result += _solid_panel(scene,'top',uv,'Major '+side+' flap','major_flap')
    # Short front/back inner flaps live below the major leaves. They leave
    # a cavity beneath the middle seam; there is no solid top closing it.
    inner_reach=float(s['inner_flap_reach_fraction']);th=float(s['cardboard_thickness_mm'])/100
    for side in ['front','back']:
        uv=standard.copy();uv[...,0]=th/w+(1-2*th/w)*uv[...,0]
        uv[...,1]=(1-inner_reach+inner_reach*uv[...,1]) if side=='front' else inner_reach*uv[...,1]
        pieces=_solid_panel(scene,'top',uv,'Short '+side+' inner flap','inner_flap',flat_inner_flap=True)
        for mesh in pieces:
            mesh['material_tag']='cardboard_inner' if mesh['material_tag']=='cardboard_outer' else mesh['material_tag']
        result += pieces
    return result

def geometry_summary(scene,meshes):
    """Convenient provenance; does not certify mechanical realism."""
    s=_spec(scene)
    return {'variant':s['variant'],'panels':len(meshes)//3,
            'triangles':sum(len(m['faces']) for m in meshes),
            'major_flap_gap_mm':s['major_flap_gap_mm'],
            'cardboard_thickness_mm':s['cardboard_thickness_mm'],
            'actual_missing_regions':len(s['tears']),
            'roles':dict(Counter(m['role'] for m in meshes)),
            'not_mechanical_simulation':True}
