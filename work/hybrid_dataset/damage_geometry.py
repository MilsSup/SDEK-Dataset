"""Shared procedural parcel damage for software and Blender renderers.

These are controlled geometric scenarios, not a cardboard-mechanics simulator.
All six face patches use one continuous deformation map. The floor remains at
z=0 and labels use the same map plus an outward surface-normal offset.
"""
from __future__ import annotations
import hashlib, math
import numpy as np

PROFILE_NAMES = ['clean_control','corner_crush','side_dent','lid_dent',
    'vertical_compression','edge_buckle','twist','creased_panels',
    'abrasion','water_stain','tape_repair','mixed_damage']
FACES = ['top','front','back','left','right','bottom']

def _seed(text):
    return int(hashlib.sha256(str(text).encode('utf-8')).hexdigest()[:12],16)

def make_damage(scene, profile=None, severity=None):
    seed=_seed(str(scene.get('scene_id',scene.get('seed',0)))+'|parcel-damage-v1')
    rng=np.random.default_rng(seed)
    profile=profile or PROFILE_NAMES[seed % len(PROFILE_NAMES)]
    if profile not in PROFILE_NAMES: raise ValueError('Unknown damage profile: '+str(profile))
    severity=float(rng.uniform(.3,1) if severity is None else severity)
    if not np.isfinite(severity) or not 0<=severity<=1: raise ValueError('severity must be between 0 and 1')
    camera=np.asarray(scene.get('camera',[4,-5,6]),float)
    face=scene.get('label_surface','front')
    if face in {'front','right'}:dent_face=face
    elif abs(camera[0])>abs(camera[1]):dent_face='right' if camera[0]>=0 else 'left'
    else:dent_face='back' if camera[1]>=0 else 'front'
    return {'version':'procedural-damage-1','profile':profile,'severity':severity,
        'severity_scale':'continuous 0..1; not a measured physical damage grade',
        'seed':seed,'corner_signs':[1 if camera[0]>=0 else -1,1 if camera[1]>=0 else -1],
        'dent_face':dent_face,'dent_center_uv':[float(rng.uniform(-.32,.32)),float(rng.uniform(.35,.7))],
        'lid_center_xy':[float(rng.uniform(-.3,.3)),float(rng.uniform(-.3,.3))],
        'twist_sign':int(rng.choice([-1,1])),
        'effects':{'geometry':profile in {'corner_crush','side_dent','lid_dent','vertical_compression','edge_buckle','twist','creased_panels','mixed_damage'},
                   'surface_wear':profile!='clean_control'},
        'interpretation':'Procedural visual scenario; no mechanical accuracy or real-world severity calibration claimed.'}

def deform_points(points, scene):
    p=np.asarray(points,dtype=float)
    if p.shape[-1]!=3: raise ValueError('Points must end in xyz coordinates')
    shape=p.shape; q=p.reshape(-1,3).copy()
    damage=scene.get('damage',{})
    profile=damage.get('profile','clean_control');s=float(damage.get('severity',0))
    if profile in {'clean_control','abrasion','water_stain','tape_repair'} or s<=0:return q.reshape(shape)
    w,d,h=map(float,scene['dimensions']);x=q[:,0]/(w/2);y=q[:,1]/(d/2);z=q[:,2]/h
    sx,sy=damage.get('corner_signs',[1,-1]);mixed=profile=='mixed_damage'
    if profile=='corner_crush' or mixed:
        # The rank-one corner map has det(J)>=1-5*a on the unit domain.
        # Keep a<=.17: a larger .24 cap can fold the actual corner even when
        # a sparse interior-point probe misses it.
        a=(.06+.11*s)*(.64 if mixed else 1)
        # Connected crease fans compress a visible upper corner on three faces.
        cx=np.clip((sx*x+1)/2,0,1)**3;cy=np.clip((sy*y+1)/2,0,1)**3;cz=z**2
        kernel=cx*cy*cz
        x=x-sx*a*kernel;y=y-sy*a*kernel;z=z*(1-a*cx*cy*z)
    if profile=='side_dent' or mixed:
        a=(.09+.18*s)*(.62 if mixed else 1)
        center,height=damage.get('dent_center_uv',[0,.55]);side=damage.get('dent_face','front')
        if side in {'right','left'}:
            across=y;normal=x;sign=1 if side=='right' else -1
        else:across=x;normal=y;sign=1 if side=='back' else -1
        gate=np.clip((sign*normal+1)/2,0,1)**2
        spot=np.exp(-((across-center)/.5)**2-((z-height)/.3)**2)
        displacement=a*gate*spot
        if side in {'right','left'}:x=x-sign*displacement
        else:y=y-sign*displacement
    if profile=='lid_dent' or mixed:
        a=(.10+.18*s)*(.6 if mixed else 1)
        cx,cy=damage.get('lid_center_xy',[0,0])
        spot=np.exp(-((x-cx)/.65)**2-((y-cy)/.65)**2)
        z=z*(1-a*z**.8*spot)
    if profile=='vertical_compression' or mixed:
        a=(.10+.20*s)*(.45 if mixed else 1)
        x=x*(1+.065*s*np.sin(math.pi*z));y=y*(1+.055*s*np.sin(math.pi*z))
        z=z*(1-a)
    if profile=='edge_buckle':
        a=.06+.12*s
        edge=np.exp(-((y-sy)/.55)**2)
        buckle=np.sin(math.pi*z)**2
        x=x+sx*a*edge*buckle
        y=y-sy*.13*s*edge*buckle*(.5+.5*np.cos(math.pi*x))
        z=z*(1-.10*s*edge*z)
    if profile=='creased_panels':
        a=.035+.065*s
        # Accordion-like longitudinal creases, continuous around shared edges.
        band=np.sin(3*math.pi*z)*np.sin(math.pi*z)
        x=x*(1-a*band);y=y*(1-.85*a*band)
        z=z*(1-.07*s)
    if profile=='twist' or mixed:
        angle=math.radians(4+18*s)*float(damage.get('twist_sign',1))*(.48 if mixed else 1)*z**1.4
        xx=x*(w/2);yy=y*(d/2)
        xx,yy=xx*np.cos(angle)-yy*np.sin(angle),xx*np.sin(angle)+yy*np.cos(angle)
        x=xx/(w/2);y=yy/(d/2)
    q[:,0]=x*(w/2);q[:,1]=y*(d/2);q[:,2]=z*h
    if np.any(q[:,2]<-1e-8):raise AssertionError('Damage moved the parcel below the floor')
    return q.reshape(shape)

def face_base_points(scene,face,uv):
    w,d,h=map(float,scene['dimensions']);uv=np.asarray(uv,float)
    origin,du,dv={
      'top':([-w/2,d/2,h],[w,0,0],[0,-d,0]),
      'front':([-w/2,-d/2,h],[w,0,0],[0,0,-h]),
      'back':([w/2,d/2,h],[-w,0,0],[0,0,-h]),
      'left':([-w/2,d/2,h],[0,-d,0],[0,0,-h]),
      'right':([w/2,-d/2,h],[0,d,0],[0,0,-h]),
      'bottom':([-w/2,-d/2,0],[w,0,0],[0,d,0])}[face]
    return np.asarray(origin)+uv[...,0,None]*np.asarray(du)+uv[...,1,None]*np.asarray(dv)

def face_grid(scene,face,resolution=16):
    n=int(resolution)
    if n<1:raise ValueError('resolution must be positive')
    yy,xx=np.mgrid[0:n+1,0:n+1];uv=np.column_stack([xx.ravel()/n,yy.ravel()/n])
    vertices=deform_points(face_base_points(scene,face,uv),scene)
    faces=[]
    for j in range(n):
        for i in range(n):
            q=j*(n+1)+i
            faces.extend([(q,q+n+1,q+n+2),(q,q+n+2,q+1)])
    return vertices,uv,np.asarray(faces,dtype=np.int32)

def _label_base(scene,u,v):
    g=scene['label_geometry'];u,v=np.broadcast_arrays(np.asarray(u,float),np.asarray(v,float))
    origin=np.asarray(g['origin_world']);du=np.asarray(g['u_axis_world'])*g['size_mm'][0]/100
    dv=np.asarray(g['v_axis_world'])*g['size_mm'][1]/100
    return origin+u[...,None]*du+v[...,None]*dv

def label_normal(scene,u,v):
    g=scene['label_geometry'];base=_label_base(scene,u,v);eps=1e-5
    du=np.asarray(g['u_axis_world']);dv=np.asarray(g['v_axis_world'])
    tangent_u=deform_points(base+du*eps,scene)-deform_points(base-du*eps,scene)
    tangent_v=deform_points(base+dv*eps,scene)-deform_points(base-dv*eps,scene)
    normal=np.cross(tangent_v,tangent_u);normal/=np.linalg.norm(normal,axis=-1,keepdims=True)
    return normal

def label_point(scene,u,v,outward_offset=0):
    base=deform_points(_label_base(scene,u,v),scene)
    return base+label_normal(scene,u,v)*float(outward_offset)

def apply_wear(texture,scene,face):
    # Lazy Pillow imports keep the geometric module importable inside Blender.
    from PIL import Image,ImageDraw,ImageFilter
    im=texture.convert('RGB').copy();damage=scene.get('damage',{});profile=damage.get('profile','clean_control')
    if profile=='clean_control':return im
    s=float(damage.get('severity',.5));rng=np.random.default_rng(_seed(str(damage.get('seed',0))+'|'+face))
    w,h=im.size;scale=min(w,h)/768
    layer=Image.new('RGBA',im.size,(0,0,0,0));draw=ImageDraw.Draw(layer)
    # Fine edge wear and scratches are shared by every matched text variant.
    count=int((12+35*s)*(2.0 if profile=='abrasion' else .6))
    for _ in range(count):
        x=float(rng.uniform(0,w));y=float(rng.uniform(0,h));length=float(rng.uniform(6,70)*scale)
        angle=float(rng.uniform(-1,1));end=(x+length,y+length*angle)
        draw.line([(x,y),end],fill=(91,66,39,int(rng.uniform(35,90))),width=max(1,int(scale*rng.uniform(1,3))))
        draw.line([(x,y+2*scale),(end[0],end[1]+2*scale)],fill=(226,200,146,110),width=max(1,int(scale)))
    if profile in {'abrasion','mixed_damage'}:
        for _ in range(int(8+18*s)):
            x=float(rng.uniform(0,w));y=float(rng.uniform(0,h));r=float(rng.uniform(10,40)*scale)
            pts=[(x+math.cos(a)*r*float(rng.uniform(.5,1.5)),y+math.sin(a)*r*.45*float(rng.uniform(.5,1.5))) for a in np.linspace(0,2*math.pi,9,endpoint=False)]
            draw.polygon(pts,fill=(214,189,141,int(70+90*s)))
    if profile in {'corner_crush','edge_buckle','creased_panels','mixed_damage'}:
        for _ in range(3 if profile!='mixed_damage' else 6):
            x=float(rng.choice([0,w]));y=float(rng.uniform(0,h));end=(float(rng.uniform(.25,.75)*w),float(rng.uniform(0,h)))
            draw.line([(x,y),end],fill=(85,59,31,int(45+45*s)),width=max(1,int(2*scale)))
            draw.line([(x+3*scale,y+3*scale),(end[0]+3*scale,end[1]+3*scale)],fill=(223,194,140,90),width=max(1,int(scale)))
    im=Image.alpha_composite(im.convert('RGBA'),layer)
    if profile in {'water_stain','mixed_damage'}:
        wet=Image.new('RGBA',(w,h),(0,0,0,0));wd=ImageDraw.Draw(wet)
        for _ in range(4):
            x=float(rng.uniform(0,w));y=float(rng.uniform(h*.4,h));rx=float(rng.uniform(.10,.25)*w);ry=float(rng.uniform(.07,.20)*h)
            wd.ellipse((x-rx,y-ry,x+rx,y+ry),fill=(73,48,26,int(35+60*s)),outline=(84,58,29,int(55+65*s)),width=max(2,int(3*scale)))
        im=Image.alpha_composite(im,wet.filter(ImageFilter.GaussianBlur(max(1,4*scale))))
    if profile in {'tape_repair','mixed_damage'}:
        patch=Image.new('RGBA',(w,h),(0,0,0,0));pd=ImageDraw.Draw(patch)
        for _ in range(2 if profile=='tape_repair' else 1):
            x=float(rng.uniform(.1,.8)*w);y=float(rng.uniform(.1,.8)*h);pw=float(rng.uniform(.12,.22)*w);ph=float(rng.uniform(.25,.6)*h)
            pd.rectangle((x,y,x+pw,y+ph),fill=(215,183,120,76),outline=(104,77,41,80),width=max(1,int(2*scale)))
            pd.line((x+pw-4*scale,y,x+pw-4*scale,y+ph),fill=(255,240,195,145),width=max(1,int(2*scale)))
        im=Image.alpha_composite(im,patch)
    return im.convert('RGB')
