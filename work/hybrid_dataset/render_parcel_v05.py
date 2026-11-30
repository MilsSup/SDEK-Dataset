"""Blender renderer for layered labels, structural seams and real cardboard tears.

Prepare JSON scenes/textures with ordinary Python, then run this file in free
Blender. No photo or paid generative API is used. Masks describe geometry and
paper presence, never human/OCR legibility or real-world damage causality.
"""
from pathlib import Path
import sys,json,math,time,argparse,hashlib
import bpy
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
sys.path.insert(0,str(Path(__file__).resolve().parent))
import parcel_structure_v05 as structure
from damage_geometry import deform_points

argv=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
parser=argparse.ArgumentParser()
parser.add_argument('--dataset',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
parser.add_argument('--scene-ids',default='')
parser.add_argument('--limit',type=int,default=48)
parser.add_argument('--samples',type=int,default=12)
parser.add_argument('--width',type=int,default=960)
parser.add_argument('--height',type=int,default=800)
parser.add_argument('--threads',type=int,default=0)
args=parser.parse_args(argv);args.dataset=args.dataset.resolve();args.out=args.out.resolve()
args.out.mkdir(parents=True,exist_ok=True)

def save_json(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def path_for(value):
    p=Path(value)
    return p if p.is_absolute() else args.dataset/p

def load_image(value):
    return bpy.data.images.load(str(path_for(value)),check_existing=True)

def material(name,color=(.5,.3,.15),roughness=.7):
    m=bpy.data.materials.new(name);m.use_nodes=True
    bs=m.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value=(*color,1)
    bs.inputs['Roughness'].default_value=roughness
    return m

def assign(obj,m):
    obj.data.materials.clear();obj.data.materials.append(m)

def alpha_shader(name,texture,black=False):
    m=material(name,(.96,.96,.94),.62)
    ns=m.node_tree.nodes;ls=m.node_tree.links;bs=ns.get('Principled BSDF');out=ns.get('Material Output')
    tx=ns.new('ShaderNodeTexImage');tx.image=load_image(texture)
    if black:
        dark=ns.new('ShaderNodeEmission');dark.inputs['Color'].default_value=(0,0,0,1);dark.inputs['Strength'].default_value=1
    else:
        ls.new(tx.outputs['Color'],bs.inputs['Base Color'])
        noise=ns.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=210
        bump=ns.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.13;bump.inputs['Distance'].default_value=.0005
        ls.new(noise.outputs['Fac'],bump.inputs['Height']);ls.new(bump.outputs['Normal'],bs.inputs['Normal'])
    mix=ns.new('ShaderNodeMixShader');clear=ns.new('ShaderNodeBsdfTransparent')
    ls.new(tx.outputs['Alpha'],mix.inputs[0]);ls.new(clear.outputs[0],mix.inputs[1]);ls.new(dark.outputs[0] if black else bs.outputs[0],mix.inputs[2]);ls.new(mix.outputs[0],out.inputs[0])
    return m

def emission(name,color=(0,0,0)):
    m=bpy.data.materials.new(name);m.use_nodes=True;ns=m.node_tree.nodes;ns.clear();ls=m.node_tree.links
    out=ns.new('ShaderNodeOutputMaterial');e=ns.new('ShaderNodeEmission');e.inputs['Color'].default_value=(*color,1)
    e.inputs['Strength'].default_value=1;ls.new(e.outputs[0],out.inputs[0]);return m

def image_emission(name,mask,alpha_texture=None):
    m=emission(name);ns=m.node_tree.nodes;ls=m.node_tree.links;tx=ns.new('ShaderNodeTexImage')
    tx.image=load_image(mask);tx.image.colorspace_settings.name='Non-Color';tx.interpolation='Closest'
    color=tx.outputs['Color']
    if alpha_texture:
        alpha=ns.new('ShaderNodeTexImage');alpha.image=load_image(alpha_texture);alpha.interpolation='Closest'
        multiply=ns.new('ShaderNodeMixRGB');multiply.blend_type='MULTIPLY';multiply.inputs[0].default_value=1
        ls.new(color,multiply.inputs[1]);ls.new(alpha.outputs['Alpha'],multiply.inputs[2]);color=multiply.outputs[0]
    ls.new(color,ns.get('Emission').inputs['Color']);return m

def tape_material(opaque=False):
    if opaque:
        m=material('Brown overlapping repair tape',(.32,.18,.075),.25)
        bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Coat Weight'].default_value=.28
        noise=m.node_tree.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=95
        bump=m.node_tree.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.08;bump.inputs['Distance'].default_value=.0008
        m.node_tree.links.new(noise.outputs['Fac'],bump.inputs['Height']);m.node_tree.links.new(bump.outputs['Normal'],bs.inputs['Normal'])
        return m
    m=bpy.data.materials.new('Clear crinkled overlapping repair tape');m.use_nodes=True
    ns=m.node_tree.nodes;ns.clear();ls=m.node_tree.links
    out=ns.new('ShaderNodeOutputMaterial');mix=ns.new('ShaderNodeMixShader');clear=ns.new('ShaderNodeBsdfTransparent')
    clear.inputs['Color'].default_value=(.985,.98,.96,1)
    try:gloss=ns.new('ShaderNodeBsdfGlossy')
    except RuntimeError:gloss=ns.new('ShaderNodeBsdfAnisotropic')
    gloss.inputs['Color'].default_value=(.99,.99,.99,1);gloss.inputs['Roughness'].default_value=.12
    fresnel=ns.new('ShaderNodeFresnel');fresnel.inputs['IOR'].default_value=1.46
    ls.new(fresnel.outputs[0],mix.inputs[0]);ls.new(clear.outputs[0],mix.inputs[1]);ls.new(gloss.outputs[0],mix.inputs[2]);ls.new(mix.outputs[0],out.inputs[0])
    return m

def cardboard_material(scene,tag,face):
    inner=tag=='cardboard_inner';edge=tag=='cardboard_edge'
    m=material(tag+' '+str(face),(.48,.32,.15) if inner else (.57,.40,.22),.86)
    maps=scene.get('damage_face_textures',{})
    image=maps.get(face,scene.get('cardboard_asset'))
    if image:
        ns=m.node_tree.nodes;ls=m.node_tree.links;bs=ns.get('Principled BSDF')
        tx=ns.new('ShaderNodeTexImage');tx.image=load_image(image)
        if inner or edge:
            mul=ns.new('ShaderNodeMixRGB');mul.blend_type='MULTIPLY';mul.inputs[0].default_value=1
            mul.inputs[2].default_value=(.66,.56,.40,1) if inner else (.83,.67,.39,1)
            ls.new(tx.outputs['Color'],mul.inputs[1]);ls.new(mul.outputs[0],bs.inputs['Base Color'])
        else:ls.new(tx.outputs['Color'],bs.inputs['Base Color'])
        noise=ns.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=160
        bump=ns.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.2;bump.inputs['Distance'].default_value=.001
        ls.new(noise.outputs['Fac'],bump.inputs['Height']);ls.new(bump.outputs['Normal'],bs.inputs['Normal'])
        if edge:
            wave=ns.new('ShaderNodeTexWave');wave.wave_type='BANDS';wave.bands_direction='X';wave.inputs['Scale'].default_value=80
            ls.new(wave.outputs['Color'],bump.inputs['Height']);bump.inputs['Strength'].default_value=.35
    return m

def mesh_object(name,vertices,faces,uv,m,role,face=None):
    mesh=bpy.data.meshes.new(name);mesh.from_pydata(np.asarray(vertices,float).tolist(),[],np.asarray(faces,int).tolist());mesh.update()
    obj=bpy.data.objects.new(name,mesh);bpy.context.collection.objects.link(obj);assign(obj,m)
    if uv is not None:
        coords=np.asarray(uv,float);layer=mesh.uv_layers.new(name='UVMap')
        for poly in mesh.polygons:
            for li in poly.loop_indices:
                u,v=coords[mesh.loops[li].vertex_index];layer.data[li].uv=(float(u),float(1-v))
    obj['parcel_role']=role
    if face is not None:obj['parcel_face']=face
    return obj

def grid_object(name,point_fn,m,role,face=None,nx=28,ny=20):
    u,v=np.meshgrid(np.linspace(0,1,nx+1),np.linspace(0,1,ny+1));uf=u.ravel();vf=v.ravel()
    uv=np.column_stack([uf,vf]);vertices=np.asarray(point_fn(uf,vf),float);faces=[]
    assert vertices.shape==(len(uv),3)
    for j in range(ny):
        for i in range(nx):
            q=j*(nx+1)+i;faces.extend([[q,q+nx+1,q+nx+2],[q,q+nx+2,q+1]])
    return mesh_object(name,vertices,faces,uv,m,role,face)

def face_size(scene,face):
    w,d,h=np.asarray(scene['dimensions'],float)
    return {'top':(w,d),'bottom':(w,d),'front':(w,h),'back':(w,h),'left':(d,h),'right':(d,h)}[face]

def outside_point(scene,face,u,v,offset=0):
    # Tape is allowed to bridge a real seam or tear; source paper placement is
    # recorded separately. Prefer the structural helper's explicit raw API.
    if hasattr(structure,'raw_surface_point'):
        p=structure.raw_surface_point(scene,face,u,v)
    else:
        try:p=structure.map_surface_point(scene,face,u,v)
        except ValueError:
            if face=='top':
                # Linear bridge between the two actual flap-edge positions.
                gap=float(scene.get('structure',{}).get('gap_mm',8))/100
                fw,_=face_size(scene,face);a=.5-gap/(2*fw)-.00005;b=.5+gap/(2*fw)+.00005
                pa=np.asarray(structure.map_surface_point(scene,face,a,v));pb=np.asarray(structure.map_surface_point(scene,face,b,v))
                p=pa+(pb-pa)*np.clip((u-a)/(b-a),0,1)
            else:
                from damage_geometry import face_base_points
                p=deform_points(face_base_points(scene,face,np.array([[u,v]])),scene)[0]
    n=outside_normal(scene,face,u,v)
    return np.asarray(p,float)+n*np.asarray(offset)[...,None]

def outside_normal(scene,face,u,v):
    try:return np.asarray(structure.surface_normal(scene,face,u,v),float)
    except (ValueError,AttributeError):
        return np.asarray({'top':[0,0,1],'bottom':[0,0,-1],'front':[0,-1,0],'back':[0,1,0],'right':[1,0,0],'left':[-1,0,0]}[face],float)

def layer_face_uv(scene,layer,u,v):
    fw,fh=face_size(scene,layer['baseface']);pw,ph=np.asarray(layer['size_mm'],float)/100
    origin=np.asarray(layer.get('face_uv_origin',[.06,.1]),float)
    rotation=int(layer.get('rotation_degrees',0))%360
    if rotation==0:return origin+np.stack([u*pw/fw,v*ph/fh],axis=-1)
    if rotation==90:return origin+np.stack([(1-v)*ph/fw,u*pw/fh],axis=-1)
    if rotation==180:return origin+np.stack([(1-u)*pw/fw,(1-v)*ph/fh],axis=-1)
    if rotation==270:return origin+np.stack([v*ph/fw,(1-u)*pw/fh],axis=-1)
    raise ValueError('Only right-angle label rotations are supported')

def local_uv_for_face(scene,layer,fu,fv):
    fw,fh=face_size(scene,layer['baseface']);pw,ph=np.asarray(layer['size_mm'],float)/100
    ab=(np.stack([fu,fv],axis=-1)-np.asarray(layer.get('face_uv_origin',[.06,.1])))*np.array([fw,fh]);a,b=ab[...,0],ab[...,1]
    rotation=int(layer.get('rotation_degrees',0))%360
    return {0:(a/pw,b/ph),90:(b/pw,1-a/ph),180:(1-a/pw,1-b/ph),270:(1-b/pw,a/ph)}[rotation]

def paper_height(layer,u,v):
    height=.0012+int(layer.get('z_order',0))*.0012
    curl=layer.get('curl',{})
    if isinstance(curl,(int,float)):curl={'lift_mm':curl,'corner':[1,1]}
    corner=curl.get('corner',[1,1]);lift=float(curl.get('lift_mm',0))/100
    height=height+lift*np.exp(-((u-float(corner[0]))/.16)**2-((v-float(corner[1]))/.16)**2)
    if layer.get('damage_profile') in {'label_creased','all_mixed'}:
        height=height+.0022*np.exp(-((u-.54)/.035)**2)*np.sin(math.pi*v)**2
    return height

def layer_point(scene,layer,u,v):
    uv=layer_face_uv(scene,layer,u,v);fu,fv=uv[...,0],uv[...,1]
    return outside_point(scene,layer['baseface'],fu,fv,paper_height(layer,u,v))

def tape_lift(scene,layers,face,fu,fv):
    height=.001
    for layer in layers:
        if layer['baseface']!=face:continue
        u,v=local_uv_for_face(scene,layer,fu,fv)
        inside=(u>=0)&(u<=1)&(v>=0)&(v<=1)
        height=np.maximum(height,np.where(inside,paper_height(layer,u,v)+.0015,0))
    return height

def create_tapes(scene,layers,stack):
    recipe=dict(stack.get('tape_recipe',scene.get('tape_recipe',{})))
    profile=scene.get('tape_profile')
    if profile:
        recipe['count']=scene.get('tape_density',{'clear_cross':4,'patchwork':6,'overwrap':8}.get(profile,4))
        recipe['opaque_fraction']={'clear_cross':0.,'patchwork':.35,'overwrap':.22}.get(profile,recipe.get('opaque_fraction',.15))
    count=min(10,max(2,int(recipe.get('count',4))))
    opaque_fraction=float(recipe.get('opaque_fraction',.15));seed=int(scene.get('tape_seed',scene.get('seed',0)))%2**32;rng=np.random.default_rng(seed+505)
    objects=[];w,d,h=scene['dimensions'];clear=tape_material(False);brown=tape_material(True)
    heavy=count>=6
    # Physical bands cover top + front/back and two horizontal closed loops.
    specs=[]
    for i in range(min(3,2 if not heavy else 3)):
        width=float(rng.uniform(42,65))/100;center=[.50,.19,.81][i]
        opaque=bool(rng.random()<opaque_fraction)
        for face in ['top','front','back']:
            fw,fh=face_size(scene,face);c=1-center if face=='back' else center;u0=max(.01,c-width/(2*fw));u1=min(.99,c+width/(2*fw))
            specs.append((face,(u0,0,u1,1),opaque,'longitudinal_'+str(i)))
    for i in range(1 if not heavy else 2):
        center=[.63,.30][i];width=float(rng.uniform(40,65))/100
        opaque=bool(rng.random()<opaque_fraction)
        for face in ['front','right','back','left']:
            fw,fh=face_size(scene,face);v0=max(.01,center-width/(2*fh));v1=min(.99,center+width/(2*fh))
            specs.append((face,(0,v0,1,v1),opaque,'crosswrap_'+str(i)))
    # A visible ACT marker identifies the target in a multi-label scene. Honour
    # the source recipe by converting an entire physical tape band to clear
    # film if an opaque segment would cross that marker's bounding region.
    protected_groups=set()
    if recipe.get('protect_target_anchor_from_opaque_tape',True):
        target_layer=next(x for x in layers if x['role']=='current')
        im=load_image(target_layer['anchor_mask']);pixels=np.empty(len(im.pixels),np.float32);im.pixels.foreach_get(pixels)
        ww,hh=im.size;mask=pixels.reshape(hh,ww,4)[:,:,:3].max(axis=2)>.5;yy,xx=np.where(mask)
        if len(xx):
            lo=(xx.min()/ww,1-(yy.max()+1)/hh);hi=((xx.max()+1)/ww,1-yy.min()/hh)
            corners=layer_face_uv(scene,target_layer,np.array([lo[0],hi[0],hi[0],lo[0]]),np.array([lo[1],lo[1],hi[1],hi[1]]))
            ax0,ay0=corners.min(axis=0);ax1,ay1=corners.max(axis=0)
            for face,rect,opaque,group in specs:
                x0,y0,x1,y1=rect
                if opaque and face==target_layer['baseface'] and min(x1,ax1)>max(x0,ax0) and min(y1,ay1)>max(y0,ay0):protected_groups.add(group)
    specs=[(face,rect,False if group in protected_groups else opaque,group) for face,rect,opaque,group in specs]
    for i,(face,rect,opaque,group) in enumerate(specs):
        u0,v0,u1,v1=rect
        def point(u,v,face=face,rect=rect,i=i):
            u0,v0,u1,v1=rect;fu=u0+(u1-u0)*u;fv=v0+(v1-v0)*v
            wrinkle=.0018*(.5+.5*np.sin(u*55+v*93+i))*np.sin(math.pi*u)**2
            lift=tape_lift(scene,layers,face,fu,fv)+.001+i*.00008+wrinkle
            return outside_point(scene,face,fu,fv,lift)
        obj=grid_object(('Opaque' if opaque else 'Clear')+' tape '+group+' '+face,point,brown if opaque else clear,
                        'opaque_tape' if opaque else 'clear_tape',face,nx=24,ny=36)
        obj['band_group']=group;objects.append(obj)
    # Join the top strip to each side strip over the actual lifted flap edge.
    # This little air bridge is tape geometry, not a closing cardboard panel.
    for group in sorted({g for f,r,o,g in specs if g.startswith('longitudinal_')}):
        face,rect,opaque,_=next(x for x in specs if x[0]=='top' and x[3]==group)
        u0,_,u1,_=rect
        for side,top_v in [('front',1.),('back',0.)]:
            def bridge(u,v,side=side,top_v=top_v,u0=u0,u1=u1):
                fu=u0+(u1-u0)*u;tv=np.full_like(fu,top_v);su=fu if side=='front' else 1-fu;sv=np.zeros_like(fu)
                a=outside_point(scene,'top',fu,tv,tape_lift(scene,layers,'top',fu,tv)+.002)
                b=outside_point(scene,side,su,sv,tape_lift(scene,layers,side,su,sv)+.002)
                return a*(1-v[...,None])+b*v[...,None]
            obj=grid_object(('Opaque' if opaque else 'Clear')+' tape edge bridge '+group+' '+side,bridge,brown if opaque else clear,
                            'opaque_tape' if opaque else 'clear_tape',side,nx=24,ny=6)
            obj['band_group']=group;obj['tape_air_bridge']=True;objects.append(obj)
    return objects

def setup(scene):
    bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
    # Every scene owns its meshes, material graphs and float image buffers.
    # Purge the previous scene recursively instead of retaining 48 copies of
    # every RGBA texture and five temporary mask materials in Blender memory.
    bpy.data.orphans_purge(do_recursive=True)
    s=bpy.context.scene;s.render.engine='CYCLES';s.cycles.device='CPU';s.cycles.samples=args.samples;s.cycles.use_denoising=True
    s.cycles.transparent_max_bounces=32;s.cycles.max_bounces=10
    if args.threads:s.render.threads_mode='FIXED';s.render.threads=args.threads
    else:s.render.threads_mode='AUTO'
    s.render.resolution_x=args.width;s.render.resolution_y=args.height;s.render.resolution_percentage=100
    s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB';s.render.film_transparent=False;s.render.dither_intensity=0
    s.view_settings.view_transform='AgX';s.view_settings.look='AgX - Medium High Contrast'
    world=bpy.data.worlds.new('Neutral studio');world.use_nodes=True
    world.node_tree.nodes['Background'].inputs['Color'].default_value=(.69,.74,.8,1)
    world.node_tree.nodes['Background'].inputs['Strength'].default_value=.28;s.world=world
    mesh_specs=structure.build_structure(scene,resolution=24,tear_resolution=96);bodies=[]
    for item in mesh_specs:
        obj=mesh_object(item['name'],item['vertices'],item['faces'],item.get('uv'),
                        cardboard_material(scene,item.get('material_tag','cardboard_outer'),item.get('face','top')),
                        item.get('role','cardboard'),item.get('face'))
        obj['material_tag']=item.get('material_tag','cardboard_outer')
        bodies.append(obj)
    stack=scene.get('label_stack',scene.get('labels',{}));layers=stack['layers'];papers=[];target=None;target_layer=None
    for layer in sorted(layers,key=lambda r:int(r.get('z_order',0))):
        obj=grid_object('Paper '+layer['id']+' '+layer['role'],lambda u,v,layer=layer:layer_point(scene,layer,u,v),
                        alpha_shader('Paper '+layer['id'],layer['texture_rgba']),layer['role'],layer['baseface'],nx=32,ny=24)
        obj['label_id']=layer['id'];obj['texture_rgba']=str(layer['texture_rgba']);papers.append((obj,layer))
        if layer['role']=='current':target=obj;target_layer=layer
    assert target is not None,'A current target label is required'
    tapes=create_tapes(scene,layers,stack)
    floor=material('Matte support',(.22,.25,.25),.84)
    bpy.ops.mesh.primitive_cube_add(size=1,location=(0,0,-.07));support=bpy.context.object;support.name='Support';support.dimensions=(200,200,.12)
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True);assign(support,floor);support['parcel_role']='support'
    h=scene['dimensions'][2]
    for name,loc,energy,size in [('Key',(-3,-4,7),800,4),('Fill',(4,2,5),280,3)]:
        data=bpy.data.lights.new(name,'AREA');data.energy=energy;data.shape='DISK';data.size=size
        obj=bpy.data.objects.new(name,data);bpy.context.collection.objects.link(obj);obj.location=loc
        obj.rotation_euler=(Vector((0,0,h*.5))-obj.location).to_track_quat('-Z','Y').to_euler()
    camdata=bpy.data.cameras.new('Camera');camera=bpy.data.objects.new('Camera',camdata);bpy.context.collection.objects.link(camera)
    camera.location=scene['camera'];camera.rotation_euler=(Vector(scene.get('camera_target',(0,0,h*.47)))-camera.location).to_track_quat('-Z','Y').to_euler()
    camdata.sensor_width=36;camdata.sensor_fit='HORIZONTAL';camdata.lens=scene.get('focal_px',1080)*36/scene.get('image_resolution',[768,640])[0]
    camdata.clip_end=1000;s.camera=camera
    manifest=[{'name':o.name,'role':o.get('parcel_role'),'face':o.get('parcel_face'),'vertices':len(o.data.vertices),'polygons':len(o.data.polygons),
               'material_tag':o.get('material_tag'),'label_id':o.get('label_id'),'texture_rgba':o.get('texture_rgba'),
               'band_group':o.get('band_group'),'tape_air_bridge':bool(o.get('tape_air_bridge',False))}
              for o in s.objects if o.type=='MESH']
    return target,target_layer,papers,tapes,camera,manifest,structure.geometry_summary(scene,mesh_specs)

def field_key(layer,key):
    aliases={'field_full_mask':['field_full_mask','target_field_mask'],'field_intact_mask':['field_intact_mask','target_field_mask'],
             'anchor_mask':['anchor_mask']}
    for name in aliases[key]:
        if name in layer:return layer[name]
    raise KeyError('Missing target layer mask '+key)

def render_masks(target,layer,papers,tapes,stem):
    s=bpy.context.scene;saved=[]
    for o in s.objects:
        if o.type=='MESH':saved.append((o,list(o.data.materials),o.hide_render))
    bg=s.world.node_tree.nodes['Background'];old_strength=bg.inputs['Strength'].default_value;bg.inputs['Strength'].default_value=0
    old_view=s.view_settings.view_transform;old_look=s.view_settings.look;s.view_settings.view_transform='Standard';s.view_settings.look='None'
    old_samples=s.cycles.samples;old_denoise=s.cycles.use_denoising;s.cycles.samples=1;s.cycles.use_denoising=False
    black=emission('Mask black')
    alpha_black={o:alpha_shader('Mask black paper '+r['id'],r['texture_rgba'],black=True) for o,r in papers if o!=target}
    paths={}
    modes=[('full',field_key(layer,'field_full_mask'),False,False),('intact',field_key(layer,'field_intact_mask'),False,False),
           ('visible',field_key(layer,'field_intact_mask'),True,True),('anchor_full',field_key(layer,'anchor_mask'),False,False),
           ('anchor_visible',field_key(layer,'anchor_mask'),True,True)]
    for kind,mask,actual,use_alpha in modes:
        for o,materials,hidden in saved:
            o.hide_render=(hidden or o.get('parcel_role')=='clear_tape') if actual else o!=target
            assign(o,alpha_black.get(o,black))
        assign(target,image_emission('Target '+kind,mask,layer['texture_rgba'] if use_alpha else None));target.hide_render=False
        out=args.out/(stem+'_'+kind+'.png');s.render.filepath=str(out);bpy.ops.render.render(write_still=True);paths[kind]=out.name
    for o,materials,hidden in saved:
        o.data.materials.clear()
        for m in materials:o.data.materials.append(m)
        o.hide_render=hidden
    bg.inputs['Strength'].default_value=old_strength;s.view_settings.view_transform=old_view;s.view_settings.look=old_look
    s.cycles.samples=old_samples;s.cycles.use_denoising=old_denoise
    return paths

def mask_stats(paths):
    masks={}
    for key,name in paths.items():
        image=bpy.data.images.load(str(args.out/name),check_existing=False);a=np.empty(len(image.pixels),np.float32);image.pixels.foreach_get(a)
        masks[key]=a.reshape(-1,4)[:,:3].max(axis=1)>.5;bpy.data.images.remove(image)
    full=masks['full'];den=int(full.sum());anchor_den=int(masks['anchor_full'].sum())
    assert den>0,'Target field projects to no pixels'
    visible=masks['visible'];intact=masks['intact'];anchor=masks['anchor_visible']
    return {'full_field_pixels':den,'intact_field_pixels':int(intact.sum()),'visible_field_pixels':int(visible.sum()),
      'intact_field_fraction':round(float((full&intact).sum()/den),8),
      'visible_field_fraction':round(float((full&visible).sum()/den),8),
      'visible_pixels_outside_full':int((visible&~full).sum()),'intact_pixels_outside_full':int((intact&~full).sum()),
      'anchor_full_pixels':anchor_den,'anchor_visible_pixels':int(anchor.sum()),
      'anchor_visible_fraction':round(float((anchor&masks['anchor_full']).sum()/anchor_den),8) if anchor_den else 0}

paths=sorted((args.dataset/'scenes').glob('*.json'));specific={x for x in args.scene_ids.split(',') if x}
scenes=[json.loads(p.read_text(encoding='utf-8')) for p in paths]
if specific:
    scenes=[s for s in scenes if s['scene_id'] in specific]
    assert {s['scene_id'] for s in scenes}==specific
results=[];started=time.perf_counter()
for scene in scenes[:args.limit]:
    target,layer,papers,tapes,camera,objects,structural_summary=setup(scene)
    stem=scene['scene_id'];rgb=args.out/(stem+'.png');s=bpy.context.scene;s.render.filepath=str(rgb)
    t=time.perf_counter();bpy.ops.render.render(write_still=True);rgb_seconds=time.perf_counter()-t
    if not results:
        bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(args.out/'layered_parcel_example.blend'))
    t=time.perf_counter();mask_paths=render_masks(target,layer,papers,tapes,stem);mask_seconds=time.perf_counter()-t
    stats=mask_stats(mask_paths);stack=scene.get('label_stack',scene.get('labels',{}));annotation=stack.get('annotation',{})
    source_city=annotation.get('source_city',layer.get('printed_fields',{}).get('city'))
    reference_city=scene.get('manifest_city',source_city)
    # All damaged/occluded/ambiguous target cases remain candidates. Geometry
    # can establish lack of visible evidence, but cannot establish readability.
    if stats['visible_field_pixels']==0:answer='недостаточно данных';status='no_visible_target_field'
    elif stats['visible_field_fraction']<1 or stats['intact_field_fraction']<1 or stats['anchor_visible_fraction']<1:
        answer=None;status='withheld_damaged_or_occluded_target_requires_review'
    elif annotation.get('answer_policy') in {'requires_visual_review','withhold_until_visual_review','withheld'}:
        answer=None;status='withheld_source_damage_requires_review'
    else:answer='совпадает' if source_city==reference_city else 'не совпадает';status='generator_reference_not_legibility_reviewed'
    row={'image':rgb.name,'scene_id':stem,'split':scene.get('split','train_candidate'),'renderer':'Blender structural parcel 0.5',
      'samples':args.samples,'resolution':[args.width,args.height],'rgb_render_seconds':round(rgb_seconds,3),'mask_render_seconds':round(mask_seconds,3),
      'structure':scene.get('structure'),'structural_mesh_summary':structural_summary,'label_profile':stack.get('profile',scene.get('label_profile')),'target_label_id':annotation.get('target_label_id',layer['id']),
      'source_city':source_city,'manifest_city':reference_city,'expected_answer':answer,'expected_answer_status':status,
      'field_visibility':stats,'mask_files':mask_paths,'objects':objects,'label_layers':len(papers),'tape_meshes':len(tapes),
      'clear_tape_mask_policy':'Clear film excluded from geometric masks; photometric glare still requires visual review.',
      'paper_alpha_mask_policy':'RGBA cut-outs and opaque overlapping papers/tape contribute to intact/visible masks.',
      'human_legibility_reviewed':False,'mechanical_simulation_validated':False,'photo_realism_validated':False,'api_calls':0}
    results.append(row);save_json(args.out/'records.json',results)
    print('PARCEL_V05_RECORD',json.dumps(row,ensure_ascii=False),flush=True)
summary={'images':len(results),'samples':args.samples,'resolution':[args.width,args.height],'elapsed_seconds':round(time.perf_counter()-started,3),
 'median_rgb_render_seconds':round(float(np.median([r['rgb_render_seconds'] for r in results])),3) if results else None,
 'opaque_or_damaged_answers_withheld':sum(r['expected_answer'] is None for r in results),'paid_api_calls':0,
 'claim_boundary':'Procedural structure and synthetic paper/tape layers; not calibrated cardboard mechanics, human legibility, or demonstrated model-training benefit.'}
save_json(args.out/'metrics.json',summary);print('PARCEL_V05_SUMMARY',json.dumps(summary),flush=True)
