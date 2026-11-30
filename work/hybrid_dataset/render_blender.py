"""Run with Blender --background --python render_blender.py -- --dataset ...

PBR extension of the deterministic generator. Uses its source label textures and
scene JSON; it does not infer annotations from a generative model prompt.
"""
import bpy, sys, json, math, argparse, time, hashlib
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
import numpy as np

argslist=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
p=argparse.ArgumentParser()
p.add_argument('--dataset',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--limit',type=int,default=9)
p.add_argument('--samples',type=int,default=24)
p.add_argument('--width',type=int,default=768)
p.add_argument('--height',type=int,default=640)
p.add_argument('--templates',default='0,8,10')
args=p.parse_args(argslist)
args.dataset=args.dataset.resolve(); args.out=args.out.resolve(); args.out.mkdir(parents=True,exist_ok=True)

def save_json(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def mat(name,color,roughness=.7):
    m=bpy.data.materials.new(name); m.use_nodes=True
    bs=m.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value=(*color,1)
    bs.inputs['Roughness'].default_value=roughness
    return m

def set_material(obj,material):
    obj.data.materials.clear(); obj.data.materials.append(material)

def make_cube(name,loc,scale,material,bevel=0):
    bpy.ops.mesh.primitive_cube_add(size=1,location=loc)
    obj=bpy.context.object; obj.name=name; obj.dimensions=scale
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    set_material(obj,material)
    if bevel:
        mod=obj.modifiers.new('Small real edge bevel','BEVEL'); mod.width=bevel; mod.segments=3
        obj.modifiers.new('Weighted normals','WEIGHTED_NORMAL')
    return obj

def cardboard(scene):
    m=mat('CC0/own cardboard',(.55,.38,.21),.82)
    ns=m.node_tree.nodes; links=m.node_tree.links; bs=ns.get('Principled BSDF')
    t=ns.new('ShaderNodeTexImage'); t.image=bpy.data.images.load(str(args.dataset/scene['cardboard_asset']),check_existing=True)
    links.new(t.outputs['Color'],bs.inputs['Base Color'])
    if scene['split']=='train':
        rp=args.dataset/'assets/Cardboard001_1K-JPG_Roughness.jpg'
        npth=args.dataset/'assets/Cardboard001_1K-JPG_NormalGL.jpg'
        if rp.exists():
            r=ns.new('ShaderNodeTexImage'); r.image=bpy.data.images.load(str(rp),check_existing=True); r.image.colorspace_settings.name='Non-Color'
            links.new(r.outputs['Color'],bs.inputs['Roughness'])
        if npth.exists():
            n=ns.new('ShaderNodeTexImage'); n.image=bpy.data.images.load(str(npth),check_existing=True); n.image.colorspace_settings.name='Non-Color'
            normal=ns.new('ShaderNodeNormalMap'); normal.inputs['Strength'].default_value=.35
            links.new(n.outputs['Color'],normal.inputs['Color']); links.new(normal.outputs['Normal'],bs.inputs['Normal'])
    return m

def paper_material(label_path):
    m=mat('Printed paper',(.95,.95,.93),.58)
    ns=m.node_tree.nodes; links=m.node_tree.links; bs=ns.get('Principled BSDF')
    image=ns.new('ShaderNodeTexImage'); image.image=bpy.data.images.load(str(label_path),check_existing=True)
    links.new(image.outputs['Color'],bs.inputs['Base Color'])
    noise=ns.new('ShaderNodeTexNoise'); noise.inputs['Scale'].default_value=180
    bump=ns.new('ShaderNodeBump'); bump.inputs['Strength'].default_value=.15; bump.inputs['Distance'].default_value=.0005
    links.new(noise.outputs['Fac'],bump.inputs['Height']); links.new(bump.outputs['Normal'],bs.inputs['Normal'])
    return m

def clear_tape_material():
    # Infinitesimally thin clear coating. A volume/transmission cube would need
    # careful nested IOR boundaries; using that shortcut produced black strips.
    m=bpy.data.materials.new('Thin clear packing film'); m.use_nodes=True
    ns=m.node_tree.nodes; ns.clear(); ls=m.node_tree.links
    out=ns.new('ShaderNodeOutputMaterial'); mix=ns.new('ShaderNodeMixShader')
    clear=ns.new('ShaderNodeBsdfTransparent')
    try: gloss=ns.new('ShaderNodeBsdfGlossy')
    except RuntimeError: gloss=ns.new('ShaderNodeBsdfAnisotropic')
    gloss.inputs['Color'].default_value=(.98,.98,.98,1); gloss.inputs['Roughness'].default_value=.11
    fresnel=ns.new('ShaderNodeFresnel'); fresnel.inputs['IOR'].default_value=1.46
    ls.new(fresnel.outputs[0],mix.inputs[0]); ls.new(clear.outputs[0],mix.inputs[1]); ls.new(gloss.outputs[0],mix.inputs[2]); ls.new(mix.outputs[0],out.inputs[0])
    return m

def label_geometry(scene):
    """Source pixels run right/down; every label is on an external box face.

    One world unit is 100 mm. Source dimensions are independent of box size;
    physical size and placement are supplied by the scene rather than inferred
    from a fraction of the top face. The fallback only reads legacy releases.
    """
    w,d,h=scene['dimensions']
    if 'label_geometry' in scene:
        g=scene['label_geometry']
        origin=np.asarray(g['origin_world'],float)
        u_axis=np.asarray(g['u_axis_world'],float)
        v_axis=np.asarray(g['v_axis_world'],float)
        normal=np.asarray(g['normal_world'],float)
        width,height=np.asarray(g['size_mm'],float)/100
        face=g['surface']
    else:
        x,y,lw,lh=scene['label_uv']
        origin=np.array([-w/2+x*w,d/2-y*d,h])
        u_axis=np.array([1.,0,0]); v_axis=np.array([0.,-1,0]); normal=np.array([0.,0,1])
        width,height=lw*w,lh*d; face='top'
    assert face in {'top','front','right'},'Labels must use a supported external face'
    assert width>0 and height>0,'Physical label dimensions must be positive'
    assert np.allclose([np.linalg.norm(a) for a in [u_axis,v_axis,normal]],1), 'Label axes must be unit vectors'
    assert np.allclose(np.cross(v_axis,u_axis),normal), 'Source right/down winding must face outward'
    corners=np.array([origin,origin+u_axis*width,origin+u_axis*width+v_axis*height,origin+v_axis*height])
    face_plane={'top':(2,h,[0,0,1]),'front':(1,-d/2,[0,-1,0]),'right':(0,w/2,[1,0,0])}[face]
    axis,plane,expected_normal=face_plane
    assert np.allclose(corners[:,axis],plane,atol=1e-7),'Label must lie on the external box plane'
    assert np.allclose(normal,expected_normal),'Paper offset must point out of the box'
    low=np.array([-w/2,-d/2,0]);high=np.array([w/2,d/2,h])
    assert np.all(corners>=low-1e-7) and np.all(corners<=high+1e-7),'Label exceeds its external face'
    return face,origin,u_axis,v_axis,normal,float(width),float(height)


def surface(scene):
    _,origin,u_axis,v_axis,normal,physical_w,physical_h=label_geometry(scene)
    max_lift=min(.008,min(physical_w,physical_h)*.012)
    def pt(u,v,offset=0):
        # Sub-millimetre paper relief, always displaced out of the closed box.
        # The annotation render uses this exact same deformed mesh.
        wrinkle=.0008*math.sin(u*13+v*3)*math.sin(v*11)
        lifted=max_lift*math.exp(-((u-.985)/.09)**2-((v-.985)/.09)**2)
        outward=.0015+wrinkle+lifted+offset
        assert outward>0,'Paper cannot move into the box'
        return tuple(origin+u*physical_w*u_axis+v*physical_h*v_axis+normal*outward)
    return pt

def grid_mesh(name,point_fn,material,rect=(0,0,1,1),resolution=20,offset=0):
    x0,y0,x1,y1=rect
    verts=[]; uv=[]; faces=[]
    for j in range(resolution+1):
        for i in range(resolution+1):
            u=x0+(x1-x0)*i/resolution; v=y0+(y1-y0)*j/resolution
            verts.append(point_fn(u,v,offset)); uv.append((u,1-v))
    for j in range(resolution):
        for i in range(resolution):
            q=j*(resolution+1)+i; faces.append([q,q+resolution+1,q+resolution+2,q+1])
    mesh=bpy.data.meshes.new(name); mesh.from_pydata(verts,[],faces); mesh.update()
    obj=bpy.data.objects.new(name,mesh); bpy.context.collection.objects.link(obj)
    layer=mesh.uv_layers.new(name='UVMap')
    for poly in mesh.polygons:
        for li in poly.loop_indices: layer.data[li].uv=uv[mesh.loops[li].vertex_index]
    set_material(obj,material)
    return obj

def emission(name,color):
    m=bpy.data.materials.new(name); m.use_nodes=True
    ns=m.node_tree.nodes; ns.clear(); out=ns.new('ShaderNodeOutputMaterial'); e=ns.new('ShaderNodeEmission')
    e.inputs['Color'].default_value=(*color,1); e.inputs['Strength'].default_value=1
    m.node_tree.links.new(e.outputs[0],out.inputs[0]); return m

def field_emission():
    m=emission('Target UV mask',(1,1,1)); ns=m.node_tree.nodes; ls=m.node_tree.links
    image=bpy.data.images.new('Known field UV mask',width=720,height=470,alpha=True)
    a=np.zeros((470,720,4),np.float32); a[:,:,3]=1
    # Blender image pixels run bottom to top. Field in source PNG is x18..702,
    # y145..220. Pixels outside that field emit black.
    a[470-221:470-145,18:703,:3]=1
    image.pixels.foreach_set(a.ravel()); image.pack()
    tx=ns.new('ShaderNodeTexImage'); tx.image=image; tx.interpolation='Closest'
    ls.new(tx.outputs['Color'],ns.get('Emission').inputs['Color'])
    return m

def project(camera,point):
    q=world_to_camera_view(bpy.context.scene,camera,Vector(point))
    return [q.x*args.width,(1-q.y)*args.height]

def setup(scene,label_path,state):
    bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete(use_global=False)
    world=bpy.data.worlds.new('Soft neutral studio world'); world.use_nodes=True
    world.node_tree.nodes['Background'].inputs['Color'].default_value=(.68,.73,.8,1)
    world.node_tree.nodes['Background'].inputs['Strength'].default_value=.3
    s=bpy.context.scene; s.world=world; s.render.engine='CYCLES'; s.cycles.device='CPU'
    s.cycles.samples=args.samples; s.cycles.use_denoising=True
    s.render.resolution_x=args.width; s.render.resolution_y=args.height; s.render.resolution_percentage=100
    s.render.image_settings.file_format='PNG'; s.render.image_settings.color_mode='RGB'
    s.render.film_transparent=False; s.render.dither_intensity=0
    s.view_settings.view_transform='AgX'; s.view_settings.look='AgX - Medium High Contrast'; s.view_settings.exposure=0
    s.render.threads_mode='AUTO'
    w,d,h=scene['dimensions']
    board=cardboard(scene)
    box=make_cube('Parameterised cardboard box',(0,0,h/2),(w,d,h),board,.018)
    bpy.context.view_layer.objects.active=box; box.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.smart_project(island_margin=.02); bpy.ops.object.mode_set(mode='OBJECT')
    make_cube('Top closing seam',(0,0,h+.001),(.009,d,.003),mat('Seam',(.09,.055,.025)),.001)
    tape=clear_tape_material()
    tape_objects=[]
    bpy.ops.mesh.primitive_plane_add(size=1,location=(0,0,h+.006))
    strip=bpy.context.object; strip.name='Single thin top tape'; strip.dimensions=(.27,d,0)
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True); set_material(strip,tape); tape_objects.append(strip)
    paper=grid_mesh('Printed label',surface(scene),paper_material(label_path))
    # Narrow transparent strip over paper creates real, light-dependent glare.
    over_tape=grid_mesh('Label clear tape',surface(scene),tape,rect=(.0,.05,1,.13),resolution=12,offset=.001)
    tape_objects.append(over_tape)
    cover=None
    if state=='covered':
        cover=grid_mesh('Opaque target cover',surface(scene),mat('Opaque strip',(.045,.055,.06),.7),
            rect=((18-6)/720,(145-6)/470,(702+6)/720,(220+6)/470),resolution=8,offset=.003)
    floor_color={'train':(.23,.25,.25),'validation':(.20,.15,.10),'test':(.13,.19,.24)}[scene['split']]
    floormat=mat('Matte support',floor_color,.8)
    ns=floormat.node_tree.nodes; ls=floormat.node_tree.links; bs=ns.get('Principled BSDF')
    nt=ns.new('ShaderNodeTexNoise'); nt.inputs['Scale'].default_value=25
    bu=ns.new('ShaderNodeBump'); bu.inputs['Strength'].default_value=.13; bu.inputs['Distance'].default_value=.006
    ls.new(nt.outputs['Fac'],bu.inputs['Height']); ls.new(bu.outputs['Normal'],bs.inputs['Normal'])
    make_cube('Support',(0,0,-.07),(200,200,.12),floormat)
    for name,loc,power,size in [('Key',(-3,-4,7),700*scene['light_intensity'],4),('Fill',(4,2,5),250,3)]:
        data=bpy.data.lights.new(name,type='AREA'); data.energy=power; data.shape='DISK'; data.size=size
        obj=bpy.data.objects.new(name,data); bpy.context.collection.objects.link(obj); obj.location=loc
        obj.rotation_euler=(Vector((0,0,h/2))-obj.location).to_track_quat('-Z','Y').to_euler()
    data=bpy.data.cameras.new('Camera'); camera=bpy.data.objects.new('Camera',data); bpy.context.collection.objects.link(camera)
    camera.location=scene['camera']; camera.rotation_euler=(Vector((0,0,h*.47))-camera.location).to_track_quat('-Z','Y').to_euler()
    # focal_px belongs to the source scene's 768-pixel calibration. Changing
    # output resolution must not silently zoom the physical camera.
    source_width=scene.get('image_resolution',[768,640])[0]
    data.sensor_width=36; data.sensor_fit='HORIZONTAL'; data.lens=scene['focal_px']*36/source_width; data.clip_end=1000
    s.camera=camera
    return paper,cover,tape_objects,camera

def render_masks(paper,cover,tape_objects,pathbase):
    s=bpy.context.scene
    saved=[]
    for obj in s.objects:
        if obj.type=='MESH':
            saved.append((obj,list(obj.data.materials))); set_material(obj,black)
    set_material(paper,field_mask)
    for obj in tape_objects: obj.hide_render=True
    old_view=s.view_settings.view_transform; old_look=s.view_settings.look
    s.view_settings.view_transform='Standard'; s.view_settings.look='None'
    old_samples=s.cycles.samples; old_denoise=s.cycles.use_denoising
    s.cycles.samples=1; s.cycles.use_denoising=False
    paths={}
    if cover: cover.hide_render=True
    for kind in ['full','visible']:
        if kind=='visible' and cover: cover.hide_render=False
        path=Path(str(pathbase)+'_'+kind+'.png'); s.render.filepath=str(path); bpy.ops.render.render(write_still=True); paths[kind]=path.name
    for obj,materials in saved:
        obj.data.materials.clear()
        for m in materials: obj.data.materials.append(m)
    for obj in tape_objects: obj.hide_render=False
    s.view_settings.view_transform=old_view; s.view_settings.look=old_look
    s.cycles.samples=old_samples; s.cycles.use_denoising=old_denoise
    return paths

black=emission('Annotation black',(0,0,0)); field_mask=field_emission()
selected=[]; wanted={int(v) for v in args.templates.split(',')}
for path in sorted((args.dataset/'scenes').glob('*.json')):
    scene=json.loads(path.read_text(encoding='utf-8'))
    if scene['template_id'] in wanted and scene['scene_id'].find('_s00')>=0: selected.append(scene)
selected=sorted(selected,key=lambda s:s['template_id'])
results=[]; started=time.perf_counter()
for scene in selected:
    for state in ['match','mismatch','covered']:
        if len(results)>=args.limit: break
        source=args.dataset/'labels'/f"{scene['scene_id']}_{state}.png"
        paper,cover,tape_objects,camera=setup(scene,source,state)
        # Reuse source-free paper in covered state; the cover is a real object.
        if state=='covered':
            base=args.dataset/'labels'/f"{scene['scene_id']}_match.png"
            set_material(paper,paper_material(base))
        stem=f"{scene['scene_id']}_{state}"
        output=args.out/f'{stem}.png'
        s=bpy.context.scene; s.render.filepath=str(output)
        t=time.perf_counter(); bpy.ops.render.render(write_still=True); rgb_seconds=time.perf_counter()-t
        if not results:
            bpy.ops.file.pack_all(); bpy.ops.wm.save_as_mainfile(filepath=str(args.out/'parameterised_box_example.blend'))
        t=time.perf_counter(); masks=render_masks(paper,cover,tape_objects,args.out/stem); mask_seconds=time.perf_counter()-t
        fn=surface(scene)
        field_quad=[project(camera,fn(u,v)) for u,v in [(18/720,145/470),(702/720,145/470),(702/720,220/470),(18/720,220/470)]]
        face,origin,u_axis,v_axis,normal,paper_w,paper_h=label_geometry(scene)
        results.append({'image':output.name,'scene_id':scene['scene_id'],'split':scene['split'],'state':state,
            'renderer':'Blender 4.5 Cycles CPU','samples':args.samples,'resolution':[args.width,args.height],
            'box_size_mm':scene.get('box_size_mm',[round(v*100,3) for v in scene['dimensions']]),
            'label_surface':face,'label_size_mm':[round(paper_w*100,3),round(paper_h*100,3)],
            'placement_policy':'external face of a closed box; independent physical label size; outward paper relief',
            'rgb_render_seconds':round(rgb_seconds,3),'two_mask_render_seconds':round(mask_seconds,3),
            'source_label':str(source.relative_to(args.dataset)).replace('\\','/'),'target_polygon_approx':field_quad,'target_mask_files':masks,
            'polygon_note':'Deformed paper: use rendered pixel masks for exact visibility, four-corner polygon is approximate.',
            'expected_answer': 'недостаточно данных' if state=='covered' else ('совпадает' if state=='match' else 'не совпадает'),
            'manifest_city':scene['manifest_city'],'visible_city':None if state=='covered' else (scene['manifest_city'] if state=='match' else scene['other_city']),
            'real_photo':False,'photo_realism_validated':False,'trained_model':False})
        save_json(args.out/'pbr_records.json',results)
        print('PBR_RECORD',json.dumps(results[-1],ensure_ascii=False))
summary={'images':len(results),'samples':args.samples,'engine':'Cycles CPU','elapsed_seconds':round(time.perf_counter()-started,3),
    'rgb_render_seconds_total':round(sum(r['rgb_render_seconds'] for r in results),3),'mask_render_seconds_total':round(sum(r['two_mask_render_seconds'] for r in results),3),
    'median_rgb_render_seconds':round(float(np.median([r['rgb_render_seconds'] for r in results])),3) if results else None,
    'real_photo_transfer_tested':False,'api_spend_usd':0}
save_json(args.out/'pbr_metrics.json',summary)
print('PBR_SUMMARY',json.dumps(summary))
