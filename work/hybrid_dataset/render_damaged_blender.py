"""Run with Blender --background --python render_damaged_blender.py -- --dataset ...

PBR extension of the deterministic generator. Uses its source label textures and
scene JSON; it does not infer annotations from a generative model prompt.
"""
import bpy, sys, json, math, argparse, time, hashlib
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from damage_geometry import face_grid, deform_points, label_point, label_normal

argslist=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
p=argparse.ArgumentParser()
p.add_argument('--dataset',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--limit',type=int,default=9)
p.add_argument('--samples',type=int,default=24)
p.add_argument('--width',type=int,default=768)
p.add_argument('--height',type=int,default=640)
p.add_argument('--templates',default='0,8,10')
p.add_argument('--all-scenes',action='store_true',help='Select all available source scenes, then apply --limit.')
p.add_argument('--scene-ids',default='',help='Comma-separated scene IDs; overrides --templates.')
p.add_argument('--states',default='match,mismatch,covered',help='Comma-separated match/mismatch/covered.')
p.add_argument('--mesh-resolution',type=int,default=48)
args=p.parse_args(argslist)
args.dataset=args.dataset.resolve(); args.out=args.out.resolve(); args.out.mkdir(parents=True,exist_ok=True)
states=[s.strip() for s in args.states.split(',') if s.strip()]
assert states and set(states)<={'match','mismatch','covered'}
assert args.mesh_resolution>=4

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

def cardboard(scene,face='top'):
    m=mat('CC0/own cardboard '+face,(.55,.38,.21),.82)
    ns=m.node_tree.nodes; links=m.node_tree.links; bs=ns.get('Principled BSDF')
    maps=scene.get('damage_face_textures',scene.get('damaged_face_textures',{}))
    color=maps.get(face,scene['cardboard_asset'])
    t=ns.new('ShaderNodeTexImage'); t.image=bpy.data.images.load(str(args.dataset/color),check_existing=True)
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


def opaque_cover_material():
    """One matching paper grid; only the target strip is opaque in RGB.

    A coarse independent rectangular grid can dip through a deeply dented
    label. Matching its complete vertex grid avoids that intersection.
    """
    m=mat('Opaque target strip',(.045,.055,.06),.7)
    ns=m.node_tree.nodes;ls=m.node_tree.links;bs=ns.get('Principled BSDF');out=ns.get('Material Output')
    uv=ns.new('ShaderNodeTexCoord');sep=ns.new('ShaderNodeSeparateXYZ');ls.new(uv.outputs['UV'],sep.inputs[0])
    gates=[]
    for axis,operation,threshold in [('X','GREATER_THAN',12/720),('X','LESS_THAN',708/720),
                                    ('Y','GREATER_THAN',1-226/470),('Y','LESS_THAN',1-139/470)]:
        gate=ns.new('ShaderNodeMath');gate.operation=operation;ls.new(sep.outputs[axis],gate.inputs[0]);gate.inputs[1].default_value=threshold;gates.append(gate.outputs[0])
    factor=gates[0]
    for other in gates[1:]:
        mul=ns.new('ShaderNodeMath');mul.operation='MULTIPLY';ls.new(factor,mul.inputs[0]);ls.new(other,mul.inputs[1]);factor=mul.outputs[0]
    clear=ns.new('ShaderNodeBsdfTransparent');mix=ns.new('ShaderNodeMixShader');ls.new(factor,mix.inputs[0]);ls.new(clear.outputs[0],mix.inputs[1]);ls.new(bs.outputs[0],mix.inputs[2]);ls.new(mix.outputs[0],out.inputs['Surface'])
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
        # A 0.6 mm base gap accommodates triangulation error of the denser
        # body mesh; it is not an assertion about adhesive film thickness.
        outward=.006+wrinkle+lifted+offset
        assert outward>0,'Paper cannot move into the box'
        # Exactly the same global deformation as the box, plus outward paper
        # relief measured along the local deformed surface normal.
        return tuple(label_point(scene,u,v,outward_offset=outward))
    return pt


def deformed_box(scene):
    """Shared boundary points give a visually closed mesh, with per-face UVs.

    Mesh triangles and deformed points are the same contract as the software
    renderer. Vertices are welded after UV assignment; no shrink-wrap guess is
    used for the label. These shapes are procedural stress cases, not results
    of a calibrated mechanical cardboard simulation.
    """
    vertices=[];triangles=[];uvs=[];material_indices=[]
    names=['top','front','back','left','right','bottom']
    for mi,face in enumerate(names):
        v,uv,tri=face_grid(scene,face,args.mesh_resolution)
        start=len(vertices);vertices.extend(np.asarray(v).tolist())
        uvs.extend(np.asarray(uv).tolist())
        triangles.extend((np.asarray(tri,dtype=int)+start).tolist())
        material_indices.extend([mi]*len(tri))
    mesh=bpy.data.meshes.new('Shared procedural damaged box')
    mesh.from_pydata(vertices,[],triangles);mesh.update()
    obj=bpy.data.objects.new('Damaged closed cardboard box',mesh)
    bpy.context.collection.objects.link(obj)
    for name in names:mesh.materials.append(cardboard(scene,name))
    layer=mesh.uv_layers.new(name='UVMap')
    for poly,mi in zip(mesh.polygons,material_indices):
        poly.material_index=mi
        for li in poly.loop_indices:
            u,v=uvs[mesh.loops[li].vertex_index]
            layer.data[li].uv=(u,1-v)
    # Weld matching boundary vertices without discarding per-loop UV islands.
    import bmesh
    bm=bmesh.new();bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=1e-7)
    bm.to_mesh(mesh);bm.free();mesh.update()
    return obj


def top_surface(scene,rect=(0,0,1,1)):
    w,d,h=scene['dimensions'];x0,y0,x1,y1=rect
    def base(u,v):
        return np.array([-w/2+(x0+(x1-x0)*u)*w,d/2-(y0+(y1-y0)*v)*d,h])
    def point(u,v,offset=0):
        q=base(u,v);eps=1e-4
        # Work in the complete top face so narrow strips do not yield a
        # degenerate finite-difference direction.
        pu=deform_points(np.array([q+[eps,0,0],q-[eps,0,0]]),scene)
        pv=deform_points(np.array([q+[0,-eps,0],q-[0,-eps,0]]),scene)
        n=np.cross(pv[0]-pv[1],pu[0]-pu[1]);n/=np.linalg.norm(n)
        return tuple(deform_points(np.array([q]),scene)[0]+n*offset)
    return point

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
    box=deformed_box(scene)
    grid_mesh('Top closing seam',top_surface(scene,rect=(.499,0,.501,1)),mat('Seam',(.09,.055,.025)),resolution=24,offset=.0008)
    tape=clear_tape_material()
    tape_objects=[]
    strip=grid_mesh('Deformed top clear tape',top_surface(scene,rect=(.5-.135/w,0,.5+.135/w,1)),tape,resolution=24,offset=.0012)
    tape_objects.append(strip)
    paper=grid_mesh('Printed label',surface(scene),paper_material(label_path),resolution=28)
    # Narrow transparent strip over paper creates real, light-dependent glare.
    over_tape=grid_mesh('Label clear tape',surface(scene),tape,rect=(.0,.05,1,.13),resolution=12,offset=.001)
    tape_objects.append(over_tape)
    cover=None
    if state=='covered':
        cover=grid_mesh('Opaque target cover',surface(scene),opaque_cover_material(),resolution=28,offset=.003)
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
    world_background=s.world.node_tree.nodes.get('Background')
    old_world_strength=world_background.inputs['Strength'].default_value
    world_background.inputs['Strength'].default_value=0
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
    saved_visibility=[(obj,obj.hide_render) for obj in s.objects if obj.type=='MESH']
    if cover: cover.hide_render=True
    for kind in ['full','visible']:
        # Full: projected paper field without occlusion by the body, floor,
        # covers or film. Visible: actual box/cover depth occlusion. This
        # distinction matters when a deep dent folds material across paper.
        for obj,was_hidden in saved_visibility:
            obj.hide_render=(obj!=paper) if kind=='full' else was_hidden
        if cover:cover.hide_render=(kind=='full')
        for obj in tape_objects:obj.hide_render=True
        path=Path(str(pathbase)+'_'+kind+'.png'); s.render.filepath=str(path); bpy.ops.render.render(write_still=True); paths[kind]=path.name
    for obj,was_hidden in saved_visibility:obj.hide_render=was_hidden
    for obj,materials in saved:
        obj.data.materials.clear()
        for m in materials: obj.data.materials.append(m)
    for obj in tape_objects: obj.hide_render=False
    s.view_settings.view_transform=old_view; s.view_settings.look=old_look
    s.cycles.samples=old_samples; s.cycles.use_denoising=old_denoise
    world_background.inputs['Strength'].default_value=old_world_strength
    return paths


def mask_statistics(paths):
    masks={}
    for kind,filename in paths.items():
        image=bpy.data.images.load(str(args.out/filename),check_existing=False)
        values=np.empty(len(image.pixels),dtype=np.float32);image.pixels.foreach_get(values)
        masks[kind]=values.reshape((-1,4))[:,:3].max(axis=1)>.5
        bpy.data.images.remove(image)
    full=masks['full'];visible=masks['visible'];denominator=int(full.sum())
    assert denominator>0,'Projected field has no pixels in this view'
    outside=int(np.logical_and(visible,~full).sum())
    # Store any raster disagreement rather than interpreting it as legibility.
    ratio=float(np.logical_and(full,visible).sum()/denominator)
    return {'full_field_pixels':denominator,'visible_field_pixels':int(visible.sum()),
            'visible_pixels_outside_full':outside,'visible_field_fraction':round(ratio,8)}

black=emission('Annotation black',(0,0,0)); field_mask=field_emission()
selected=[]; wanted={int(v) for v in args.templates.split(',')}
specific={s.strip() for s in args.scene_ids.split(',') if s.strip()}
for path in sorted((args.dataset/'scenes').glob('*.json')):
    scene=json.loads(path.read_text(encoding='utf-8'))
    if specific:
        choose=scene['scene_id'] in specific
    else:
        choose=args.all_scenes or (scene['template_id'] in wanted and scene['scene_id'].find('_s00')>=0)
    if choose:selected.append(scene)
selected=sorted(selected,key=lambda s:(s['template_id'],s['scene_id']))
if specific:assert {s['scene_id'] for s in selected}==specific,'Unknown requested scene ID'
results=[]; started=time.perf_counter()
for scene in selected:
    for state in states:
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
        visibility=mask_statistics(masks)
        fraction=visibility['visible_field_fraction']
        answer=('недостаточно данных' if fraction==0 else
                ('совпадает' if state=='match' else 'не совпадает') if fraction==1 else None)
        answer_status=('insufficient_field_visibility' if fraction==0 else
                       'generator_reference_not_legibility_reviewed' if fraction==1 else
                       'withheld_partial_visibility_requires_review')
        fn=surface(scene)
        field_quad=[project(camera,fn(u,v)) for u,v in [(18/720,145/470),(702/720,145/470),(702/720,220/470),(18/720,220/470)]]
        face,origin,u_axis,v_axis,normal,paper_w,paper_h=label_geometry(scene)
        results.append({'image':output.name,'scene_id':scene['scene_id'],'split':scene['split'],'state':state,
            'renderer':'Blender 4.5 Cycles CPU damaged mesh','samples':args.samples,'resolution':[args.width,args.height],
            'damage':scene.get('damage'),
            'field_visibility':visibility,'expected_answer_status':answer_status,
            'box_size_mm':scene.get('box_size_mm',[round(v*100,3) for v in scene['dimensions']]),
            'body_mesh_resolution':args.mesh_resolution,'label_outward_base_gap_mm':.6,
            'label_surface':face,'label_size_mm':[round(paper_w*100,3),round(paper_h*100,3)],
            'placement_policy':'external deformed face of a closed box; same deformation for body/label/tape; independent physical source label size',
            'rgb_render_seconds':round(rgb_seconds,3),'two_mask_render_seconds':round(mask_seconds,3),
            'source_label':str(source.relative_to(args.dataset)).replace('\\','/'),'target_polygon_approx':field_quad,'target_mask_files':masks,
            'polygon_note':'Deformed paper: use rendered pixel masks for exact visibility, four-corner polygon is approximate.',
            'expected_answer':answer,
            'manifest_city':scene['manifest_city'],'visible_city':(scene['manifest_city'] if state=='match' else scene['other_city']) if fraction==1 else None,
            'source_city':scene['manifest_city'] if state!='mismatch' else scene['other_city'],
            'real_photo':False,'photo_realism_validated':False,'trained_model':False})
        save_json(args.out/'pbr_records.json',results)
        print('PBR_RECORD',json.dumps(results[-1],ensure_ascii=False))
summary={'images':len(results),'samples':args.samples,'engine':'Cycles CPU damaged mesh','elapsed_seconds':round(time.perf_counter()-started,3),
    'rgb_render_seconds_total':round(sum(r['rgb_render_seconds'] for r in results),3),'mask_render_seconds_total':round(sum(r['two_mask_render_seconds'] for r in results),3),
    'median_rgb_render_seconds':round(float(np.median([r['rgb_render_seconds'] for r in results])),3) if results else None,
    'real_photo_transfer_tested':False,'api_spend_usd':0,
    'damage_profiles':sorted({r['damage']['profile'] for r in results if r.get('damage')}),
    'mechanical_simulation_validated':False,'claim_boundary':'Procedural visual stress cases, not calibrated transport-damage probabilities or proven OCR/VLM training benefit.'}
save_json(args.out/'pbr_metrics.json',summary)
print('PBR_SUMMARY',json.dumps(summary))
