"""Actual exported mesh rays, construction clearances and posed appearance samples.

Posed renders diagnose construction; the separate force-validation report proves
dynamic operation without state edits after reset. No architecture is hidden.
"""
import os
os.environ.setdefault('MUJOCO_GL', 'egl')
from pathlib import Path
import hashlib, json
import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/task_expansion_20261121'
meta = json.loads((ROOT / 'scenes/office/task40_authoring.json').read_text())
source = hashlib.sha256((ROOT / 'source/blender_master/office.blend').read_bytes()).hexdigest()
assert source == meta['source_sha256']
parity=json.loads((OUT/'office_usd_cavity_parity.json').read_text())
assert parity['status']=='passed' and parity['source_sha256']==source
assert {row['stage'] for row in parity['stages']}=={'authored','native','dual_render'}
for stage in parity['stages']:
    assert stage['sha256']==hashlib.sha256((ROOT/stage['file']).read_bytes()).hexdigest()
goal = meta['goals']['O11']['drawer_extract']
m = mujoco.MjModel.from_xml_path(str(ROOT / 'scenes/office/scene.xml'))
d = mujoco.MjData(m)
fixture, drawer, prop = [m.body(goal[k]).id for k in ('fixture','drawer','object')]
joint = m.joint(goal['drawer'] + '_joint').id
qa = int(m.jnt_qposadr[joint]); propqa = int(m.jnt_qposadr[int(m.body_jntadr[prop])])
mujoco.mj_forward(m,d)
origin = d.xpos[fixture].copy(); rotation = d.xmat[fixture].reshape(3,3).copy()
fixed = [g for g in range(m.ngeom) if m.geom_bodyid[g] == fixture and m.geom_group[g] == 1]
moving = [g for g in range(m.ngeom) if m.geom_bodyid[g] == drawer and m.geom_group[g] == 1]
assert all(m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH for g in fixed + moving)

def box(body, center, dimensions):
    hits = [g for g in range(m.ngeom) if m.geom_bodyid[g] == body and m.geom_contype[g]
            and np.allclose(m.geom_pos[g],center,atol=2e-6)
            and np.allclose(m.geom_size[g]*2,dimensions,atol=2e-6)]
    assert len(hits)==1,(center,dimensions,hits)
    g=hits[0]
    return {'geom':m.geom(g).name,'min':m.geom_pos[g]-m.geom_size[g],'max':m.geom_pos[g]+m.geom_size[g]}

left = box(fixture,[.016,-.009,.6215],[.002,.462,.197])
right = box(fixture,[.606,-.009,.6215],[.002,.462,.197])
roof = box(fixture,[.311,-.009,.719],[.588,.462,.002])
back = box(drawer,[0,.204,.053],[.546,.012,.094])
floor = box(drawer,[0,-.0175,0],[.570,.455,.012])
fascia = box(drawer,[0,-.251,.085],[.600,.018,.190])
drawer_x = float(m.body_pos[drawer][0]); drawer_z = float(m.body_pos[drawer][2])
side_gaps = [drawer_x+floor['min'][0]-left['max'][0],right['min'][0]-drawer_x-floor['max'][0]]
top_gap = roof['min'][2]-(drawer_z+back['max'][2])
closed_gap = roof['min'][2]-(drawer_z+fascia['max'][2])
rail_gaps=[]
for fixed_x,sign in [(.020,-1),(.6035,1)]:
    fr=box(fixture,[fixed_x,-.0175,.586],[.003,.435,.026])
    mr=box(drawer,[sign*.286,-.0175,.051],[.002,.435,.018])
    rail_gaps.append(float(drawer_x+mr['min'][0]-fr['max'][0] if sign<0 else fr['min'][0]-drawer_x-mr['max'][0]))
assert min(side_gaps)>.007 and min(rail_gaps)>.002
assert .002 < closed_gap < .004 and top_gap>.080

def ray(local,geoms):
    start=origin+rotation@np.array(local); direction=rotation@np.array([0.,1.,0.])
    hits=[(mujoco.mj_rayMesh(m,d,g,start,direction),g) for g in geoms]
    hits=[(dist,g) for dist,g in hits if dist>=0]
    assert hits,local
    dist,g=min(hits)
    return {'origin_fixture_local_m':list(local),'direction_fixture_local':[0,1,0],
            'first_distance_m':float(dist),'first_geom':m.geom(g).name,
            'first_hit_world_m':(start+direction*dist).tolist()}

static_rays=[ray([x,-.26,z],fixed) for x in [.0725,.3125,.5525] for z in [.55,.59,.62,.66,.70]]
assert min(r['first_distance_m'] for r in static_rays)>.47
d.qpos[qa]=.32;mujoco.mj_forward(m,d)
# These rays pass through the real mouth above the low moving back/side boards.
# Both fixed carcass and moving drawer visual meshes participate in the query.
open_rays=[ray([x,-.26,z],fixed+moving) for x in [.0725,.3125,.5525] for z in [.67,.70]]
assert min(r['first_distance_m'] for r in open_rays)>.47

renderer=mujoco.Renderer(m,height=850,width=1100)
opt=mujoco.MjvOption();opt.geomgroup[:]=1;opt.geomgroup[2]=0;opt.geomgroup[5]=0;opt.sitegroup[:]=0
renders=[]
initial_prop=d.qpos[propqa:propqa+3].copy()
axis_world=rotation@m.jnt_axis[joint]
for label,q in [('closed',0.),('half',.16),('open',.32)]:
    d.qpos[qa]=q;d.qpos[propqa:propqa+3]=initial_prop+axis_world*q;mujoco.mj_forward(m,d)
    for view,azimuth,elevation,distance in [('oblique',155.,-30.,1.65),('mouth',165.,-15.,1.55)]:
        cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam)
        cam.lookat[:]=origin+[.23,0,.60];cam.distance=distance;cam.azimuth=azimuth;cam.elevation=elevation
        renderer.update_scene(d,camera=cam,scene_option=opt)
        path=OUT/f'office_drawer_reveal_{label}_{view}.png';Image.fromarray(renderer.render()).save(path)
        renders.append({'image':str(path.relative_to(ROOT)),'label':label,'joint_q_m':q,'camera':{'lookat':cam.lookat.tolist(),'distance':distance,'azimuth':azimuth,'elevation':elevation},'architecture_visible':True,'state':'Explicit geometric diagnostic pose; not the force rollout.'})
renderer.close()
report={'status':'passed','source_sha256':source,'scope':__doc__.strip(),
        'usd_cavity_parity_proof':'office_usd_cavity_parity.json',
        'native_sha256':parity['native_sha256'],
        'usd_triangle_stage_hashes':{row['stage']:row['sha256'] for row in parity['stages']},
        'fixture':goal['fixture'],'drawer':goal['drawer'],'range_m':m.jnt_range[joint].tolist(),
        'original_front_and_handle_proof':'office_original_drawer_appearance_proof.json',
        'handle_stapler_revision_proof':'office_o11_handle_stapler_revision.json',
        'force_operation_proof':'office_drawer_force_validation.json',
        'independent_all_parent_collision_sweep':'office_drawer_sweep_geometry.json',
        'diagnosis':'The prior Boolean cavity was already real, but identical oak on the moving back and cavity rear obscured it. This correction adds solid dark liners and steel runners and lowers the moving plywood box behind the unchanged original fascia.',
        'clearances':{'lined_side_air_gaps_m':[float(x) for x in side_gaps],'fixed_moving_runner_air_gaps_m':rail_gaps,'air_above_moving_back_m':float(top_gap),'closed_fascia_top_reveal_m':float(closed_gap)},
        'actual_static_visual_mesh_rays':static_rays,'actual_full_open_visual_mesh_rays':open_rays,
        'ray_coverage':'Actual exported triangle meshes, including fixed carcass and added liners. Open rays also include moving drawer. No contact exclusions, hidden collision proxies, or material opacity determine these ray results.',
        'renders':renders}
(OUT/'office_drawer_reveal_validation.json').write_text(json.dumps(report,indent=2))
print(json.dumps({'status':'passed','source_sha256':source,'clearances':report['clearances'],'renders':len(renders)},indent=2))
