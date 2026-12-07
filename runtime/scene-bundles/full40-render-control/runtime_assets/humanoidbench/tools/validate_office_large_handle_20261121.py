"""Matching compact O11 pulls, actual openings and retained80mm inward prop.

Source-derived exported meshes/collision boxes and reset metadata are inspected.
This is a geometry/reset regression, not an autonomous manipulation rollout.
"""
from pathlib import Path
import hashlib,itertools,json,sys,xml.etree.ElementTree as ET
import mujoco
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from humanoidbench.tasks import apply_reset
BACKUP=ROOT.parent/'humanoidbench_backups/o11_compact_matching_handles_20261121_before'
INWARD_BASELINE=ROOT.parent/'humanoidbench_backups/o11_large_handle_stapler_inward_20261121_before'
OUT=ROOT/'artifacts/task_expansion_20261121'
meta=json.loads((ROOT/'scenes/office/task40_authoring.json').read_text())
before=json.loads((BACKUP/'scenes/office/task40_authoring.json').read_text())
source=hashlib.sha256((ROOT/'source/blender_master/office.blend').read_bytes()).hexdigest()
assert source==meta['source_sha256']
goal=meta['goals']['O11']['drawer_extract'];assert meta['goals']['O11']==before['goals']['O11']
assert meta['robot_spawns']['O11']==before['robot_spawns']['O11']
assert meta['joint_resets']['O11']==before['joint_resets']['O11']

def load(folder,metadata):
    xmlpath=folder/'scenes/office/scene.xml';xml=ET.parse(xmlpath).getroot()
    for asset in xml.findall('./asset/*[@file]'):
        path=Path(asset.get('file'))
        if not path.is_absolute():path=(xmlpath.parent/path).resolve()
        if not path.exists():
            path=ROOT/'assets_v3'/path.name
            assert path.exists() and hashlib.sha256(path.read_bytes()).hexdigest().startswith(path.stem),path
        asset.set('file',str(path))
    m=mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'));d=mujoco.MjData(m)
    apply_reset(m,d,{'reset':metadata['resets']['O11'],'joint_reset':metadata['joint_resets']['O11'],'robot_spawn':None})
    mujoco.mj_forward(m,d)
    return m,d

m,d=load(ROOT,meta);oldm,oldd=load(BACKUP,before)
drawer=m.body(goal['drawer']).id;fixture=m.body(goal['fixture']).id;prop=m.body(goal['object']).id
rot=d.xmat[drawer].reshape(3,3).copy();origin=d.xpos[drawer].copy()
collision=[g for g in range(m.ngeom) if m.geom_bodyid[g]==drawer and m.geom_contype[g]]
def bounds(model,data,g,frame_rotation,frame_origin):
    corners=np.asarray(list(itertools.product([-1,1],repeat=3)))*model.geom_size[g]
    world=data.geom_xpos[g]+corners@data.geom_xmat[g].reshape(3,3).T
    local=(world-frame_origin)@frame_rotation
    return local.min(0),local.max(0)
def find(center,dimensions,body_id=drawer,frame_rot=None,frame_origin=None):
    hits=[g for g in range(m.ngeom)if m.geom_bodyid[g]==body_id and m.geom_contype[g]and np.allclose(m.geom_pos[g],center,atol=1e-6)
          and np.allclose(m.geom_size[g]*2,dimensions,atol=1e-6)]
    assert len(hits)==1,(center,hits)
    g=hits[0];lo,hi=bounds(m,d,g,rot if frame_rot is None else frame_rot,origin if frame_origin is None else frame_origin)
    return g,lo,hi
bar,blo,bhi=find([0,-.325,.125],[.180,.020,.020])
left,llo,lhi=find([-.080,-.2925,.125],[.020,.065,.020])
right,rlo,rhi=find([.080,-.2925,.125],[.020,.065,.020])
fascia,flo,fhi=find([0,-.251,.085],[.600,.018,.190])
inner_span=float(rlo[0]-lhi[0]);rear_gap=float(flo[1]-bhi[1])
assert abs(inner_span-.140)<1e-6 and abs(rear_gap-.055)<1e-6
site=m.site(goal['drawer']+'_grasp').id
grasp_local=rot.T@(d.site_xpos[site]-origin)
np.testing.assert_allclose(grasp_local,[0,-.325,.125],atol=1e-6)
np.testing.assert_allclose(d.site_xpos[site],d.geom_xpos[bar],atol=1e-6)
# The visual material group is solely the redesigned dark handle. Ray through
# its empty XY opening from above; a whole-loop bounding proxy would fail too.
handle_visuals=[g for g in range(m.ngeom) if m.geom_bodyid[g]==drawer and m.geom_group[g]==1
                and m.geom_matid[g]>=0 and m.mat(int(m.geom_matid[g])).name=='office_dark']
assert handle_visuals
visual_points=[]
for g in handle_visuals:
    mid=int(m.geom_dataid[g]);start=int(m.mesh_vertadr[mid]);count=int(m.mesh_vertnum[mid])
    world=d.geom_xpos[g]+m.mesh_vert[start:start+count]@d.geom_xmat[g].reshape(3,3).T
    visual_points.extend((world-origin)@rot)
visual_points=np.asarray(visual_points);visual_lo=visual_points.min(0);visual_hi=visual_points.max(0)
np.testing.assert_allclose(visual_hi-visual_lo,[.180,.075,.020],atol=1e-6)
hole_rays=[]
all_drawer_box_bounds=[bounds(m,d,g,rot,origin)for g in collision]
for x in [-.05,0,.05]:
    for y in [-.300,-.275]:
        local=np.array([x,y,.24]);start=origin+rot@local;direction=rot@np.array([0.,0.,-1.])
        hits=[mujoco.mj_rayMesh(m,d,g,start,direction)for g in handle_visuals]
        assert all(t<0 for t in hits),(local,hits)
        # Full vertical line misses each of all three solid handle members.
        assert not any(lo[0]<=x<=hi[0] and lo[1]<=y<=hi[1]
                       for lo,hi in all_drawer_box_bounds)
        hole_rays.append({'origin_drawer_local_m':local.tolist(),'direction_drawer_local':[0,0,-1],'visual_hit':False,'physical_member_hit':False})
bar_ray_start=origin+rot@np.array([0.,-.325,.24]);direction=rot@np.array([0.,0.,-1.])
bar_hit=min(t for g in handle_visuals if (t:=mujoco.mj_rayMesh(m,d,g,bar_ray_start,direction))>=0)
assert abs(bar_hit-.105)<1e-6

# The left pull is fixed to the original adjacent fascia and matches the right.
fixture_rot=d.xmat[fixture].reshape(3,3).copy();left_origin=d.xpos[fixture]+fixture_rot@np.array([-.3125,0,.535])
left_bar,lbar_lo,lbar_hi=find([-.3125,-.325,.660],[.180,.020,.020],fixture,fixture_rot,left_origin)
left_post1,lp1lo,lp1hi=find([-.3925,-.2925,.660],[.020,.065,.020],fixture,fixture_rot,left_origin)
left_post2,lp2lo,lp2hi=find([-.2325,-.2925,.660],[.020,.065,.020],fixture,fixture_rot,left_origin)
left_visuals=[g for g in range(m.ngeom)if m.geom_bodyid[g]==fixture and m.geom_group[g]==1 and m.geom_matid[g]>=0 and m.mat(int(m.geom_matid[g])).name=='office_dark']
left_points=[]
for g in left_visuals:
    mid=int(m.geom_dataid[g]);a=int(m.mesh_vertadr[mid]);n=int(m.mesh_vertnum[mid])
    world=d.geom_xpos[g]+m.mesh_vert[a:a+n]@d.geom_xmat[g].reshape(3,3).T
    local=(world-left_origin)@fixture_rot
    left_points.extend(local[(abs(local[:,0])<.12)&(local[:,1]<-.259)&(abs(local[:,2]-.125)<.02)])
left_points=np.asarray(left_points);assert len(left_points)
np.testing.assert_allclose(left_points.min(0),visual_lo,atol=1e-6);np.testing.assert_allclose(left_points.max(0),visual_hi,atol=1e-6)
assert np.sqrt(((left_points[:,None]-visual_points[None])**2).sum(2).min(1)).max()<1e-6
assert all(m.geom_matid[g]==m.geom_matid[handle_visuals[0]]for g in left_visuals)
fixed_colliders=[g for g in range(m.ngeom)if m.geom_bodyid[g]==fixture and m.geom_contype[g]]
left_fixed_bounds=[bounds(m,d,g,fixture_rot,left_origin)for g in fixed_colliders]
left_rays=[]
for x in [-.05,0,.05]:
    for y in [-.300,-.275]:
        local=np.array([x,y,.24]);start=left_origin+fixture_rot@local;direction=fixture_rot@np.array([0.,0.,-1.])
        assert all(mujoco.mj_rayMesh(m,d,g,start,direction)<0 for g in left_visuals)
        assert not any(lo[0]<=x<=hi[0]and lo[1]<=y<=hi[1]for lo,hi in left_fixed_bounds)
        left_rays.append({'origin_handle_frame_m':local.tolist(),'direction':[0,0,-1],'visual_hit':False,'physical_member_hit':False})

old_drawer=oldm.body(goal['drawer']).id;old_rot=oldd.xmat[old_drawer].reshape(3,3);old_origin=oldd.xpos[old_drawer]
old_site=oldm.site(goal['drawer']+'_grasp').id
old_colliders=[g for g in range(oldm.ngeom)if oldm.geom_bodyid[g]==old_drawer and oldm.geom_contype[g]]
old_bar=min(old_colliders,key=lambda g:np.linalg.norm(oldd.geom_xpos[g]-oldd.site_xpos[old_site]))
old_lo,old_hi=bounds(oldm,oldd,old_bar,old_rot,old_origin)
compact_old_prop=oldd.xpos[oldm.body(goal['object']).id].copy();new_prop=d.xpos[prop].copy()
np.testing.assert_allclose(new_prop,compact_old_prop,atol=1e-7)
baseline_meta=json.loads((INWARD_BASELINE/'scenes/office/task40_authoring.json').read_text())
baseline_model,baseline_data=load(INWARD_BASELINE,baseline_meta)
old_prop=baseline_data.xpos[baseline_model.body(goal['object']).id].copy();delta=new_prop-old_prop
np.testing.assert_allclose(delta,[-.080,0,0],atol=1e-6)
new_reset=np.asarray(meta['resets']['O11'][goal['object']]['position'])
np.testing.assert_allclose(new_prop,new_reset,atol=1e-7)
np.testing.assert_allclose(new_prop,[.35,old_prop[1],old_prop[2]],atol=1e-6)
fixture_rotation=d.xmat[fixture].reshape(3,3);fixture_local=fixture_rotation.T@(new_prop-d.xpos[fixture])
np.testing.assert_allclose(fixture_local,[.3125,0,.5413],atol=1e-6)
manifest=json.loads((ROOT/'isaac_assets/office/authoring_manifest.json').read_text())
oldmanifest=json.loads((BACKUP/'isaac_assets/office/authoring_manifest.json').read_text())
for field in ['world_matrix','parent','joints','inertial']:
    assert next(b for b in manifest['bodies']if b['id']==goal['drawer'])[field]==next(b for b in oldmanifest['bodies']if b['id']==goal['drawer'])[field],field
old_fixture=next(b for b in oldmanifest['bodies']if b['id']==goal['fixture'])
new_fixture=next(b for b in manifest['bodies']if b['id']==goal['fixture'])
old_left_geoms=[g for g in range(oldm.ngeom)if oldm.geom_bodyid[g]==oldm.body(goal['fixture']).id and oldm.geom_contype[g]and np.allclose(oldm.geom_pos[g],[-.3125,-.275,.660],atol=1e-6)]
assert len(old_left_geoms)==1
exclude_before={oldm.geom(old_left_geoms[0]).name};exclude_after={m.geom(g).name for g in [left_bar,left_post1,left_post2]}
assert [{k:v for k,v in c.items()if k!='name'}for c in old_fixture['collisions']if c['name']not in exclude_before]==[{k:v for k,v in c.items()if k!='name'}for c in new_fixture['collisions']if c['name']not in exclude_after]
appearance=json.loads((OUT/'office_original_drawer_appearance_proof.json').read_text())
assert appearance['status']=='passed' and appearance['source_sha256']==source
assert appearance['results']['Drawer handle.001']['unchanged']['material_binding_and_shader_sha256']
export_prop=next(b for b in manifest['bodies']if b['id']==goal['object'])
np.testing.assert_allclose(np.asarray(export_prop['world_matrix'])[:3,3],new_reset,atol=1e-7)
report={'status':'passed','source_sha256':source,'scope':__doc__.strip(),'before_source_sha256':before['source_sha256'],
        'backup':str(BACKUP),'handle':{'original_span_m':float(old_hi[0]-old_lo[0]),'original_bar_dimensions_drawer_m':(old_hi-old_lo).tolist(),'original_rear_clearance_m':float(flo[1]-old_hi[1]),'outer_span_m':float(visual_hi[0]-visual_lo[0]),'bar_cross_section_m':(bhi-blo)[1:].tolist(),'inner_clear_span_m':inner_span,'inner_front_clearance_m':rear_gap,'actual_handle_site_drawer_local_m':grasp_local.tolist(),'actual_handle_site_world_m':d.site_xpos[site].tolist(),'physical_member_geoms':[m.geom(g).name for g in [bar,left,right]],'physical_member_count':3,'no_filled_loop_bounding_collider':True,'actual_visual_bounds_drawer_m':[visual_lo.tolist(),visual_hi.tolist()],'actual_opening_rays':hole_rays,'bar_control_ray_hit_distance_m':float(bar_hit),'dark_material_preserved':True},
        'stapler':{'before_world_m':old_prop.tolist(),'after_world_m':new_prop.tolist(),'actual_world_displacement_m':delta.tolist(),'expected_world_displacement_m':[-.080,0,0],'inward_distance_m':float(-delta[0]),'source_export_reset_pose_match':True,'reset_world_m':new_reset.tolist(),'after_fixture_local_m':fixture_local.tolist()},
        'original_fascia_proof':'office_original_drawer_appearance_proof.json','drawer_cavity_goal_range_spawn_unchanged':True,'independent_actual_Dex3_fit_and_pull_proof':'office_g1_handle_pull_validation.json'}
report['handle']['opening_physical_ray_coverage']='All '+str(len(collision))+' actual drawer collision boxes, including fascia, tray, runners and three handle members.'
report['handle']['adjacent_left_handle']={'fixed':True,'object':'Drawer handle','outer_span_m':float(left_points[:,0].max()-left_points[:,0].min()),'bar_cross_section_m':(lbar_hi-lbar_lo)[1:].tolist(),'inner_clear_span_m':float(lp2lo[0]-lp1hi[0]),'inner_front_clearance_m':float(flo[1]-lbar_hi[1]),'bar_center_fixture_local_m':m.geom_pos[left_bar].tolist(),'actual_bar_center_world_m':d.geom_xpos[left_bar].tolist(),'material':'office_dark','physical_member_geoms':[m.geom(g).name for g in [left_bar,left_post1,left_post2]],'physical_member_count':3,'actual_opening_rays':left_rays,'no_filled_loop_bounding_collider':True,'matches_right_handle':True,'matching_actual_visual_geometry':True,'same_color_material':True,'opening_physical_ray_coverage':'All'+str(len(fixed_colliders))+' actual cabinet collision boxes.'}
report['handle']['bar_bevel_m']=.004
report['stapler'].update(inward_baseline_backup=str(INWARD_BASELINE),before_compact_revision_world_m=compact_old_prop.tolist(),compact_revision_displacement_m=(new_prop-compact_old_prop).tolist(),preserved_during_compact_revision=True)
path=OUT/'office_o11_handle_stapler_revision.json';temp=path.with_suffix('.json.tmp');temp.write_text(json.dumps(report,indent=2));temp.replace(path)
print(json.dumps({'status':'passed','source_sha256':source,'handle_inner_clear_m':[inner_span,rear_gap],'stapler_delta_world_m':delta.tolist(),'empty_aperture_rays':len(hole_rays)}))
