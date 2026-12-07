"""Check final task/rubric/export/render provenance, without advancing physics."""
from pathlib import Path
import hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),'/home/wbc/BenchMark/robocasa-tools']
from humanoidbench.tasks import catalog,spec
from g1_task_scoring import load_rubric,RUBRIC_PATH
from g1_scoring_observer import task_rules,PHASE_COUNTS
OUT=ROOT/'artifacts/task_expansion_20261121'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
tasks=catalog();rubric=load_rubric();by_id={t['id']:t for t in rubric['tasks']}
assert len(tasks)==len(by_id)==len(PHASE_COUNTS)==45
assert sum(len(t['phases']) for t in rubric['tasks'])==146
retired={'I14','I15','I16'}
assert not retired.intersection(by_id) and not retired.intersection(PHASE_COUNTS)
for tid,typ,count in [('I11',4,12),('I12',5,6),('I13',6,6)]:
 row=next(t for t in tasks if t['id']==tid)
 assert row['objects']==[f'F31_part_{typ}_0','F32_bin',f'F31_bin_{typ}','F32_cart']
 assert row['scoring_candidates']==[f'F31_part_{typ}_{i}' for i in range(count)]
for filename,key in [('g1_motion_quality_tasks_20261121_wide_flat_parts.json','tasks'),('g1_motion_quality_20261121_wide_flat_parts.json','task_phase_profiles'),('g1_spatial_randomization.json','tasks')]:
 assert not retired.intersection(read(Path('/home/wbc/BenchMark/robocasa-tools/configs')/filename)[key])
# The current scene keeps one receiving cart/bin for all three new tasks.
import xml.etree.ElementTree as ET
factory_xml=ET.parse(ROOT/'scenes/factory/scene.xml').getroot()
assert factory_xml.find(".//body[@name='F32_cart']") is not None
assert factory_xml.find(".//body[@name='F32_bin']") is not None
assert not [b for b in factory_xml.iter('body') if b.get('name','').startswith('F32_bin_')]
sources={};assets={}
for scene in ['reference_apartment','office','retail','factory']:
 sources[scene]=sha(ROOT/'source/blender_master'/f'{scene}.blend')
 if scene=='reference_apartment':continue
 paths=[ROOT/'scenes'/scene/'task40_authoring.json',*[ROOT/'isaac_assets'/scene/f for f in ['authoring_manifest.json','native_interactions.json','dual_render.json']]]
 for p in paths:assert read(p)['source_sha256']==sources[scene],p
 if scene=='factory':
  for field in ('resets','joint_resets','robot_spawns','layout_overrides','goals'):
   assert not retired.intersection(read(paths[0]).get(field,{})),field
 dual=read(paths[-1]);assert dual['native_sha256']==sha(ROOT/'isaac_assets'/scene/'native.usdc')
 for xml,h in dual['mjcf_sha256'].items():assert sha(ROOT/'scenes'/scene/xml)==h
 assets[scene]={name:sha(ROOT/'isaac_assets'/scene/name) for name in ['native.usdc','dual_render.usdc']}
 scene_tasks=read(ROOT/'scenes'/scene/'task_design.json')['tasks']
 assert {t['id'] for t in scene_tasks}=={t['id'] for t in tasks if scene in t['scenes']}
for row in tasks:
 resolved=spec(row['scenes'][0],row['id']);score=by_id[row['id']]
 assert len(task_rules(row['id'],resolved['objects']))==len(score['phases'])==PHASE_COUNTS[row['id']]
 assert abs(sum(p['max'] for p in score['phases'])-100)<1e-8
baseline=read(Path('/home/wbc/projects/humanoidbench_backups/task_expansion_20261121_before/benchmark_runtime/configs/g1_task_scoring_rubric_20261114_o07_single_hand.json'))
for old in baseline['tasks']:assert by_id[old['id']]==old,old['id']
original_catalog=read(Path('/home/wbc/projects/humanoidbench_backups/task_expansion_20261121_before/tasks/catalog40.json'))
current_catalog={t['id']:t for t in tasks}
for old in original_catalog['tasks']:assert current_catalog[old['id']]==old,old['id']
integration=read(OUT/'task_score_integration.json');assert integration['status']=='passed' and integration['passed_tasks']==45 and integration['failed_tasks']==0
assert integration['source_sha256']==sources
for image in read(OUT/'isaac_rtx_validation.json'):
 scene=image['scene'];assert image['source_blend_sha256']==sources[scene]
 assert image['dual_render_sha256']==assets[scene]['dual_render.usdc']
 assert image['image_sha256']==sha(ROOT/image['image'])
 assert image['pose_error']['position_m']<1e-5
native=read(OUT/'native_physx_smoke.json')
for row in native:
 scene=row['scene'];assert row['source_blend_sha256']==sources[scene]
 assert row['native_usdc_sha256']==assets[scene]['native.usdc']
 assert row['finite'] and row['maximum_new_body_displacement_m']<.005
# Current geometry must be backed by current-scene physical and visual proofs.
for filename in ('office_drawer_force_validation.json','office_original_drawer_appearance_proof.json','office_drawer_sweep_geometry.json','office_o11_scoring_contacts.json'):
 proof=read(OUT/filename);assert proof['status']=='passed' and proof['source_sha256']==sources['office'],filename
revision=read(OUT/'office_o11_handle_stapler_revision.json')
assert revision['status']=='passed' and revision['source_sha256']==sources['office']
handle=revision['handle']
assert abs(handle['outer_span_m']-.18)<2e-6
assert all(abs(v-.02)<2e-6 for v in handle['bar_cross_section_m'])
assert handle['inner_front_clearance_m']>.0549 and handle['inner_clear_span_m']>.1399
assert handle['physical_member_count']==3 and handle['no_filled_loop_bounding_collider']
assert len(handle['actual_opening_rays'])>=6
assert all(not ray['visual_hit'] and not ray['physical_member_hit'] for ray in handle['actual_opening_rays'])
adjacent=handle['adjacent_left_handle']
assert adjacent['matches_right_handle'] and adjacent['fixed']
assert adjacent['matching_actual_visual_geometry'] and adjacent['same_color_material']
assert adjacent['physical_member_count']==3 and adjacent['no_filled_loop_bounding_collider']
assert abs(adjacent['outer_span_m']-handle['outer_span_m'])<2e-6
assert all(abs(a-b)<2e-6 for a,b in zip(adjacent['bar_cross_section_m'],handle['bar_cross_section_m']))
assert abs(adjacent['inner_clear_span_m']-handle['inner_clear_span_m'])<2e-6
assert abs(adjacent['inner_front_clearance_m']-handle['inner_front_clearance_m'])<2e-6
assert len(adjacent['physical_member_geoms'])==3 and len(adjacent['actual_opening_rays'])>=6
assert all(not ray['visual_hit'] and not ray['physical_member_hit'] for ray in adjacent['actual_opening_rays'])
stapler=revision['stapler']
assert all(abs(v-w)<2e-6 for v,w in zip(stapler['actual_world_displacement_m'],[-.08,0,0]))
assert stapler['source_export_reset_pose_match']
hand_pull=read(OUT/'office_g1_handle_pull_validation.json')
assert hand_pull['status']=='passed' and hand_pull['source_sha256']==sources['office']
assert hand_pull['scene_g1_sha256']==sha(ROOT/'scenes/office/scene_g1.xml')
assert hand_pull['native_sha256']==assets['office']['native.usdc']
assert hand_pull['dual_render_sha256']==assets['office']['dual_render.usdc']
assert all(hand_pull[field]==0 for field in ('state_writes_after_initialization','drawer_applied_forces','attachment_constraints'))
assert hand_pull['assets_modified'] is False
geometry=hand_pull['geometry_audit']
assert geometry['status']=='passed' and geometry['source_sha256']==sources['office']
assert len(geometry['native_handle_colliders_match_actual_mjcf'])==3
assert all(member['passed'] for member in geometry['native_handle_colliders_match_actual_mjcf'])
for mesh in geometry['actual_hand_source_meshes']:assert sha(ROOT/mesh['path'])==mesh['sha256']
production_hand=hand_pull['production_timestep_case']
production_dt=float(ET.parse(ROOT/'scenes/office/scene_g1.xml').getroot().find('option').get('timestep'))
assert production_hand['status']=='passed' and production_hand['timestep_s']==production_dt
for case in (hand_pull,production_hand):
 active=case['active_contact_trial'];negative=case['no_hand_contact_negative_control']
 assert active['passed'] and active['final_drawer_displacement_m']>=.24 and active['drawer_pull_phase_displacement_m']>=.24
 assert active['handle_contact_samples_during_pull']>0 and active['unwanted_fascia_contact_count']==0
 assert active['max_handle_penetration_m']<.002 and active['maximum_finger_torque_fraction']<=1
 assert not any(active['warning_counts'].values())
 assert negative['passed'] and negative['max_drawer_displacement_m']<1e-6 and negative['handle_contact_steps']==0
 assert not any(negative['warning_counts'].values())
reveal=read(OUT/'office_drawer_reveal_validation.json')
assert reveal['status']=='passed' and reveal['source_sha256']==sources['office']
clearance=reveal['clearances']
assert min(clearance['lined_side_air_gaps_m'])>.006
assert min(clearance['fixed_moving_runner_air_gaps_m'])>.002
assert .002<clearance['closed_fascia_top_reveal_m']<.004
assert clearance['air_above_moving_back_m']>.08
for sample_set in ('actual_static_visual_mesh_rays','actual_full_open_visual_mesh_rays'):
 assert len(reveal[sample_set])>=6
 assert all(ray['first_distance_m']>.4 for ray in reveal[sample_set])
usd_cavity=read(OUT/'office_usd_cavity_parity.json')
assert usd_cavity['status']=='passed' and usd_cavity['source_sha256']==sources['office']
assert usd_cavity['native_sha256']==assets['office']['native.usdc']
assert {stage['stage'] for stage in usd_cavity['stages']}=={'authored','native','dual_render'}
for stage in usd_cavity['stages']:
 assert stage['status']=='passed' and stage['sha256']==sha(ROOT/stage['file'])
 assert stage['actual_carcass_mesh']['face_vertex_counts']==[3]
 assert len(stage['actual_mesh_rays'])>=18
 assert all(ray['usd_first_distance_m']>.47 and ray['surface_distance_error_m']<2e-6 for ray in stage['actual_mesh_rays'])
factory_proof=read(OUT/'factory/physics_validation.json')
assert factory_proof['all_passed'] and factory_proof['source_sha256']==sources['factory']
assert len(factory_proof['source_bins'])==6 and len(factory_proof['receiver_drop_checks'])==24
assert factory_proof['source_parts_total']==42 and factory_proof['accepted_candidate_total']==24
assert factory_proof['all_parts_single_flat_layer']
for measured in factory_proof['source_bins']:
 assert abs(measured['depth_to_thickness_ratio']-2)<1e-5
authoring=read(ROOT/'artifacts/wide_flat_real_parts_20261121/factory/authoring.json')
assert authoring['source_sha256']==sources['factory']
assert len(authoring['stations'])==6
assert sum(s['source_count'] for s in authoring['stations'])==42
target=authoring['shared_target']
assert abs(target['effective_depth_m']-.065)<1e-6
assert abs(target['local_min'][2]-.006)<1e-6 and abs(target['local_max'][2]-.071)<1e-6
for station in authoring['stations']:
 assert abs(station['bin_depth_to_thickness_ratio']-2)<1e-6
 assert abs(station['bin_effective_depth_m']-2*station['flat_thickness_m'])<1e-6
 assert all(abs(a-b)<1e-6 for a,b in zip(station['bin_outer_dimensions_m'][:2],[.60,.37]))
 assert len(station['pieces'])==station['source_count']
cad=read(ROOT/'asset_library/factory_ipd_parts/index.json')
provenance=read(ROOT/cad['provenance'])
assert cad['license']==provenance['license']=='CC-BY-4.0'
assert set(cad['objects'])=={'8','11','20'}
for obj in cad['objects'].values():
 assert sha(ROOT/obj['source_file'])==obj['source_sha256']
 assert obj['source_units_mm_to_m']==.001 and obj['convex_hulls']>1
 assert obj['collision_method'].startswith('CoACD')
seating=read(OUT/'factory/receiver_seating_validation.json')
assert seating['all_passed'] and seating['source_sha256']==sources['factory']
assert seating['native_sha256']==assets['factory']['native.usdc']
for state in ('mujoco_initial','mujoco_after5s','native_initial','native_after5s'):
 surface=seating[state]
 assert surface['all_passed'] and surface['maximum_absolute_visual_gap_m']<.001
 assert surface['all_floor_vertices_project_to_real_deck_triangles']
 assert abs(surface['receiver_outer_height_m']-.071)<1e-4
for filename in ('cart_pushability.json','cart_support_validation.json','wheel_drive_schema_validation.json'):
 proof=read(OUT/'factory'/filename);assert proof['all_passed'] and proof['source_sha256']==sources['factory'],filename
 if filename=='wheel_drive_schema_validation.json':assert proof['native_sha256']==assets['factory']['native.usdc']
mapping=read(OUT/'left_parts_mapping_validation.json');assert mapping['status']=='passed' and mapping['source_sha256']==sources['factory']
servo=read(OUT/'native_drawer_manual_servo.json');assert servo['passed'] and servo['source_blend_sha256']==sources['office']
assert servo['source_native_sha256']==assets['office']['native.usdc']
backup=read(OUT/'o11_compact_handles_backup_validation.json')
assert backup['status']=='passed' and backup['all_sha256_match'] and backup['relative_scene_asset_dependencies_complete']
assert backup['files_checked']==5047
report=dict(status='passed',task_count=45,phase_count=146,baseline_40_rubric_unchanged=True,
 factory_task_mapping={'I11':'IPD_000008_hubbed_chain_sprocket','I12':'IPD_000011_pneumatic_manifold','I13':'IPD_000020_bridge_mounting_bracket'},factory_source_parts=42,candidate_counts={'I11':12,'I12':6,'I13':6},factory_internal_depth_to_flat_thickness=2,receiving_cart='F32_cart',shared_receiving_bin='F32_bin',retired_task_ids=sorted(retired),
 receiving_bin_outer_height_m=.071,receiving_bin_effective_depth_m=.065,receiving_bin_seating_maximum_gap_m=max(seating[s]['maximum_absolute_visual_gap_m'] for s in ('mujoco_initial','mujoco_after5s','native_initial','native_after5s')),office_drawer_clearances_m=clearance,
 office_handle_dimensions_m=dict(outer_span=handle['outer_span_m'],bar_cross_section=handle['bar_cross_section_m'],inner_front_clearance=handle['inner_front_clearance_m'],inner_clear_span=handle['inner_clear_span_m']),office_stapler_world_displacement_m=stapler['actual_world_displacement_m'],
 office_adjacent_left_handle=adjacent,
 office_actual_dex3_controlled_pull=dict(timestep_s=production_dt,drawer_displacement_m=production_hand['active_contact_trial']['final_drawer_displacement_m'],maximum_handle_penetration_m=production_hand['active_contact_trial']['max_handle_penetration_m'],fascia_contacts=production_hand['active_contact_trial']['unwanted_fascia_contact_count'],no_contact_control_displacement_m=production_hand['no_hand_contact_negative_control']['max_drawer_displacement_m'],scope=hand_pull['scope']),
 source_sha256=sources,asset_sha256=assets,rubric_sha256=sha(RUBRIC_PATH),export_pipeline_sha256=sha(ROOT/'tools/blender_pipeline/export_master.py'),
 actual_rtx_views=len(read(OUT/'isaac_rtx_validation.json')),
 integrated_tasks=integration['passed_tasks'],required_measurements_missing=integration['required_measurements_missing'],
 native_physics=[dict(scene=r['scene'],seconds=r['dt_s']*r['steps'],max_displacement_m=r['maximum_new_body_displacement_m']) for r in native],
 scope='Export/metadata/provenance validation and references to separate physical/predicate checks; no autonomous G1 rollout.',
 backup=backup['backup'],backup_files=backup['files_checked'])
(OUT/'delivery_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False,indent=2))
