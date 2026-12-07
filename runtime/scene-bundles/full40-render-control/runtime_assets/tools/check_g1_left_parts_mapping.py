"""Real CAD lineage, flat single-layer stock, and the three left task mappings.

Read-only asset/metadata checks; no grasp policy or robot rollout is implied.
"""
import hashlib
import json
from pathlib import Path
import struct
import sys
import xml.etree.ElementTree as E

import numpy as np
from scipy.spatial import cKDTree

ROOT=Path('/home/wbc/projects/humanoidbench')
sys.path.insert(0,str(ROOT))
from humanoidbench.tasks import catalog,spec
from humanoidbench.execution.plans import program
from g1_task_scoring import TaskScorer,load_rubric,RUBRIC_PATH
from g1_scoring_observer import PHASE_COUNTS,task_rules
from g1_motion_quality import load_config
from g1_motion_quality_observer import load_task_bindings,phase_bindings

MAPPING={'I11':(4,'链轮'),'I12':(5,'歧管'),'I13':(6,'桥形')}
COUNTS={1:6,2:6,3:6,4:12,5:6,6:6}
DEFAULT_CANDIDATE={4:0,5:0,6:0}
CAD={4:(8,1.4,'4455dd0813fec719b8114be0dd8692b339334cd5b7ac6f20376dd7849d9fe593'),
     5:(11,1.,'f8cf99231bac76f6db0ccc6441ff3919d4af0cc374df6c2bfeed0c64c3778e2b'),
     6:(20,1.,'21bbcc9f26d9ca28a549ac12226fa63ca9c906bf5531b1aec2e3b709a36ff2fe')}
VERSION='factory-wide-flat-real-parts-20261121-v1'
RETIRED={'I14','I15','I16'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ply_mesh(path):
    """Parse the original BOP binary PLY without optional CAD dependencies."""
    types={'float':'<f4','double':'<f8','uchar':'u1','uint8':'u1','int':'<i4','uint':'<u4'}
    with path.open('rb') as f:
        properties=[];element=None;nv=nf=0
        while True:
            line=f.readline().decode('ascii').strip();words=line.split()
            if line=='end_header':break
            if words[:1]==['format']:assert words[1]=='binary_little_endian'
            if words[:2]==['element','vertex']:element='vertex';nv=int(words[2])
            elif words[:2]==['element','face']:element='face';nf=int(words[2])
            elif words[:1]==['element']:element=words[1]
            elif words[:1]==['property'] and element=='vertex':properties.append((words[2],types[words[1]]))
        vertices=np.frombuffer(f.read(nv*np.dtype(properties).itemsize),dtype=np.dtype(properties),count=nv)
        points=np.column_stack([vertices[k] for k in ('x','y','z')]).astype(float)
        faces=[]
        for _ in range(nf):
            count=struct.unpack('<B',f.read(1))[0]
            faces.append(list(struct.unpack('<'+'i'*count,f.read(4*count))))
    assert all(len(face)==3 for face in faces)
    return points,np.asarray(faces,dtype=int)


def triangle_signature(points,faces):
    # Export duplicates triangle corners; compare coordinate triangles instead
    # of source indices so holes/topology cannot become a filled convex hull.
    quantized=np.rint(np.asarray(points)*1e6).astype(np.int64)
    triangles=sorted(tuple(sorted(tuple(quantized[k]) for k in face)) for face in faces)
    return hashlib.sha256(repr(triangles).encode()).hexdigest()


def obj_mesh(path):
    points=[];faces=[]
    for line in path.read_text().splitlines():
        words=line.split()
        if not words:continue
        if words[0]=='v':points.append([float(v) for v in words[1:4]])
        elif words[0]=='f':faces.append([int(v.split('/')[0])-1 for v in words[1:]])
    return np.asarray(points),faces


def original_right_model_appearance(current):
    before=ROOT.parent/'humanoidbench_backups/task_expansion_20261121_before'
    original=E.parse(before/'scenes/factory/scene.xml').getroot()
    def surfaces(root,folder,name):
        assets={a.get('name'):a for a in root.findall('./asset/mesh')}
        material_defs={a.get('name'):dict(a.attrib) for a in root.findall('./asset/material')}
        body=root.find(f'.//body[@name="{name}"]');by_material={}
        for geom in body.findall('geom'):
            if geom.get('group')!='1':continue
            material=geom.get('material')
            points,faces=by_material.setdefault(material,([],[]))
            asset=assets[geom.get('mesh')]
            pts,tri=obj_mesh((folder/asset.get('file')).resolve())
            offset=len(points);points.extend(pts);faces.extend([[v+offset for v in f] for f in tri])
        return {mat:{'points':np.asarray(pts),'faces':tri,'shader_attributes':material_defs[mat]}
                for mat,(pts,tri) in by_material.items()}
    def compare(old,new,label):
        assert set(old)==set(new),(label,'material bindings changed')
        errors=[]
        for material,a in old.items():
            b=new[material]
            assert a['shader_attributes']==b['shader_attributes'],(label,material,'shader changed')
            distance,indices=cKDTree(a['points']).query(b['points'])
            error=max(float(distance.max()),float(cKDTree(b['points']).query(a['points'])[0].max()))
            assert error<2e-6,(label,material,error)
            assert triangle_signature(a['points'][indices],b['faces'])==triangle_signature(a['points'],a['faces']),(label,'triangle surfaces changed')
            errors.append(error)
        return max(errors)
    result=[]
    for typ,name in enumerate(('F13','F14','F15'),1):
        old=surfaces(original,before/'scenes/factory',name)
        new=surfaces(current,ROOT/'scenes/factory',name)
        max_error=compare(old,new,name)
        for n in range(COUNTS[typ]):
            copy=surfaces(current,ROOT/'scenes/factory',f'F31_part_{typ}_{n}')
            max_error=max(max_error,compare(old,copy,f'F31_part_{typ}_{n}'))
        result.append(dict(body=name,material_names=sorted(new),
            right_stock_copies_checked=COUNTS[typ],
            max_export_vertex_difference_m=max_error,
            original_visual_triangles_and_material_shader_attributes_preserved=True,
            signatures={mat:{'triangle_surface_sha256':triangle_signature(a['points'],a['faces']),
                             'shader_attributes':a['shader_attributes']} for mat,a in old.items()}))
    return result


def cad_lineage(model):
    provenance=json.loads((ROOT/'source/external/ipd/provenance.json').read_text())
    index=json.loads((ROOT/'asset_library/factory_ipd_parts/index.json').read_text())
    assert provenance['license']==index['license']=='CC-BY-4.0'
    assert provenance['units']=='millimeters'
    assert provenance['project_url']=='https://github.com/intrinsic-ai/ipd'
    assert (ROOT/'source/external/ipd/ATTRIBUTION.txt').is_file()
    assets={a.get('name'):a for a in model.findall('./asset/mesh')}
    results=[]
    for typ,(number,scale,sha) in CAD.items():
        info=index['objects'][str(number)]
        source=ROOT/info['source_file']
        assert source.name==f'obj_{number:06d}.ply'
        assert digest(source)==info['source_sha256']==sha
        assert provenance['selected_objects'][str(number)]['sha256']==sha
        assert info['source_units_mm_to_m']==.001 and info['uniform_scale']==scale
        rotation=np.array(info['flat_rotation_matrix']);translation=np.array(info['flat_translation_m'])
        np.testing.assert_allclose(rotation@rotation.T,np.eye(3),atol=1e-8)
        assert abs(np.linalg.det(rotation)-1)<1e-8
        original,faces=ply_mesh(source)
        flat=(original*.001*scale)@rotation.T+translation
        dims=np.ptp(flat,axis=0)
        np.testing.assert_allclose(dims,info['flat_dimensions_m'],atol=2e-8)
        assert abs(flat[:,2].min())<1e-8
        assert abs(dims[2]-info['flat_thickness_m'])<1e-8
        assert dims[2]<=np.median(np.ptp(original*.001*scale,axis=0))+1e-8
        data=json.loads((ROOT/info['asset_file']).read_text())
        assert digest(ROOT/info['asset_file'])==info['collision_sha256']
        np.testing.assert_allclose(data['vertices'],flat,atol=1e-12)
        np.testing.assert_array_equal(data['faces'],faces)
        assert info['collision_method'].startswith('CoACD') and info['convex_hulls']>1
        # Verify actual exported visual surfaces retain the original CAD shape,
        # rather than trusting only a provenance label or bounding box.
        compared=set();max_error=0.
        for n in range(COUNTS[typ]):
            body=model.find(f'.//body[@name="F31_part_{typ}_{n}"]')
            visual=[g for g in body.findall('geom') if g.get('group')=='1']
            assert visual and all(g.get('type')=='mesh' for g in visual)
            points=[];triangles=[]
            for geom in visual:
                asset=assets[geom.get('mesh')]
                file=(ROOT/'scenes/factory'/asset.get('file')).resolve()
                pts,tri=obj_mesh(file);offset=len(points)
                assert geom.get('pos','0 0 0')=='0 0 0' and geom.get('quat','1 0 0 0')=='1 0 0 0'
                assert asset.get('scale','1 1 1')=='1 1 1'
                points.extend(pts);triangles.extend([[v+offset for v in f] for f in tri])
            pts=np.asarray(points)
            forward,index_near=cKDTree(flat).query(pts)
            error=max(forward.max(),cKDTree(pts).query(flat)[0].max())
            assert error<2e-6,(typ,n,error)
            assert triangle_signature(flat[index_near],triangles)==triangle_signature(flat,faces),(typ,n,'visual CAD triangle surfaces changed')
            max_error=max(max_error,float(error));compared.add(n)
        results.append(dict(type=typ,ipd_object_number=number,source_sha256=sha,
            source_units_mm_to_m=.001,uniform_scale=scale,flat_dimensions_m=dims.tolist(),
            flat_thickness_m=float(dims[2]),source_vertices=len(original),source_triangles=len(faces),
            exported_instances_checked=len(compared),max_export_vertex_difference_m=max_error,
            original_CAD_triangle_surfaces_preserved=True))
    return results


def flat_stock_geometry(stations):
    import mujoco
    model=mujoco.MjModel.from_xml_path(str(ROOT/'scenes/factory/scene.xml'))
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    def visual_points(name):
        body=model.body(name).id;points=[]
        for g in range(model.ngeom):
            if model.geom_bodyid[g]!=body or model.geom_group[g]!=1:continue
            assert model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH
            mesh=model.geom_dataid[g];start=model.mesh_vertadr[mesh];n=model.mesh_vertnum[mesh]
            points.extend(model.mesh_vert[start:start+n]@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g])
        assert points,name
        return np.asarray(points)
    result=[]
    for typ,station in sorted(stations.items()):
        source=model.body(f'F31_bin_{typ}').id
        rotation=data.xmat[source].reshape(3,3);origin=data.xpos[source]
        authored_bounds=station['bin_inner_bounds']
        inner=np.asarray([authored_bounds['local_min'],authored_bounds['local_max']] if isinstance(authored_bounds,dict) else authored_bounds)
        box_points=(visual_points(f'F31_bin_{typ}')-origin)@rotation
        measured_depth=float(box_points[:,2].max()-inner[0,2])
        assert abs(measured_depth-station['bin_effective_depth_m'])<.0002,(typ,measured_depth,station['bin_effective_depth_m'])
        bounds=[];bottom=[]
        for n in range(COUNTS[typ]):
            name=f'F31_part_{typ}_{n}'
            pts=visual_points(name);local=(pts-origin)@rotation
            lo,hi=local.min(0),local.max(0)
            assert np.all(lo>=inner[0]-.002) and np.all(hi<=inner[1]+.002),(name,lo,hi,inner)
            assert abs((hi-lo)[2]-station['flat_thickness_m'])<2e-5,(name,hi-lo)
            bounds.append((name,lo,hi));bottom.append(float(lo[2]))
        assert np.ptp(bottom)<.001,(typ,bottom,'stock is stacked rather than one flat layer')
        gaps=[]
        for i,(a,alo,ahi) in enumerate(bounds):
            for b,blo,bhi in bounds[i+1:]:
                axis_gaps=np.maximum(alo[:2]-bhi[:2],blo[:2]-ahi[:2])
                assert np.max(axis_gaps)>=-1e-5,(a,b,'stock bounding rectangles overlap')
                gaps.append(float(np.max(axis_gaps)))
        result.append(dict(type=typ,parts=len(bounds),flat_single_layer=True,
            bottom_height_spread_m=float(np.ptp(bottom)),
            visual_thickness_m=float(station['flat_thickness_m']),
            bin_effective_depth_m=float(station['bin_effective_depth_m']),
            actual_visual_bin_depth_above_floor_m=measured_depth,
            depth_to_flat_thickness_ratio=float(station['bin_effective_depth_m']/station['flat_thickness_m']),
            minimum_between_piece_xy_aabb_gap_m=min(gaps),
            scope='Actual exported visual envelopes inside authored cavity; no IK, force closure, or robot policy assertion'))
    return result


def rejected(fn):
    try:fn()
    except (ValueError,KeyError):return
    raise AssertionError('Retired task was accepted')


def checks():
    rows={t['id']:t for t in catalog()};rubric={t['id']:t for t in load_rubric()['tasks']}
    quality=load_config()['task_phase_profiles'];bindings=load_task_bindings()['tasks']
    assert len(rows)==len(rubric)==len(quality)==len(bindings)==len(PHASE_COUNTS)==44
    assert sum(PHASE_COUNTS.values())==142
    assert not RETIRED & (set(rows)|set(rubric)|set(quality)|set(bindings)|set(PHASE_COUNTS))
    assert RUBRIC_PATH.name=='g1_task_scoring_rubric_20261122_office_renumber.json'
    original=json.loads((ROOT.parent/'humanoidbench_backups/task_expansion_20261121_before/tasks/catalog40.json').read_text())['tasks']
    old={t['id']:t for t in original}
    for tid in ('I01','I02','I03'):assert rows[tid]==old[tid]
    authoring=json.loads((ROOT/'scenes/factory/task40_authoring.json').read_text())
    for field in ('resets','joint_resets','robot_spawns','goals'):
        assert not RETIRED & set(authoring.get(field,{})),field
    model=E.parse(ROOT/'scenes/factory/scene_g1.xml').getroot()
    expected_parts={f'F31_part_{typ}_{n}' for typ,count in COUNTS.items() for n in range(count)}
    actual_parts={b.get('name') for b in model.findall('.//body') if b.get('name','').startswith('F31_part_')}
    assert actual_parts==expected_parts and len(actual_parts)==42
    for typ in range(1,7):
        assert model.find(f'.//body[@name="F31_bin_{typ}"]') is not None
        for n in range(COUNTS[typ]):assert model.find(f'.//body[@name="F31_part_{typ}_{n}"]/joint[@type="free"]') is not None
    receiving=[b.get('name') for b in model.findall('.//body') if b.get('name','').startswith('F32_bin')]
    assert receiving==['F32_bin'],receiving
    cart=model.find('.//body[@name="F32_cart"]')
    assert cart is not None and cart.find('.//body[@name="F32_bin"]') is not None
    physical=json.loads((ROOT/'artifacts/wide_flat_real_parts_20261121/factory/authoring.json').read_text())
    stations={s['type']:s for s in physical['stations']}
    assert set(stations)==set(COUNTS)
    for typ,station in stations.items():
        assert station['source_count']==COUNTS[typ]
        assert station['pieces']==[f'F31_part_{typ}_{n}' for n in range(COUNTS[typ])]
        assert abs(station['bin_depth_to_thickness_ratio']-2)<.02
        assert abs(station['bin_effective_depth_m']/station['flat_thickness_m']-2)<.02
        np.testing.assert_allclose(sorted(station['bin_outer_dimensions_m'][:2]),[.37,.60],atol=1e-6)
        if typ<=3:assert station['source_model_body']=={1:'F13',2:'F14',3:'F15'}[typ]
        else:
            assert int(station['model_number'])==CAD[typ][0]
            assert station['uniform_scale']==CAD[typ][1]
    # The original task models stay intact while new stock copies lie flat.
    manifest=json.loads((ROOT/'isaac_assets/factory/authoring_manifest.json').read_text())
    baseline=json.loads((ROOT.parent/'humanoidbench_backups/task_expansion_20261121_before/isaac_assets/factory/authoring_manifest.json').read_text())
    for name in ('F13','F14','F15'):
        old_body=next(b for b in baseline['bodies'] if b['id']==name)
        new_body=next(b for b in manifest['bodies'] if b['id']==name)
        for key in ('world_matrix','parent','joints','inertial'):assert old_body[key]==new_body[key],(name,key)
        stripped=lambda body:[{k:v for k,v in g.items() if k!='name'} for g in body['collisions']]
        assert stripped(old_body)==stripped(new_body),name
    source_hash=digest(ROOT/'source/blender_master/factory.blend')
    assert source_hash==authoring['source_sha256']==manifest['source_sha256']
    for p in ('native_interactions.json','dual_render.json'):
        assert json.loads((ROOT/'isaac_assets/factory'/p).read_text())['source_sha256']==source_hash
    cad_results=cad_lineage(model)
    original_appearance=original_right_model_appearance(model)
    geometry_results=flat_stock_geometry(stations)
    results=[]
    for tid,(typ,label) in MAPPING.items():
        row=spec('factory',tid);pieces=[f'F31_part_{typ}_{n}' for n in range(COUNTS[typ])]
        expected=[pieces[DEFAULT_CANDIDATE[typ]],'F32_bin',f'F31_bin_{typ}','F32_cart']
        assert row['scoring_condition_version']==VERSION
        assert row['objects']==rubric[tid]['objects']==expected,(tid,row['objects'])
        assert row['scoring_candidates']==pieces
        assert set(pieces).issubset(row['reset'])
        assert {p for p in row['reset'] if p.startswith('F31_part_')}==set(pieces)
        assert set(row['goals']['placement'])=={'F32_bin'}
        assert label in row['instruction']
        assert row['robot_spawn'] and len(row['robot_spawn']['xy'])==2
        assert [p['id'] for p in rubric[tid]['phases']]==[f'{tid}-{n:02d}' for n in range(1,4)]
        rules=task_rules(tid,expected)
        assert len(rules)==len(phase_bindings(tid))==3
        assert rules[0]['source_bin']==expected[2]
        assert [r['destination'] for r in rules[1:]]==['F32_bin','F32_bin']
        plan=program('factory',tid)
        assert plan['id']==tid
        assert {s['destination'] for s in plan['steps'] if s['kind']=='place'}=={'F32_bin'}
        results.append(dict(task_id=tid,physical_type=typ,ipd_object_number=CAD[typ][0],
            default_candidate=pieces[0],candidate_count=len(pieces),candidates=pieces,
            source_bin=expected[2],target_bin=expected[1]))
    for tid in RETIRED:
        for operation in (lambda:spec('factory',tid),lambda:TaskScorer(tid),lambda:phase_bindings(tid),
                          lambda:task_rules(tid,['part','target','source','cart']),lambda:program('factory',tid)):
            rejected(operation)
    return dict(status='passed',task_count=44,phase_count=142,mapping=results,
        retired_ids_rejected=sorted(RETIRED),right_original_tasks_preserved=['I01','I02','I03'],
        physical_source_bins=6,physical_receiving_bins=1,shared_destination='F32_bin',
        physical_source_parts=42,source_counts=COUNTS,condition_version=VERSION,
        real_CAD_lineage=cad_results,flat_stock_geometry=geometry_results,
        retained_original_right_model_appearance=original_appearance,
        original_F13_F14_F15_physics_preserved=True,
        source_sha256=authoring['source_sha256'],factory_source_sha256=authoring['source_sha256'])


if __name__=='__main__':print(json.dumps(checks(),ensure_ascii=False,indent=2))
