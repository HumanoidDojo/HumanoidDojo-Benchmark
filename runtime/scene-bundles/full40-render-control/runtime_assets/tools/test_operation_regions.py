"""Full-scene contact audit before filtering, then validate all task-region models."""
import sys,json
from pathlib import Path
import numpy as np
import mujoco
sys.path.insert(0,'/home/wbc/projects/humanoidbench')
from humanoidbench.env import SceneEnv
from humanoidbench.tasks import catalog
from g1_humanoidbench_tasks import configure
from g1_humanoidbench_camera_mounts import attach_camera_mounts
from g1_humanoidbench_bridge import SonicAdapter
from g1_humanoidbench_perf import measure_physics
OUT=Path('/home/wbc/projects/humanoidbench/artifacts/operation_region_audit');OUT.mkdir(exist_ok=True)
SONIC=Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl')

def contacts(e):
    hits={}
    for c in e.data.contact:
        if c.dist>=-.002:continue
        names=tuple(e.model.body(int(e.model.geom_bodyid[g])).name for g in (c.geom1,c.geom2))
        if all(n.startswith('g1_') for n in names):continue
        key=' / '.join(names)
        if key not in hits or hits[key]['depth_mm'] < -1000*c.dist:
            hits[key]={'depth_mm':float(-1000*c.dist),'position':c.pos.tolist(),
                       'geoms':[int(c.geom1),int(c.geom2)]}
    return hits

import argparse
parser=argparse.ArgumentParser();parser.add_argument('--scene')
parser.add_argument('--compact-retail', action='store_true', help='Check the four proximity-filtered retail tasks')
args=parser.parse_args()
results=[]
for scene in ('reference_apartment','office','retail','factory'):
 if args.compact_retail and scene != 'retail':continue
 if args.scene and scene!=args.scene:continue
 for t in [t for t in catalog() if scene in t['scenes']]:
    tid=t['id']
    if args.compact_retail and tid not in ('R02','R04','R05','R07'):continue
    with SceneEnv(scene,robot=True,task=tid) as e:
        adapter=SonicAdapter(e,SONIC);adapter.initialize(None)
        full_contacts=contacts(e)
        old=e.model
        old_names={old.geom(g).name for g in range(old.ngeom)}
        configure(e);attach_camera_mounts(e)
        m=e.model;profile=e.task['physics_profile']
        assert old_names <= {m.geom(g).name for g in range(m.ngeom)}
        for name in e.task['objects']:
            assert name not in profile['visual_only_props']
        inactive=set()
        for name in profile['visual_only_props']:
            inactive.add(m.body(name).id)
        for b in range(1,m.nbody):
            if int(m.body_parentid[b]) in inactive:inactive.add(b)
        for b in inactive:
            assert m.body_jntnum[b]==0
            ids=np.where(m.geom_bodyid==b)[0]
            assert not m.geom_contype[ids].any() and not m.geom_conaffinity[ids].any()
        for name in profile['active_props']:
            bid=m.body(name).id
            assert m.body_mass[bid]>0 and m.body_jntnum[bid]>0
            assert m.body_mass[bid]==old.body_mass[bid]
        for g in range(m.ngeom):
            if m.geom_contype[g] or m.geom_conaffinity[g]:
                assert np.isfinite(m.geom_friction[g]).all() and m.geom_friction[g,0]>0
        adapter=SonicAdapter(e,SONIC);adapter.initialize(None)
        proximity = getattr(e, 'proximity_collision', None)
        if proximity is not None:
            # Guard objects have no DOFs. The task target/container/door keeps
            # its original mass/inertia, and distant stock has no contacts.
            for b in proximity.bodies:
                assert m.body_jntnum[b] == 0
            assert proximity.diagnostics()['active_total'] <= proximity.config['preferred_total']
            for name, ids in zip(proximity.names, proximity.ids):
                if name not in proximity.active:
                    assert not m.geom_contype[ids].any() and not m.geom_conaffinity[ids].any()
            # Clear all guards, then restore through the state transport. This
            # exercises real mask restoration, including basket handle bodies.
            from g1_humanoidbench_bridge import encode_state, decode_state
            original = proximity.diagnostics()['active_collision_guards']
            packet = encode_state(e, 'region-audit', 'running', 1)
            proximity.set_active([])
            decode_state(packet, e)
            assert sorted(proximity.active) == original
            # All candidate BVH geometry was compiled while enabled.
            # Switching a distant collision candidate back on must restore
            # its body aggregate mask as well as the geom masks.
            proximity.set_active(proximity.names)
            assert np.array_equal(m.geom_contype[proximity.geoms], proximity.types)
            assert np.array_equal(m.body_contype[proximity.bodies], proximity.body_types)
            e.reset();adapter.initialize(None)
            assert proximity.diagnostics()['active_total'] <= proximity.config['preferred_total']
        filtered_contacts=contacts(e)
        perf=measure_physics(e,adapter)
        command=np.zeros(219);motors=command[:215].reshape(43,5)
        motors[:,0]=e.data.qpos[adapter.qa]
        motors[:29,2]=[150,150,150,200,40,40]*2+[250]*3+[100,100,40,40,20,20,20]*2
        motors[:29,3]=[2,2,2,4,2,2]*2+[5]*3+[5,5,2,2,2,2,2]*2
        for _ in range(round(.3/m.opt.timestep)):
            adapter.apply_command(command);e.step()
        settled_contacts=contacts(e)
        result={'region_after_0_3s_penetrations_over_2mm':settled_contacts,'scene':scene,'task':tid,'source_sha256':e.task['source_sha256'],
                'full_scene_initial_penetrations_over_2mm':full_contacts,
                'region_initial_penetrations_over_2mm':filtered_contacts,
                'physics_profile':profile,'physics':perf,'nv':m.nv,
                'mass_friction_checks_passed':True,'visuals_retained':True}
        if proximity is not None:
            result['proximity_collision'] = proximity.diagnostics()
        results.append(result)
        output_name = ('validation_retail_compact.json' if args.compact_retail else
                       (f'validation_{args.scene}.json' if args.scene else 'validation.json'))
        (OUT/output_name).write_text(json.dumps(results,indent=2))
        print(scene,tid,'full',len(full_contacts),'region',len(filtered_contacts),'active',len(profile['active_props']),
              'ms',round(perf['mean_cycle_ms'],2),flush=True)
