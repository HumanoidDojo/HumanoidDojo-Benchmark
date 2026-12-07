"""CPU integration of every current task through the real teleop setup chain.

No controllers, DDS, GUI, renderer, simulator stepping or external writes are
started. Camera mounts compile local MuJoCo models; source exports stay intact.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path('/home/wbc/projects/humanoidbench')
sys.path.insert(0,str(ROOT))
from humanoidbench.env import SceneEnv
from humanoidbench.tasks import catalog
from g1_humanoidbench_tasks import configure
from g1_humanoidbench_camera_mounts import attach_camera_mounts
from g1_humanoidbench_bridge import SonicAdapter,validate_exports
from g1_scoring_observer import SceneScoringObserver,PHASE_COUNTS
from g1_motion_quality_observer import MotionQualityObserver,load_task_bindings
from g1_task_scoring import load_rubric
from check_g1_scoring_observer import fingerprint

OUT=ROOT/'artifacts/task_expansion_20261121'
NEW={'O08','R08',*(f'I{i:02d}' for i in range(11,14))}
OVERRIDES={'O02','O05','O06','O09','R09'}


def check(task):
    tid,scene=task['id'],task['scenes'][0]
    began=time.perf_counter()
    row=dict(task_id=tid,scene=scene,status='failed')
    try:
        aligned=validate_exports(ROOT,scene)
        with SceneEnv(scene,robot=True,task=tid) as e:
            configure(e)
            attach_camera_mounts(e)
            SonicAdapter(e,Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl')).initialize()
            current=hashlib.sha256((ROOT/'source/blender_master'/f'{scene}.blend').read_bytes()).hexdigest()
            assert e.task['source_sha256']==current==aligned['source_sha256']
            before=fingerprint(e)
            scorer=SceneScoringObserver(e).start()
            quality=MotionQualityObserver(e,scorer,epoch='CPU-expansion-'+tid).start()
            scorer.capture_step();quality.capture_step()
            scored=scorer.observe();quality.set_phase_context(scored)
            measured=quality.sample()
            assert fingerprint(e)==before,'Scoring/quality observers mutated physical state'
            json.dumps(scored,allow_nan=False);json.dumps(measured,allow_nan=False)
            assert not scored['terminal'],'Initial state satisfies terminal'
            assert len(scored['phases'])==len(measured['phases'])==PHASE_COUNTS[tid]
            required=[u for u in scored['unavailable'] if u.get('required',True)]
            assert not required,required
            assert not measured['unavailable'],measured['unavailable']
            assert len(measured['robot']['joint_positions'])==43
            assert {p['phase_id'] for p in measured['phases']}==set(scored['phases'])
            override=e.task.get('local_override_status',{})
            if tid in OVERRIDES:
                assert override.get('status')=='applied',override
            row.update(status='passed',source_sha256=current,source_hash_matches=True,
                scoring_condition_version=e.task.get('scoring_condition_version'),
                phases=len(scored['phases']),initial_terminal=bool(scored['terminal']),
                required_scoring_unavailable=required,quality_unavailable=measured['unavailable'],
                non_required_scoring_unavailable=scored['unavailable'],
                initial_fatal_events=scored['fatal_events'],
                model_dimensions=dict(nbody=e.model.nbody,ngeom=e.model.ngeom,nq=e.model.nq,nv=e.model.nv),
                local_override_status=override,objects=e.task['objects'],
                read_only=True,json_safe=True,quality_joint_count=43,
                active_dynamic_props=e.task.get('physics_profile',{}).get('active_props'),
                binding_sha256=measured['binding_sha256'])
    except Exception as exc:
        row['error']=type(exc).__name__+': '+str(exc)
    row['elapsed_s']=round(time.perf_counter()-began,3)
    print(tid,row['status'],row.get('error',''),flush=True)
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenes',nargs='+')
    p.add_argument('--tasks',nargs='+')
    p.add_argument('--output',type=Path,default=OUT/'task_score_integration.json')
    a=p.parse_args()
    tasks=catalog();rubric=load_rubric();bindings=load_task_bindings()
    assert len(tasks)==len(rubric['tasks'])==len(bindings['tasks'])==43
    assert sum(PHASE_COUNTS.values())==sum(len(t['phases']) for t in rubric['tasks'])==137
    picked=[t for t in tasks if (not a.scenes or t['scenes'][0] in a.scenes) and (not a.tasks or t['id'] in a.tasks)]
    rows=[]
    report=dict(status='running',scope=__doc__.strip(),total_catalog_tasks=43,total_catalog_phases=137,
        selected_tasks=len(picked),simulation_steps=0,gpu_dds_gui_started=False,rows=rows)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    for task in picked:
        rows.append(check(task));a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    report.update(status='passed' if all(r['status']=='passed' for r in rows) else 'failed',
        passed_tasks=sum(r['status']=='passed' for r in rows),
        new_tasks_checked=[r['task_id'] for r in rows if r['task_id'] in NEW])
    report.update(task_count=len(tasks),phase_count=137,failed_tasks=sum(r['status']!='passed' for r in rows),required_measurements_missing=sum(len(r.get('required_scoring_unavailable',[]))+len(r.get('quality_unavailable',[])) for r in rows),initial_terminal_tasks=[r['task_id'] for r in rows if r.get('initial_terminal')],source_sha256={scene:hashlib.sha256((ROOT/'source/blender_master'/f'{scene}.blend').read_bytes()).hexdigest() for scene in sorted({t['scenes'][0] for t in tasks})})
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    if report['status']!='passed':raise SystemExit(1)


if __name__=='__main__':main()
