"""Original gripper stage rules on a new full-rate archive, in a fresh CPU process.

Default evidence uses the original sampled archive12Hz physical-step schedule,
including non-grid final states. An explicit20Hz option is new support only.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from runtime import REPO,read,sha,PUBLIC


def plain(value):
    import numpy as np
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,set):return sorted(value)
    raise TypeError(type(value).__name__)


def score(parent,output,native_library):
    import mujoco
    parent=Path(parent).resolve(strict=True);output=Path(output).absolute()
    if output.exists() or output==parent or parent.is_relative_to(output) or output.is_relative_to(parent/'trajectory'):raise ValueError('Use a new scoring directory separate from physical evidence')
    plan=read(parent/'plan.json');manifest=read(parent/'trajectory/manifest.json');rollout=read(parent/'rollout.json')
    if manifest.get('binding_protocol')!='native-public-gripper-stage-v1' or not manifest.get('complete') or rollout.get('error') is not None:raise ValueError('Expected a complete explicit gripper rollout')
    if sha(parent/'trajectory/manifest.json')!=rollout['trajectory_manifest_sha256'] or manifest['case']!=rollout['case']:raise ValueError('Rollout/physical evidence identity differs')
    if manifest.get('control_substeps')!=10 or manifest.get('physics_timestep_s')!=.002:raise ValueError('Expected gripper500Hz physics /50Hz control')
    total=manifest.get('scored_physics_frames')
    if type(total) is not int or total<=0 or manifest['integrated_physics_steps']!=manifest['physics_frames'] or manifest['preparation_physics_steps']+total!=manifest['physics_frames']:raise ValueError('Missing or inconsistent physical step counts')
    case=manifest['case'];task=PUBLIC.get(plan.get('task'));trial=plan.get('trial')
    if task is None or type(trial) is not int or not 0<=trial<20:raise ValueError('Expected an admitted frozen gripper task/trial')
    authority=next(row for row in read(REPO/'runtime/scene-bundles/full40-render-control/task-assets.json') if row['runtime_task']==task)
    initial=authority['initial_states'][trial]
    required=dict(task=task,public_task=plan['task'],trial=trial,episode_seed=initial['seed'],sha256=initial['sha256'],model_sha256=authority['model_sha256'])
    if any(case.get(k)!=v for k,v in required.items()) or manifest['task_spec']['model_sha256']!=authority['model_sha256']:raise ValueError('Archive source case/model differs from the independent original frozen inventory')
    if manifest.get('score_cadence')!=plan.get('score_cadence') or manifest['identity'].get('score_cadence')!=plan.get('score_cadence'):raise ValueError('Archive scoring schedule identity differs')
    sys.path[:0]=[str(REPO/'extensions/scoring/python')]
    os.environ['HUMANOIDDOJO_SCORING_NATIVE']=str(Path(native_library).resolve(strict=True))
    import scoring
    scoring.activate('gripper')
    from physical_sources import prepare
    physical,physical_identity=prepare(output.parent/(output.name+'-physical-source'))
    # The historical observer differs from current Main; never fall back to
    # the current control bundle's similarly named module.
    sys.path[:0]=[str(physical/'robocasa-tools'),str(physical/'humanoidbench')]
    from dense_reader import NativeSnapshot,restored_frames,checked_file
    from g1_scoring_observer import SceneScoringObserver
    from g1_task_scoring import TaskScorer,_refresh
    pins=read(REPO/'extensions/scoring/vendor/gripper/scorer-pins.json')
    binding=read(REPO/'extensions/scoring/gripper-protocol.json')
    cadence=plan.get('score_cadence','legacy-archive-12hz')
    if cadence not in ('legacy-archive-12hz','fullrate-capture20hz'):raise ValueError('Explicit supported scoring cadence required')
    from tactile import verified_reference
    reference,_=verified_reference()
    sample_tree=ast.parse((reference/'sampled_archive.py').read_text())
    scheduled=next(n for n in sample_tree.body if isinstance(n,ast.FunctionDef) and n.name=='scheduled_step')
    sampling={'PHYSICS_HZ':500,'FPS':12};exec(compile(ast.Module(body=[scheduled],type_ignores=[]),'original_sampled_archive_schedule','exec'),sampling)
    tree=ast.parse((REPO/'extensions/scoring/vendor/gripper/replay_batch.py').read_text())
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='stage_snapshot')
    ns={'_refresh':_refresh};exec(compile(ast.Module(body=[function],type_ignores=[]),'original_gripper_stage_snapshot','exec'),ns)
    model=mujoco.MjModel.from_binary_path(str(parent/'trajectory/model.mjb'));data=mujoco.MjData(model)
    if sha(parent/'trajectory/model.mjb')!=manifest['model_sha256'] or model.nu!=43:raise ValueError('Gripper archived model differs')
    for kind in ('inference_blocks','control_blocks','tactile_blocks'):
        for block in manifest.get(kind,[]):checked_file(parent/'trajectory',block)
    spec=manifest['task_spec'];task=spec['task']['id']
    if task!=PUBLIC[plan['task']]:raise ValueError('Gripper task binding differs')
    env=SimpleNamespace(model=model,data=data,task=spec['task'],size=spec['size'],scene=spec['scene'],catalog=spec['interaction_catalog'],contact_information_scope='all')
    native=NativeSnapshot();observer=scorer=None;observations=[];fatal=None;last=-1;first_global=None;start=None
    rows=restored_frames(parent/'trajectory',manifest,model,data);grid_index=0;next_grid=0
    for record in rows:
        step=int(record['scored_step'])
        if observer is None:
            if step!=0 or record['kind']!=manifest['kinds']['boundary']:raise ValueError('Scored boundary is missing')
            first_global=int(record['global_step']);start=float(data.time)
            before=native.pack(model,data);observer=SceneScoringObserver(env).start();scorer=TaskScorer(task,mode='autonomous');scorer.start(start)
            if native.pack(model,data)!=before:raise ValueError('Original observer start mutated native state')
        elif step!=last+1 or int(record['global_step'])!=first_global+step:raise ValueError('Scored physical evidence is not contiguous')
        before=native.pack(model,data)
        final=step==total
        # Original replay_batch calls capture/observe only on stored12fps
        # snapshots, not on the intervening physical states. Keep that default.
        selected=step==next_grid or final if cadence=='legacy-archive-12hz' else step%25==0 or final
        if cadence=='fullrate-capture20hz' or selected:observer.capture_step()
        if selected:
            observed=observer.observe_final() if final else observer.observe();observed['scored_step']=step
            observations.append(observed)
            if fatal is None:
                state=scorer.update(observed)
                if state.get('execution_valid') is False or state.get('terminated'):
                    fatal=ns['stage_snapshot'](observer,scorer,observed,step,'system_error' if state.get('execution_valid') is False else 'terminated')
            if cadence=='legacy-archive-12hz' and step==next_grid:
                grid_index+=1;next_grid=sampling['scheduled_step'](grid_index)
        if native.pack(model,data)!=before:raise ValueError('Original physical observer mutated native evidence')
        last=step
    if last<=0 or last!=total:raise ValueError('Missing or empty physical evidence')
    reason='timeout' if rollout['finish_reason']=='control_step_limit' else 'archive_end'
    direct=fatal or ns['stage_snapshot'](observer,scorer,observations[-1],last,reason)
    row=dict(episode_id=parent.name,task_id=task,numbering_version='runtime-full40-20261203-snapshot',protocol=binding['protocol'],observer_source_sha256=pins['robocasa-tools/g1_scoring_observer.py'],start_sim_time=start,observations=observations,finish_reason=reason)
    # This uses the exact independent CLI API path, not Main replay_runtime.
    replayed=scoring.score_gripper(row)
    if replayed['result']!=direct:raise ValueError('Live-order original stage updates and standard evidence replay differ')
    output.mkdir(parents=True)
    (output/'observations.jsonl').write_text(json.dumps(row,default=plain,allow_nan=False)+'\n')
    result=dict(schema='humanoiddojo-gripper-new-entry-stage-v1',status='passed',protocol=binding['protocol'],
        observation_schedule=cadence,legacy_archive_step_selection_matched=cadence=='legacy-archive-12hz',
        source_rollout_sha256=sha(parent/'rollout.json'),physical_steps=last,observation_rows=len(observations),
        original_physical_sources=physical_identity,
        stage=replayed,original_direct_vs_replay_exact=True,terminal_only_outcome_produced=False,
        formal_denominator=0,closed_loop_accepted=False,scope='Original frozen observer/scorer/rubric/finalizer. Default12Hz uses exact original archive physical-step selection plus final state; optional20Hz is separate new support. New rollout does not itself prove legacy VLA/SR equality; terminal outcomes remain separate.')
    (output/'stage-score.json').write_text(json.dumps(result,default=plain,indent=2,allow_nan=False)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--native-library',type=Path,required=True);a=p.parse_args();r=score(a.archive,a.output,a.native_library);print(json.dumps({k:v for k,v in r.items() if k!='stage'}))
