"""Bind separately reviewed runtime recipes to immutable checkpoint plans."""
import copy
import os
from pathlib import Path
from fullspeed import read,digest,file_sha
from task_partition import per_gpu_target

SERVICE=Path('@WORKSPACE@/runtime/xr1-741/active/offline_eval_20261202')

def admission(record,checkpoint_id):
    location = SERVICE/'gripper4_runtime_20261203'/'admissions' if record.get('scene')=='G' else SERVICE/'admissions'
    if record.get('scene')=='D':
        location=SERVICE/'fivefinger_newS01_r03_20261203/terminal_only/admissions'
    if checkpoint_id.startswith("V4_"):
        import socket
        if socket.gethostname() not in ("aibox-rc709a19cf4a-7574877b8-qb8nq","aibox-r68c93682e0b-86c9dd6857-d9pf7"):return None
        location=SERVICE/"v4_20weights_20261205/admissions"
    path=location/(checkpoint_id+'.json')
    if not path.is_file():return None
    a=read(path)
    if a.get('status')!='READY' or a.get('registered_plan_sha256')!=record['digest']:
        return None
    return a

def effective_plan(plan,record):
    a=admission(record,plan['checkpoint']['id'])
    if a is None:raise ValueError('Checkpoint runtime has not passed admission')
    for row in a['runtime_files']:
        if file_sha(row['path'])!=row['sha256']:
            raise ValueError('Admitted runtime input changed: '+row['path'])
    p=copy.deepcopy(plan)
    p['checkpoint']['spec'].update(a['spec_overlay'])
    p['config'].update(a['config_overlay'])
    defaults=read(SERVICE/'config.json').get('evaluation_defaults',{})
    widths=defaults.get('weight_parallel_trials',{})
    p['config'].update(parallel_trials=widths.get(plan['checkpoint']['id'],defaults.get('parallel_trials',8)),
                       policy_batch_size=p['config'].get('policy_batch_size',defaults.get('policy_batch_size',8)),
                       cross_task_refill=defaults.get('cross_task_refill',True),
                       cross_task_render_affinity=defaults.get('cross_task_render_affinity',True))
    target=per_gpu_target(plan['checkpoint']['backend'], defaults)
    if target is not None:
        p['config']['parallel_trials_per_gpu']=target
        if os.environ.get('GUOBENCH_TASK_RULE')=='formal-task-plan-device-v4':
            p['config']['parallel_trials']=target
    p['runtime_admission']=dict(path=str(a.get('admission_path', SERVICE/'admissions'/(plan['checkpoint']['id']+'.json'))),
        sha256=digest(a),registered_plan_sha256=record['digest'])
    return p
