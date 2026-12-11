"""Run only the explicitly selected original/bound Wuji no-tactile2update pair."""
import argparse
import json
from pathlib import Path
import subprocess
import time


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--acceptance-root',type=Path,required=True);a=p.parse_args();root=a.acceptance_root
    cpu={kind:json.loads((root/f'xiaomi-wuji-dex-{kind}-native-cpu-batch-v2.json').read_text()) for kind in ('reference','bound')}
    if not all(value['passed'] and not value['cuda_initialized'] for value in cpu.values()) or cpu['reference']['tensors']!=cpu['bound']['tensors']:
        raise ValueError('Successful independent CPU native batches must match exactly before GPU work')
    foundation=cpu['reference']['foundation']
    if not foundation or not foundation['metadata_only_fake_tensors']:raise ValueError('Actual foundation shape metadata check required')
    admission=json.loads((root/'xiaomi_wuji_dex_cpu_bound_v1/launch-plan.json').read_text())
    python=admission['python'];prefix=admission['conda_prefix'];runner=root/'toolkit/xiaomi_wuji_acceptance_v1/run.py'
    states=[]
    for kind in ('before','after'):
        output=root/f'xiaomi_wuji_notac_{kind}_2updates_v1'
        if output.exists():raise ValueError('Never overwrite any native pair output')
        command=[python,'-B',str(runner),'--model','XiaomiXR1','--suite','dex','--variant','fivefinger',
            '--env-prefix',prefix,'--legacy-root','/gaozt-test1/guoerxin/guobench',
            '--prepared-data','/gaozt-test1/guoerxin/guobench/jobs/dex_bench2dex_v4_16runs_20261205/data/five-finger_30hz',
            '--output',str(output),'--steps','2','--gpus','0,1,2,3,4,5,6,7']
        if kind=='before':command.append('--reference-original')
        states.append(dict(kind=kind,output=str(output),command=command,log=str(output.with_suffix('.launcher.log'))))
    status=root/'xiaomi-wuji-notac-two-update-pair-v1-status.json'
    plan=dict(model='XiaomiXR1',group='fivefinger_no_tactile',native_state_dim=72,physical_action_dim=104,
        native_scheduler_steps=40000,requested_optimizer_updates=2,global_batch=64,world_size=8,micro_batch=4,gradient_accumulation=2,
        original_fused_adam_bf16_precision_preserved=True,cpu_native_batches_exact_equal=True,foundation_metadata=foundation,
        scope='Only this explicitly allocated pair. No tactile or additional job is automatically started.',runs=states)
    plan_path=root/'XiaomiXR1-Dex-fivefinger-two-update-prepared-plan.json'
    if plan_path.exists() or status.exists():raise ValueError('Use fresh plan/status paths')
    plan_path.write_text(json.dumps(plan,indent=2)+'\n')
    for row in states:
        with Path(row['log']).open('w') as log:
            child=subprocess.Popen(row['command'],stdout=log,stderr=subprocess.STDOUT)
            row.update(pid=child.pid,started_unix=time.time(),state='running');status.write_text(json.dumps(plan,indent=2)+'\n')
            code=child.wait();row.update(returncode=code,ended_unix=time.time(),state='completed' if code==0 else 'failed_native_checks')
        status.write_text(json.dumps(plan,indent=2)+'\n')
    plan['pair_finished']=True;status.write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps(dict(pair_finished=True,returncodes=[row['returncode'] for row in states],status=str(status))),flush=True)
