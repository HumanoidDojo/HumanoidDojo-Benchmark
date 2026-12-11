"""Measure complete native Xiaomi Tac reload/actions without optimizer or physics."""
import argparse,hashlib,importlib.util,json,os
from pathlib import Path
import random,subprocess,sys,time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('run','loader','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--gpu',type=int,required=True);parser.add_argument('--child',action='store_true')
    args=parser.parse_args();plan=json.loads((args.run/'launch-plan.json').read_text())
    if args.output.exists():raise ValueError('Use a new report')
    if not args.child:
        if json.loads((args.run/'exit.json').read_text())['returncode']!=0:raise ValueError('All training ranks must have exited successfully')
        used=subprocess.check_output(['nvidia-smi','--id='+str(args.gpu),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
        if int(used)>1024:raise ValueError('Allocated GPU is occupied')
        env=json.loads((args.run/'environment.json').read_text());env['CUDA_VISIBLE_DEVICES']=str(args.gpu)
        for key in list(env):
            if key in ('RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT')or key.startswith('TORCHELASTIC_'):env.pop(key)
        command=[plan['python'],'-B',str(Path(__file__).resolve()),'--run',str(args.run),'--loader',str(args.loader),'--output',str(args.output),'--gpu',str(args.gpu),'--child']
        subprocess.run(command,env=env,check=True);return
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(args.gpu):raise ValueError('Expected exactly the allocated GPU')
    import numpy as np
    import torch
    from inputs import Frames,contact_positions
    torch.set_num_threads(2);torch.cuda.set_device(0);started=time.monotonic()
    spec=importlib.util.spec_from_file_location('xiaomi_actual_tac_native',args.loader);loader=importlib.util.module_from_spec(spec);spec.loader.exec_module(loader)
    checkpoint=Path(plan['native_output'])/'final_model';policy=loader.load_native(checkpoint)
    frames=Frames(policy['spec']['view']);positions=contact_positions(frames,tail=29);cases=[];outputs={}
    if len(positions)!=4:raise ValueError('Four distinct actual contact task observations are required')
    versions={name:value._version for name,value in policy['model'].named_parameters()}
    for index in positions:
        sample=frames.sample(index,30);predictions={}
        for mode in ('real','repeat','zero','masked','masked_zero'):
            touch=sample['tactile'].copy()
            if mode in ('zero','masked_zero'):touch.fill(0)
            torch.manual_seed(92731);torch.cuda.manual_seed_all(92731);random.seed(92731);np.random.seed(92731)
            predictions[mode]=loader.predict_raw(policy,state=sample['state'],rgb=sample['image'],prompt=sample['prompt'],tactile=touch,tactile_enabled=not mode.startswith('masked'),frame_index=int(sample['frame']))
            outputs[str(index)+'_'+mode]=predictions[mode]
        delta=lambda a,b:float(np.abs(predictions[a]-predictions[b]).max())
        row=dict(index=index,frame=int(sample['frame']),prompt=sample['prompt'],state_sha256=hashlib.sha256(sample['state'].tobytes()).hexdigest(),rgb_sha256=hashlib.sha256(sample['image'].tobytes()).hexdigest(),tactile_nonzero=int(np.count_nonzero(sample['tactile'])),shape=list(predictions['real'].shape),all_finite=all(np.isfinite(v).all()for v in predictions.values()),repeat_max_abs=delta('real','repeat'),masked_vs_masked_zero_max_abs=delta('masked','masked_zero'),real_vs_zero_max_abs=delta('real','zero'),action_sha256={k:hashlib.sha256(v.tobytes()).hexdigest()for k,v in predictions.items()})
        cases.append(row);print(json.dumps(dict(index=index,shape=row['shape'],real_zero=row['real_vs_zero_max_abs'])),flush=True)
    if versions!={name:value._version for name,value in policy['model'].named_parameters()}:raise ValueError('An inference parameter changed')
    artifact=args.output.with_suffix('.actions.npz');np.savez(artifact,**outputs)
    passed=all(r['all_finite']and r['repeat_max_abs']==0 and r['masked_vs_masked_zero_max_abs']==0 for r in cases)
    report=dict(schema='humanoiddojo-native-xiaomi-tac-prediction-v1',passed=passed,actual_completed_updates=policy['receipt']['actual_completed_updates'],strict_reload=policy['receipt'],cases=cases,all_four_task_values_have_visible_effect=all(r['real_vs_zero_max_abs']>0 for r in cases),parameter_versions_unchanged=True,original_flow_steps=policy['model'].num_steps,physical_gpu=args.gpu,peak_allocated_bytes=torch.cuda.max_memory_allocated(),elapsed_seconds=time.monotonic()-started,optimizer_updates=0,closed_loop=False,scoring=False,hardware=False,loader_sha256=hashlib.sha256(args.loader.read_bytes()).hexdigest(),actions_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),scope='Actual complete saved Tac weights and four current observations; finite/repeat/mask admission separated from tactile sensitivity and training equivalence')
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    if not passed:raise ValueError('Native Tac inference contracts failed; retain report')


if __name__=='__main__':main()
