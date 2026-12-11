"""Read-only by default. An explicit --start is required to allocate GPUs."""
from __future__ import annotations
import argparse
import ast
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
from common import (BASE,JOB_DIR,PYTHON,ROOT,clean_training_environment,fixed_global_batch,local_node,now,plan,
                    read_json,resources_ready,run_directory,tensor_header,validate_final,
                    verify_package,verify_sources,write_json)

def runtime():
    if Path(sys.executable).resolve()!=PYTHON.resolve():
        os.execv(str(PYTHON),[str(PYTHON),'-B',str(Path(__file__).resolve()),*sys.argv[1:]])

def validate_gpu_inventory(config):
    nodes = config['nodes']
    expected_slots = list(range(config.get('gpus_per_experiment', 8)))
    known = []
    for node in nodes:
        if not node.get('enabled', True) and not node['gpus'] and not node['gpu_uuids']:
            continue
        if not node.get('hostname') or node['gpus'] != expected_slots or len(node['gpu_uuids']) != len(expected_slots):
            raise ValueError(f"Invalid GPU inventory for host {node['ssh_port']}")
        known.append(node)
    uuids = [uuid for node in known for uuid in node['gpu_uuids']]
    if len({node['ssh_port'] for node in nodes}) != len(nodes) or len({node['hostname'] for node in known}) != len(known):
        raise ValueError('Duplicate training host or SSH port')
    if not all(uuids) or len(set(uuids)) != len(uuids) or len(uuids) != config.get('total_gpus', len(uuids)):
        raise ValueError('Registered GPUs must match the inventory and have unique UUIDs')
    active = [node for node in known if node.get('enabled', True)]
    active_gpus = sum(len(node['gpus']) for node in active)
    if len(active) != config.get('enabled_host_count', len(active)) or active_gpus != config.get('enabled_gpu_count', active_gpus):
        raise ValueError('Enabled host or GPU count does not match the inventory')


def preflight(group=None, model=None, check_resources=True):
    """No model import, training, checkpoint export or CUDA context creation."""
    config=plan()
    validate_gpu_inventory(config)
    for name in config['models']:
        fixed_global_batch(config, name)
    node=local_node()
    if JOB_DIR!=Path(config['job_dir']): raise ValueError('Unexpected deployed job directory')
    verify_sources();verify_package()
    for path in JOB_DIR.glob('*.py'):ast.parse(path.read_text(),filename=str(path))
    results={}
    from prepare_data import validate_view,source_selection
    for name in ([model] if model else config['models']):
        spec=config['models'][name];root=Path(spec['root']);pretrained=Path(spec['pretrained'])
        python=Path(spec['python'])
        if not os.access(python,os.X_OK):raise PermissionError(f'Interpreter unavailable: {python}')
        version=subprocess.check_output([str(python),'--version'],text=True,timeout=15).strip()
        subprocess.run(['bash','-n',str(JOB_DIR/spec['entry_script'])],check=True)
        if name=='Psi0':
            files=[pretrained/x for x in ('config.json','model.safetensors','action_header.safetensors')]
            files += [root/'assets/clip-vit-large-patch14'/x for x in ('config.json','model.safetensors','tokenizer_config.json','vocab.json','merges.txt')]
        elif name=='XR1':
            files=[pretrained/'model.safetensors',root/'pretrained/paligemma-3b-pt-224/tokenizer.model',root/'pretrained/paligemma-3b-pt-224/config.json']
        elif name=='XiaomiXR1':
            from xiaomi_entry import check_assets
            check_assets(root)
            files=[pretrained,root/'sonic/configs/model/posttrain_sonic.yaml',root/'receipts/weights.json']
        elif name=='FastWAM':
            foundation=Path(spec['foundation'])
            files=[pretrained,foundation/'config.json',foundation/'Wan2.2_VAE.pth',foundation/'models_t5_umt5-xxl-enc-bf16.pth']
            index=read_json(foundation/'diffusion_pytorch_model.safetensors.index.json')
            files += [foundation/x for x in set(index['weight_map'].values())]
        elif name=='OpenWAM':
            files=[pretrained/'config.yaml',pretrained/'checkpoint_step_154000.safetensors'];tensor_header(files[-1])
        elif name in ('GR00T','StarVLA'):
            index=read_json(pretrained/'model.safetensors.index.json')
            files=[pretrained/'config.json',pretrained/'model.safetensors.index.json',
                   *(pretrained/x for x in set(index['weight_map'].values()))]
        else:
            files=[pretrained/'_METADATA',pretrained/'manifest.ocdbt']
        for path in files:
            if not path.is_file() or not os.access(path,os.R_OK) or path.stat().st_size<=0:raise RuntimeError(f'Missing model asset: {path}')
        if name in ('Psi0','XR1'):tensor_header(pretrained/'model.safetensors')
        elif name in ('GR00T','StarVLA'):
            for filename in set(index['weight_map'].values()):tensor_header(pretrained/filename)
        groups=[]
        for selected in ([group] if group else [spec['training_group']]):
            sources=source_selection(selected);validate_view(selected,name);groups.append(selected)
            if name=='XiaomiXR1':
                from xiaomi_data import validate as validate_xiaomi
                validate_xiaomi(selected,verify_episodes=True)
            if name=='FastWAM':
                from wam_data import fast_prompt_files
                for prompt_file in fast_prompt_files(sources):
                    if not prompt_file.is_file() or prompt_file.stat().st_size<=100000:
                        raise ValueError(f'Missing FastWAM prompt embedding for {selected}: {prompt_file}')
            if name in ('GR00T','StarVLA','FastWAM','OpenWAM'):
                marker=read_json(JOB_DIR/'data'/spec['data_kind']/selected/'meta/model_validation.json')
                if marker['status']!='passed' or marker['model']!=name:raise RuntimeError('Native model/data validation missing')
        ancestor=Path(spec['output_root'])
        while not ancestor.exists():ancestor=ancestor.parent
        if not os.access(ancestor,os.W_OK|os.X_OK):raise PermissionError(f'Output is not writable: {ancestor}')
        results[name]=dict(python=version,prepared_groups=groups,global_batch=spec['global_batch'],action_horizon=spec['action_horizon'])
    shared=shutil.disk_usage(JOB_DIR).free;local=shutil.disk_usage('/tmp').free
    if shared<500*1024**3:raise RuntimeError('At least 500 GiB shared headroom required for all 12 experiments')
    if local<5*1024**3:raise RuntimeError('At least 5 GiB local free space required')
    return dict(status='passed',hostname=socket.gethostname(),ssh_port=node['ssh_port'],ssh_user=node['user'],uid=os.getuid(),
                gpus=resources_ready() if check_resources else node['gpus'],resource_availability_checked=check_resources,models=results,shared_free_gib=round(shared/1024**3,2),local_free_gib=round(local/1024**3,2),
                training_started=False,checked_at=now())

def latest_progress(path):
    with Path(path).open('rb') as stream:
        end=stream.seek(0,os.SEEK_END);stream.seek(max(0,end-131072));tail=stream.read().decode(errors='replace')
    for line in reversed(tail.splitlines()):
        try:
            if 'PSI_PROGRESS ' in line:event=json.loads(line.split('PSI_PROGRESS ',1)[1])
            elif 'TRAIN_PROGRESS ' in line:event=json.loads(line.split('TRAIN_PROGRESS ',1)[1])
            elif line.startswith('{'):event=json.loads(line)
            else:continue
            if {'step','loss','time'}<=event.keys():return event
        except ValueError:continue
    return None

def xr1_config(group,output,seed,batch=None,benchmark=False,task_view=None):
    from prepare_data import validate_view
    validate_view(group,'XR1');data=Path(task_view) if task_view else JOB_DIR/'data/native'/group
    validation=read_json(data/'meta/validation.json');norm=read_json(data/'meta/xr1_norm.json')
    spec=plan()['models']['XR1']
    batch=spec['global_batch'] if batch is None else batch
    if batch!=128:raise ValueError('The user requires fixed global batch128')
    return dict(output_dir=str(output),gpus=list(range(8)),steps=50 if benchmark else 40000,
                save_steps=0 if benchmark else 40000,smoke_steps=50 if benchmark else 0,benchmark_only=benchmark,schedule_total_steps=40000,
                seed=seed,effective_batch_size=batch,per_gpu_batch_size=batch//8,
                gradient_accumulation_steps=1,data_workers=spec.get('data_workers',4),
                learning_rate=1e-4,initial_checkpoint=plan()['models']['XR1']['pretrained'],resume_checkpoint=None,
                preserve_normalization=True,data=dict(dataset_path=str(data),fps=validation['fps'],episodes=validation['episodes'],frames=validation['frames'],
                state_dim=46,action_dim=78,action_horizon=30,normalization=norm),retention='final_inference_weights_only')

def start(group,run_id,seed,model='Psi0'):
    node=local_node();spec=plan()['models'][model];output=run_directory(group,run_id,model)
    if group!=spec['training_group']:raise ValueError('This model requires its native 30 Hz real-robot mixture')
    if output.exists():raise FileExistsError(f'Refusing to overwrite: {output}')
    if not node.get('enabled',True):
        raise RuntimeError(f'Training is disabled on port {node["ssh_port"]}')
    verify_sources();verify_package()
    lock_path=JOB_DIR/'.locks'/f"host-{node['ssh_port']}.lock";lock_path.parent.mkdir(parents=True,exist_ok=True)
    with lock_path.open('a+') as lock:
        try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('This host already has an active experiment') from None
        resources_ready()
        from prepare_data import prepare
        prepare(group,model=model)
        preflight(group,model)
        output.mkdir(parents=True,exist_ok=False)
        status=dict(status='starting',hostname=socket.gethostname(),ssh_port=node['ssh_port'],ssh_user=node['user'],model=model,
                    group=group,run_id=run_id,seed=seed,output_dir=str(output),started_at=now(),global_step=0,target_steps=40000,
                    global_batch=None if plan().get('autotune',{}).get('enabled') else spec['global_batch'],
                    selected_batch=None,stage='starting',gpus=node['gpus'],resume_state_saved=False)
        write_json(output/'launch_plan.json',dict(node=node,group=plan()['groups'][group],model=spec,seed=seed,run_id=run_id))
        write_json(output/'run_status.json',status)
        command=[str(PYTHON),'-B','-u',str(Path(__file__).resolve()),'--model',model,'--group',group,'--run-id',run_id,
                 '--seed',str(seed),'--supervise','--lock-fd',str(lock.fileno())]
        try:
            with (output/'supervisor.log').open('xb',buffering=0) as log:
                child=subprocess.Popen(command,cwd=JOB_DIR,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                    env=clean_training_environment(os.environ),start_new_session=True,close_fds=True,pass_fds=(lock.fileno(),))
            status['launcher_pid']=child.pid;write_json(output/'run_status.json',status)
        except BaseException as error:
            status.update(status='failed',error=str(error),ended_at=now());write_json(output/'run_status.json',status);raise
    return status

def training_environment(model,output):
    import hashlib
    environment=clean_training_environment(os.environ)
    cache=JOB_DIR/'runtime_cache'/socket.gethostname()/model
    # multiprocessing's AF_UNIX listeners have a 108-byte pathname limit.
    temporary=BASE/'.tmp/t12'/hashlib.sha256(str(output).encode()).hexdigest()[:12]
    if len(os.fsencode(str(temporary)))>65:raise ValueError('IPC temporary root is too long')
    for path in (temporary,cache,*(cache/name for name in ('torch_extensions','triton','jax','xdg','cuda','huggingface','datasets'))):
        path.mkdir(parents=True,exist_ok=True)
    environment.update(PREFLIGHT_VERIFIED='yes',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',
                       TMPDIR=str(temporary),TORCH_EXTENSIONS_DIR=str(cache/'torch_extensions'),
                       TRITON_CACHE_DIR=str(cache/'triton'),JAX_COMPILATION_CACHE_DIR=str(cache/'jax'),
                       XDG_CACHE_HOME=str(cache/'xdg'),CUDA_CACHE_PATH=str(cache/'cuda'))
    environment.update(HF_HOME=str(cache/'huggingface'),HF_DATASETS_CACHE=str(cache/'datasets'))
    return environment

def supervise(group,run_id,seed,lock_fd,model='Psi0'):
    node=local_node();output=run_directory(group,run_id,model)
    lock_path=JOB_DIR/'.locks'/f"host-{node['ssh_port']}.lock"
    if lock_fd is None or os.fstat(lock_fd).st_ino!=lock_path.stat().st_ino:raise RuntimeError('Missing inherited host reservation')
    for _ in range(100):
        status=read_json(output/'run_status.json')
        if status.get('launcher_pid')==os.getpid():break
        time.sleep(.1)
    else:raise RuntimeError('Supervisor registration failed')
    child=None;code=1
    def update(**values):status.update(values);write_json(output/'run_status.json',status)
    def interrupt(signum,frame):raise KeyboardInterrupt
    def stop_child():
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
    def stage(directory,batch,benchmark,kv_mode=None):
        nonlocal child
        directory.mkdir(parents=True,exist_ok=True)
        if model=='XR1':write_json(directory/'worker_config.json',xr1_config(group,directory,seed,batch,benchmark,cache_input.get('view')))
        environment=training_environment(model,directory)
        environment.pop('XIAOMI_TEACHER_KV_MODE', None)
        if kv_mode is not None:
            if model != 'XiaomiXR1' or kv_mode not in ('baseline', 'prefix'):
                raise ValueError('Invalid Xiaomi teacher comparison stage')
            environment['XIAOMI_TEACHER_KV_MODE'] = kv_mode
        environment.pop('GUOBENCH_TASK_DATA_VIEW', None)
        environment.pop('GUOBENCH_TASK_OUTPUT', None)
        environment.pop('GUOBENCH_TASK_FORCE_ORIGINAL', None)
        if cache_input.get('view'):
            environment.update(GUOBENCH_TASK_DATA_VIEW=cache_input['view'], GUOBENCH_TASK_OUTPUT=str(output))
        elif cache_input.get('mode') == 'recipe_input':
            environment['GUOBENCH_TASK_FORCE_ORIGINAL'] = '1'
        formal_steps = 40000
        if model == 'Psi0':
            recipe = plan()['models'][model]
            formal_steps = recipe.get('steps', 40000)
            environment['PSI_DATA_WORKERS'] = str(recipe.get('data_workers', 4))
            if batch != recipe['per_gpu_batch'] * recipe.get('gpus_per_experiment', 8) or formal_steps != 40000:
                raise ValueError('Psi0 recipe differs from the fixed batch or step contract')
        benchmark_steps = 100 if kv_mode is not None else 50
        expected_steps = benchmark_steps if benchmark else formal_steps
        environment.update(GLOBAL_BATCH_SIZE=str(batch), TRAIN_STEPS=str(expected_steps),
                           BENCHMARK_ONLY='yes' if benchmark else 'no')
        with (directory/'train.log').open('xb') as log:
            child=subprocess.Popen(['bash',str(script),group,f'realrobot-v3-{model}-{group}-{run_id}-b{batch}',str(directory),str(seed)],
                    cwd=JOB_DIR,env=environment,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
            update(status='running',stage='benchmarking' if benchmark else 'training',torchrun_pid=child.pid,
                   benchmark_batch=batch if benchmark else None,benchmark_step=0 if benchmark else None,
                   benchmark_target_steps=expected_steps if benchmark else None,benchmark_loss=None)
            if kv_mode is not None:
                update(xiaomi_kv_variant=kv_mode)
            began=time.monotonic()
            while child.poll() is None:
                time.sleep(1)
                event=latest_progress(directory/'train.log')
                if event:
                    if benchmark:update(benchmark_step=event['step'],benchmark_loss=event['loss'])
                    else:update(global_step=event['step'],last_loss=event['loss'],last_log_time=event['time'])
                if benchmark and time.monotonic()-began>1800:
                    stop_child();raise TimeoutError(f'{benchmark_steps}-step candidate exceeded 30 minutes including initialization/compilation')
            result=child.wait()
        event=latest_progress(directory/'train.log')
        if result:raise RuntimeError(f'Stage exited with status {result}; inspect {directory/"train.log"}')
        if not event or event['step']!=expected_steps:raise RuntimeError('Stage optimizer count was not confirmed')
        if not benchmark:update(global_step=event['step'],last_loss=event['loss'],last_log_time=event['time'])
        return event
    signal.signal(signal.SIGTERM,interrupt)
    try:
        verify_sources();verify_package();resources_ready()
        script=JOB_DIR/plan()['models'][model]['entry_script']
        batch = fixed_global_batch(plan(), model)
        update(stage='preparing_cache',global_batch=batch,selected_batch=batch)
        from ram_inputs import prepare_training
        cache_input=prepare_training(model,group,output)
        update(cache_input=cache_input)
        verify_sources();verify_package();resources_ready()
        update(stage='training_startup',global_batch=batch,selected_batch=batch,global_step=0,benchmark_batch=None,benchmark_step=None)
        selected_kv = None
        trial = None
        if model == 'XiaomiXR1' and (JOB_DIR / 'xiaomi_kv_trial.json').is_file():
            from xiaomi_kv_trial import requested, run as run_kv_trial
            config = read_json(JOB_DIR / 'xiaomi_kv_trial.json')
            if requested(config, model, group, run_id):
                trial = run_kv_trial(output, batch, seed, config, stage, stop_child)
                if trial['selected'] == 'prefix':
                    selected_kv = 'prefix'
                write_json(output/'startup_validation.json', dict(status='passed', global_batch=batch,
                           steps=trial['original_startup_steps'], last_progress=trial['original_last_progress'],
                           decision=str(output/'xiaomi_kv_decision.json'), checked_at=now()))
                update(stage='training_startup', global_step=0, benchmark_batch=None, benchmark_step=None,
                       benchmark_loss=None, xiaomi_kv_variant=trial['selected'], xiaomi_kv_trial=trial['status'])
        if trial is None and plan()['models'][model].get('startup_validation_steps')==50:
            checked=stage(output/f'startup_validation_batch{batch}',batch,True)
            write_json(output/'startup_validation.json',dict(status='passed',global_batch=batch,steps=50,last_progress=checked,checked_at=now()))
            update(stage='training_startup',global_step=0,benchmark_batch=None,benchmark_step=None,benchmark_loss=None)
        stage(output,batch,False,selected_kv)
        code=0
        if status['global_step']!=40000:raise RuntimeError('Final optimizer update was not confirmed')
        write_json(output/'completion_validation.json',validate_final(output,model));verify_sources()
        update(status='completed',exit_code=0,ended_at=now())
    except BaseException as error:
        code=130 if isinstance(error,KeyboardInterrupt) else code or 1
        import traceback
        traceback.print_exc();update(status='stopped' if code==130 else 'failed',exit_code=code,error=str(error),ended_at=now())
    finally:
        stop_child()
        os.close(lock_fd)
    return code

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=tuple(plan()['models']),default='Psi0')
    parser.add_argument('--group',choices=tuple(plan()['groups']));parser.add_argument('--run-id')
    parser.add_argument('--seed',type=int,default=plan()['seed']);parser.add_argument('--lock-fd',type=int,help=argparse.SUPPRESS)
    actions=parser.add_mutually_exclusive_group()
    for action in ('start','preflight','prepare-data','status','supervise'):actions.add_argument('--'+action,action='store_true')
    args=parser.parse_args()
    if not 0<=args.seed<2**32:parser.error('Invalid random seed')
    if (args.start or args.status or args.supervise) and (not args.group or not args.run_id):parser.error('--group and --run-id required')
    if args.start or args.preflight or args.prepare_data or args.supervise:runtime()
    if args.start:result=start(args.group,args.run_id,args.seed,args.model)
    elif args.supervise:return supervise(args.group,args.run_id,args.seed,args.lock_fd,args.model)
    elif args.preflight:result=preflight(args.group,args.model)
    elif args.prepare_data:
        from prepare_data import prepare
        result={g:prepare(g,args.model) for g in ([args.group] if args.group else plan()['groups'])}
    elif args.status:
        output=run_directory(args.group,args.run_id,args.model);path=output/'run_status.json'
        result=read_json(path) if path.exists() else dict(status='not_started',output_dir=str(output))
    else:result=dict(plan=plan(),training_started=False)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True);return 0

if __name__=='__main__':sys.exit(main())
