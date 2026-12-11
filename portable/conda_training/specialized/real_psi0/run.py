"""Conda binding for the original Real Psi0 160-episode training job.

Only explicit source/resource paths and startup change. The original shell,
trainer, native augmentation, 40000-update schedule and eight-GPU batch128 stay.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
OLD_MODEL = '/gaozt-test1/guoerxin/guobench/models/Psi0'
TASKS = ['drawer_pick_toy', 'kneel_pick_toy_to_basket', 'place_cushion_on_chair', 'throw_trash_long_dis']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def verified_sources(repo=REPO):
    manifest = json.loads((HERE / 'provenance.json').read_text())
    files = manifest['files']
    if {p.name for p in (HERE / 'source').iterdir() if p.is_file()} != {r['path'] for r in files}:
        raise ValueError('Original Real job source inventory differs')
    for row in files:
        file = HERE / 'source' / row['path']
        if file.stat().st_size != row['bytes'] or sha(file) != row['sha256']:
            raise ValueError('Original Real job source differs: ' + row['path'])
    shared = json.loads((HERE / 'source/source_sha256.json').read_text())
    selected = {name: value for name, value in shared.items() if not Path(name).is_absolute()}
    if len(selected) != 105:
        raise ValueError('Original Psi0 source contract differs')
    for name, expected in selected.items():
        path = repo / 'benchmark/sources/models/Psi0' / name
        if not path.is_file() or sha(path) != expected:
            raise ValueError('Frozen shared Psi0 source differs: ' + name)
    return files


def contract(view, raw):
    info = json.loads((view / 'meta/info.json').read_text())
    validation = json.loads((view / 'meta/validation.json').read_text())
    manifest = json.loads((view / 'meta/view_manifest.json').read_text())
    expected = (30, 160, 158911, [43], [78])
    actual = (info['fps'], info['total_episodes'], info['total_frames'],
              info['features']['states']['shape'], info['features']['action']['shape'])
    if actual != expected or manifest['tasks'] != TASKS or Path(manifest['source']).resolve() != raw:
        raise ValueError('This original Real recipe requires its Dataset.v3 160 episodes/158911 frames/30Hz, state43/action78 prepared view; model padding remains45/80')
    if (validation['status'], validation['episodes'], validation['frames']) != ('PASS', 160, 158911):
        raise ValueError('Original prepared Real validation differs')
    return info


def materialize(output, repo=REPO):
    files = verified_sources(repo)
    source = output / 'source'
    shutil.copytree(HERE / 'source', source)
    model = output / 'model'
    model.mkdir()
    for name in ('src', 'scripts'):
        (model / name).symlink_to(repo / 'benchmark/sources/models/Psi0' / name, target_is_directory=True)
    changed = []
    for row in files:
        path = source / row['path']
        if path.suffix != '.py':
            continue
        tree = ast.parse(path.read_text())
        class Bind(ast.NodeTransformer):
            def visit_Constant(self, node):
                if isinstance(node.value, str) and (node.value == OLD_MODEL or node.value.startswith(OLD_MODEL + '/')):
                    changed.append(dict(path=row['path'], line=node.lineno, old=node.value,
                                        new=str(model) + node.value[len(OLD_MODEL):]))
                    return ast.copy_location(ast.Constant(str(model) + node.value[len(OLD_MODEL):]), node)
                return node
        tree = ast.fix_missing_locations(Bind().visit(tree))
        if any(record['path'] == row['path'] for record in changed):
            path.write_text(ast.unparse(tree) + '\n')
        compile(path.read_text(), str(path), 'exec')
    write(output / 'source-bindings.json', dict(source_manifest_sha256=sha(HERE / 'provenance.json'),
          changes=changed, source_bytes_modified=False, algorithm_changes=False, shared_model_files_copied=False))
    return source, model


PREFLIGHT = r'''
import hashlib,importlib,json,runpy,sys
from pathlib import Path
job=Path(sys.argv[1]);sys.path[:0]=[str(job),str(job.parent/'model/src'),str(job.parent/'model')]
import torch
from prepare_data import validate_view
result=validate_view('real_robot','Psi0')
import joint_runtime
joint_runtime.apply()
runpy.run_path(str(job/'train_entry.py'),run_name='__mp_main__')
import tyro
native=json.loads(Path(sys.argv[2]).read_text())
from psi.config.train.finetune_sonic_psi0_config import DynamicLaunchConfig
cfg=tyro.cli(DynamicLaunchConfig,config=(tyro.conf.ConsolidateSubcommandArgs,),args=native[1:])
assert cfg.train.max_training_steps==40000 and cfg.train.train_batch_size==16
assert cfg.model.odim==45 and cfg.model.action_dim==80 and cfg.model.action_chunk_size==30
foreign={n:str(m.__file__) for n,m in sys.modules.items() if getattr(m,'__file__',None) and '/.venv' in str(m.__file__)}
assert not foreign and not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,validation=result,config_parsed=True,steps=40000,state_dim=45,action_dim=80,horizon=30,
    optimizer_updates=0,model_constructed=False,foreign_venv_modules=foreign,
    modules={n:str(sys.modules[n].__file__) for n in ['torch','transformers','psi','psi.trainers.finetune']},
    original_joint_runtime_installed=True,cuda_initialized=False)))
'''


def verify_raw_manifest(raw):
    original='/gaozt-test1/guoerxin/guobench/Dataset.v3/maching/'
    proof=json.loads((HERE/'source/dataset_sha256.json').read_text())
    count=0
    for name,expected in proof.items():
        if not name.startswith(original):raise ValueError('Unexpected original raw-data inventory path')
        relative=Path(name.removeprefix(original))
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Raw-data inventory escapes its root')
        path=raw/relative
        digest=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024**2),b''):digest.update(block)
        if digest.hexdigest()!=expected:raise ValueError('Original Real raw-data checksum differs: '+str(path))
        count+=1
    return dict(mode='manifest',raw_checksums_verified=True,checked_files=count,
                source_manifest_sha256=sha(HERE/'source/dataset_sha256.json'))


def execute(prefix, view, raw, weights, clip, output, check_only=False, repo=REPO, verify_raw=False):
    prefix, view, raw, weights, clip = [p.resolve(strict=True) for p in (prefix, view, raw, weights, clip)]
    python = prefix / 'bin/python'
    if not python.is_file() or not (prefix / 'conda-meta').is_dir():
        raise ValueError('Select an independently installed Psi0 Conda prefix')
    if json.loads(subprocess.check_output([str(python), '-I', '-c', 'import sys,json;print(json.dumps(list(sys.version_info[:2])))'], text=True)) != list(sys.version_info[:2]):
        raise ValueError('Run the path binder with the selected Psi0 Conda Python')
    output = output.resolve()
    if output.exists() or any(output.is_relative_to(path) or path.is_relative_to(output) for path in (HERE, view, raw, weights, clip)):
        raise ValueError('Use a new output directory disjoint from source/data/resources')
    info = contract(view, raw)
    raw_verification=verify_raw_manifest(raw) if verify_raw else dict(mode='structure',raw_checksums_verified=False)
    output.mkdir(parents=True)
    write(output/'raw-data-verification.json',raw_verification)
    source, model = materialize(output, repo)
    for name, target in (('psi0/postpre.sonic1.0.unifolm.2609092156.40k', weights), ('assets/clip-vit-large-patch14', clip)):
        link = model / name; link.parent.mkdir(parents=True, exist_ok=True); link.symlink_to(target, target_is_directory=True)
    (source / 'data/psi0').mkdir(parents=True)
    (source / 'data/psi0/real_robot').symlink_to(view, target_is_directory=True)
    recipe = json.loads((source / 'psi0_defaults.json').read_text())
    recipe.update(root=str(model), python=str(python), pretrained=str(weights), output_root=str(output / 'train'))
    plan = dict(models={'Psi0': recipe}, groups={'real_robot':dict(tasks=TASKS, episodes=160, frames=158911, fps=30)},
                source_dataset=str(raw), steps=40000, gpus_per_experiment=8, batch_policy=dict(global_batch=128),
                nodes=[dict(hostname=socket.gethostname(), ssh_port=0)])
    write(source / 'plan.json', plan)
    write(output / 'generated-plan-receipt.json', dict(original_plan_restored=False, generated_resource_plan=True,
          basis=['Original pinned psi0_defaults.json','Original pinned audit_report.json','Explicit user resource paths'],
          raw_data=str(raw), prepared_data=str(view), resampling=False, new_split=False, v4_200_extension=False))
    env = dict(os.environ)
    for key in list(env):
        if key in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','LD_PRELOAD','RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT') or key.startswith(('TORCHELASTIC_','SLURM_')):
            env.pop(key, None)
    env.update(PSI_ROOT=str(model), PSI_VENV=str(prefix), CONDA_PREFIX=str(prefix),
               PYTHONPATH=os.pathsep.join(map(str,(source,model/'src',model))),
               PATH=str(prefix/'bin')+os.pathsep+env.get('PATH',''), PYTHONNOUSERSITE='1',
               PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               WANDB_MODE='offline', POOLED_TEXT_ENCODER_PATH=str(clip), CUDA_VISIBLE_DEVICES='',
               TRAIN_STEPS='40000', GLOBAL_BATCH_SIZE='128', BENCHMARK_ONLY='no')
    # Extract only the original cache/environment function, never queue/start/main.
    spec=importlib.util.spec_from_file_location('real_psi0_original_common',source/'common.py')
    common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
    tree=ast.parse((source/'launch.py').read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='training_environment')
    namespace=dict(clean_training_environment=common.clean_training_environment, JOB_DIR=source,
                   BASE=Path('/tmp')/('dojo-real-'+hashlib.sha256(str(output).encode()).hexdigest()[:12]),
                   Path=Path,socket=socket,os=os)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(source/'launch.py'),'exec'),namespace)
    original_env=dict(os.environ)
    try:
        os.environ.clear();os.environ.update(env)
        env=namespace['training_environment']('Psi0',output/'train')
    finally:
        os.environ.clear();os.environ.update(original_env)
    shell=['bash',str(source/'train_psi0.sh'),'real_robot','real_robot',str(output/'train'),'292285']
    dry=subprocess.check_output(shell,env=dict(env,DRY_RUN='1'),text=True)
    (output/'native-shell-dry-run.log').write_text(dry)
    import shlex
    line=next(line for line in dry.splitlines() if line.startswith('DRY_RUN_ARGS:'))
    native=shlex.split(line.removeprefix('DRY_RUN_ARGS:'))
    write(output/'native-argv.json',native)
    result=subprocess.run([str(python),'-B','-c',PREFLIGHT,str(source),str(output/'native-argv.json')],env=dict(env,CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True)
    (output/'preflight.stdout.log').write_text(result.stdout);(output/'preflight.stderr.log').write_text(result.stderr)
    write(output/'preflight-exit.json',dict(returncode=result.returncode))
    if result.returncode:
        raise ValueError('Original Real Psi0 import/data/CLI preflight failed: '+str(output/'preflight.stderr.log'))
    preflight=json.loads(result.stdout.strip().splitlines()[-1]);write(output/'preflight.json',preflight)
    write(output/'launch.json',dict(model='Psi0',suite='Real',source='original_realrobot_v3_maching_20261202',
          conda_prefix=str(prefix),python=str(python),data=str(view),raw_data=str(raw),steps=40000,
          global_batch=128,world_size=8,state_dim=45,action_dim=80,horizon=30,
          prepared_manifest_verified=True,raw_entire_manifest_verified=raw_verification['raw_checksums_verified'],algorithm_changes=False,
          training_started=False,docker_used=False,real_hardware_connected=False,scoring=False))
    if check_only:return
    if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
        raise ValueError('Original eight-GPU recipe requires no existing GPU compute process; none is stopped')
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()
    devices={int(x[0]):list(map(int,x[1:])) for row in rows if (x:=row.split(','))}
    if any(i not in devices or devices[i][0]-devices[i][1]<64000 or devices[i][1]>1024 or devices[i][2]>10 for i in range(8)):
        raise ValueError('Original Real recipe requires eight idle GPUs; no running process is stopped')
    # Keep the original verified host-RAM view and final-only checkpoint policy.
    sys.path.insert(0,str(source))
    from ram_inputs import prepare_training
    train=output/'train';train.mkdir()
    cache=prepare_training('Psi0','real_robot',train)
    env.update(GUOBENCH_TASK_DATA_VIEW=cache['view'],GUOBENCH_TASK_OUTPUT=str(train),PREFLIGHT_VERIFIED='yes')
    write(output/'training-start.json',dict(training_started=True,steps=40000,global_batch=128,world_size=8,command=shell))
    with (output/'training.log').open('w') as log:
        subprocess.run(shell,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    checkpoint=train/'checkpoints/ckpt_40000/model.safetensors'
    if not checkpoint.is_file():raise ValueError('Original final-only checkpoint not produced')
    write(output/'training-completion.json',dict(passed=True,checkpoint=str(checkpoint),steps=40000,
          evaluation_reload_validated=False,real_hardware_connected=False,scoring=False))


def launch(args):
    if args.model!='Psi0' or args.suite!='Real':raise ValueError('real-psi0 is the original Psi0 Real branch only')
    if args.steps not in (None,40000) or args.resume or args.task or args.config or args.prepare_data or args.tactile:
        raise ValueError('Original Real Psi0 keeps its fresh40000/8GPU/batch128 recipe; no two-step shortcut, task override or resume')
    if args.gpus and args.gpus!='0,1,2,3,4,5,6,7':raise ValueError('Original shell selects exactly GPUs0..7')
    project=args.project.resolve(strict=True)
    prefix=(args.env_prefix or project/'envs/psi0').resolve(strict=True)
    view=(args.data or project/'jobs/realrobot_v3_maching_20261202/data/psi0/real_robot').resolve(strict=True)
    raw=(args.dataset_root or project/'Dataset.v3/maching').resolve(strict=True)
    resources=dict(weights=project/'models/Psi0/psi0/postpre.sonic1.0.unifolm.2609092156.40k',clip=project/'models/Psi0/assets/clip-vit-large-patch14')
    for item in args.resource:
        name,separator,path=item.partition('=')
        if not separator or name not in resources:raise ValueError('Use --resource weights|clip=/absolute/path')
        resources[name]=Path(path)
    if args.output is None:raise ValueError('Select an explicit new --output for the original Real recipe')
    if args.dry_run:
        verified_sources();contract(view,raw)
        print(json.dumps(dict(model='Psi0',suite='Real',steps=40000,global_batch=128,state_dim=45,action_dim=80,horizon=30,
                              data=str(view),raw_data=str(raw),training_started=False,real_hardware_connected=False),indent=2));return
    command=[str(prefix/'bin/python'),'-B',str(HERE/'run.py'),'--env-prefix',str(prefix),'--data',str(view),'--raw-data',str(raw),
             '--weights',str(resources['weights']),'--clip',str(resources['clip']),'--output',str(args.output)]
    if args.check_env:command.append('--check-only')
    if args.data_verification=='manifest':command.append('--verify-raw-manifest')
    subprocess.run(command,check=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('env-prefix','data','raw-data','weights','clip','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--verify-raw-manifest',action='store_true')
    a=parser.parse_args()
    execute(a.env_prefix,a.data,a.raw_data,a.weights,a.clip,a.output,a.check_only,verify_raw=a.verify_raw_manifest)
