"""Run restored native suite trainers with one explicit Conda interpreter.

The recovered source remains immutable. This wrapper extracts only the original
command/environment functions, never its queue/SSH orchestration or Real control.
"""
import argparse
import ast
import copy
import datetime
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import uuid
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
OLD_ROOT = Path('/gaozt-test1/guoerxin/guobench')
MODELS = {'GR00T': 'groot', 'FastWAM': 'fastwam', 'pi05': 'pi05', 'XiaomiXR1': 'xiaomi', 'XR1':'xr1'}
JOBS = {'dex_job': 'dex_bench2dex_v4_16runs_20261205',
        'real_job': 'real_priority_3models_20261205',
        'real_groot_job': 'dex_real_fourmodels_16runs_20261204'}


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def selection(model, suite, variant='fivefinger', tactile=None):
    suite = suite.lower()
    if model not in MODELS or suite not in ('dex', 'tac', 'real'):
        raise ValueError('Select a recovered native suite trainer')
    if model=='XR1' and suite!='real':
        raise ValueError('Original native-v4 BeijingXR1 alias supports Real46 only; use the explicit Wuji/point entry for Dex/Tac')
    if suite == 'real':
        if tactile == 'on':
            raise ValueError('The original Real recipe has no tactile input')
        return ('real_groot_job' if model == 'GR00T' else 'real_job'), 'real_robot'
    expected = suite == 'tac'
    if tactile is not None and (tactile == 'on') != expected:
        raise ValueError('Dex is no-tactile; Tac is tactile')
    if variant not in ('fivefinger', 'gripper') or (suite == 'dex' and variant != 'fivefinger'):
        raise ValueError('Logical Dex contains fivefinger only; select Tac for tactile gripper')
    return 'dex_job', variant+('_tactile' if expected else '_no_tactile')


def conda_python(prefix):
    # Preserve the interpreter prefix; resolving bin/python loses venv identity.
    prefix = Path(prefix).expanduser().absolute()
    if not (prefix/'conda-meta').is_dir() or not (prefix/'bin/python').is_file():
        raise ValueError('An existing model-specific Conda prefix is required: '+str(prefix))
    return prefix, prefix/'bin/python'


def resource_bindings(model, legacy_root, job_key, data, overrides):
    """Map resources only; never alias a whole model source directory."""
    legacy_root = Path(legacy_root).resolve(strict=True)
    job_name = JOBS[job_key]
    relative = {
        'runtime': 'deps/a800_n1.7_20261105/ffmpeg6',
        'hub': 'models/hub',
        'groot_weights': 'models/GR00T-N1.7-3B',
        'fastwam_weights': 'models/FastWAM/checkpoints',
        'pi05_weights': 'models/pi05/cache/openpi-assets/checkpoints/pi05_base/params',
        'tokenizer': 'models/pi05/cache/big_vision/paligemma_tokenizer.model',
        'xiaomi_weights': 'models/Xiaomi-Robotics-1/weights/model_states_sonic80.pt',
        'fused_adam': 'models/Xiaomi-Robotics-1/prebuilt_adam',
        'cuda_home': 'models/Xiaomi-Robotics-1/cuda-12.8',
        'xr1_weights':'models/XR-1/XR-1-Stage2',
        'xr1_tokenizer':'models/XR-1/pretrained/paligemma-3b-pt-224',
    }
    choices = {key: (str(OLD_ROOT/rel), legacy_root/rel) for key, rel in relative.items()}
    choices.update(foundation=('/gaozt-test1/projects/Wan2.2-TI2V-5B', Path('/gaozt-test1/projects/Wan2.2-TI2V-5B')),
                   hf_home=('/gaozt-test1/projects/xr1_locomanilab/hf', Path('/gaozt-test1/projects/xr1_locomanilab/hf')))
    choices['text_cache']=(str(OLD_ROOT/'jobs'/job_name/'assets/fastwam_text'),legacy_root/'jobs'/job_name/'assets/fastwam_text')
    names = ['runtime'] + {'GR00T': ['hub', 'groot_weights'],
        'FastWAM': ['foundation', 'fastwam_weights', 'text_cache'],
        'pi05': ['pi05_weights', 'tokenizer'],
        'XiaomiXR1': ['xiaomi_weights', 'fused_adam', 'cuda_home', 'hf_home'],
        'XR1':['xr1_weights','xr1_tokenizer']}[model]
    normalized = {}
    for item in overrides:
        name, separator, value = item.partition('=')
        if name == 'weights':
            name = {'GR00T':'groot_weights','FastWAM':'fastwam_weights',
                    'pi05':'pi05_weights','XiaomiXR1':'xiaomi_weights','XR1':'xr1_weights'}[model]
        if name=='tokenizer' and model=='XR1':name='xr1_tokenizer'
        if not separator or name not in names or not value:
            raise ValueError('Unknown resource; use '+', '.join(names)+' as NAME=/absolute/path')
        normalized[name] = Path(value).expanduser().resolve(strict=True)
    bindings, resources = {}, {}
    for name in names:
        old, default = choices[name]
        path = normalized.get(name, default).resolve(strict=True)
        bindings[old] = str(path)
        resources[name] = str(path)
    data = Path(data).resolve(strict=True)
    info = json.loads((data/'meta/info.json').read_text())
    prepared = json.loads((data/'prepared.json').read_text())
    if prepared['category'] not in ('five-finger','gripper','real') or type(info['fps']) is not int or info['fps'] not in (30,50):
        raise ValueError('Invalid prepared view category/frequency')
    data_name = prepared['category']+'_'+str(info['fps'])+'hz'
    bindings[str(OLD_ROOT/'jobs'/job_name/'data'/data_name)] = str(data)
    if model == 'FastWAM':
        assets = Path(resources['text_cache'])
        if not assets.is_dir():
            raise ValueError('The original prepared FastWAM T5 cache is required: '+str(assets))
    return bindings, resources, info


def legacy_functions(job_key, base, job, bindings, inherited=None):
    """Compile only two audited original functions, without importing launch.py."""
    source = HERE/'source'/job_key/'launch.py'
    helper = load_module('native_v4_path_binding', HERE/'materialize.py')
    bound, changes, unbound = helper.bind_python(source.read_bytes(), str(source), bindings)
    tree = ast.parse(bound)
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in ('command', 'environment')]
    if {node.name for node in nodes} != {'command', 'environment'}:
        raise ValueError('Original command/environment functions are incomplete')
    folders = next((node for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == 'FOLDERS' for target in node.targets)),None)
    namespace = dict(BASE=base, JOB=job, FOLDERS=ast.literal_eval(folders.value) if folders else {},
                     os=SimpleNamespace(environ=dict(os.environ if inherited is None else inherited)),
                     Path=Path, tempfile=tempfile, shutil=shutil)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace, dict(source=str(source), source_sha256=sha(source), path_changes=changes,
                           unbound_paths=unbound, executed_functions=['command', 'environment'],
                           queue_or_remote_orchestration_executed=False)


def native_command(functions, spec, output, steps):
    command=functions['command']
    if 'interval' in inspect.signature(command).parameters:
        return command(spec,output,steps,None,5000),5000
    return command(spec,output,steps),None


def isolate_conda(env, prefix, gpus, resources):
    env = dict(env)
    removed = [value for value in env.get('PYTHONPATH', '').split(os.pathsep)
               if value and ('site-packages' in Path(value).parts or any('.venv' in p for p in Path(value).parts))]
    env['PYTHONPATH'] = os.pathsep.join(value for value in env.get('PYTHONPATH', '').split(os.pathsep)
                                     if value and value not in removed)
    env.pop('PYTHONHOME', None)
    env.pop('VIRTUAL_ENV', None)
    env.update(CONDA_PREFIX=str(prefix), PATH=str(prefix/'bin')+os.pathsep+env.get('PATH', ''),
               CUDA_VISIBLE_DEVICES=','.join(gpus), PYTHONNOUSERSITE='1')
    env['LD_LIBRARY_PATH'] = env.get('LD_LIBRARY_PATH', '')+os.pathsep+str(prefix/'lib')
    if 'hf_home' in resources:
        env['HF_HOME'] = resources['hf_home']
    return env, removed


PREFLIGHT = r'''
from pathlib import Path
import sys,json,hashlib,importlib,importlib.util,numpy as np
job=Path(sys.argv[1]);slug=sys.argv[2];spec=json.loads(Path(sys.argv[3]).read_text())
module_spec=importlib.util.spec_from_file_location('native_suite_preflight',job/slug/'train.py')
module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
critical={'groot':('torch','transformers','gr00t.model','gr00t.experiment.trainer'),
          'fastwam':('torch','hydra','accelerate','fastwam.trainer','tactile_extension'),
          'pi05':('jax','flax','orbax.checkpoint','openpi.training.config','openpi.models.pi0_config','openpi.training.data_loader','lerobot.common.datasets.lerobot_dataset'),
          'xiaomi':('torch','transformers','deepspeed','lightning','mibot.models'),
          'xr1':('torch','transformers','accelerate','native.h01_training','lerobot.common.policies.xr1.modeling_xr1_stage2')}[slug]
for name in critical:importlib.import_module(name)
from inputs import Frames,sample_positions
frames=Frames(spec['view']);samples=[]
assert len(frames)==frames.info['total_frames']
for index in sample_positions(frames):
 sample=frames.sample(index,spec['horizon'],decode=True)
 assert sample['state'].shape==(spec['state'],) and sample['actions'].shape==(spec['horizon'],spec['action'])
 assert np.isfinite(sample['state']).all() and np.isfinite(sample['actions']).all()
 if spec['tactile']:
  assert sample['tactile'].shape==tuple(spec['shape']) and np.isfinite(sample['tactile']).all()
 samples.append(dict(index=index,state_shape=list(sample['state'].shape),action_shape=list(sample['actions'].shape),
                     state_sha256=hashlib.sha256(sample['state'].tobytes()).hexdigest(),
                     actions_sha256=hashlib.sha256(sample['actions'].tobytes()).hexdigest(),
                     tactile_sha256=hashlib.sha256(sample['tactile'].tobytes()).hexdigest() if spec['tactile'] else None,
                     image_shape=list(sample['image'].shape),image_sha256=hashlib.sha256(sample['image'].tobytes()).hexdigest()))
assert len(samples)==4 and len(frames.episodes)==spec['episodes']
text_cache=None
if slug=='fastwam':
 from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
 tasks=[json.loads(line) for line in (Path(spec['view'])/'meta/tasks.jsonl').read_text().splitlines() if line.strip()]
 files=[job/'assets/fastwam_text'/(hashlib.sha256(DEFAULT_PROMPT.format(task=row['task']).encode()).hexdigest()+'.t5_len128.wan22ti2v5b.pt') for row in tasks]
 text_cache=dict(ready=all(path.is_file() and path.stat().st_size>0 for path in files),files=list(map(str,files)),gpu_precomputation_started=False)
origins={name:getattr(module,'__file__',None) for name,module in sys.modules.items()
         if name in ('torch','numpy','transformers','gr00t','jax','flax','lightning','fastwam','mibot')}
borrowed={name:getattr(m,'__file__',None) for name,m in sys.modules.items()
          if any('.venv' in p for p in Path(getattr(m,'__file__','') or '').parts)}
assert not borrowed,borrowed
print(json.dumps(dict(passed=True,python=sys.version,prefix=sys.prefix,modules=origins,
                     episodes=len(frames.episodes),frames=len(frames),samples=samples,
                     critical_imports=list(critical),foreign_venv_modules=borrowed,
                     text_cache=text_cache,
                     model_constructed=False,training_started=False)))
'''


def reference_source(helper, output, bindings, model, suite):
    """Independent byte-exact source copy for an original-host control only."""
    manifest, rows = helper.verified(HERE)
    project=output/'project'; planned=[]
    for row,raw in rows:
        if not helper.selected(row['path'],model,suite):
            continue
        original=Path(row['source'])
        if not original.is_relative_to(OLD_ROOT) or not original.is_file() or sha(original)!=row['sha256']:
            raise ValueError('Reference source on original host differs: '+str(original))
        target=project/original.relative_to(OLD_ROOT)
        planned.append((target,raw))
    targets={path for path,_ in planned}
    aliases=[]
    for old,value in bindings.items():
        source=Path(old);target=Path(value).resolve(strict=True)
        if source.is_relative_to(OLD_ROOT):
            alias=project/source.relative_to(OLD_ROOT)
            if any(helper.overlap(alias,p) for p in targets):
                raise ValueError('Reference resource aliases source code')
            aliases.append((alias,target))
        elif not source.exists() or source.resolve()!=target:
            raise ValueError('Original reference control requires original external resource path: '+old)
    output.mkdir(parents=True)
    for path,raw in planned:
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
    for alias,target in aliases:
        alias.parent.mkdir(parents=True,exist_ok=True);alias.symlink_to(target,target_is_directory=target.is_dir())
    return dict(project=str(project),bindings={},original_reference=True,
                source_file_count=len(rows),selected_files=len(planned),path_string_changes=0)


def xr1_original_shared_source(output,project):
    """Use the byte-verified original XR1 code, retaining native relative paths.

    This native Real builder already handles its original tokenizer location;
    it must not receive the optional Main tokenizer_path model-source overlay.
    """
    helper=load_module('native_real_xr1_source_verifier',REPO/'portable/xr1/prepare.py')
    shared=helper.prepare(REPO,output/'shared-xr1')
    archive=REPO/'benchmark/sources/models/XR-1/source'
    for relative in ('lerobot/common/policies/xr1/configuration_xr1_stage2.py',
                     'lerobot/common/policies/xr1/modeling_xr1_stage2.py'):
        shutil.copyfile(archive/relative,shared/'source'/relative)
    expected=[]
    for row in json.loads((REPO/'policies/XR1/source-files.json').read_text()):
        prefix='benchmark/sources/models/XR-1/source/'
        if row['path'].startswith(prefix):expected.append(dict(path=row['path'].removeprefix(prefix),sha256=row['sha256']))
    expected.extend(dict(path=row['path'],sha256=row['sha256']) for row in json.loads((REPO/'portable/xr1/source-supplement.json').read_text())['files'])
    for row in expected:
        if sha(shared/'source'/row['path'])!=row['sha256']:raise ValueError('Original native XR1 shared source identity differs: '+row['path'])
    alias=project/'models/XR-1/source';alias.parent.mkdir(parents=True,exist_ok=True)
    # A directory symlink changes getcwd() to the staging parent and breaks the
    # original model's ../pretrained tokenizer lookup. Keep the original physical
    # source/pretrained sibling layout, rather than patching model behavior.
    shutil.copytree(shared/'source',alias)
    if alias.resolve()!=alias or not (alias/'../pretrained/paligemma-3b-pt-224/tokenizer_config.json').is_file():
        raise ValueError('Original physical source/pretrained tokenizer relationship is incomplete')
    for row in expected:
        if sha(alias/row['path'])!=row['sha256']:raise ValueError('Private original source copy differs')
    receipt=dict(shared_source=str(alias),verified_staging_source=str(shared/'source'),selected_directory_only='source',
        original_relative_tokenizer_cwd_preserved=True,
        source_files_exact=len(expected),source_archive_and_supplement_verified=True,
        tokenizer_path_overlay_not_used=True,source_numerical_changes=False,
        native_builder='Original real_job/xr1/native/h01_training.py; no current Main trainer substitution')
    write(output/'original-xr1-shared-source.json',receipt)
    return receipt


def prepare(model, suite, variant, prefix, legacy_root, data, output, resources=(), bindings_file=None,
            reference_original=False):
    job_key, group = selection(model, suite, variant)
    output = Path(output).resolve()
    if output.exists() or output.is_relative_to(HERE) or HERE.is_relative_to(output):
        raise ValueError('Use a new output directory disjoint from recovered sources')
    prefix, python = conda_python(prefix)
    selected_version=json.loads(subprocess.check_output([str(python),'-I','-B','-c',
        'import json,sys; print(json.dumps(list(sys.version_info[:2])))'],text=True))
    if selected_version!=list(sys.version_info[:2]):
        raise ValueError('Run this path binder with the selected model Conda Python, not another Python version')
    bindings, resource_paths, info = resource_bindings(model, legacy_root, job_key, data, resources)
    if bindings_file:
        extra = json.loads(Path(bindings_file).read_text())
        if not isinstance(extra, dict):
            raise ValueError('Bindings must be an object')
        bindings.update(extra)
    helper = load_module('native_v4_path_binding', HERE/'materialize.py')
    if reference_original:
        if Path(legacy_root).resolve()!=OLD_ROOT.resolve() or bindings_file:
            raise ValueError('Original source control is restricted to its verified original resource host/root')
        materialization=reference_source(helper,output/'source',bindings,model,suite)
    else:
        materialization=helper.materialize(HERE, output/'source', bindings, model, suite)
    project = Path(materialization['project'])
    xr1_source=xr1_original_shared_source(output,project) if model=='XR1' else None
    job = project/'jobs'/JOBS[job_key]
    smoke = None
    if (Path(data)/'smoke-selection.json').is_file():
        selected=json.loads((Path(data)/'smoke-selection.json').read_text())
        if selected.get('episodes')!=10 or selected.get('formal_dataset')is not False:
            raise ValueError('Explicit ten-episode smoke receipt required')
        if suite=='real' or reference_original:
            raise ValueError('Ten-episode private smoke binding uses the isolated Dex/Tac source control')
        smoke=load_module('native_smoke_count',HERE/'smoke_context.py').apply(job,10)
        materialization_file=output/'source/materialization.json'
        record=json.loads(materialization_file.read_text());record['smoke_data_binding']=smoke
        materialization_file.write_text(json.dumps(record,indent=2)+'\n')
    common = load_module('native_v4_specification', job/'common.py')
    native_model='BeijingXR1' if model=='XR1' else model
    spec = common.specification(native_model, group)
    prepared = json.loads((Path(spec['view'])/'prepared.json').read_text())
    for key, actual in (('episodes',info['total_episodes']),('fps',info['fps']),
                        ('state',info['features']['observation.state']['shape'][0]),
                        ('action',info['features']['action']['shape'][0])):
        if spec[key] != actual:
            raise ValueError('Original '+key+' contract differs; no silent dataset override')
    if not prepared['passed']:
        raise ValueError('Prepared data view did not pass its original validation')
    native = output/'native';native.mkdir()
    functions, audit = legacy_functions(job_key, OLD_ROOT if reference_original else project, job,
                                        materialization['bindings'])
    env = functions['environment'](spec, native)
    # Editable-install pointers in an old virtualenv are not valid Conda
    # dependencies. Bind the identical recovered source packages explicitly.
    explicit_python_sources=[]
    if model=='pi05':
        explicit_python_sources.append(project/'models/pi05/external/openpi/packages/openpi-client/src')
        lerobot=load_module('native_original_lerobot',HERE/'lerobot_runtime.py')
        lerobot_source,lerobot_receipt=lerobot.prepare(REPO,output/'original-lerobot')
        explicit_python_sources.append(lerobot_source)
    if model=='XiaomiXR1' and suite=='real':
        explicit_python_sources.append(project/'jobs'/JOBS['dex_job']/'vendor')
    for source in explicit_python_sources:
        if not source.is_dir():raise ValueError('Recovered dependency source is incomplete: '+str(source))
    if explicit_python_sources:
        env['PYTHONPATH']=os.pathsep.join(map(str,explicit_python_sources))+os.pathsep+env['PYTHONPATH']
    gpus = [str(i) for i in range(8)]
    env, removed = isolate_conda(env, prefix, gpus, resource_paths)
    plan = dict(model=model,suite=suite,variant=variant,job_key=job_key,job=str(job),
                specification=spec,python=str(python),conda_prefix=str(prefix),native_output=str(native),
                resources=resource_paths,removed_foreign_environment_paths=removed,
                explicit_recovered_python_dependencies=list(map(str,explicit_python_sources)),
                functions=audit,source_manifest_sha256=sha(HERE/'provenance.json'),
                original_source_bytes_modified=False,algorithm_changes=False,docker_used=False,
                real_hardware_connected=False,scoring_started=False,reference_original=reference_original,
                explicit_smoke_data_binding=smoke)
    if model=='XR1':plan.update(native_model_alias='BeijingXR1',original_shared_source=xr1_source,
        alias_identity='Original result identifies Beijing Open-X-Humanoid XR-1; original46D Real recipe retained')
    write(output/'specification.json',spec)
    write(output/'launch-plan.json',plan)
    write(output/'environment.json',env)
    return plan, env, functions


def execute(model, suite, variant, prefix, legacy_root, data, output, steps=40000,
            resources=(), bindings_file=None, check_only=False, gpus=None,reference_original=False):
    if type(steps) is not int or not 0<steps<=40000:
        raise ValueError('Use 1..40000 optimizer updates; the original scheduler remains 40000')
    gpus = list(map(str,gpus if gpus is not None else range(8)))
    if len(gpus)!=8 or len(set(gpus))!=8 or not all(value.isdigit() for value in gpus):
        raise ValueError('The original native suite recipe requires eight distinct GPUs')
    output=Path(output).resolve()
    plan,env,functions=prepare(model,suite,variant,prefix,legacy_root,data,output,resources,bindings_file,reference_original)
    cpu=dict(env,CUDA_VISIBLE_DEVICES='')
    result=subprocess.run([plan['python'],'-B','-c',PREFLIGHT,plan['job'],MODELS[model],str(output/'specification.json')],env=cpu,capture_output=True,text=True)
    (output/'preflight.stdout.log').write_text(result.stdout);(output/'preflight.stderr.log').write_text(result.stderr)
    write(output/'preflight-exit.json',dict(returncode=result.returncode))
    if result.returncode:
        raise RuntimeError('Native import/data preflight failed; inspect '+str(output/'preflight.stderr.log'))
    preflight=json.loads(result.stdout.strip().splitlines()[-1]);write(output/'preflight.json',preflight)
    if check_only:
        return plan
    if model=='FastWAM' and not preflight['text_cache']['ready']:
        raise ValueError('FastWAM text cache is incomplete. Run tools/prepare_training_text.py explicitly before training; CPU preflight never computes embeddings.')
    occupied=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    if occupied:
        raise ValueError('GPUs occupied; no existing job is terminated')
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.total,memory.used',
                                  '--format=csv,noheader,nounits'],text=True).splitlines()
    devices={str(int(parts[0])):(int(parts[1]),int(parts[2])) for line in rows if (parts:=line.split(','))}
    if any(index not in devices or devices[index][0]<75000 or devices[index][1]>=1500 for index in gpus):
        raise ValueError('Original full-batch recipe needs eight selected idle GPUs with at least 75,000 MiB each')
    # The explicit three-update acceptance writes only its native final export.
    # Keep the full-run reserve for every ordinary/formal invocation.
    quick=steps<=3 and plan.get('explicit_smoke_data_binding') is not None
    reserve=150 if plan['job_key']=='real_groot_job' or quick else 500
    if shutil.disk_usage(output).free<=reserve*1024**3:
        raise ValueError('Original checkpoint reserve requires '+str(reserve)+' GiB free')
    env['CUDA_VISIBLE_DEVICES']=','.join(gpus)
    native=Path(plan['native_output'])
    command,interval=native_command(functions,plan['specification'],native,steps)
    command[0]=plan['python']
    write(output/'command.json',dict(command=command,gpus=gpus,steps=steps,scheduler_steps=40000,
                                    original_checkpoint_interval=interval,training_started=True))
    if model=='FastWAM':
        with (output/'text-cache.log').open('w') as log:
            subprocess.run([plan['python'],'-B',str(Path(plan['job'])/'fastwam/train.py'),
                            '--group',plan['specification']['group'],'--output',str(native),
                            '--steps',str(steps),'--text-only'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    cwd=Path(plan['job']).parents[1]/'models/FastWAM' if model=='FastWAM' else Path(plan['job'])
    with (output/'training.log').open('w') as log:
        child=subprocess.Popen(command,env=env,cwd=cwd,start_new_session=True,stdout=log,stderr=subprocess.STDOUT)
        write(output/'process.json',dict(pid=child.pid,command=command))
        code=child.wait()
    write(output/'exit.json',dict(returncode=code))
    if code:
        raise subprocess.CalledProcessError(code,command)
    result=json.loads((native/'result.json').read_text())
    if not result.get('passed') or result.get('step')!=steps:
        raise ValueError('Original trainer did not confirm the requested optimizer updates')
    if model in ('FastWAM','pi05','GR00T','XiaomiXR1') and suite!='real':
        assets=load_module('native_saved_inference_assets',HERE/'inference_assets.py')
        assets.export(plan)
    write(output/'acceptance.json',dict(software_training_passed=True,optimizer_updates=steps,
          hardware_connected=False,scoring_run=False,before_after_equivalence_accepted=False,
          scope='Original native suite trainer completion; paired numerical acceptance is separate.'))
    return plan


def launch(args):
    """Thin public dispatcher; materialization uses the model's own Python."""
    suite=args.suite.lower();variant=getattr(args,'variant',None) or 'fivefinger'
    selection(args.model,suite,variant,args.tactile)
    steps=40000 if args.steps is None else args.steps
    if type(steps) is not int or not 0<steps<=40000:
        raise ValueError('Use 1..40000 optimizer updates; the original scheduler remains 40000')
    if getattr(args,'data_verification','manifest') != 'structure':
        raise ValueError('native-v4 checks its original prepared receipt/schema and four task samples; '
                         'full raw-data manifest verification is separate. Explicitly use --data-verification structure')
    if args.resume or args.task or args.config or args.prepare_data:
        raise ValueError('native-v4 uses its original four-task prepared view/config; '
                         'use --prepared-data and --check-env, not --task/--config/--resume/--prepare-data')
    legacy_root=getattr(args,'legacy_root',None)
    data=getattr(args,'prepared_data',None) or args.data
    if legacy_root is None or data is None:
        raise ValueError('native-v4 requires --legacy-root and --prepared-data for the original resource/data layout')
    project=Path(args.project).resolve(strict=True)
    prefix,python=conda_python(args.env_prefix or project/'envs'/args.model.lower())
    output=(args.output or project/'runs'/('native-v4-'+args.model.lower()+'-'+
             datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6])).absolute()
    if args.dry_run:
        helper=load_module('native_v4_path_binding',HERE/'materialize.py');helper.verified(HERE)
        bindings,resources,info=resource_bindings(args.model,legacy_root,selection(args.model,suite,variant)[0],data,args.resource)
        print(json.dumps(dict(model=args.model,suite=suite,variant=variant,python=str(python),output=str(output),
             data=str(data),episodes=info['total_episodes'],fps=info['fps'],resources=resources,
             optimizer_updates=steps,scheduler_steps=40000,training_started=False,
             real_hardware_connected=False,docker_used=False),indent=2));return
    command=[str(python),'-B',str(HERE/'run.py'),'--model',args.model,'--suite',suite,'--variant',variant,
             '--env-prefix',str(prefix),'--legacy-root',str(legacy_root),'--prepared-data',str(data),'--output',str(output),
             '--steps',str(steps),'--gpus',args.gpus or '0,1,2,3,4,5,6,7']
    if args.check_env:command.append('--check-only')
    if getattr(args,'bindings',None):command.extend(['--bindings',str(args.bindings)])
    for resource in args.resource:command.extend(['--resource',resource])
    result=subprocess.run(command)
    if result.returncode:
        raise ValueError('Native suite runner failed; inspect its output directory and the original trainer logs')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=MODELS,required=True);p.add_argument('--suite',choices=('dex','tac','real'),required=True)
    p.add_argument('--variant',choices=('fivefinger','gripper'),default='fivefinger')
    p.add_argument('--env-prefix',type=Path,required=True);p.add_argument('--legacy-root',type=Path,required=True)
    p.add_argument('--prepared-data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resource',action='append',default=[]);p.add_argument('--bindings',type=Path)
    p.add_argument('--steps',type=int,default=40000);p.add_argument('--check-only',action='store_true')
    p.add_argument('--reference-original',action='store_true',help='Original-host byte-exact source control, separate fresh output')
    p.add_argument('--gpus',default='0,1,2,3,4,5,6,7')
    a=p.parse_args()
    try:
        plan=execute(a.model,a.suite,a.variant,a.env_prefix,a.legacy_root,a.prepared_data,a.output,
                     a.steps,a.resource,a.bindings,a.check_only,a.gpus.split(','),a.reference_original)
    except (ValueError,OSError,KeyError,RuntimeError,subprocess.CalledProcessError) as error:
        p.exit(2,str(error)+'\n')
    print(json.dumps(dict(output=str(a.output),model=a.model,suite=a.suite,check_only=a.check_only,
                          real_hardware_connected=False),indent=2))


if __name__=='__main__':
    main()
