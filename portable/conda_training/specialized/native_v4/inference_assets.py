"""Preserve native inference metadata/cache beside a completed training run."""
import hashlib
import json
from pathlib import Path
import shutil

PROMPT="A video recorded from a robot's point of view executing the following instruction: {task}"


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export(plan):
    if plan['model'] not in ('FastWAM','pi05','GR00T','XiaomiXR1') or plan['suite']=='real':return None
    native=Path(plan['native_output']);result=json.loads((native/'result.json').read_text());spec=plan['specification']
    step=result['step']
    if not result['passed'] or type(step) is not int or not 0<step<=spec['steps'] or spec['steps']!=40000:
        raise ValueError('Successful native actual-step and40000 target receipts are required')
    output=native/'inference_assets'
    if output.exists():raise ValueError('Never replace an existing inference asset export')
    output.mkdir();files={}
    def copy(source,name):
        target=output/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target);files[name]=sha(target)
    view=Path(spec['view'])
    for name in ('info.json','tasks.jsonl','modality.json','tactile_contract.json'):
        path=view/'meta'/name
        if path.is_file():copy(path,'input_meta/'+name)
    tasks=[json.loads(line) for line in (view/'meta/tasks.jsonl').read_text().splitlines() if line.strip()]
    if len(tasks)!=4 or sorted(row['task_index'] for row in tasks)!=list(range(4)):raise ValueError('Four native saved task indices are required')
    episodes=json.loads((view/'episodes.json').read_text());by_index={row['task_index']:row['task'] for row in tasks};bindings={}
    for episode in episodes:
        public=Path(episode['source_dataset']).parent.name;index=episode['task_index']
        if episode['tasks']!=[by_index[index]]:raise ValueError('Prepared episode prompt differs from saved numeric task index')
        row=dict(public_task=public,task_index=index,prompt=by_index[index])
        if public in bindings and bindings[public]!=row:raise ValueError('Prepared source public task/index/prompt binding is inconsistent')
        bindings[public]=row
    if len(bindings)!=4 or {row['task_index'] for row in bindings.values()}!=set(by_index):raise ValueError('Four original task bindings are required')
    binding_file=output/'task-bindings.json';binding_file.write_text(json.dumps(dict(
        schema='native-prepared-task-binding-v1',tasks=bindings,numeric_indices_preserved=True,
        public_indices_renumbered=False,prepared_episodes_sha256=sha(view/'episodes.json')),indent=2)+'\n')
    files[binding_file.name]=sha(binding_file)
    raw_info=Path(episodes[0]['source_dataset'])/'meta/info.json'
    if raw_info.is_file():copy(raw_info,'input_meta/raw-info.json')
    if plan['model']=='FastWAM':
        copy(native/'dataset_stats.json','dataset_stats.json');copy(native/'effective_config.yaml','effective_config.yaml')
        for row in tasks:
            name=hashlib.sha256(PROMPT.format(task=row['task']).encode()).hexdigest()+'.t5_len128.wan22ti2v5b.pt'
            copy(Path(plan['resources']['text_cache'])/name,'text/'+name)
    elif plan['model']=='pi05':
        copy(native/'effective_config.txt','effective_config.txt');copy(plan['resources']['tokenizer'],'paligemma_tokenizer.model')
    manifest=dict(schema='humanoiddojo-native-v4-inference-assets-v1',model=plan['model'],
        spec=spec,actual_completed_updates=step,configured_target_updates=40000,files=files,
        metadata_and_cache_original_bytes=True,cache_reencoded=False,weights_modified=False,
        original_training_source_modified=False,evaluation_reload_validated=False)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def admit(run,model):
    run=Path(run).resolve(strict=True);plan=json.loads((run/'launch-plan.json').read_text());native=Path(plan['native_output']).resolve(strict=True)
    if native!=run/'native' or plan['model']!=model:raise ValueError('Select this model native run directory')
    result=json.loads((native/'result.json').read_text());spec=json.loads((run/'specification.json').read_text())
    assets=native/'inference_assets';manifest=json.loads((assets/'manifest.json').read_text())
    if manifest['model']!=model or manifest['spec']!=spec or manifest['actual_completed_updates']!=result['step'] or not result['passed']:
        raise ValueError('Actual native result/spec/inference-asset identities differ')
    if (spec['state'],spec['action'],spec['group']) not in ((72,104,'fivefinger_no_tactile'),(72,104,'fivefinger_tactile'),(46,78,'gripper_tactile')):
        raise ValueError('This native adapter admits Dex/Wuji or Tac/Wuji/gripper only')
    if spec['steps']!=40000 or type(result['step']) is not int or not 0<result['step']<=40000:raise ValueError('Native actual-step identity differs')
    for name,expected in manifest['files'].items():
        path=assets/name
        if not path.resolve().is_relative_to(assets.resolve()) or sha(path)!=expected:raise ValueError('Native saved inference asset differs: '+name)
    return run,native,spec,result,assets,manifest
