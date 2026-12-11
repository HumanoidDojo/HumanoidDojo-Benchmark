"""Build a separate formal v4 job; reference code and old runs stay untouched."""
from pathlib import Path
import hashlib
import json
import shutil

BASE = Path('/gaozt-test1/guoerxin/guobench')
REF = BASE / 'jobs/dex6_bench2dex_v4_20261205'
OLD = BASE / 'jobs/dex_real_fourmodels_16runs_20261204'
JOB = BASE / 'jobs/dex_bench2dex_v4_16runs_20261205'


def write(relative, text):
    p = JOB / relative
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def replace(relative, replacements):
    p = JOB / relative
    text = p.read_text()
    for before, after in replacements:
        if before not in text:
            raise ValueError('Patch anchor absent: ' + relative + ': ' + before[:100])
        text = text.replace(before, after)
    p.write_text(text)


def main():
    JOB.mkdir(exist_ok=True)
    assert not (JOB / 'build.json').exists(), 'Preserve the existing build'
    for name in ['common.py', 'inputs.py', 'prepare_data.py', 'prepare_model_assets.py',
                 'progress.py', 'video_cache.py', 'reuse_verified_cache.py']:
        shutil.copy2(OLD / name, JOB / name)
    for model in ['fastwam', 'xiaomi', 'groot', 'pi05']:
        (JOB / model).mkdir(exist_ok=True)
        shutil.copy2(OLD / model / 'train.py', JOB / model / 'train.py')
    shutil.copy2(OLD / 'xiaomi/data.py', JOB / 'xiaomi/data.py')
    for name in ['reference', 'source', 'validation', 'queue', 'logs', 'data', 'assets', 'cache']:
        (JOB / name).mkdir(exist_ok=True)
    code = {}
    for hand in ['five-finger', 'gripper']:
        for folder in ['common', 'pi05/overlay', 'xiaomi', 'groot', 'fastwam']:
            for p in (REF / hand / folder).rglob('*'):
                rel = p.relative_to(REF)
                if not p.is_file() or p.suffix not in ['.py', '.sh', '.yaml']:
                    continue
                if any(x in rel.parts for x in ['tmp', 'output', 'result', 'assets', '__pycache__']):
                    continue
                target = JOB / 'reference' / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target)
                code[str(rel)] = hashlib.sha256(p.read_bytes()).hexdigest()
    for name in ['README.txt', 'ARCHITECTURES.txt', 'REPORT.txt', 'completion.json',
                 'dataset_audit.json', 'dataset_provenance.json', 'nnx_fusion_parity.json', 'code_manifest.json']:
        shutil.copy2(REF / name, JOB / 'reference' / name)
    shutil.copytree(REF / 'training_plans', JOB / 'reference/training_plans')
    shutil.copytree(REF / 'five-finger/common', JOB / 'common', ignore=shutil.ignore_patterns('__pycache__'))
    replace('common.py', [
        ('"episodes":195', '"episodes":200'),
        ('"horizon":40', '"horizon":64'),
        ('"real_robot":{"category":"real","tactile":False,"episodes":160,"state":46,"action":78,"shape":None}',
         '"gripper_no_tactile":{"category":"gripper","tactile":False,"episodes":200,"state":46,"action":78,"shape":[2,1,3,11]}'),
        ('if group=="real_robot":value["fps"]=30', 'value["checkpoint_interval"]=5000\n    value["source_root"]=str(BASE/"dataset_v4_clear/dex")\n    value["architecture"]="Bench2Dex_post_DiT_residual"'),
    ])
    replace('prepare_data.py', [
        ('selected v3 episode', 'selected v4_clear episode'),
        ('SOURCE=BASE/"Dataset.v3"', 'SOURCE=BASE/"dataset_v4_clear/dex"'),
        ('"Input outside v3 "', '"Input outside explicitly selected v4_clear "'),
        ('SOURCE/"dex/five-finger"', 'SOURCE/"five-finger"'),
        ('roots=[SOURCE/"dex/gripper"/(str(fps)+"hz")]', 'roots=[SOURCE/"gripper"/t/(str(fps)+"hz") for t in ["H05","I01","O03","R06"]]'),
        ('SOURCE/"dex/gripper/30hz/meta/info.json"', 'SOURCE/"gripper/H05/30hz/meta/info.json"'),
        ('"gripper":195', '"gripper":200'),
        ('[("five-finger",30),("five-finger",50),("gripper",30),("gripper",50),("real",30)]', '[("five-finger",30),("five-finger",50),("gripper",30),("gripper",50)]'),
    ])
    replace('prepare_model_assets.py', [
        ('["five-finger_30hz","gripper_30hz","real_30hz"]', '["five-finger_30hz","gripper_30hz"]'),
    ])
    # Formal all-episode dataset, verified post-DiT model implementation.
    old_adapter = (OLD / 'fastwam/tactile_extension.py').read_text()
    new_adapter = (REF / 'five-finger/fastwam/tactile_extension.py').read_text()
    text = old_adapter.split('class TactileFastWAM')[0]
    text += '\nfrom bench2dex_fusion import Bench2DexPostFusion\n\n'
    text += new_adapter[new_adapter.index('class TactileFastWAM'):]
    write('fastwam/tactile_extension.py', text)
    replace('fastwam/train.py', [
        ('"save_every=40000","+save_training_state=false"', '"save_every=5000","+save_training_state=true"'),
        ('"resume=null"', '"resume="+str(getattr(config,"resume_path",None) or "null")'),
        ('p.add_argument("--text-only",action="store_true");a=p.parse_args()', 'p.add_argument("--text-only",action="store_true");p.add_argument("--resume");p.add_argument("--checkpoint-every",type=int,default=5000);a=p.parse_args()\n    config.resume_path=a.resume'),
        ('spec=specification("FastWAM",a.group);cfg=config(spec,a.output)', 'spec=specification("FastWAM",a.group);cfg=config(spec,a.output)\n    cfg.save_every=a.checkpoint_every'),
        ('if self.global_step!=a.steps or getattr(self,"exported",False):return {"weights_path":None,"state_path":None}\n            self.exported=True;return super().save_checkpoint()',
         'if self.global_step in getattr(self,"saved_steps",set()):return {"weights_path":None,"state_path":None}\n            if not hasattr(self,"saved_steps"):self.saved_steps=set()\n            self.saved_steps.add(self.global_step)\n            result=super().save_checkpoint()\n            if self.accelerator.is_main_process:\n                from checkpoint_support import publish_checkpoint\n                publish_checkpoint(Path(result["state_path"]),self.global_step,spec)\n            self.accelerator.wait_for_everyone()\n            return result'),
    ])
    # Hand-specific verified Xiaomi adapter and stateful native ZeRO recovery.
    replace('xiaomi/train.py', [
        ('import tactile_extension', 'sys.path.insert(0,str(JOB/"reference"/("gripper" if os.environ["DEX_GROUP"].startswith("gripper") else "five-finger")/"xiaomi"))\nimport tactile_extension'),
        ('assert all(k.startswith("model.tactile_encoder.") for k in result.missing_keys)', 'assert all(k.startswith(("model.tactile_encoder.","model.tactile_fusion.")) for k in result.missing_keys)'),
        ('    if spec["tactile"]:cfg.model.params.model.tactile_shape=spec["shape"]\n', ''),
        ('assert changes["shared_cnn.0.weight"]>0 and max(gradients)>0', 'assert max(changes.values())>0 and max(gradients)>0'),
    ])
    shutil.copy2(REF / 'five-finger/groot/tactile_extension.py', JOB / 'groot/tactile_extension.py')
    replace('groot/train.py', [
        ('m.tune_llm=True;m.tune_visual=True', 'm.tune_llm=False;m.tune_visual=False'),
        ('m.action_horizon=40', 'm.action_horizon=64'),
        ('delta_indices=list(range(40))', 'delta_indices=list(range(64))'),
        ('"scope":"full_model","horizon":40', '"scope":"frozen_visual_llm_train_action_encoder_fusion","horizon":64'),
        ('assert any(p.requires_grad for p in model.backbone.parameters())', 'assert not any(p.requires_grad for p in model.backbone.parameters())'),
        ('p.add_argument("--steps",type=int,required=True);a=p.parse_args()', 'p.add_argument("--steps",type=int,required=True);p.add_argument("--resume");p.add_argument("--checkpoint-every",type=int,default=5000);a=p.parse_args()'),
        ('save_strategy="no"', 'save_strategy="steps",save_steps=a.checkpoint_every,save_total_limit=None,save_only_model=False'),
        ('    trainer.train()', '    trainer.train(resume_from_checkpoint=a.resume)'),
        ('tail=39', 'tail=63'),
        ('        def on_train_end(self,args,state,control,**kw):',
         '        def on_save(self,args,state,control,**kw):\n            torch.distributed.barrier()\n            if state.is_world_process_zero:\n                from checkpoint_support import publish_checkpoint\n                publish_checkpoint(a.output/("checkpoint-%d"%state.global_step),state.global_step,spec)\n            torch.distributed.barrier()\n        def on_train_end(self,args,state,control,**kw):'),
    ])
    replace('pi05/train.py', [
        ('Path(model_lib.__file__).is_relative_to(JOB/"pi05/overlay")', 'Path(model_lib.__file__).is_relative_to(JOB/"reference"/spec["category"]/"pi05/overlay")'),
        ('k.startswith("tactile_encoder/") or k.startswith("action_in_proj/")', 'k.startswith("tactile_encoder/") or k.startswith("tactile_fusion/") or k.startswith("action_in_proj/")'),
        ('p.add_argument("--steps",type=int,required=True);a=p.parse_args()', 'p.add_argument("--steps",type=int,required=True);p.add_argument("--resume");p.add_argument("--checkpoint-every",type=int,default=5000);a=p.parse_args()'),
        ('name="dex_real16_"+a.group', 'name="dex_bench2dex_v4_"+a.group'),
    ])
    matrix = []
    sys_path = __import__('sys').path
    sys_path.insert(0, str(JOB))
    import common
    for model in ['FastWAM', 'XiaomiXR1', 'pi05', 'GR00T']:
        for group in common.GROUPS:
            spec = common.specification(model, group)
            task = 'q-v4-' + hashlib.sha256((model+':'+group).encode()).hexdigest()[:12]
            matrix.append(dict(id=task,run_id=task+'-r01',status='preparing',global_step=0,**spec))
    write('queue/state.json',json.dumps(dict(schema_version=1,paused=True,jobs=matrix),indent=2)+'\n')
    write('source/reference_code.json',json.dumps(code,indent=2)+'\n')
    write('source/data_authorization.json',json.dumps(dict(
        source_root=str(BASE/'dataset_v4_clear/dex'),
        reason='User explicitly selected the v4 Bench2Dex rerun in this side conversation, superseding the project v3 default for these new 16 runs only.',
        xiaomi_global_batch=64,other_global_batch=128,optimizer_steps=40000,checkpoint_interval=5000,
        original_runs_and_weights_preserved=True),indent=2)+'\n')
    for p in JOB.rglob('*.py'):
        compile(p.read_text(),str(p),'exec')
    write('build.json',json.dumps(dict(passed=True,reference=str(REF),old_training_code=str(OLD),experiments=16),indent=2)+'\n')
    print('NEW_FORMAL_JOB_BUILT',JOB,flush=True)


if __name__ == '__main__':
    main()
