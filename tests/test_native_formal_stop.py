"""Bound actual native updates without shortening the configured scheduler."""
import ast
import importlib.util
from pathlib import Path
import tempfile
import json
import unittest

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'portable/conda_training/specialized/postdit'
spec=importlib.util.spec_from_file_location('formal_stop_control_test',HERE/'stop_control.py')
control=importlib.util.module_from_spec(spec);spec.loader.exec_module(control)


class NativeFormalStopTests(unittest.TestCase):
    def test_actual_archived_sources_only_change_three_psi_or_two_xr_control_tests(self):
        for model,path,kind,count in [('XR1','overlay/xr1/dex_entry.py','xr1',2),
                ('Psi0','overlay/psi/train_core.py','psi0',3)]:
            raw=(HERE/'source'/path).read_text();derived,audit=control.transform(raw,kind,2)
            self.assertEqual(len(audit['changes']),count)
            self.assertEqual(audit['configured_target_updates'],40000)
            self.assertFalse(audit['math_loader_rng_optimizer_scheduler_changed'])
            # The complete list of update, scheduler-creation, loader and RNG
            # call ASTs is byte-identical after normalization, including order.
            def calls(text):
                names={'step','zero_grad','backward','clip_grad_norm_','DataLoader','LambdaLR',
                    'set_seed','seed_everything','create_optimizer_and_scheduler','create_dataloaders'}
                return [ast.dump(n,include_attributes=False) for n in ast.walk(ast.parse(text))
                    if isinstance(n,ast.Call) and ((isinstance(n.func,ast.Attribute) and n.func.attr in names)
                    or (isinstance(n.func,ast.Name) and n.func.id in names))]
            self.assertEqual(calls(raw),calls(derived))
            compile(derived,path,'exec')
            with self.assertRaisesRegex(ValueError,'contexts changed'):control.transform(derived,kind,3)

    def test_xr_complete_updates_keep_original_target_and_native_final_saver(self):
        fixture="""def train(cfg, update, save_checkpoint):
 step=0
 while step<cfg['steps']:
  for batch in range(100):
   update(step,batch,cfg['steps'])
   step+=1
   if step==cfg['steps']:break
 save_checkpoint(step,cfg)
"""
        text,audit=control.transform(fixture,'xr1',2);ns={};exec(text,ns)
        trace=[];cfg={'steps':40000}
        ns['train'](cfg,lambda *a:trace.append(('update',*a)),lambda n,c:trace.append(('save',n,c['steps'])))
        self.assertEqual(trace,[('update',0,0,40000),('update',1,1,40000),('save',2,40000)])
        self.assertEqual(cfg['steps'],40000)

    def test_psi_native_completed_update_save_and_final_assert_use_actual_step(self):
        fixture="""def train(trainer,config,should_save_training_checkpoint):
 global_step=0
 for local_step in range(100):
  trainer.step(global_step)
  completed_step=global_step+1
  if should_save_training_checkpoint(completed_step,config.train.checkpointing_steps,trainer.max_training_steps):
   trainer.save_checkpoint(completed_step)
  global_step+=1
  if global_step>=trainer.max_training_steps:break
 if global_step!=trainer.max_training_steps:raise RuntimeError('unfinished')
 return global_step
"""
        from types import SimpleNamespace
        text,_=control.transform(fixture,'psi0',2);ns={};exec(text,ns);trace=[]
        trainer=SimpleNamespace(max_training_steps=40000,step=lambda n:trace.append(('update',n)),save_checkpoint=lambda n:trace.append(('save',n)))
        config=SimpleNamespace(train=SimpleNamespace(checkpointing_steps=5000))
        target=[]
        def native_trigger(step,interval,total):target.append(total);return step%interval==0 or step==total
        self.assertEqual(ns['train'](trainer,config,native_trigger),2)
        self.assertEqual(trace,[('update',0),('update',1),('save',2)])
        self.assertEqual(target,[40000,40000]);self.assertEqual(trainer.max_training_steps,40000)

    def test_private_materialization_leaves_source_bytes_and_normal_full_entry_unchanged(self):
        import shutil
        for model in ('XR1','Psi0'):
            with tempfile.TemporaryDirectory() as tmp:
                out=Path(tmp);shutil.copytree(HERE/'source',out/'source')
                raw={p.relative_to(out/'source'):p.read_bytes() for p in (out/'source').rglob('*.py')}
                receipt=control.apply(out/'source',model,2)
                self.assertEqual(receipt['original_formal_target_updates'],40000)
                changed={p.relative_to(out/'source') for p in (out/'source').rglob('*.py') if p.read_bytes()!=raw[p.relative_to(out/'source')]}
                self.assertEqual(changed,{Path(row['path']) for row in receipt['files']})
                for name,original in raw.items():self.assertEqual((HERE/'source'/name).read_bytes(),original)
        raw=(HERE/'source/overlay/psi/train_core.py').read_text()
        self.assertEqual(control.transform(raw,'psi0',None)[0],raw)
        for bad in (0,40001,True,2.5):
            with self.assertRaises(ValueError):control.validate(bad)

    def test_own_saved_prompt_cache_assets_keep_real_step_and_original_bytes(self):
        spec=importlib.util.spec_from_file_location('native_saved_assets_test',HERE/'checkpoint_assets.py')
        assets=importlib.util.module_from_spec(spec);spec.loader.exec_module(assets)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'run';out.mkdir();raw=root/'raw';raw.mkdir()
            cache=out/'clip.pt';cache.write_bytes(b'actual original cache serialization; never reencoded')
            (out/'stats.json').write_text('{"original":true}')
            for task in ('S01','S02','S03','S04'):
                meta=raw/task/'30hz/meta';meta.mkdir(parents=True)
                (meta/'tasks.jsonl').write_text(json.dumps({'task':'Original '+task+' punctuation.'})+'\n')
                (meta/'info.json').write_text(json.dumps({'features':{'observation.state':{'names':['native_input_joint']}}}))
            cfg=dict(model=dict(pooled_cache_path=str(cache),use_tactile=False,action_chunk_size=64,odim=72,action_dim=104),
                train=dict(max_training_steps=40000),data=dict(root_dir=str(raw),train_repo_ids=[t+'/30hz' for t in ('S01','S02','S03','S04')],transform=dict(repack={})))
            (out/'native-config.json').write_text(json.dumps(cfg))
            checkpoint=out/'train/checkpoints/ckpt_2';checkpoint.mkdir(parents=True)
            (checkpoint/'integrity.json').write_text('{"step":2}')
            profile=assets.export(out,'Psi0',checkpoint,suite='Dex',variant='fivefinger',actual_step=2)
            self.assertEqual(profile['actual_completed_updates'],2)
            self.assertEqual(profile['configured_target_updates'],40000)
            self.assertEqual((checkpoint/'clip.pt').read_bytes(),cache.read_bytes())
            prompts=json.loads((checkpoint/'training-prompts.json').read_text())['tasks']
            self.assertEqual(prompts['COFFEE']['prompt'],'Original S04 punctuation.')
            self.assertFalse(profile['cache_reencoded']);self.assertFalse(profile['evaluation_reload_validated'])
            with self.assertRaisesRegex(ValueError,'directory'):assets.export(out,'Psi0',checkpoint,suite='Dex',variant='fivefinger',actual_step=3)
            xr=dict(steps=40000,use_tactile=False,horizon=30,datasets=[str(raw/t/'30hz') for t in ('S01','S02','S03','S04')])
            (out/'native-config.json').write_text(json.dumps(xr));checkpoint=out/'train/checkpoint-2';checkpoint.mkdir()
            native_stats=b'{"state":{"mean":[0]},"action":{"mean":[1]}}'
            (checkpoint/'stats.json').write_bytes(native_stats)
            profile=assets.export(out,'XR1',checkpoint,suite='Dex',variant='fivefinger',actual_step=2)
            self.assertEqual((checkpoint/'stats.json').read_bytes(),native_stats)
            self.assertEqual(profile['inference_assets']['stats.json'],assets.sha(checkpoint/'stats.json'))


if __name__=='__main__':unittest.main()
