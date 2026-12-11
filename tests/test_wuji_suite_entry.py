"""CPU protocol/unit checks; these fixtures are never VLA acceptance evidence."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'runtime/suites/dex_tac'
sys.path.insert(0,str(FOLDER))
spec=importlib.util.spec_from_file_location('_wuji_suite_entry_test',FOLDER/'evaluate.py')
entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)


class WujiEntryTests(unittest.TestCase):
    def test_explicit_profiles_and_no_main78_fallback(self):
        self.assertEqual(entry.contract('XR1-wuji','dex','S01')['action_dim'],104)
        self.assertEqual(entry.contract('Psi0-wuji','tac','S04')['state_dim'],72)
        for values in [('GR00T','dex','S01'),('FastWAM-wuji-noTac','tac','S01'),('pi05-wuji-tac','tac','S01')]:
            with self.assertRaises(ValueError):entry.contract(*values)
        with self.assertRaises(ValueError):entry.contract('XR1-wuji','dex','S01',2)

    def test_distinct_initial_banks_are_explicit(self):
        path='scenes/S04/initial-00.npz'
        legacy=entry.initial_pins('fixed-delivery')[path]['sha256']
        english=entry.initial_pins('english-assets')[path]['sha256']
        self.assertEqual(legacy,'1603be8b374cf762c578ab98e8bef588d83295580752298dbc6f3440567b1f67')
        self.assertEqual(english,'ab9353e35d1ad181ff377762ab13e1769ceb6c14a3305a7ec2ea3853ec1041eb')
        self.assertNotEqual(legacy,english)
        with self.assertRaises(ValueError):entry.initial_pins('auto')

    def test_json_semantics_preserve_numeric_types(self):
        from audit_initial_banks import typed_json
        self.assertNotEqual(typed_json({'v':True}),typed_json({'v':1}))
        self.assertNotEqual(typed_json({'v':1}),typed_json({'v':1.}))
        self.assertNotEqual(typed_json({'v':0.}),typed_json({'v':-0.}))
        self.assertEqual(typed_json({'b':[1.,False],'a':None}),typed_json({'a':None,'b':[1.,False]}))

    def test_short_xr1_checkpoint_is_not_relabeled(self):
        from policy_worker import checkpoint_identity
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'progress.json').write_text('{"global_step": 2, "target_steps": 40000}')
            with self.assertRaisesRegex(ValueError,'actual step40000'):
                checkpoint_identity(dict(model='XR1'),root,root)

    def test_nested_original_tokenizer_uses_existing_parent_alias(self):
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'source';leaf=source/'model/assets/paligemma_tokenizer.model'
            leaf.parent.mkdir(parents=True);leaf.write_bytes(b'original tokenizer resource fixture')
            output=Path(directory)/'private'
            audit=dict(top_level_resources_present=True,profile=dict(source_resources=[
                dict(path='model'),dict(path='model/assets/paligemma_tokenizer.model')]))
            with patch.object(entry.native_policy,'inspect',return_value=audit):
                entry.prepare_policy_resources('pi05-gripper-tac',source,output)
            self.assertTrue((output/'model').is_symlink())
            self.assertEqual((output/'model/assets/paligemma_tokenizer.model').resolve(),leaf.resolve())
            self.assertEqual(leaf.read_bytes(),b'original tokenizer resource fixture')

    def test_xr_original_oden_is_retained_when_missing_prompts_are_bound(self):
        original=json.loads((FOLDER/'policy_reference/XR1-wuji/tasks.json').read_text())
        full=json.loads((ROOT/'portable/conda_training/specialized/postdit/inference_source/evidence/xr1-original-fourtask-tasks.json').read_text())
        merged,receipt=entry.native_policy.task_binding('XR1-wuji',original)
        self.assertEqual(merged['ODEN'],original['ODEN'])
        self.assertNotEqual(full['ODEN'],original['ODEN'])
        for alias in ('S02','S03','COFFEE'):
            self.assertEqual(merged[alias],dict(prompt=full[alias]['prompt']))
        self.assertEqual(receipt['added_prompt_aliases'],['S02','S03','COFFEE'])
        self.assertFalse(receipt['scenes_initial_states_or_model_hashes_replaced'])

    def test_pi_fourtask_prompt_shim_leaves_original_s04_profile_restricted(self):
        from policy_worker import saved_pi_task_prompt
        expected=entry.read(ROOT/'extensions/scoring/scene-tasks.json')['tasks']
        with tempfile.TemporaryDirectory() as directory:
            resources=Path(directory);path=resources/'model/input_meta/tasks.jsonl';path.parent.mkdir(parents=True)
            path.write_text(''.join(json.dumps(dict(task=row['prompt']))+'\n' for row in expected))
            for tactile,suite in [(False,'dex'),(True,'tac')]:
                suffix='tac' if tactile else 'noTac'
                for i,task in enumerate(('S01','S02','S03','S04')):
                    spec=entry.contract('pi05-wuji-fourtask-'+suffix,suite,task)
                    prompt,receipt=saved_pi_task_prompt(resources,spec)
                    self.assertEqual(prompt,expected[i]['prompt']);self.assertFalse(receipt['original_fourtask_runtime_equivalence'])
                    self.assertEqual(spec['original_profile'],'pi05-wuji-'+suffix)
                with self.assertRaises(ValueError):entry.contract('pi05-wuji-'+suffix,suite,'S01')
            path.write_text(path.read_text().replace(expected[0]['prompt'],'unrecognized model prompt'))
            with self.assertRaisesRegex(ValueError,'prompt order'):saved_pi_task_prompt(resources,spec)

    def test_psi979_profile_uses_distinct_pinned_postdit_source(self):
        spec=entry.contract('Psi0-wuji-postdit','tac','S04')
        self.assertEqual((spec['horizon'],spec['policy_hz'],spec['replan_frames'],spec['mode']),(64,30,25,'rtc'))
        self.assertTrue(spec['postdit']);self.assertEqual(spec['actual_checkpoint_step'],40000)
        for suite,step in [('dex',40000),('tac',50)]:
            with self.assertRaises(ValueError):entry.contract('Psi0-wuji-postdit',suite,'S04',step)
        helper=entry.module('_prepare_psi979_fixture',entry.native_policy.INFERENCE_SOURCE/'prepare.py')
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);processor=base/'processor';processor.mkdir()
            for name in ('config.json','tokenizer_config.json'):(processor/name).write_text('{}')
            helper.prepare('Psi0',processor,base/'postdit',variant='postdit')
            entry.prepare_policy_resources('Psi0-wuji-postdit',base/'postdit',base/'private')
            audit=entry.native_policy.inspect_postdit(base/'private')
            self.assertEqual(audit['original_core_sha256'],'70eb19b38e3c530c81cbb8ac502a7f1de3ea9b4ac4bf13fd846c4b557473ff8a')
            self.assertEqual(audit['source_files_verified'],audit['base_inventory_files_verified']+1)
            self.assertTrue(audit['additional_original_fusion_file_verified'])
            self.assertFalse(audit['gpu_used']);self.assertFalse(audit['neural_weights_loaded'])
            helper.prepare('Psi0',processor,base/'legacy')
            with self.assertRaisesRegex(ValueError,'distinct original postdit'):entry.native_policy.inspect_postdit(base/'legacy')

    def test_fixed_scene_source_and_safe_archive_paths(self):
        spec=importlib.util.spec_from_file_location('_wuji_prepare_scene_test',ROOT/'tools/prepare_wuji_scenes.py')
        tool=importlib.util.module_from_spec(spec);spec.loader.exec_module(tool)
        self.assertEqual(tool.source('fixed-delivery')['sha256'],'d6d488a8312d5b9939e53696b7914d158b6800fd5d3ea48ad6902cac4f069c85')
        self.assertNotEqual(tool.source('fixed-delivery')['sha256'],tool.source('english-assets')['sha256'])
        for name in ['/file','../file','a/../file','a//file','./file','a\\file']:
            with self.assertRaises(ValueError):tool.safe_name(name)
        self.assertEqual(str(tool.safe_name('bundle/scenes/S04/model.mjb')),'bundle/scenes/S04/model.mjb')
        with self.assertRaises(ValueError):tool.new_output(ROOT/'runs/new-wuji-assets')

    def test_native_gr00t_step_and_execution_are_explicit(self):
        profile='GR00T-native-v4-wuji'
        for step,execution in [(None,'h64-queue-hold-50hz'),(50,None),(True,'h64-queue-hold-50hz')]:
            with self.assertRaises(ValueError):entry.contract(profile,'tac','S04',step,execution)
        c=entry.contract(profile,'tac','S04',50,'h64-queue-hold-50hz')
        self.assertEqual(c['actual_checkpoint_step'],50);self.assertEqual(c['horizon'],64)
        self.assertEqual(c['mode'],'queue_hold');self.assertTrue(c['tactile'])
        self.assertIn('no_legacy_tac_equivalence',c['schedule_scope'])
        with self.assertRaises(ValueError):entry.contract('XR1-wuji','tac','S04',50)

    def test_own_native_profiles_preserve_actual2_and_original_scheduling(self):
        for model,horizon,rate,mode in [('XR1',30,50,'async_replan'),('Psi0',64,30,'rtc')]:
            for suite in ('dex','tac'):
                spec=entry.contract(model+'-trained-wuji',suite,'S02',2)
                self.assertEqual((spec['actual_checkpoint_step'],spec['horizon'],spec['policy_hz'],spec['mode']),(2,horizon,rate,mode))
                self.assertEqual(spec['tactile'],suite=='tac')
                with self.assertRaises(ValueError):entry.contract(model+'-trained-wuji',suite,'S02')
        spec=entry.contract('XR1-trained-wuji','dex','S01',2)
        helper=entry.module('_selftrained_admission_boundary_test',FOLDER/'self_trained.py')
        with self.assertRaisesRegex(ValueError,'evidence is missing'):
            helper.validate_external(dict(schema='humanoiddojo-selftrained-wuji-admission-v1',profile='XR1-trained-wuji',model='XR1',suite='dex',actual_training_step=2,
                state_dim=72,action_dim=104,horizon=30,policy_hz=50,tactile=False,ml_packages_imported=False,gpu_used=False,implementation_sha256=entry.sha(FOLDER/'policy_reference/XR1-wuji/policy.py'),files=[]),spec)

    def test_new_native_queue_uses_all64_physical_rows(self):
        try:import numpy as np
        except ImportError:self.skipTest('numpy required')
        q=entry.NativeCompleteQueue();actions=np.arange(64*104,dtype=np.float32).reshape(64,104)
        q.accept(actions,1,0,0)
        with self.assertRaises(RuntimeError):q.accept(actions,2,0,0)
        for i in range(64):
            value,row,held=q.pop_or_hold();self.assertEqual(row,i);self.assertFalse(held);self.assertTrue(np.array_equal(value,actions[i]))
        value,row,held=q.pop_or_hold();self.assertTrue(held);self.assertEqual(row,63);self.assertTrue(np.array_equal(value,actions[-1]))
        with self.assertRaises(ValueError):q.accept(actions,1,65,65)

    def test_native_xiaomi_keeps_actual_step_and_all30_rows_at30hz(self):
        try:import numpy as np
        except ImportError:self.skipTest('numpy required')
        profile='XiaomiXR1-native-v4-wuji-noTac'
        c=entry.contract(profile,'dex','S04',2,'h30-native30hz-queue-hold50hz')
        self.assertEqual((c['horizon'],c['policy_hz'],c['actual_checkpoint_step']),(30,30,2))
        for suite,step,execution in [('tac',2,'h30-native30hz-queue-hold50hz'),('dex',None,'h30-native30hz-queue-hold50hz'),('dex',2,'h64-queue-hold-50hz')]:
            with self.assertRaises(ValueError):entry.contract(profile,suite,'S04',step,execution)
        q=entry.Native30HzQueue();values=np.arange(30*104,dtype=np.float32).reshape(30,104)
        q.accept(values,0,0,0);rows=[]
        with self.assertRaises(RuntimeError):q.accept(values,1,0,0)
        for tick in range(50):
            actual,row,held=q.pop_or_hold();rows.append(row)
            self.assertEqual(row,tick*30//50);self.assertFalse(held)
            self.assertEqual(actual.tobytes(),values[row].tobytes())
        self.assertEqual(set(rows),set(range(30)));self.assertEqual(rows[-1],29)
        actual,row,held=q.pop_or_hold();self.assertTrue(held);self.assertEqual(row,29)
        self.assertEqual(actual.tobytes(),values[-1].tobytes())
        with self.assertRaises(ValueError):q.accept(values,0,50,50)
        with self.assertRaises(ValueError):q.accept(values,1,52,51)
        q.accept(values,1,50,50)

    def test_native_safetensors_header_checks_real_ranges(self):
        import struct
        from native_groot import header
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'part.safetensors'
            encoded=json.dumps({'weights':dict(dtype='BF16',shape=[2],data_offsets=[0,4])}).encode()
            path.write_bytes(struct.pack('<Q',len(encoded))+encoded+b'\x00'*4)
            self.assertEqual(header(path)['weights']['shape'],[2])
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):header(path)

    def test_native_saved_layout_rejects_joint_reordering(self):
        from native_groot import STATES,ACTIONS,saved_contract
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);spec=dict(model='GR00T',state=72,action=104,horizon=64,fps=50,category='five-finger',tactile=True,shape=[2,1,24,32])
            modality={kind:{key:dict(start=a,end=b) for key,(a,b) in table.items()} for kind,table in [('state',STATES),('action',ACTIONS)]}
            mc=dict(state=dict(modality_keys=list(STATES),delta_indices=[0]),action=dict(modality_keys=list(ACTIONS),delta_indices=list(range(64)),action_configs=[dict(rep='ABSOLUTE',type='NON_EEF',format='DEFAULT')]*3),video=dict(modality_keys=['ego_view'],delta_indices=[0]))
            processor=dict(max_state_dim=132,max_action_dim=132,max_action_horizon=64,use_percentiles=True,modality_configs=dict(new_embodiment=mc))
            stats={kind:{key:dict(q01=[0.]*(b-a),q99=[1.]*(b-a)) for key,(a,b) in table.items()} for kind,table in [('state',STATES),('action',ACTIONS)]}
            for name,value in [('adapter_config.json',spec),('config.json',dict(action_horizon=64,max_state_dim=132,max_action_dim=132,num_inference_timesteps=4)),('processor_config.json',dict(processor_kwargs=processor)),('statistics.json',dict(new_embodiment=stats))]:entry.write(root/name,value)
            _,receipt=saved_contract(root,50,'tac',modality);self.assertEqual(receipt['flow_steps'],4)
            modality['action']['left_hand_joints']['start']=84
            with self.assertRaisesRegex(ValueError,'slice'):saved_contract(root,50,'tac',modality)

    def test_original_complete_queues_consume_and_hold(self):
        try:import numpy as np
        except ImportError:self.skipTest('numpy required for original queue code')
        for model,horizon in [('FastWAM',32),('pi05',16)]:
            queue=entry.checked_scheduling(model,'action_queue.py').CompleteActionQueue()
            actions=np.arange(horizon*104,dtype=np.float32).reshape(horizon,104)
            queue.accept(actions,0,0,0)
            with self.assertRaises(RuntimeError):queue.accept(actions,1,0,0)
            for index in range(horizon):
                action,row,held=queue.pop_or_hold();self.assertEqual(row,index);self.assertFalse(held)
                self.assertTrue(np.array_equal(action,actions[index]))
            action,row,held=queue.pop_or_hold();self.assertTrue(held);self.assertTrue(np.array_equal(action,actions[-1]))
            with self.assertRaises(ValueError):queue.accept(actions,0,1,2)
            queue.accept(actions,1,horizon,horizon+3)

    def test_hook_observes_each_step_and_restores_original(self):
        data=SimpleNamespace(time=0.);env=SimpleNamespace(data=data);events=[]
        def physical(env,adapter,command):events.append('physics');env.data.time+=.001
        runtime=SimpleNamespace(physics_step=physical)
        scorer=SimpleNamespace(finished=False,capture_step=lambda:events.append('observe'))
        recorder=SimpleNamespace(capture=lambda **kwargs:events.append(('record',kwargs['scored_step'])))
        with entry.ObservedControl(runtime,env,None,scorer,recorder) as observed:
            runtime.physics_step(env,None,None);runtime.physics_step(env,None,None)
            self.assertEqual(observed.steps,2)
        self.assertIs(runtime.physics_step,physical)
        self.assertEqual(events,['physics','observe',('record',1),'physics','observe',('record',2)])
        self.assertEqual(data.time,.002)

    def test_hook_records_step_even_if_original_guard_raises(self):
        env=SimpleNamespace(data=SimpleNamespace(time=0.));calls=[]
        def physical(env,*args):env.data.time+=.001;raise RuntimeError('original guard')
        runtime=SimpleNamespace(physics_step=physical)
        scorer=SimpleNamespace(finished=False,capture_step=lambda:calls.append('observe'))
        recorder=SimpleNamespace(capture=lambda **kwargs:calls.append(kwargs['scored_step']))
        with self.assertRaisesRegex(RuntimeError,'original guard'):
            with entry.ObservedControl(runtime,env,None,scorer,recorder):runtime.physics_step(env,None,None)
        self.assertIs(runtime.physics_step,physical);self.assertEqual(calls,['observe',1])

    def test_process_group_cleanup(self):
        process=subprocess.Popen([sys.executable,'-I','-B','-c','import time; time.sleep(30)'],start_new_session=True)
        entry.terminate(process);self.assertIsNotNone(process.poll())

    def test_standalone_cli_profiles(self):
        result=subprocess.run([sys.executable,'-I','-B',str(ROOT/'tools/evaluate_suite.py'),'profiles'],capture_output=True,text=True,check=True)
        report=json.loads(result.stdout);self.assertFalse(report['formal_suite_accepted'])
        self.assertEqual(report['profiles']['FastWAM-wuji-tac']['horizon'],32)

    def test_empty_archive_cannot_pass(self):
        frozen=entry.read(entry.SCORING/'scene-tasks.json')['tasks'][0];case=frozen['cases'][0]
        identity=dict(task_id=frozen['id'],trial=0,seed=case['seed'],source_model_sha256=frozen['model_sha256'],initial_sha256=case['initial_sha256'])
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);archive=root/'archive';archive.mkdir();(archive/'trajectory').mkdir()
            m=dict(binding_protocol=entry.PROTOCOL,schema='guobench-lossless-physics-v1',complete=True,case=identity,
                   identity=dict(protocol=entry.PROTOCOL,case=identity,max_control_steps=9000),physics_frames=0,frames=1)
            entry.write(archive/'trajectory/manifest.json',m);entry.write(archive/'stage-score.json',{});(archive/'execution.jsonl').write_text('')
            row=dict(protocol=entry.PROTOCOL,error=None,case=identity,max_control_steps=9000,physics_steps=0,
                     trajectory_manifest_sha256=entry.sha(archive/'trajectory/manifest.json'),stage_score_sha256=entry.sha(archive/'stage-score.json'),execution_sha256=entry.sha(archive/'execution.jsonl'))
            entry.write(archive/'rollout.json',row)
            with patch.object(entry,'checked_environment',return_value={}):
                with self.assertRaisesRegex(ValueError,'Empty/missing'):entry.replay(archive,root/'out',root/'none')


if __name__=='__main__':unittest.main()
