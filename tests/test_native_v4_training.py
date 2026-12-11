"""Conda suite startup boundaries; no model or hardware execution."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('native_v4_runner',ROOT/'portable/conda_training/specialized/native_v4/run.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)


class NativeSuiteStartupTests(unittest.TestCase):
    def test_beijing_xr1_alias_selects_original_real46_and_never_wuji(self):
        self.assertEqual(runner.selection('XR1','Real'),('real_job','real_robot'))
        for suite in ('Dex','Tac'):
            with self.assertRaisesRegex(ValueError,'Real46 only'):runner.selection('XR1',suite)
        helper=runner.load_module('native_xr1_selected_original_sources',runner.HERE/'materialize.py')
        self.assertTrue(helper.selected('source/real_job/xr1/native/h01_training.py','XR1','real'))
        self.assertTrue(helper.selected('source/real_job/xr1/native/h01_data.py','XR1','real'))
        self.assertFalse(helper.selected('source/dex_job/groot/train.py','XR1','real'))

    def test_original_xr1_shared_source_preserves_physical_relative_tokenizer_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'out';output.mkdir();project=output/'source/project'
            tokenizer=Path(tmp)/'tokenizer';tokenizer.mkdir();(tokenizer/'tokenizer_config.json').write_text('{}')
            directory=project/'models/XR-1/pretrained';directory.mkdir(parents=True)
            (directory/'paligemma-3b-pt-224').symlink_to(tokenizer,target_is_directory=True)
            receipt=runner.xr1_original_shared_source(output,project)
            selected=Path(receipt['shared_source'])
            self.assertFalse(selected.is_symlink());self.assertEqual(selected.resolve(),selected)
            self.assertTrue((selected/'../pretrained/paligemma-3b-pt-224/tokenizer_config.json').is_file())
            self.assertTrue(receipt['original_relative_tokenizer_cwd_preserved'])
            self.assertTrue(receipt['tokenizer_path_overlay_not_used'])
            self.assertGreater(receipt['source_files_exact'],100)
            relative='lerobot/common/policies/xr1/modeling_xr1_stage2.py'
            self.assertEqual((selected/relative).read_bytes(),(ROOT/'benchmark/sources/models/XR-1/source'/relative).read_bytes())

    @unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('safetensors'), 'Requires CPU torch and safetensors')
    def test_complete_sharded_reload_retains_saved_dtype_and_rejects_missing_keys(self):
        import torch
        from safetensors.torch import save_file
        spec=importlib.util.spec_from_file_location('strict_groot_reload',ROOT/'portable/conda_training/tests/verify_groot_native_checkpoint.py')
        verifier=importlib.util.module_from_spec(spec);spec.loader.exec_module(verifier)
        model=torch.nn.Linear(2,3)
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            save_file({'weight':torch.ones((3,2),dtype=torch.bfloat16)},directory/'part1.safetensors')
            save_file({'bias':torch.zeros((3,),dtype=torch.float32)},directory/'part2.safetensors')
            index=directory/'model.safetensors.index.json'
            index.write_text(json.dumps({'weight_map':{'weight':'part1.safetensors','bias':'part2.safetensors'}}))
            result=verifier.strict_sharded_load(model,directory)
            self.assertTrue(result['all_expected_keys_loaded'])
            self.assertEqual(model.weight.dtype,torch.bfloat16)
            self.assertEqual(model.bias.dtype,torch.float32)
            index.write_text(json.dumps({'weight_map':{'weight':'part1.safetensors'}}))
            with self.assertRaisesRegex(ValueError,'Complete checkpoint keys differ'):
                verifier.strict_sharded_load(model,directory)

    def test_unimplemented_raw_checksum_mode_is_not_silently_accepted(self):
        args=SimpleNamespace(suite='Dex',model='GR00T',variant=None,tactile=None,steps=2,data_verification='manifest')
        with self.assertRaisesRegex(ValueError,'Explicitly use --data-verification structure'):
            runner.launch(args)

    def test_zero_updates_never_turn_into_a_formal_run(self):
        for steps in (0,-1,True,40001):
            args=SimpleNamespace(suite='Dex',model='GR00T',variant=None,tactile=None,steps=steps)
            with self.assertRaisesRegex(ValueError,'1..40000'):
                runner.launch(args)

    def test_main_entry_rejects_native_variant_instead_of_ignoring_it(self):
        result=subprocess.run([sys.executable,'-B',str(ROOT/'tools/train.py'),'XR1','--variant','gripper','--dry-run'],capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0)
        self.assertIn('require --specialized native-v4',result.stderr)

    def test_logical_suites_do_not_silently_change_tactile_or_hand_layout(self):
        self.assertEqual(runner.selection('GR00T','Dex'),('dex_job','fivefinger_no_tactile'))
        self.assertEqual(runner.selection('pi05','Tac','gripper'),('dex_job','gripper_tactile'))
        self.assertEqual(runner.selection('GR00T','Real'),('real_groot_job','real_robot'))
        self.assertEqual(runner.selection('XiaomiXR1','Real'),('real_job','real_robot'))
        for args in [('GR00T','Dex','gripper'),('GR00T','Dex','fivefinger','on'),
                     ('pi05','Real','fivefinger','on')]:
            with self.assertRaises(ValueError):runner.selection(*args)

    def test_conda_isolation_removes_foreign_environments_without_changing_native_flags(self):
        env=dict(PYTHONPATH='/original/job/groot:/old/.venv/lib/python3.12/site-packages:/original/code',
                 PYTHONHOME='/wrong',VIRTUAL_ENV='/wrong',PATH='/system/bin',
                 LD_LIBRARY_PATH='/cuda/compat:/ffmpeg/lib',LD_PRELOAD='/ffmpeg/lib/libstdc++.so.6',
                 OMP_NUM_THREADS='2',DEX_GROUP='fivefinger_tactile',MAX_LENGTH='20000',
                 NCCL_ALGO='Tree',HF_HUB_OFFLINE='1')
        actual,removed=runner.isolate_conda(env,Path('/chosen/conda'),list(map(str,range(8))),{})
        self.assertEqual(removed,['/old/.venv/lib/python3.12/site-packages'])
        self.assertEqual(actual['PYTHONPATH'],'/original/job/groot:/original/code')
        self.assertNotIn('PYTHONHOME',actual);self.assertNotIn('VIRTUAL_ENV',actual)
        self.assertEqual(actual['LD_PRELOAD'],env['LD_PRELOAD'])
        self.assertEqual(actual['LD_LIBRARY_PATH'],'/cuda/compat:/ffmpeg/lib:/chosen/conda/lib')
        for name in ('OMP_NUM_THREADS','MAX_LENGTH','NCCL_ALGO','DEX_GROUP','HF_HUB_OFFLINE'):
            self.assertEqual(actual[name],env[name])
        self.assertEqual(env['PYTHONHOME'],'/wrong')

    def test_original_functions_extracted_without_running_launcher_side_effects(self):
        helper=runner.load_module('native_v4_binding_test',runner.HERE/'materialize.py')
        # Actual source contains its queue/SSH orchestration; only these two
        # functions may enter the executable namespace.
        functions,audit=runner.legacy_functions('dex_job',Path('/private'),Path('/private/jobs/original'),{},
                                               inherited={'PATH':'/system/bin'})
        command=functions['command']({'model':'GR00T','group':'fivefinger_no_tactile'},Path('/new-run'),2)
        self.assertIn('--nproc_per_node=8',command)
        self.assertEqual(command[-4:],['--steps','2','--checkpoint-every','5000'])
        self.assertNotIn('main',functions)
        self.assertFalse(audit['queue_or_remote_orchestration_executed'])
        self.assertEqual(audit['executed_functions'],['command','environment'])
        old_functions,_=runner.legacy_functions('real_groot_job',Path('/private'),Path('/private/jobs/real'),{},
                                                inherited={'PATH':'/system/bin'})
        old_command,interval=runner.native_command(old_functions,{'model':'GR00T','group':'real_robot'},Path('/run'),2)
        self.assertEqual(old_command[-2:],['--steps','2'])
        self.assertIsNone(interval)

    def test_prepared_data_alias_uses_contract_not_directory_basename(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            for rel in ('deps/a800_n1.7_20261105/ffmpeg6','models/hub','models/GR00T-N1.7-3B'):
                (base/rel).mkdir(parents=True)
            data=base/'my-compatible-view';(data/'meta').mkdir(parents=True)
            (data/'meta/info.json').write_text(json.dumps(dict(fps=50,total_episodes=200)))
            (data/'prepared.json').write_text(json.dumps(dict(category='five-finger')))
            bindings,resources,info=runner.resource_bindings('GR00T',base,'dex_job',data,[])
            expected=str(runner.OLD_ROOT/'jobs/dex_bench2dex_v4_16runs_20261205/data/five-finger_50hz')
            self.assertEqual(bindings[expected],str(data))
            (data/'prepared.json').write_text(json.dumps(dict(category='../groot')))
            with self.assertRaisesRegex(ValueError,'category'):
                runner.resource_bindings('GR00T',base,'dex_job',data,[])


if __name__=='__main__':
    unittest.main()
