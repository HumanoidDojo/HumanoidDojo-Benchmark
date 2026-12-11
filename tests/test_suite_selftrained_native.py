"""Own checkpoint schedules and receipts stay separate from legacy artifacts."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch
import contextlib
import io
import sys

ROOT=Path(__file__).resolve().parents[1]

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value

class OwnNativeSuite(unittest.TestCase):
    def test_native_h32_and_h16_can_be_selected_through_the_public_parser(self):
        wu=module('own_native_public_parser',ROOT/'runtime/suites/dex_tac/evaluate.py')
        for model,horizon in [('FastWAM',32),('pi05',16)]:
            argv=['evaluate_suite.py','run','--suite','tac','--task','S01','--output','/tmp/unused-parse-only',
                '--profile',model+'-trained-native-wuji','--checkpoint-step','3','--execution',f'h{horizon}-queue-hold-50hz',
                '--policy-python','/tmp/unused-parse-only']
            for flag in ['scenes','render-bundle','sonic','sim-python','native-library','renderer-python','renderer-runtime']:
                argv+=['--'+flag,'/tmp/unused-parse-only']
            with patch.object(sys,'argv',argv),patch.object(wu,'supervise',return_value={'parse_only':True})as run,contextlib.redirect_stdout(io.StringIO()):
                wu.main()
            self.assertEqual(run.call_args.args[0].execution,f'h{horizon}-queue-hold-50hz')

    def test_all_four_methods_require_actual_step_and_explicit_wuji_clock(self):
        wu=module('own_native_wuji_test',ROOT/'runtime/suites/dex_tac/evaluate.py')
        for model,hz,horizon in [('GR00T',50,64),('FastWAM',50,32),('pi05',50,16),('XiaomiXR1',30,30)]:
            profile=model+'-trained-native-wuji'
            execution='h30-native30hz-queue-hold50hz' if hz==30 else f'h{horizon}-queue-hold-50hz'
            for suite in ['dex','tac']:
                spec=wu.contract(profile,suite,'S02',2,execution)
                self.assertEqual((spec['actual_checkpoint_step'],spec['policy_hz'],spec['horizon']),(2,hz,horizon))
                self.assertIs(spec['tactile'],suite=='tac')
                for step,clock in [(None,execution),(2,None),(40001,execution),(2,'other-clock')]:
                    with self.assertRaises(ValueError):wu.contract(profile,suite,'S02',step,clock)
        with self.assertRaises(ValueError):wu.contract('FastWAM-wuji-noTac','dex','S02',2)

    def test_own_gripper_actual_step_does_not_relax_original_40000_profile(self):
        grip=module('own_native_gripper_test',ROOT/'runtime/suites/gripper/policy_worker.py')
        for model in ['GR00T','FastWAM','pi05','XiaomiXR1']:
            spec=grip.spec_for(model+'-trained-native-gripper','H05',50)
            self.assertEqual(spec['actual_training_step'],50)
            self.assertTrue(spec['own_native'])
            with self.assertRaises(ValueError):grip.spec_for(model+'-trained-native-gripper','H05',0)
        with self.assertRaises(ValueError):grip.spec_for('XiaomiXR1-gripper-fourtask-shim','H05',50)

if __name__=='__main__':unittest.main()
