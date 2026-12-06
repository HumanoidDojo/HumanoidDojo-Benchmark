"""CPU-only auto-render handoff checks, including a real fork/exec identity test.

All process probes, renderers, and raw validators are isolated test stubs. The
real-exec child replaces itself with a tiny CPU identity-checking driver. No
live user process is queried, signalled, or started; no Isaac/GPU/DDS is used.
"""
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import g1_deferred_autorender as auto
import render_g1_deferred_dataset as driver

HERE = Path(__file__).resolve().parent


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value)+'\n')


def fixture(folder):
    raw = Path(folder)/'raw'
    (raw/'meta/scene_recording').mkdir(parents=True)
    hb = Path(folder)/'hb'
    (hb/'.venv/bin').mkdir(parents=True)
    (hb/'.venv/bin/python').symlink_to(sys.executable)
    source = {'humanoidbench_root':str(hb), 'producer':{'pid':987654321,'proc_start_ticks':'17'}}
    source_path = raw/'meta/scene_recording/source.json'
    dump(source_path, source)
    digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    manifest_path = Path(folder)/'producer/deferred_render_manifest.json'
    dump(manifest_path, source)
    dump(raw/'meta/scene_recording/source_link.json',
         {'manifest_path':str(manifest_path), 'manifest_sha256':digest,
          'collector':auto.current_identity()})
    dump(raw/'meta/info.json', {'total_frames':3,'total_episodes':1})
    dump(raw/'meta/deferred_render.json', {'camera_mode':'deferred','sealed':True,
         'status':'pending','rgb_available':False,'quality_complete':False})
    dump(manifest_path.with_name('deferred_render_complete.json'),
         {'status':'sealed','manifest_sha256':digest,'producer':source['producer']})
    return raw, manifest_path


def start_stub(raw, **kwargs):
    validate = kwargs.pop('validator', lambda *args,**kw:{'total_frames':3})
    fake_module = SimpleNamespace(validate_raw_dataset=validate)
    with patch.dict(sys.modules, {'g1_deferred_dataset':fake_module}), patch.object(auto.os, 'execv', **kwargs) as execute:
        result = auto.start_after_collection(raw)
    return result, execute


def token_for(raw):
    return json.loads((raw/'meta/auto_render_handoff.json').read_text())['token']


class AutoRenderChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.raw, self.manifest_path = fixture(self.temporary.name)

    def status(self):
        return json.loads((self.raw/'meta/auto_render.json').read_text())['status']

    def handoff(self):
        result, execute = start_stub(self.raw)
        self.assertTrue(result)
        self.assertEqual(execute.call_count, 1)
        return token_for(self.raw)

    def test_exec_command_and_exact_self_handoff(self):
        token = self.handoff()
        proof = auto.validate_handoff(self.raw, token)
        self.assertEqual(proof['collector'], auto.current_identity())
        self.assertTrue(auto.handoff_exempts_collector(self.raw, token, auto.current_identity()))
        self.assertFalse(auto.handoff_exempts_collector(self.raw, token, {'pid':123,'proc_start_ticks':'9'}))

    def test_empty_is_normal_skip(self):
        dump(self.raw/'meta/info.json', {'total_frames':0,'total_episodes':0})
        result, execute = start_stub(self.raw)
        self.assertFalse(result);execute.assert_not_called()
        self.assertEqual(self.status(), 'skipped_empty')

    def test_failed_raw_does_not_exec(self):
        dump(self.raw/'meta/deferred_render.json', {'camera_mode':'deferred','sealed':True,
             'status':'failed','rgb_available':False})
        result, execute = start_stub(self.raw)
        self.assertFalse(result);execute.assert_not_called()
        self.assertEqual(self.status(), 'failed')

    def test_full_raw_validation_failure_does_not_exec(self):
        def corrupt(*args, **kwargs):raise ValueError('sidecar/parquet mismatch')
        result, execute = start_stub(self.raw, validator=corrupt)
        self.assertFalse(result);execute.assert_not_called()
        self.assertEqual(self.status(), 'failed')

    def test_wrong_collector_or_reused_identity_does_not_exec(self):
        path = self.raw/'meta/scene_recording/source_link.json'
        value = json.loads(path.read_text());value['collector']['proc_start_ticks'] = 'not-current'
        dump(path, value)
        result, execute = start_stub(self.raw)
        self.assertFalse(result);execute.assert_not_called()

    def test_bad_token_and_changed_provenance_rejected(self):
        token = self.handoff()
        with self.assertRaises(ValueError):auto.validate_handoff(self.raw, token+'bad')
        dump(self.raw/'meta/info.json', {'total_frames':4,'total_episodes':1})
        with self.assertRaisesRegex(ValueError, 'raw_info_sha256'):
            auto.validate_handoff(self.raw, token)

    def test_exec_failure_preserves_raw_and_allows_retry(self):
        result, execute = start_stub(self.raw, side_effect=OSError('synthetic exec failure'))
        self.assertFalse(result)
        self.assertEqual(self.status(), 'failed')
        self.assertFalse((self.raw/'meta/auto_render_handoff.json').exists())
        self.assertEqual(json.loads((self.raw/'meta/info.json').read_text())['total_frames'], 3)
        self.handoff()

    def test_duplicate_handoff_cannot_replace_token(self):
        token = self.handoff()
        result, execute = start_stub(self.raw)
        self.assertFalse(result);execute.assert_not_called()
        self.assertEqual(token_for(self.raw), token)

    def test_wait_producer_then_other_sim_then_idle(self):
        token = self.handoff()
        owner = iter(['17', None, None])
        simulations = iter([[], [{'pid':300,'proc_start_ticks':'21'}], []])
        sleeps = []
        auto.wait_until_idle(self.raw, token, owner_probe=lambda pid:next(owner),
                             simulation_probe=lambda:next(simulations), sleep=sleeps.append)
        self.assertEqual(sleeps, [1.,1.])

    def test_pid_reuse_is_not_original_producer(self):
        token = self.handoff()
        auto.wait_until_idle(self.raw, token, owner_probe=lambda pid:'new-start-ticks',
                             simulation_probe=lambda:[], sleep=lambda seconds:self.fail('must not wait'))

    def test_dead_producer_missing_seal_is_failure(self):
        token = self.handoff()
        self.manifest_path.with_name('deferred_render_complete.json').unlink()
        with self.assertRaisesRegex(ValueError, '缺少有效封存'):
            auto.wait_until_idle(self.raw, token, owner_probe=lambda pid:None,
                                 simulation_probe=lambda:[], sleep=lambda seconds:self.fail('must not wait'))

    def test_live_producer_missing_seal_waits_and_can_cancel(self):
        token = self.handoff()
        self.manifest_path.with_name('deferred_render_complete.json').unlink()
        def cancel(seconds):raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            auto.wait_until_idle(self.raw, token, owner_probe=lambda pid:'17',
                                 simulation_probe=lambda:[], sleep=cancel)

    def test_per_raw_lock_rejects_second_job(self):
        with auto.render_job_lock(self.raw):
            with self.assertRaisesRegex(RuntimeError,'重复启动'):
                with auto.render_job_lock(self.raw):self.fail('second lock acquired')

    def build_plan_fixture(self, *, producer_is_self=False):
        source_path=self.raw/'meta/scene_recording/source.json'
        source=json.loads(source_path.read_text())
        source.update(camera_names=['ego_view'],camera_metadata={'ego_view':{}})
        if producer_is_self:source['producer']=auto.current_identity()
        dump(source_path,source)
        link_path=self.raw/'meta/scene_recording/source_link.json'
        link=json.loads(link_path.read_text())
        link['manifest_sha256']=hashlib.sha256(source_path.read_bytes()).hexdigest()
        dump(link_path,link)
        dump(self.manifest_path.with_name('deferred_render_complete.json'),
             {'status':'sealed','manifest_sha256':link['manifest_sha256'],'producer':source['producer']})
        dump(self.raw/'meta/info.json',{'total_frames':1,'total_episodes':1,'fps':50,'chunks_size':1000,
             'data_path':'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet'})
        data=self.raw/'data/chunk-000/episode_000000.parquet';data.parent.mkdir(parents=True);data.write_bytes(b'CPU table stub')
        dump(self.raw/'scene_state/episode_000000.jsonl',
             {'frame_index':0,'snapshot':{'manifest_sha256':link['manifest_sha256'],'epoch':'fixture'}})
        table=type('Table',(),{'num_rows':1,'__getitem__':lambda self,key:SimpleNamespace(to_pylist=lambda:[0])})()
        pq=types.ModuleType('pyarrow.parquet');pq.read_table=lambda *args,**kwargs:table
        arrow=types.ModuleType('pyarrow');arrow.parquet=pq
        modules={'pyarrow':arrow,'pyarrow.parquet':pq,
                 'g1_scene_recording':SimpleNamespace(load_manifest=lambda *args,**kwargs:source,
                     decode_scene_snapshot=lambda value:b'validated stub'),
                 'g1_deferred_dataset':SimpleNamespace(validate_raw_dataset=lambda *args,**kwargs:{})}
        identity=auto.current_identity()
        return modules,lambda pid:identity['proc_start_ticks'] if pid==identity['pid'] else None

    def test_actual_build_plan_own_collector_without_token_rejected(self):
        modules,probe=self.build_plan_fixture()
        with patch.dict(sys.modules,modules),patch.object(driver,'process_identity',side_effect=probe),patch.object(driver,'reject_active_simulation'):
            with self.assertRaisesRegex(RuntimeError,'Recording owner is still active'):
                driver.build_plan(self.raw,Path(self.temporary.name)/'stage')

    def test_actual_build_plan_exact_collector_with_token_allowed(self):
        modules,probe=self.build_plan_fixture();token=self.handoff()
        with patch.dict(sys.modules,modules),patch.object(driver,'process_identity',side_effect=probe),patch.object(driver,'reject_active_simulation'):
            plan=driver.build_plan(self.raw,Path(self.temporary.name)/'stage',collector_handoff=token)
        self.assertEqual(plan['total_frames'],1)

    def test_actual_build_plan_same_identity_as_producer_is_not_exempt(self):
        modules,probe=self.build_plan_fixture(producer_is_self=True);token=self.handoff()
        with patch.dict(sys.modules,modules),patch.object(driver,'process_identity',side_effect=probe),patch.object(driver,'reject_active_simulation'):
            with self.assertRaisesRegex(RuntimeError,'Recording owner is still active'):
                driver.build_plan(self.raw,Path(self.temporary.name)/'stage',collector_handoff=token)

    def args(self, token):
        return SimpleNamespace(dataset=self.raw, output_dir=None, isaac_python=None,
                               collector_handoff=token, preflight_only=False)

    def test_driver_wait_cancellation_and_renderer_failure_statuses(self):
        token = self.handoff()
        def cancel(*args):raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):driver.run_driver(self.args(token),wait_fn=cancel)
        self.assertEqual(self.status(),'cancelled')
        with patch.object(driver, 'build_plan', return_value={'staging':'fixture'}):
            def failure(*args):raise RuntimeError('synthetic renderer failure')
            with self.assertRaisesRegex(RuntimeError,'synthetic renderer'):
                driver.run_driver(self.args(token),wait_fn=lambda *args:None,runner=failure)
        self.assertEqual(self.status(),'failed')

    def test_driver_success_updates_both_raw_and_rgb_status(self):
        token = self.handoff()
        def success(plan, output, python):
            (output/'meta').mkdir(parents=True)
            return {'status':'complete','total_frames':3}
        with patch.object(driver,'build_plan',return_value={'staging':'fixture'}):
            driver.run_driver(self.args(token),wait_fn=lambda *args:None,runner=success)
        self.assertEqual(self.status(),'complete')
        rgb=self.raw.with_name(self.raw.name+'_rgb')
        value=json.loads((rgb/'meta/auto_render.json').read_text())
        self.assertEqual(value['status'],'complete');self.assertEqual(value['raw_dataset'],str(self.raw))
        with self.assertRaises(FileExistsError):
            driver.run_driver(self.args(token),wait_fn=lambda *args:None,runner=success)

    def test_manual_driver_remains_strict_and_preflight_does_not_print_complete(self):
        args=self.args(None);args.preflight_only=True
        plan={'total_frames':3,'episodes':[{}],'camera_names':['ego_view']}
        with patch.object(driver,'build_plan',return_value=plan) as build:
            with redirect_stdout(io.StringIO()) as stream:
                driver.run_driver(args)
        self.assertIsNone(build.call_args.kwargs['collector_handoff'])
        self.assertIn('preflight_pass',stream.getvalue());self.assertNotIn('"complete"',stream.getvalue())
        self.assertFalse((self.raw/'meta/auto_render.json').exists())

    def test_real_exec_preserves_identity_and_validates_handoff(self):
        # The child alone updates this fixture's collector identity. It then
        # execs a tiny CPU stub, which validates the *actual* inherited PID.
        stub=Path(self.temporary.name)/'stub';stub.mkdir()
        output=Path(self.temporary.name)/'exec_result.json'
        (stub/'render_g1_deferred_dataset.py').write_text(
            'import json,sys\nfrom pathlib import Path\n'
            f'sys.path.insert(0,{str(HERE)!r})\n'
            'import g1_deferred_autorender as a\n'
            'raw=Path(sys.argv[1]);token=sys.argv[3]\n'
            'proof=a.validate_handoff(raw,token)\n'
            f'Path({str(output)!r}).write_text(json.dumps({{"before":proof["collector"],"after":a.current_identity()}}))\n')
        child=Path(self.temporary.name)/'child.py'
        child.write_text(
            'import json,sys\nfrom pathlib import Path\nfrom types import SimpleNamespace\n'
            f'sys.path.insert(0,{str(HERE)!r})\n'
            'import g1_deferred_autorender as a\n'
            f'raw=Path({str(self.raw)!r})\n'
            'p=raw/"meta/scene_recording/source_link.json";v=json.loads(p.read_text());v["collector"]=a.current_identity();p.write_text(json.dumps(v))\n'
            'sys.modules["g1_deferred_dataset"]=SimpleNamespace(validate_raw_dataset=lambda *args,**kwargs:{})\n'
            f'a.HERE=Path({str(stub)!r})\n'
            'assert a.start_after_collection(raw)\n')
        result=subprocess.run([sys.executable,str(child)],capture_output=True,text=True,timeout=20)
        self.assertEqual(result.returncode,0,result.stderr)
        value=json.loads(output.read_text())
        self.assertEqual(value['before'],value['after'])
        self.assertNotEqual(value['after']['pid'],os.getpid())


if __name__=='__main__':
    unittest.main(verbosity=2)
