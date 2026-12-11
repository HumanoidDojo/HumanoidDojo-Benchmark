"""Real CPU process-tree acceptance; no actual renderer, policy or GPU startup."""
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

HERE=Path(__file__).resolve().parents[1]
SOURCE=HERE/'acceptance/run_concurrent_pair.py'

FIXTURE=r'''import argparse,json,os,signal,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser()
for key in ['request','policy-receipt','policy-socket','isaac-python','output','wall-timeout']:p.add_argument('--'+key,required=True)
a=p.parse_args();root=Path(a.output);root.mkdir();(root/'cache').mkdir()
mode=json.loads(Path(a.policy_receipt).read_text())['mode'];children=[]
report={'status':'running','local_workers_stopped':False,'fixture_only':True,'args':vars(a)}
def write(): (root/'result.json').write_text(json.dumps(report))
write()
# Each renderer fixture starts another setsid process. The outer's own group
# cleanup intentionally cannot reach it: supervisor subreaper cleanup must.
renderer="""import json,os,socket,subprocess,sys,time
from pathlib import Path
root=Path(sys.argv[1]);g=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)'],start_new_session=True)
(root/'grandchild.pid').write_text(str(g.pid))
s=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);s.bind(str(root/'figure.sock'));s.listen(1)
(root/'renderer-ready').write_text(str(os.getpid()));time.sleep(120)
"""
try:
 children.append(subprocess.Popen([sys.executable,'-u','-c',renderer,str(root)],start_new_session=True))
 children.append(subprocess.Popen([sys.executable,'-u','-c','import time; time.sleep(120)'],start_new_session=True))
 (root/'workers.json').write_text(json.dumps({'renderer':children[0].pid,'simulation':children[1].pid}))
 until=time.monotonic()+5
 while not (root/'renderer-ready').exists():
  if time.monotonic()>until:raise RuntimeError('CPU fixture renderer not ready')
  time.sleep(.01)
 (root/'all-ready').write_text('fixture')
 if mode=='abrupt':os._exit(7)
 if mode=='oom':
  (root/'renderer.log').write_text('OutOfMemoryError: explicit CPU fixture diagnostic, no GPU allocated\n')
  time.sleep(120)
 if mode=='fail':time.sleep(.3);raise RuntimeError('explicit CPU fixture failure')
 time.sleep(1.4 if mode=='success' else 120)
 report['status']='completed'
except BaseException as error:
 report.update(status='error',error=type(error).__name__+': '+str(error));raise
finally:
 for child in children:
  try:os.killpg(child.pid,signal.SIGTERM)
  except ProcessLookupError:pass
 for child in children:
  try:child.wait(timeout=2)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
 report['local_workers_stopped']=True;write()
'''

DRIVER=r'''import importlib.util,os,sys
from pathlib import Path
source,helper=sys.argv[1:3];args=sys.argv[3:]
spec=importlib.util.spec_from_file_location('pair_driver',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
calls=[0]
def sample():
 calls[0]+=1
 return {'status':'ok','source':'synthetic CPU fixture (no GPU query/start)','gpus':[{'uuid':'fixture','index':0,'used_mib':100+calls[0]}],'compute_processes':[]}
raise SystemExit(m.main(args,episode_helper=Path(helper),sample_provider=sample,cleanup_grace=3,startup_allowance=0))
'''


def wait_file(path,process,timeout=10):
    until=time.monotonic()+timeout
    while time.monotonic()<until:
        if path.is_file():return
        if process.poll() is not None:raise AssertionError('Driver exited before ready: '+str(process.returncode))
        time.sleep(.01)
    raise AssertionError('No fixture ready file: '+str(path))


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:process.wait(timeout=10)
        except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)


class ConcurrentPairTests(unittest.TestCase):
    def start(self,root,modes):
        helper=root/'fixture.py';helper.write_text(FIXTURE)
        (root/'request.json').write_text(json.dumps({'max_control_steps':9000,'fixture_only':True}))
        listeners=[]
        for side,mode in zip(['before','after'],modes):
            (root/f'{side}.json').write_text(json.dumps({'mode':mode,'fixture_only':True}))
            listener=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);listener.bind(str(root/f'{side}.sock'));listener.listen(1);listeners.append(listener)
        log=(root/'driver.log').open('w')
        cmd=[sys.executable,'-I','-B','-c',DRIVER,str(SOURCE),str(helper),
             '--request',str(root/'request.json'),'--isaac-python',sys.executable,
             '--before-receipt',str(root/'before.json'),'--before-socket',str(root/'before.sock'),
             '--after-receipt',str(root/'after.json'),'--after-socket',str(root/'after.sock'),
             '--output',str(root/'pair'),'--wall-timeout','15']
        process=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        return process,listeners,log

    def assert_gone(self,pid):
        with self.assertRaises(ProcessLookupError):os.kill(pid,0)

    def assert_owned_cleanup(self,root):
        report=json.loads((root/'pair/pair.json').read_text())
        self.assertTrue(report['cleanup']['clean'],report['cleanup'])
        for side in ['before','after']:
            self.assert_gone(report['runs'][side]['pid'])
            for pid in json.loads((root/f'pair/{side}/workers.json').read_text()).values():self.assert_gone(pid)
            self.assert_gone(int((root/f'pair/{side}/grandchild.pid').read_text()))
        for event in report['cleanup']['signal_events']:
            self.assertIn(event['pid'],[row['pid'] for row in report['owned_process_identities']])
            self.assertTrue(event['start_ticks'])
        return report

    def run_case(self,modes,expected,interrupt=False):
        with tempfile.TemporaryDirectory(prefix='dojo-pair-') as tmp:
            root=Path(tmp);unrelated=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)'],start_new_session=True)
            process,listeners,log=self.start(root,modes)
            try:
                for side in ['before','after']:wait_file(root/f'pair/{side}/all-ready',process)
                if interrupt:process.send_signal(signal.SIGTERM)
                self.assertEqual(process.wait(timeout=15),expected,(root/'driver.log').read_text())
                self.assertIsNone(unrelated.poll(),'An unrelated process was signalled')
                report=self.assert_owned_cleanup(root)
                self.assertEqual(report['original_simulated_seconds'],180)
                self.assertFalse(report['performance_baseline']);self.assertFalse(report['barrier_added'])
                self.assertFalse(report['render_profile_changed'])
                self.assertIn('remaining side runs alone',report['concurrency_scope'])
                for run in report['runs'].values():
                    self.assertGreaterEqual(run['completion_wall_offset_s'],run['launched_wall_offset_s'])
                    self.assertIsNotNone(run['launched_wall_utc']);self.assertIsNotNone(run['exit_observed_wall_utc'])
                self.assertTrue(report['memory_monitor']['monitor_stopped'])
                self.assertGreaterEqual(report['memory_monitor']['samples'],1)
                peaks=report['memory_monitor']['observed_peaks']['gpus']['fixture']
                self.assertIn('observed_peak_mib_at_1s_sampling',peaks)
                for side in ['before','after']:
                    args=json.loads((root/f'pair/{side}/result.json').read_text()).get('args')
                    if args:
                        self.assertEqual(args['request'],str(root/'request.json'))
                        self.assertEqual(args['isaac_python'],sys.executable)
                        self.assertEqual(args['output'],str(root/f'pair/{side}'))
                return report
            finally:
                stop(process);stop(unrelated)
                for listener in listeners:listener.close()
                log.close()

    def test_sampling_failure_keeps_status_error_and_does_not_invent_a_peak(self):
        spec=importlib.util.spec_from_file_location('cpu_memory_monitor',SOURCE)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory(prefix='dojo-mem-') as tmp:
            root=Path(tmp)
            def failed_query():raise OSError('explicit CPU fixture read failure; no GPU query')
            monitor=module.MemoryMonitor(root,module.OwnedProcesses(),failed_query)
            monitor.start()
            until=time.monotonic()+3
            while monitor.samples<1 and time.monotonic()<until:time.sleep(.01)
            summary=monitor.stop()
            self.assertTrue(summary['monitor_stopped'])
            self.assertGreaterEqual(summary['samples'],1)
            row=json.loads((root/'gpu-memory.jsonl').read_text().splitlines()[0])
            self.assertEqual(row['status'],'unavailable');self.assertIn('OSError',row['error'])
            self.assertEqual(row['sample'],0)
            self.assertEqual(summary['observed_peaks'],{'gpus':{},'compute_processes':{}})
            self.assertEqual(summary['errors'][0]['status'],'unavailable')

    def test_success_starts_two_real_independent_process_trees_and_cleans_setsid_descendants(self):
        report=self.run_case(['success','success'],0)
        self.assertEqual(report['status'],'completed')
        self.assertGreaterEqual(report['memory_monitor']['samples'],2)
        offsets=[row['launched_wall_offset_s'] for row in report['runs'].values()]
        self.assertLess(abs(offsets[0]-offsets[1]),1)

    def test_one_side_failure_stops_other_outer_and_its_setsid_descendants(self):
        report=self.run_case(['hold','fail'],2)
        self.assertEqual(report['status'],'error');self.assertIn('after outer helper failed',report['error'])

    def test_abrupt_outer_exit_adopts_orphaned_setsid_workers_and_preserves_identity(self):
        report=self.run_case(['hold','abrupt'],2)
        self.assertEqual(report['status'],'error')
        self.assertTrue(any('subreaper' in row['ownership'] for row in report['owned_process_identities']))

    def test_oom_diagnostic_stops_both_owned_process_trees_without_gpu_startup(self):
        report=self.run_case(['hold','oom'],2)
        self.assertEqual(report['status'],'error');self.assertEqual(report['oom_evidence']['side'],'after')

    def test_supervisor_sigterm_invokes_child_wrapper_finally_and_leaves_unrelated_process_alive(self):
        report=self.run_case(['hold','hold'],128+signal.SIGTERM,interrupt=True)
        self.assertEqual(report['status'],'interrupted')


if __name__=='__main__':unittest.main()
