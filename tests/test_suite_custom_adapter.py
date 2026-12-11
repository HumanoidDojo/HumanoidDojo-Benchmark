"""CPU socket contracts only. Numeric fixtures are not neural/SR evidence."""
import importlib.util
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'runtime/suites'))
import custom_policy as custom
sys.path.insert(0,str(ROOT/'portable/evaluation'))
from policy_api import send,receive


class CustomSuiteTests(unittest.TestCase):
    def config(self,variant):
        return json.loads((ROOT/f'examples/custom_policy/suites/{variant}.json').read_text())

    def test_distinct_hand_contracts_and_no_cross_padding(self):
        w=self.config('fivefinger');g=self.config('gripper')
        self.assertEqual(custom.contract(w,'tac','S01')['action_dim'],104)
        self.assertEqual(custom.contract(g,'tac','R06')['tactile_shape'],[2,1,3,11])
        for config,suite,task in [(g,'dex','R06'),(w,'tac','R06')]:
            with self.assertRaises(ValueError):custom.contract(config,suite,task)
        g['tactile_shape']=[2,1,24,32]
        with self.assertRaises(ValueError):custom.contract(g,'tac','R06')

    def test_template_refuses_dummy_model(self):
        path=ROOT/'examples/custom_policy/suites/adapter.py'
        spec=importlib.util.spec_from_file_location('_unimplemented_suite_adapter',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with self.assertRaises(NotImplementedError):module.Adapter(Path('/missing'),{})

    def test_real_socket_shapes_camera_tactile_and_sequence(self):
        try:import numpy as np
        except ImportError:self.skipTest('numpy required for CPU IPC contract fixtures')
        for variant,task,failure in [('fivefinger','S04','camera'),('gripper','R06','camera'),('fivefinger','S04','sequence'),('gripper','R06','sequence')]:
            with self.subTest(variant=variant,failure=failure), tempfile.TemporaryDirectory(prefix='dojo-adapter-test-') as directory:
                root=Path(directory);config=self.config(variant)
                # Deliberately a numeric protocol fixture, never labeled a model.
                adapter=root/'protocol_fixture.py'
                adapter.write_text('import numpy as np\nclass Adapter:\n def __init__(self,checkpoint,contract):self.c=contract\n def reset(self,**kwargs):pass\n def predict(self,**kwargs):\n  return np.arange(self.c["horizon"]*self.c["action_dim"],dtype=np.float32).reshape(self.c["horizon"],self.c["action_dim"])\n')
                (root/'fixture.bin').write_bytes(b'protocol test only')
                config.update(adapter_file=str(adapter),checkpoint=str(root),checkpoint_files=['fixture.bin'])
                path=root/'config.json';path.write_text(json.dumps(config));address=root/'worker.sock'
                proc=subprocess.Popen([sys.executable,'-I','-B',str(ROOT/'runtime/suites/custom_policy.py'),'--config',str(path),'--suite','tac','--task',task,'--socket',str(address)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
                connection=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);connection.settimeout(5)
                try:
                    until=time.monotonic()+15
                    while not (root/'policy-ready.json').is_file():
                        if proc.poll() is not None:raise AssertionError(proc.communicate()[1].decode())
                        if time.monotonic()>until:raise AssertionError('bounded fixture startup timed out')
                        time.sleep(.02)
                    connection.connect(str(address));spec=custom.contract(config,'tac',task)
                    send(connection,op='reset',protocol=spec['protocol'],task=task,seed=7)
                    self.assertEqual(str(receive(connection)['status']),'READY')
                    rgb=np.zeros((480,640,3),np.uint8);state=np.zeros(spec['state_dim'],np.float32)
                    tactile=np.arange(np.prod(spec['tactile_shape']),dtype=np.float32).reshape(spec['tactile_shape']);tactile/=max(1,tactile.size-1)
                    presence=np.array([True,False],bool)
                    send(connection,op='predict',sequence=0,rgb=rgb,state=state,tactile=tactile,presence=presence)
                    reply=receive(connection);self.assertEqual(reply['actions'].shape,(64,spec['action_dim']))
                    # The actual socket rejects a wrong camera before the adapter.
                    send(connection,op='predict',sequence=1 if failure=='camera' else 0,rgb=rgb[:1] if failure=='camera' else rgb,state=state,tactile=tactile,presence=presence)
                    self.assertIn('Actual RGB' if failure=='camera' else 'Stale/out-of-order',str(receive(connection)['error']))
                finally:
                    connection.close()
                    try:proc.communicate(timeout=5)
                    except subprocess.TimeoutExpired:proc.kill();proc.communicate()

    def test_finite_actions_and_presence_are_explicit(self):
        try:import numpy as np
        except ImportError:self.skipTest('numpy required')
        spec=custom.contract(self.config('gripper'),'tac','R06')
        with self.assertRaises(ValueError):custom.actions(spec,np.zeros((64,104),np.float32))
        with self.assertRaises(ValueError):custom.actions(spec,np.full((64,78),np.nan,np.float32))
        with self.assertRaises(ValueError):custom.observation(spec,np.zeros((480,640,3),np.uint8),np.zeros(46,np.float32),np.zeros((2,1,3,11),np.float32),np.ones(66,bool))


if __name__=='__main__':unittest.main()
