"""Real CPU policy worker/client/proxy subprocess and framing acceptance."""
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[1]
SOURCE = HERE/'acceptance/packet_capture.py'
spec = importlib.util.spec_from_file_location('original_packet_capture', SOURCE)
packet_capture = importlib.util.module_from_spec(spec); spec.loader.exec_module(packet_capture)


def packet(**values):
    stream = io.BytesIO(); np.savez(stream, **values); body=stream.getvalue()
    return struct.pack('<Q',len(body))+body


def wait_ready(path, process, seconds=10):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        if path.exists():
            return
        if process.poll() is not None:
            raise AssertionError('Process exited before ready: '+str(process.returncode))
        time.sleep(.01)
    raise AssertionError('No ready file: '+str(path))


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill();process.wait(timeout=5)


class PacketCaptureTests(unittest.TestCase):
    def test_frame_boundaries_eof_and_exact_forward_without_decoding(self):
        source, sender=socket.socketpair(); sink, receiver=socket.socketpair()
        try:
            frame=struct.pack('<Q',17)+bytes(range(17))
            sender.sendall(frame);sender.shutdown(socket.SHUT_WR)
            self.assertEqual(packet_capture.forward(source,sink),frame)
            self.assertEqual(packet_capture.read_frame(receiver),frame)
            self.assertIsNone(packet_capture.read_frame(source))
            self.assertIsNone(packet_capture.forward(source,sink))
        finally:
            for connection in [source,sender,sink,receiver]:connection.close()

    def test_rejects_truncated_header_payload_and_oversize_before_allocation(self):
        cases=[(b'abc',EOFError),(struct.pack('<Q',9)+b'abc',EOFError),
               (struct.pack('<Q',packet_capture.MAX_BYTES+1),ValueError)]
        for frame,exception in cases:
            with self.subTest(frame=frame[:8], kind=exception.__name__):
                source,sender=socket.socketpair()
                try:
                    sender.sendall(frame);sender.shutdown(socket.SHUT_WR)
                    with self.assertRaises(exception):packet_capture.read_frame(source)
                finally:
                    source.close();sender.close()

    def fixture(self, root):
        plugin=root/'capture_test_plugin.py'
        plugin.write_text('''import json
from pathlib import Path
import numpy as np
def create_policy(config):
 root=Path(config['runtime_paths']['scratch'])
 class Policy:
  def reset(self, episode):
   (root/'upstream-reset.json').write_text(json.dumps(episode))
  def predict(self, observation):
   assert observation['state'].dtype==np.float32
   assert observation['rgb'].dtype==np.uint8
   offset=observation['state'][0]+observation['rgb'][0,0,0]/255+observation['seed']%7
   return (np.arange(30*78,dtype=np.float32).reshape(30,78)/100+offset).astype(np.float32)
  def close(self):pass
 return Policy()
''')
        model=json.loads((HERE/'examples/new_model.json').read_text())
        model.update(factory='capture_test_plugin:create_policy',runtime_paths=dict(adapter_dir=str(root),scratch=str(root)))
        (root/'model.json').write_text(json.dumps(model))
        return model

    def upstream(self, root, logs):
        self.fixture(root)
        log=(root/'upstream.log').open('w');logs.append(log)
        return subprocess.Popen([sys.executable,'-I','-B',str(HERE/'policy_worker.py'),
            '--spec',str(root/'model.json'),'--socket',str(root/'actual.sock')],
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)

    def proxy(self, root, logs):
        log=(root/'proxy.log').open('w');logs.append(log)
        return subprocess.Popen([sys.executable,'-I','-B',str(SOURCE),'--listen',str(root/'proxy.sock'),
            '--upstream',str(root/'actual.sock'),'--output',str(root/'capture')],
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)

    def test_actual_upstream_and_independent_client_process_preserve_three_exchanges(self):
        with tempfile.TemporaryDirectory(prefix='dojo-cap-') as tmp:
            root=Path(tmp);logs=[];processes=[]
            frames=[packet(op='reset',api_version=1,instruction='raw packets keep 中文 and original ZIP bytes')]
            states=[];rgbs=[]
            for index in range(2):
                state=np.linspace(-.5,.75,46,dtype=np.float32)+index
                rgb=((np.arange(480*640*3,dtype=np.uint32)+index*31)%256).astype(np.uint8).reshape(480,640,3)
                states.append(state);rgbs.append(rgb)
                frames.append(packet(op='predict',sequence=index,seed=812+index,state=state,rgb=rgb))
            for index,frame in enumerate(frames):(root/f'input-{index}.packet').write_bytes(frame)
            try:
                worker=self.upstream(root,logs);processes.append(worker);wait_ready(root/'policy-ready.json',worker)
                proxy=self.proxy(root,logs);processes.append(proxy);wait_ready(root/'capture/ready.json',proxy)
                client_source='''import importlib.util,socket,sys
from pathlib import Path
source,root=sys.argv[1:];root=Path(root)
spec=importlib.util.spec_from_file_location('capture_wire',source);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:
 sock.connect(str(root/'proxy.sock'))
 for index in range(3):
  frame=(root/f'input-{index}.packet').read_bytes()
  for part in (frame[:3],frame[3:19],frame[19:]):sock.sendall(part)
  reply=module.read_frame(sock)
  if reply is None:raise EOFError('Missing reply')
  (root/f'client-reply-{index}.packet').write_bytes(reply)
'''
                client=subprocess.Popen([sys.executable,'-I','-B','-c',client_source,str(SOURCE),str(root)],
                                        start_new_session=True);processes.append(client)
                self.assertEqual(client.wait(timeout=10),0)
                self.assertEqual(proxy.wait(timeout=10),0,(root/'proxy.log').read_text())
                self.assertEqual(worker.wait(timeout=10),0,(root/'upstream.log').read_text())
                receipt=json.loads((root/'capture/capture.json').read_text())
                self.assertEqual(receipt['status'],'completed')
                self.assertEqual((receipt['requests'],receipt['replies'],receipt['exchanges']),(3,3,3))
                self.assertFalse(receipt['payload_decoded']);self.assertFalse(receipt['payload_reencoded'])
                self.assertTrue(receipt['sockets_closed']);self.assertTrue(receipt['listen_socket_removed'])
                self.assertTrue(receipt['ready_file_removed']);self.assertFalse((root/'proxy.sock').exists())
                self.assertFalse((root/'capture/ready.json').exists())
                self.assertTrue((root/'actual.sock').exists())  # Proxy never unlinks somebody else's socket.
                self.assertEqual(json.loads((root/'policy-complete.json').read_text())['calls'],2)
                self.assertEqual(json.loads((root/'upstream-reset.json').read_text())['instruction'],'raw packets keep 中文 and original ZIP bytes')
                rows=[json.loads(line) for line in (root/'capture/frames.jsonl').read_text().splitlines()]
                self.assertEqual([(r['direction'],r['sequence']) for r in rows],[(d,i) for i in range(3) for d in ['request','reply']])
                for index,frame in enumerate(frames):
                    self.assertEqual((root/f'capture/request-{index:06d}.packet').read_bytes(),frame)
                    captured=(root/f'capture/reply-{index:06d}.packet').read_bytes()
                    self.assertEqual(captured,(root/f'client-reply-{index}.packet').read_bytes())
                    with np.load(io.BytesIO(captured[8:]),allow_pickle=False) as reply:
                        if index==0:self.assertEqual(str(reply['status']),'READY')
                        else:
                            n=index-1;offset=states[n][0]+rgbs[n][0,0,0]/255+(812+n)%7
                            expected=(np.arange(30*78,dtype=np.float32).reshape(30,78)/100+offset).astype(np.float32)
                            np.testing.assert_array_equal(reply['actions'],expected)
                            self.assertEqual(int(reply['sequence']),n)
                for row in rows:
                    raw=(root/'capture'/row['filename']).read_bytes()
                    self.assertEqual(row['sha256'],hashlib.sha256(raw).hexdigest())
                    self.assertEqual(row['payload_bytes'],struct.unpack('<Q',raw[:8])[0])
                    self.assertEqual(row['bytes'],len(raw))
            finally:
                for process in reversed(processes):stop(process)
                for log in logs:log.close()

    def test_bad_request_terminates_proxy_and_cleans_owned_paths(self):
        for raw in [b'abc',struct.pack('<Q',99)+b'abc',struct.pack('<Q',packet_capture.MAX_BYTES+1)]:
            with self.subTest(header=raw[:8]), tempfile.TemporaryDirectory(prefix='dojo-bad-') as tmp:
                root=Path(tmp);logs=[];processes=[]
                try:
                    worker=self.upstream(root,logs);processes.append(worker);wait_ready(root/'policy-ready.json',worker)
                    proxy=self.proxy(root,logs);processes.append(proxy);wait_ready(root/'capture/ready.json',proxy)
                    client_source='''import socket,sys
s=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);s.connect(sys.argv[1]);s.sendall(bytes.fromhex(sys.argv[2]));s.close()
'''
                    client=subprocess.Popen([sys.executable,'-I','-B','-c',client_source,str(root/'proxy.sock'),raw.hex()]);processes.append(client)
                    self.assertEqual(client.wait(timeout=5),0)
                    self.assertEqual(proxy.wait(timeout=10),2)
                    worker.wait(timeout=10)
                    receipt=json.loads((root/'capture/capture.json').read_text())
                    self.assertEqual(receipt['status'],'error');self.assertIn('EOFError' if len(raw)<8 or len(raw)>8 else 'ValueError',receipt['error'])
                    self.assertTrue(receipt['sockets_closed']);self.assertFalse((root/'proxy.sock').exists())
                    self.assertFalse((root/'capture/ready.json').exists())
                    self.assertEqual(receipt['requests'],0)
                finally:
                    for process in reversed(processes):stop(process)
                    for log in logs:log.close()

    def test_sigterm_while_accepting_cleans_owned_paths_and_records_interruption(self):
        with tempfile.TemporaryDirectory(prefix='dojo-stop-') as tmp:
            root=Path(tmp);logs=[];processes=[]
            try:
                worker=self.upstream(root,logs);processes.append(worker);wait_ready(root/'policy-ready.json',worker)
                proxy=self.proxy(root,logs);processes.append(proxy);wait_ready(root/'capture/ready.json',proxy)
                proxy.send_signal(signal.SIGTERM)
                self.assertEqual(proxy.wait(timeout=10),128+signal.SIGTERM)
                worker.wait(timeout=10)
                receipt=json.loads((root/'capture/capture.json').read_text())
                self.assertEqual(receipt['status'],'interrupted');self.assertEqual(receipt['signal'],signal.SIGTERM)
                self.assertTrue(receipt['sockets_closed']);self.assertFalse((root/'proxy.sock').exists())
                self.assertFalse((root/'capture/ready.json').exists())
            finally:
                for process in reversed(processes):stop(process)
                for log in logs:log.close()


if __name__=='__main__':
    unittest.main()
