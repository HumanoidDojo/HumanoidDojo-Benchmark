import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
import unittest

import numpy as np
try:
    from PIL import Image
except ImportError:
    Image = None

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from acceptance.replay_recorded_policy import audit_inputs, replay
from policy_api import receive, send


@unittest.skipUnless(Image is not None, 'Run in the simulator environment, which includes Pillow')
class OrderedReplayTests(unittest.TestCase):
    def fixture(self, root):
        simulation = root/'simulation'
        (simulation/'observations').mkdir(parents=True)
        (simulation/'trajectory').mkdir()
        state = np.arange(86, dtype=np.float32).reshape(2, 43)
        seeds = np.random.default_rng(42).integers(0, 2**63, size=2, dtype=np.int64)
        images = []
        running = 0
        actions = []
        for index in range(2):
            rgb = np.zeros((480, 640, 3), dtype=np.uint8)
            rgb[..., index] = index+37
            rgb[0, 0, :] = [1, 2, 3]
            Image.fromarray(rgb).save(simulation/'observations'/f'{index:06d}.png')
            images.append(rgb)
            running += float(state[index, 0])
            actions.append(np.full((160, 78), running, dtype=np.float32))
        actions = np.stack(actions)
        np.savez(simulation/'trajectory/policy-requests.npz', state=state, seed=seeds,
                 actions=actions, global_step=np.array([1000, 1100]),
                 scored_step=np.array([0, 100]), latency_s=np.zeros(2))
        np.savez(simulation/'trajectory/first-policy-input-output.npz', rgb=images[0],
                 state=state[0], seed=seeds[0], actions=actions[0])
        (simulation/'episode_manifest.json').write_text(json.dumps(dict(seed=42, policy_prompt='move a block')))
        return simulation, images, state, seeds

    def test_lossless_complete_sequence_and_first_packet(self):
        with tempfile.TemporaryDirectory() as directory:
            simulation, _, _, _ = self.fixture(Path(directory))
            report, _ = audit_inputs(simulation, 2)
            self.assertTrue(report['episode_seed_stream_exact'])
            self.assertTrue(all(report['first_packet_matches'].values()))
            self.assertEqual(report['calls'], 2)
            self.assertFalse(report['packet_wire_bytes_retained'])

    def test_rejects_missing_image_and_changed_seed_order(self):
        with tempfile.TemporaryDirectory() as directory:
            simulation, _, _, _ = self.fixture(Path(directory))
            (simulation/'observations/000001.png').unlink()
            with self.assertRaisesRegex(ValueError, 'gap'):
                audit_inputs(simulation, 2)
        with tempfile.TemporaryDirectory() as directory:
            simulation, _, _, _ = self.fixture(Path(directory))
            file = simulation/'trajectory/policy-requests.npz'
            with np.load(file, allow_pickle=False) as data:
                arrays = {key:data[key] for key in data.files}
            arrays['seed'][1] = 0
            np.savez(file, **arrays)
            with self.assertRaisesRegex(ValueError, 'RNG'):
                audit_inputs(simulation, 2)

    def test_one_reset_preserves_history_over_real_socket(self):
        with tempfile.TemporaryDirectory(prefix='dojo-seq-') as directory:
            root = Path(directory)
            simulation, images, states, seeds = self.fixture(root)
            address = root/'server.sock'
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(str(address)); server.listen(1)
            errors = []
            def serve():
                try:
                    with server.accept()[0] as connection:
                        reset = receive(connection)
                        self.assertEqual(str(reset['op']), 'reset')
                        self.assertEqual(str(reset['instruction']), 'move a block')
                        send(connection, status='READY')
                        running = 0
                        for index in range(2):
                            request = receive(connection)
                            self.assertEqual(str(request['op']), 'predict')
                            self.assertEqual(int(request['sequence']), index)
                            self.assertEqual(int(request['seed']), int(seeds[index]))
                            self.assertTrue(np.array_equal(request['rgb'], images[index]))
                            self.assertTrue(np.array_equal(request['state'], states[index]))
                            running += float(request['state'][0])
                            send(connection, sequence=index,
                                 actions=np.full((160, 78), running, dtype=np.float32))
                        self.assertEqual(connection.recv(1), b'')
                except BaseException as error:
                    errors.append(error)
                finally:
                    server.close()
            thread = threading.Thread(target=serve, daemon=True)
            thread.start()
            report = replay(simulation, address, root/'replay', 2)
            thread.join(10)
            self.assertFalse(thread.is_alive())
            if errors:
                raise errors[0]
            self.assertEqual(report['reset_count'], 1)
            self.assertEqual(report['exact_calls'], 2)
            self.assertTrue(report['recorded_action_comparison']['bytes_equal'])


if __name__ == '__main__':
    unittest.main()
