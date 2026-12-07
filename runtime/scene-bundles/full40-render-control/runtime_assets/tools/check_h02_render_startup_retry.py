"""CPU-only fixtures for the opt-in H02 startup retry gate (no Isaac import)."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

import h02_render_startup_retry as retry


EINVAL = ("terminate called after throwing an instance of 'std::system_error'\n"
          "what(): Invalid argument\n"
          "libomniclient.so!omniclient::provider_file::FileThread::_M_run()\n")
OOM = "LLVM ERROR: out of memory\nlibomniclient.so!FileThread::_M_run()\n"
REASON = "CalledProcessError: Command '['python', 'isaac.py']' died with <Signals.SIGABRT: 6>."


class StartupRetryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.raw = Path(self.temp.name) / 'batch'
        self.raw.mkdir()
        self.serial = 0

    def tearDown(self):
        self.temp.cleanup()

    def fixture(self, log=EINVAL, **marker_changes):
        started = time.time_ns()
        # Kernel filesystem timestamp resolution can be coarser than time_ns.
        time.sleep(.01)
        self.serial += 1
        stage = self.raw / '.deferred_render' / f'episode_000007-{self.serial:08x}'
        stage.mkdir(parents=True)
        plan = dict(episode_mode=True, recording_scope='sealed_episode',
                    raw_dataset=str(self.raw), staging=str(stage),
                    created_unix_s=time.time(), episodes=[dict(episode_index=7,
                    videos={'ego_view': 'videos/ego_view/episode_000007.mp4'})])
        (stage / 'render_plan.json').write_text(json.dumps(plan))
        (stage / 'isaac.log').write_text(log)
        marker = self.raw / 'meta/episode_render/episode_000007.json'
        marker.parent.mkdir(parents=True, exist_ok=True)
        row = dict(status='failed', episode_index=7, raw_dataset=str(self.raw),
                   staging=str(stage), reason=REASON)
        row.update(marker_changes)
        marker.write_text(json.dumps(row))
        return started, stage, marker

    def check_rejected(self, log=EINVAL, **changes):
        started, _, _ = self.fixture(log, **changes)
        result = retry.classify_startup_abort(self.raw, 7, started)
        self.assertFalse(result['retryable'], result)
        json.dumps(result, allow_nan=False)

    def test_native_signatures_and_symlink_dataset(self):
        alias = Path(self.temp.name) / 'alias'
        alias.symlink_to(self.raw, target_is_directory=True)
        for log in (EINVAL, OOM):
            started, _, _ = self.fixture(log)
            self.assertTrue(retry.classify_startup_abort(alias, 7, started)['retryable'])

    def test_any_offline_rgb_even_zero_or_one_frame_rejected(self):
        for frames in (0, 1, 100):
            self.check_rejected(EINVAL + f'OFFLINE_RGB episode=7 frames={frames}/100\n')

    def test_post_startup_rejected(self):
        self.check_rejected(EINVAL + 'Simulation App Startup Complete\n')

    def test_validation_failure_other_signal_and_publication_rejected(self):
        for changes in ({'reason': 'ValueError: Source SHA mismatch'},
                        {'reason': REASON.replace('SIGABRT: 6', 'SIGSEGV: 11')},
                        {'status': 'complete'}, {'status': 'publishing'},
                        {'episode_index': 6}):
            self.check_rejected(**changes)

    def test_missing_or_unrecognized_native_signature(self):
        for log in ('std::system_error Invalid argument',
                    'LLVM ERROR: out of memory',
                    'libomniclient.so!FileThread: unrelated error',
                    EINVAL.replace('Invalid argument', 'Resource unavailable'),
                    EINVAL + 'Traceback (most recent call last):\n'):
            self.check_rejected(log)

    def test_old_logs_and_old_staging_rejected(self):
        started, stage, _ = self.fixture()
        old = started - 10_000_000_000
        os.utime(stage / 'isaac.log', ns=(old, old))
        self.assertFalse(retry.classify_startup_abort(self.raw, 7, started)['retryable'])
        time.sleep(.01)
        self.assertFalse(retry.classify_startup_abort(self.raw, 7, time.time_ns())['retryable'])

    def test_reports_encoder_artifacts_and_publications_rejected(self):
        for artifact in ('render_report.json', 'videos', 'output.mp4', 'ffmpeg.log'):
            started, stage, _ = self.fixture()
            (stage / artifact).write_text('{}')
            self.assertFalse(retry.classify_startup_abort(self.raw, 7, started)['retryable'])
        started, _, _ = self.fixture()
        published = self.raw / 'videos/ego_view/episode_000007.mp4'
        published.parent.mkdir(parents=True)
        published.write_bytes(b'published')
        self.assertFalse(retry.classify_startup_abort(self.raw, 7, started)['retryable'])

    def test_default_does_not_retry_or_probe(self):
        calls = []
        def run():
            calls.append(1)
            self.fixture()
            return subprocess.CompletedProcess(['fake'], 1)
        result = retry.run_with_startup_retry(run, self.raw, 7,
            resource_probe=lambda: self.fail('default must not probe'))
        self.assertEqual(result.returncode, 1)
        self.assertEqual(len(calls), 1)

    def test_two_retries_limit_preserves_stages_logs_and_serializable_events(self):
        stages, sleeps, events = [], [], []
        def run():
            _, stage, _ = self.fixture(OOM)
            stages.append(stage)
            return subprocess.CompletedProcess(['fake'], 1)
        result = retry.run_with_startup_retry(run, self.raw, 7, max_retries=2,
            resource_probe=lambda: 16 * 1024 ** 3, sleep_fn=sleeps.append,
            on_attempt=events.append)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(len(stages), 3)
        self.assertEqual(sleeps, [3, 3])
        for stage in stages:
            self.assertEqual((stage / 'isaac.log').read_text(), OOM)
        self.assertEqual(sum(e['event'] == 'retry_scheduled' for e in events), 2)
        json.dumps(events, allow_nan=False)

    def test_recovery_returns_success_unchanged(self):
        good = subprocess.CompletedProcess(['fake'], 0)
        calls = []
        def run():
            calls.append(1)
            if len(calls) == 1:
                self.fixture()
                return subprocess.CompletedProcess(['fake'], 1)
            return good
        self.assertIs(retry.run_with_startup_retry(run, self.raw, 7, max_retries=2,
            resource_probe=lambda: retry.MIN_MEM_AVAILABLE_BYTES, sleep_fn=lambda _: None), good)
        self.assertEqual(len(calls), 2)

    def test_low_or_unknown_memory_stops_after_one(self):
        for available in (0, retry.MIN_MEM_AVAILABLE_BYTES - 1, None):
            calls = []
            def run():
                calls.append(1)
                self.fixture()
                return subprocess.CompletedProcess(['fake'], 1)
            retry.run_with_startup_retry(run, self.raw, 7, max_retries=2,
                resource_probe=lambda: available,
                sleep_fn=lambda _: self.fail('must not sleep/retry'))
            self.assertEqual(len(calls), 1)

    def test_old_stage_cannot_be_reused_even_with_fresh_contents(self):
        _, old_stage, marker = self.fixture()
        def run():
            time.sleep(.01)
            plan = json.loads((old_stage / 'render_plan.json').read_text())
            plan['created_unix_s'] = time.time()
            (old_stage / 'render_plan.json').write_text(json.dumps(plan))
            (old_stage / 'isaac.log').write_text(EINVAL)
            row = json.loads(marker.read_text())
            marker.write_text(json.dumps(row))
            (old_stage / 'new_file').touch()
            return subprocess.CompletedProcess(['fake'], 1)
        events = []
        retry.run_with_startup_retry(run, self.raw, 7, max_retries=2,
            resource_probe=lambda: self.fail('old stage must not probe'), on_attempt=events.append)
        classified = [e for e in events if e['event'] == 'attempt_classified'][0]
        self.assertEqual(classified['evidence']['decision'], 'staging_existed_before_attempt')

    def test_checked_subprocess_failure_preserved_and_other_exceptions_not_retried(self):
        original = subprocess.CalledProcessError(1, ['fake'])
        def run():
            self.fixture()
            raise original
        with self.assertRaises(subprocess.CalledProcessError) as caught:
            retry.run_with_startup_retry(run, self.raw, 7, max_retries=1,
                resource_probe=lambda: 0)
        self.assertIs(caught.exception, original)
        with self.assertRaisesRegex(ValueError, 'validation'):
            retry.run_with_startup_retry(lambda: (_ for _ in ()).throw(ValueError('validation')),
                                         self.raw, 7, max_retries=2)

    def test_invalid_limits_rejected(self):
        for maximum in (-1, 3, True):
            with self.assertRaises(ValueError):
                retry.run_with_startup_retry(lambda: None, self.raw, 7, max_retries=maximum)


if __name__ == '__main__':
    unittest.main()
