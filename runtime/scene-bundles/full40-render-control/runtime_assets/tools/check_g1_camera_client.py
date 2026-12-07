"""Deterministic regression for slow cameras, stream loss and scene pauses."""
import unittest

from g1_camera_client import CaptureCameraClient


class CameraDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.now = 100.
        self.messages = []
        self.raw = None
        self.client = CaptureCameraClient(self, clock=lambda: self.now,
            wall_clock=lambda: self.now, emit=self.messages.append, decode=lambda raw: raw)
        self.client.set_active(True)

    def receive_message_nonblocking(self, timeout_ms=0):
        raw, self.raw = self.raw, None
        return raw

    def frame(self, stamp=None):
        self.raw = {'timestamps': {'ego_view': self.now if stamp is None else stamp},
                    'images': {'ego_view': 'test image'}}
        return self.client.read()

    def warnings(self):
        return [message for message in self.messages if '[WARNING]' in message]

    def test_ten_hz_jitter_is_normal(self):
        self.client.configure({'ego_view': {'requested_fps': 10}})
        image = self.frame()
        for _ in range(100):
            self.now += .12
            self.assertIs(self.client.read(), image)
            image = self.frame()
        self.assertFalse(self.warnings())

    def test_fifty_hz_and_lost_stream(self):
        self.frame()
        for _ in range(200):
            self.now += .02
            self.frame()
        self.assertFalse(self.warnings())
        self.now += .12
        self.client.read()
        self.assertIn('expected 50Hz', self.warnings()[0])
        self.now += .01
        self.client.read()
        self.assertEqual(len(self.warnings()), 1)

    def test_source_age_not_refreshed_by_receipt(self):
        stamp = self.now
        for _ in range(30):
            self.now += .02
            image = self.frame(stamp)
        self.assertEqual(image['timestamps']['ego_view'], stamp)
        self.assertIn('capture age=', self.warnings()[0])

    def test_pause_clears_cache_and_resume_detects_loss(self):
        self.frame()
        self.client.set_active(False)
        self.now += 10.
        self.assertIsNone(self.client.read())
        self.assertIsNone(self.frame())
        self.assertFalse(self.warnings())
        self.client.set_active(True)
        self.assertIsNone(self.client.read())
        self.now += .12
        self.client.read()
        self.assertEqual(len(self.warnings()), 1)

    def test_disabled_images_stay_quiet(self):
        self.client.enabled = False
        self.client.set_active(True)
        self.now += 10.
        self.assertIsNone(self.frame())
        self.assertFalse(self.warnings())

    def test_custom_quality_limit_is_not_relaxed(self):
        self.client.max_age = .08
        self.client.configure({'ego_view': {'requested_fps': 5}})
        self.frame()
        self.now += .09
        self.client.read()
        self.assertEqual(self.client.gap_limit, .08)
        self.assertIn('capture age=', self.warnings()[0])


if __name__ == '__main__':
    unittest.main()
