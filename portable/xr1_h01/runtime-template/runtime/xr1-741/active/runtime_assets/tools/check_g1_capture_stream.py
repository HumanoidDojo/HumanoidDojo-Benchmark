"""CPU camera framing regressions for the shared RoboCasa/Isaac relay."""
import contextlib
import io
import struct
import unittest
from unittest.mock import MagicMock, patch

import zmq

import g1_capture_stream as capture
import g1_humanoidbench_stream as isaac


class CameraFramingTests(unittest.TestCase):
    def test_all_supported_views_preserve_exact_named_payload_boundaries(self):
        sizes = {'ego_view': 2, 'left_wrist': 3, 'right_wrist': 1, 'exo_view': 4}
        expected = {'ego_view': b'ab', 'left_wrist': b'cde',
                    'right_wrist': b'f', 'exo_view': b'ghij'}
        self.assertEqual(capture.unpack_images({'image_sizes': sizes}, b'abcdefghij'), expected)
        self.assertIs(isaac.unpack_images, capture.unpack_images)
        self.assertEqual(isaac.unpack_images({'image_sizes': sizes}, b'abcdefghij'), expected)

    def test_unknown_names_remain_rejected_even_with_valid_payload_length(self):
        for name in ('external_view', 'exo', 'exo_view_extra', '../exo_view', ''):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'camera name'):
                capture.unpack_images({'image_sizes': {name: 1}}, b'x')

    def test_exo_payload_cannot_hide_truncation_extra_bytes_or_invalid_sizes(self):
        for payload in (b'abc', b'abcde'):
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, 'payload length'):
                capture.unpack_images({'image_sizes': {'ego_view': 2, 'exo_view': 2}}, payload)
        for size in (0, -1, 1.5, '1', None):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, 'JPEG size'):
                capture.unpack_images({'image_sizes': {'exo_view': size}}, b'x')

    def test_tactile_only_packets_still_accept_no_images(self):
        self.assertEqual(capture.unpack_images({}, b''), {})

    def test_both_relays_reject_oversized_frames_before_reading_payload(self):
        # Supply only a framing header. An oversized metadata/JPEG declaration
        # must fail before any body is received or allocated in either relay.
        for module in (capture, isaac):
            for n_meta, n_jpeg in ((1_000_001, 0), (0, 12_000_001)):
                with self.subTest(relay=module.__name__, n_meta=n_meta, n_jpeg=n_jpeg):
                    context = MagicMock()
                    transport = MagicMock()
                    transport.recv.side_effect = [struct.pack('!II', n_meta, n_jpeg),
                                                  AssertionError('Oversized body was read')]
                    tactile = MagicMock()
                    argv = ['camera-relay', '--fd', '10'] if module is capture else [
                        'isaac-relay', '--tactile-fd', '10', '--camera-fd', '11']
                    with contextlib.ExitStack() as stack:
                        stack.enter_context(patch('sys.argv', argv))
                        stack.enter_context(patch.object(zmq, 'Context', return_value=context))
                        stack.enter_context(patch.object(module.socket, 'socket',
                            side_effect=[transport] if module is capture else [tactile, transport]))
                        if module is isaac:
                            stack.enter_context(patch.object(module.select, 'select',
                                                             return_value=([transport], [], [])))
                        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                        with self.assertRaisesRegex(ValueError, 'size limit|Oversized Isaac'):
                            module.main()
                    self.assertEqual(transport.recv.call_count, 1)
                    transport.recv.assert_called_once_with(8)


if __name__ == '__main__':
    unittest.main(verbosity=2)
