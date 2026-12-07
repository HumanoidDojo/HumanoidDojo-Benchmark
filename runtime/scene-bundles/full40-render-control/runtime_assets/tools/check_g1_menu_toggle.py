"""Check the local PICO Menu tap adapter without a headset."""
from enum import IntEnum
from types import SimpleNamespace
import unittest

from g1_sonic_pico import install_menu_toggle


class Mode(IntEnum):
    OFF = 0
    POSE = 1
    PLANNER = 2
    POSE_PAUSE = 4


class MenuToggleTest(unittest.TestCase):
    def setUp(self):
        self.down = False
        self.sent = []

        def inputs():
            return self.down, .1, .2, .3, .4

        def pack(data, topic='pose', version=3):
            self.sent.append((topic, data, version))
            return b'unchanged-wire-format'

        self.manager = SimpleNamespace(StreamMode=Mode, get_controller_inputs=inputs,
                                       pack_pose_message=pack)
        install_menu_toggle(self.manager)

    def mode(self, mode):
        result = self.manager.pack_pose_message({'stream_mode': [mode]}, topic='manager_state')
        self.assertEqual(result, b'unchanged-wire-format')

    def read_menu(self, down):
        self.down = down
        result = self.manager.get_controller_inputs()
        self.assertEqual(result[1:], (.1, .2, .3, .4))
        return result[0]

    def test_tap_toggles_pause_and_held_button_does_not_repeat(self):
        self.mode(Mode.POSE)
        self.assertFalse(self.read_menu(False))
        self.assertTrue(self.read_menu(True))
        self.mode(Mode.POSE_PAUSE)
        self.assertTrue(self.read_menu(True))
        self.assertTrue(self.read_menu(False))
        self.assertTrue(self.read_menu(False))
        self.assertFalse(self.read_menu(True))
        self.mode(Mode.POSE)
        self.assertFalse(self.read_menu(True))
        self.assertFalse(self.read_menu(False))
        self.assertTrue(self.read_menu(True))

    def test_other_modes_clear_pause_and_ignore_menu(self):
        self.mode(Mode.PLANNER)
        self.assertFalse(self.read_menu(True))
        self.mode(Mode.POSE)
        self.assertFalse(self.read_menu(True))
        self.assertFalse(self.read_menu(False))
        self.assertTrue(self.read_menu(True))
        self.mode(Mode.OFF)
        self.assertFalse(self.read_menu(False))
        self.mode(Mode.POSE)
        self.assertFalse(self.read_menu(False))
        self.assertTrue(self.read_menu(True))


if __name__ == '__main__':
    unittest.main()
