"""Preserve the SDK's coherent full-body rotations for the SMPL converter.

The retired trunk-only pitch flip was based on a diagnostic forward axis with
its sign reversed. Flipping pelvis/spine while retaining hip/knee/ankle local
rotations distorts squat references. The upstream conversion already carries
SDK anatomical forward (-Z in the neutral root frame) into SMPL forward (+Z).
"""
import numpy as np


class TrunkPitchAlignment:
    """Compatibility API: never alter the internally consistent SDK skeleton."""
    def __init__(self, mode='upstream'):
        if mode not in ('calibrated', 'upstream'):
            raise ValueError(mode)
        self.requested_mode = mode
        self.mode = 'upstream'
        self.neutral = None

    @property
    def ready(self):
        return self.neutral is not None

    def calibrate(self, poses):
        poses = np.asarray(poses, dtype=float)
        if poses.shape != (24, 7) or not np.isfinite(poses).all():
            raise ValueError('PICO calibration requires 24 finite joint poses')
        self.neutral = poses.copy()

    def apply(self, poses, parents):
        return poses


def install_pitch_alignment(manager, mode):
    alignment = TrunkPitchAlignment(mode)
    manager.pose_pitch_alignment = alignment
    if mode == 'calibrated':
        print('[PoseLoop] Retired trunk-only pitch correction disabled; preserving the full SDK skeleton.', flush=True)
    return alignment
