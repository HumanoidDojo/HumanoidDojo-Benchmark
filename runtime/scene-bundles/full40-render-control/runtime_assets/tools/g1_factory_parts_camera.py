"""Migrated I01-I03 operator view, isolated from other tasks."""
import math
import mujoco
import numpy as np

class _TaskFollowCamera:
    """Convert a task-specific eye and target to MuJoCo camera parameters."""
    def __init__(self, model, data):
        self.data = data
        self.torso = model.body('g1_torso_link').id

    def update(self, camera):
        eye, target = self.pose(camera.distance)
        direction = target-eye
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = target
        camera.azimuth = math.degrees(math.atan2(direction[1], direction[0]))
        camera.elevation = math.degrees(math.atan2(direction[2], np.linalg.norm(direction[:2])))
        camera.distance = float(np.linalg.norm(direction))


class PartsTrayFollowCamera(_TaskFollowCamera):
    """Shared close, high rear operator view for I01-I03's source trays."""
    default_distance = 1.8

    def pose(self, distance=default_distance):
        forward = self.data.xmat[self.torso].reshape(3, 3)[:2, 0]
        yaw = math.atan2(float(forward[1]), float(forward[0]))
        heading = np.array([math.cos(yaw), math.sin(yaw), 0.])
        target = self.data.xpos[self.torso] + .35*heading + np.array([0., 0., .10])
        pitch = math.radians(65.)
        offset = -math.cos(pitch)*heading + np.array([0., 0., math.sin(pitch)])
        return target + float(np.clip(distance, 1.3, 2.0))*offset, target


