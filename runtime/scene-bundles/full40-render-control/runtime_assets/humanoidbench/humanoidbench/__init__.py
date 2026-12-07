"""Local four-scene MuJoCo project; not the upstream HumanoidBench benchmark."""
from .env import SceneEnv, SCENES

def make(scene="reference_apartment", *, robot=False):
    return SceneEnv(scene, robot=robot)

__all__ = ["make", "SceneEnv", "SCENES"]
