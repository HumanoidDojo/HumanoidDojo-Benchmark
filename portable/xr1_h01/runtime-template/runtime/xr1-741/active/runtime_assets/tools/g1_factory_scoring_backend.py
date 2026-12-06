"""Common scoring rules, with physical observers for migrated part assets."""
from importlib import import_module
from pathlib import Path
from factory_scoring_20261123 import uses_updated_scoring

PART_OBSERVERS = frozenset(('g1_scoring_observer', 'g1_motion_quality_observer', 'g1_contact_visibility'))

def module(name, scene, task_id):
    prefix = 'factory_scoring_20261123.' if name in PART_OBSERVERS and uses_updated_scoring(scene, task_id) else ''
    return import_module(prefix + name)

def source_path(name, scene, task_id):
    base = Path(__file__).parent
    candidate = base/'factory_scoring_20261123'/name
    specialized = Path(name).stem in PART_OBSERVERS and uses_updated_scoring(scene, task_id)
    return candidate if specialized and candidate.is_file() else base/name
