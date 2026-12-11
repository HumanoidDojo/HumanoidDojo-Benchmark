"""Only new run-local paths are redirected; native recipes remain the default."""
import os
from pathlib import Path

def video_view(default):
    value = os.environ.get('GUOBENCH_TASK_DATA_VIEW')
    if not value:
        return Path(default)
    path = Path(value)
    output = Path(os.environ['GUOBENCH_TASK_OUTPUT'])
    if not path.resolve().is_relative_to((output/'cache_assessment').resolve()):
        raise ValueError('Private cache view escaped its training run')
    return path

def data_home(default):
    if os.environ.get('GUOBENCH_TASK_DATA_VIEW'):
        return video_view(default).parent
    return Path(default)

