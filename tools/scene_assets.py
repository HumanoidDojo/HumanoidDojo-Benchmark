"""Resolve public task IDs in an assembled full40 bundle."""
import json
from pathlib import Path

def resolve(bundle, task):
    config = json.loads((bundle / 'scene-visuals.json').read_text())
    row = config['tasks'][task.upper()]
    result = dict(row)
    for key in ('stage', 'profile', 'body_mapping'):
        path = (bundle / row[key]).resolve(strict=True)
        if not path.is_relative_to(bundle):
            raise ValueError('Resource escapes bundle')
        result[key] = str(path)
    result['public_task'] = task.upper()
    result['renderer'] = 'PathTracing'
    result['physics'] = 'MuJoCo; Isaac Sim is used only for rendering'
    return result


