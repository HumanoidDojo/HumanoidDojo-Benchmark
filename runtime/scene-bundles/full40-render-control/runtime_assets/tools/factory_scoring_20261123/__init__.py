"""Packaged scoring, restricted to the migrated industrial part tasks."""
import copy

# Internal source IDs only; public tasks are I01-I10.
TASK_ALIASES = {'I01': 'I11', 'I02': 'I12', 'I03': 'I13'}
PART_TASKS = frozenset(TASK_ALIASES)

def uses_updated_scoring(scene, task_id):
    return scene == 'factory' and task_id in PART_TASKS

def remap_task(value, source, target):
    if isinstance(value, str):
        return value.replace(source, target)
    if isinstance(value, list):
        return [remap_task(v, source, target) for v in value]
    if isinstance(value, dict):
        return {remap_task(k, source, target): remap_task(v, source, target)
                for k, v in value.items()}
    return copy.deepcopy(value)

def replace_task_rows(rows):
    originals = {row['id']: row for row in rows}
    return [remap_task(originals[TASK_ALIASES[row['id']]], TASK_ALIASES[row['id']], row['id'])
            if row['id'] in TASK_ALIASES else row for row in rows
            if row['id'] not in TASK_ALIASES.values()]
