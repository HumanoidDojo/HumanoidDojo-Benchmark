"""Task-key compatibility for unchanged, saved Blender scene authorities."""
from copy import deepcopy


OFFICE_TASK_ID_REVISION = '2026-11-22-office-renumber'
RETAIL_TASK_ID_REVISION = '2026-11-22-retail-renumber'
R08_INSTANT_SCAN_REVISION = '2026-11-22-r08-instant-scan-v1'
R08_RAY_HIT_REVISION = '2026-11-22-r08-ray-hit-v1'
_TASK_FIELDS = ('resets', 'joint_resets', 'robot_spawns',
                'layout_overrides', 'goals')


def remap_office_task_metadata(taskmeta, task_catalog):
    """Project legacy Office task keys without renaming physical object IDs.

    The saved scene keeps its byte-identical authority and source SHA. Apply
    the task-only projection when both the legacy drawer goal and the current
    stapler catalog entry identify the two sides of this particular revision.
    """
    result = deepcopy(taskmeta)
    if result.get('scene') != 'office':
        return result
    if result.get('task_id_revision') == OFFICE_TASK_ID_REVISION:
        return result
    rows = task_catalog['tasks'] if isinstance(task_catalog, dict) else task_catalog
    tasks = {row['id']: row for row in rows}
    drawer_goal = result.get('goals', {}).get('O11', {})
    if ('O11' in tasks
            or 'O_stapler' not in tasks.get('O08', {}).get('objects', ())
            or not isinstance(drawer_goal, dict)
            or 'drawer_extract' not in drawer_goal):
        return result

    for field in _TASK_FIELDS:
        if field not in result:
            continue
        old = result[field]
        new = {key: value for key, value in old.items()
               if key not in ('O08', 'O09', 'O11')}
        if 'O08' in old:
            new['O09'] = old['O08']
        if 'O11' in old:
            new['O08'] = old['O11']
        result[field] = new
    result['task_id_revision'] = OFFICE_TASK_ID_REVISION
    return result


def remap_retail_task_metadata(taskmeta, task_catalog):
    """Migrate retail task keys while preserving physical stock identifiers."""
    result = deepcopy(taskmeta)
    if result.get('scene') != 'retail' or result.get('task_id_revision') == RETAIL_TASK_ID_REVISION:
        return result
    rows = task_catalog['tasks'] if isinstance(task_catalog, dict) else task_catalog
    tasks = {row['id']: row for row in rows}
    if ('R11' in tasks or tasks.get('R08', {}).get('objects') != ['R_scanner', 'R_barcode_box']
            or 'barcode_scan' not in result.get('goals', {}).get('R11', {})):
        return result
    mapping = {'R06': 'R09', 'R09': 'R06', 'R11': 'R08'}
    for field in _TASK_FIELDS:
        if field in result:
            result[field] = {mapping.get(key, key): value
                             for key, value in result[field].items() if key != 'R08'}
    result['task_id_revision'] = RETAIL_TASK_ID_REVISION
    return result


def remap_task_metadata(taskmeta, task_catalog):
    result = remap_retail_task_metadata(remap_office_task_metadata(taskmeta, task_catalog), task_catalog)
    return apply_r08_instant_scan_metadata(result, task_catalog)


def apply_r08_instant_scan_metadata(taskmeta, task_catalog):
    """Keep the current completion policy when exporting the saved old scene.

    The barcode's physical identity and optics remain authored in Blender.
    The catalog selects its completion revision explicitly, so older catalogs
    and captured metadata retain their dwell and incidence policies.
    """
    result = deepcopy(taskmeta)
    if result.get('scene') != 'retail':
        return result
    rows = task_catalog['tasks'] if isinstance(task_catalog, dict) else task_catalog
    task = next((row for row in rows if row['id'] == 'R08'), {})
    revision = task.get('scoring_condition_version')
    if (revision not in (R08_INSTANT_SCAN_REVISION, R08_RAY_HIT_REVISION)
            or task.get('objects') != ['R_scanner', 'R_barcode_box']):
        return result
    goal = result.get('goals', {}).get('R08', {}).get('barcode_scan')
    if (not isinstance(goal, dict) or goal.get('scanner') != 'R_scanner'
            or goal.get('box') != 'R_barcode_box'):
        return result
    goal.update(completion_policy='optical_hit', dwell_s=0.0)
    if revision == R08_RAY_HIT_REVISION:
        goal['max_incidence_deg'] = 90.0
    result['task_condition_revision'] = revision
    return result
