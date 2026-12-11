"""Suite-aware task discovery without changing the frozen runtime registries.

Dataset folder names and paper suite names are different. Bind them explicitly
using the existing recipes, numbering map and dataset inventory, not guesses
based on folder names. Discovery does not claim a runnable model or scorer.
"""
import copy
import hashlib
import json
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
SUITES = ('main', 'dex', 'tac', 'real')


def read(path):
    return json.loads(Path(path).read_text())


def catalog(root=ROOT):
    root = Path(root)
    main = read(root / 'benchmark/public/tasks.json')
    numbering = read(root / 'benchmark/manifests/task-numbering.json')
    scoring = read(root / 'extensions/scoring/public/tasks.json')
    dataset = read(root / 'datasets/v1.0/files.json')['files']
    gripper_recipe = read(root / 'benchmark/recipes/gripper_fourmodel_smoke_20261202.json')
    real_recipe = read(root / 'benchmark/recipes/realrobot_v3_maching_20261202.json')
    dataset_views = {}
    for path in dataset:
        if path.endswith('/meta/info.json'):
            view = path.removesuffix('/meta/info.json')
            parent, hz = view.rsplit('/', 1)
            dataset_views.setdefault(parent, {})[int(hz.removesuffix('hz'))] = view

    def binding(parent):
        views = dataset_views.get(parent, {})
        return {str(fps): dict(upstream=path, storage='/'.join(
            quote(part, safe='-_.') for part in path.split('/'))) for fps, path in sorted(views.items())}

    rows = []
    for task in main['tasks']:
        public = task['task_id']
        scene = {'H': 'Apartment', 'O': 'Office', 'R': 'Retail', 'I': 'Industry'}[public[0]]
        rows.append(dict(suite='main', task_id=public, name=task['name'],
                         runtime_task_id=task['runtime_task_id'],
                         numbering_version=main['numbering_version'],
                         phases=copy.deepcopy(task['phases']),
                         dataset_views=binding(f'Humanoid-Main /{scene}/{public}'),
                         observation_action_profile='dex3-main', tactile=False,
                         scoring_protocol=main['scoring_version'],
                         acceptance='pending_end_to_end'))
    fingers = [task for task in scoring['tasks'] if task['suite'] == 'fivefinger']
    for suite, tactile in [('dex', False), ('tac', True)]:
        for task in fingers:
            rows.append(dict(suite=suite, task_id=task['task_id'], name=task['name'],
                             runtime_task_id=task['runtime_task_id'],
                             numbering_version='fivefinger-public-S01-S04',
                             phases=copy.deepcopy(task['phases']),
                             dataset_views=binding('Humanoid-Tac/five-finger/' + task['task_id']),
                             observation_action_profile='wuji-fivefinger', tactile=tactile,
                             scoring_protocol=task['scoring_version'],
                             recipe='benchmark/recipes/dex_fivefinger_newS01_20261203.json',
                             acceptance='pending_end_to_end'))
    by_main = {row['task_id']: row for row in rows if row['suite'] == 'main'}
    for internal in gripper_recipe['groups']['gripper_tactile']['tasks']:
        public = numbering['runtime_to_public'][internal]
        reference = by_main[public]
        rows.append(dict(suite='tac', task_id=public, name=reference['name'],
                         runtime_task_id=internal, numbering_version=main['numbering_version'],
                         phases=copy.deepcopy(reference['phases']),
                         dataset_views=binding('Humanoid-Dex/gripper/' + public),
                         observation_action_profile='dex3-gripper-tactile', tactile=True,
                         scoring_protocol='gripper-archive-phase-completion-v1-20261203',
                         protocol_binding='extensions/scoring/gripper-protocol.json',
                         phase_metadata_source='public task description; score with the separately locked original gripper protocol',
                         recipe='benchmark/recipes/gripper_fourmodel_smoke_20261202.json',
                         acceptance='pending_end_to_end'))
    for task in real_recipe['groups']['real_robot']['tasks']:
        rows.append(dict(suite='real', task_id=task, name=task,
                         runtime_task_id=task, numbering_version='real-robot-native',
                         phases=[], dataset_views=binding('Humanoid-Real/maching/' + task),
                         observation_action_profile='real-sonic-dex1', tactile=False,
                         scoring_protocol='not_required_real_software_and_training_workflow',
                         recipe='benchmark/recipes/realrobot_v3_maching_20261202.json',
                         acceptance='pending_software_offline_data_and_training'))
    expected = {'main': (40, 129), 'dex': (4, 12), 'tac': (8, 23), 'real': (4, 0)}
    for suite, (count, phases) in expected.items():
        subset = [row for row in rows if row['suite'] == suite]
        if len(subset) != count or sum(len(row['phases']) for row in subset) != phases:
            raise ValueError('Suite metadata count mismatch: ' + suite)
        if any(not row['dataset_views'] for row in subset):
            raise ValueError('Missing pinned dataset binding: ' + suite)
    sources = ['benchmark/public/tasks.json', 'benchmark/manifests/task-numbering.json',
               'extensions/scoring/public/tasks.json', 'datasets/v1.0/files.json',
               'benchmark/recipes/gripper_fourmodel_smoke_20261202.json',
               'benchmark/recipes/dex_fivefinger_newS01_20261203.json',
               'benchmark/recipes/realrobot_v3_maching_20261202.json',
               'extensions/scoring/gripper-protocol.json']
    return dict(schema='humanoiddojo-suite-catalog-v1', tasks=rows,
                source_sha256={name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in sources},
                note='Metadata coverage is not training, simulation, scoring or hardware acceptance.')


def resolve(suite, task_id, root=ROOT):
    if suite not in SUITES:
        raise ValueError('Unknown suite: ' + str(suite))
    for row in catalog(root)['tasks']:
        if row['suite'] == suite and row['task_id'] == task_id:
            return row
    raise ValueError(f'Unknown {suite} task: {task_id}')


def data_path(dataset_root, suite, task_id, fps, root=ROOT):
    task = resolve(suite, task_id, root)
    if str(fps) not in task['dataset_views']:
        raise ValueError(f'No pinned {fps} Hz view for {suite}/{task_id}; available: ' + ', '.join(task['dataset_views']))
    return Path(dataset_root) / task['dataset_views'][str(fps)]['storage']
