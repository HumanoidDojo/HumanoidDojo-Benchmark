"""Small, atomic collector status records and read-only dataset totals."""
import json
import os
from pathlib import Path
import time
import uuid

HERE = Path(__file__).resolve().parent


def _read(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def _start_ticks(pid):
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return int(fields[19]) if fields[0] != 'Z' else None
    except (OSError, ValueError, IndexError):
        return None


def _session_log_init_done(dataset, epoch):
    """Read old running sessions that predate the capture status field.

    Match episode epochs to numbered SONIC sessions only when both complete
    ordered lists have the same length; otherwise report unknown.
    """
    link = _read(dataset/'meta/scene_recording/source_link.json') or {}
    manifest = link.get('manifest_path') if isinstance(link, dict) else None
    if not isinstance(manifest, str):
        return None
    manifest = Path(manifest).resolve()
    runs = (HERE/'g1-humanoidbench-teleop').resolve()
    if manifest.name != 'deferred_render_manifest.json':
        return None
    try:
        manifest.relative_to(runs)
    except ValueError:
        return None
    sessions_dir = manifest.parent/'sessions'
    history = dataset/'meta/simulation_sessions.jsonl'
    if not sessions_dir.is_dir() or not history.is_file():
        return None
    sessions = sorted(path for path in sessions_dir.iterdir()
                      if path.is_dir() and len(path.name) == 3 and path.name.isdecimal())
    epochs = []
    seen = set()
    try:
        for line in history.read_text(encoding='utf-8').splitlines():
            packet = json.loads(line)
            value = packet.get('epoch')
            if isinstance(value, str) and value not in seen:
                epochs.append(value)
                seen.add(value)
    except (OSError, ValueError):
        return None
    if epoch not in epochs:
        return None
    if len(epochs) == len(sessions) + 1 and epoch == epochs[-1]:
        # The newest episode has been announced, but SONIC never created its
        # session log (for example, startup failed before Init Done).
        return False
    if len(epochs) != len(sessions):
        return None
    log = sessions[epochs.index(epoch)]/'sonic.log'
    try:
        with log.open('rb') as stream:
            return b'Init Done' in stream.read(131072)
    except OSError:
        return None


class CollectionStatus:
    def __init__(self, dataset):
        self.path = Path(dataset).resolve()/'meta/collection_status.json'
        self.record = {'schema_version': 1, 'dataset': str(Path(dataset).resolve()),
                       'scene': os.environ.get('G1_COLLECTION_SCENE'),
                       'task': os.environ.get('G1_COLLECTION_TASK'),
                       'appearance_profile': None,
                       'pid': os.getpid(), 'proc_start_ticks': _start_ticks(os.getpid()),
                       'started_unix_s': time.time(), 'active': True,
                       'simulation_epoch': None, 'simulation_state': 'waiting',
                       'episode_index': 0, 'recording_state': 'idle', 'decision': None,
                       'sonic_init_done': None, 'collection_paused': False}
        self._publish()

    def _publish(self):
        self.record['updated_unix_s'] = time.time()
        _write(self.path, self.record)

    def boundary(self, epoch, simulation_state, episode_index, sonic_init_done=None,
                 collection_paused=None, scene=None, task=None, appearance_profile=None):
        changed = epoch != self.record['simulation_epoch']
        if changed:
            self.record.update(simulation_epoch=epoch, episode_index=int(episode_index),
                               recording_state='idle', decision=None, sonic_init_done=None,
                               collection_paused=False)
        init_changed = False
        if isinstance(sonic_init_done, bool) and (sonic_init_done or self.record['sonic_init_done'] is None):
            init_changed = sonic_init_done != self.record['sonic_init_done']
            self.record['sonic_init_done'] = sonic_init_done
        paused_changed = (isinstance(collection_paused, bool)
                          and collection_paused != self.record['collection_paused'])
        if isinstance(collection_paused, bool):
            self.record['collection_paused'] = collection_paused
        metadata_changed = False
        for key, value in (('scene', scene), ('task', task),
                           ('appearance_profile', appearance_profile)):
            if isinstance(value, str) and value and value != self.record.get(key):
                self.record[key] = value
                metadata_changed = True
        if changed or init_changed or paused_changed or metadata_changed or simulation_state != self.record['simulation_state']:
            self.record['simulation_state'] = simulation_state
            self._publish()

    def paused(self, value):
        """Report capture pause independently of the retained recording state."""
        if isinstance(value, bool) and value != self.record['collection_paused']:
            self.record['collection_paused'] = value
            self._publish()

    def recording(self, state, episode_index):
        status = {'recording': 'recording', 'need_to_save': 'saving'}.get(state)
        if status is None:
            return
        if (status != self.record['recording_state']
                or int(episode_index) != self.record['episode_index']):
            self.record.update(episode_index=int(episode_index), recording_state=status,
                               decision=None)
            self._publish()

    def saved(self, episode_index, discarded):
        self.record.update(episode_index=int(episode_index), recording_state='finished',
                           decision='discarded' if discarded else 'saved')
        self._publish()

    def close(self):
        self.record['active'] = False
        self._publish()


def collection_overview(root):
    """Count saved episodes by scene, task and their actual appearance."""
    root = Path(root).resolve()
    scenes = {}
    groups = {}
    statuses = []
    for dataset in root.iterdir() if root.is_dir() else ():
        if not dataset.is_dir():
            continue
        info = _read(dataset/'meta/info.json')
        if not isinstance(info, dict):
            continue
        source = _read(dataset/'meta/scene_recording/source.json') or {}
        status = _read(dataset/'meta/collection_status.json') or {}
        if not isinstance(source, dict) or not isinstance(status, dict):
            continue
        scene = source.get('scene') or status.get('scene')
        if not isinstance(scene, str) or not scene:
            continue
        try:
            total = max(0, int(info.get('total_episodes') or 0))
        except (TypeError, ValueError):
            continue
        discarded_indices = info.get('discarded_episode_indices', [])
        if not isinstance(discarded_indices, list):
            discarded_indices = []
        discarded = {index for index in discarded_indices
                     if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < total}
        saved = total-len(discarded)
        row = scenes.setdefault(scene, {'scene': scene, 'saved': 0, 'discarded': 0,
                                        'total': 0, 'datasets': 0})
        row['saved'] += saved
        row['discarded'] += len(discarded)
        row['total'] += total
        row['datasets'] += 1
        task = source.get('task') or status.get('task') or 'unknown'
        if not isinstance(task, str) or not task:
            task = 'unknown'
        render = _read(dataset/'meta/deferred_render.json') or {}
        episodes = render.get('episodes', {}) if isinstance(render, dict) else {}
        if not isinstance(episodes, dict):
            episodes = {}
        variable = source.get('appearance_policy') in ('random_per_reset', 'manual_switch')
        dataset_groups = set()
        for index in range(total):
            episode = episodes.get(str(index), {})
            profile = episode.get('appearance_profile') if isinstance(episode, dict) else None
            if not profile and not variable:
                appearance = source.get('scene_appearance')
                profile = source.get('appearance_profile') or (appearance.get('profile')
                    if isinstance(appearance, dict) else None) or status.get('appearance_profile')
            if not isinstance(profile, str) or not profile:
                profile = 'unknown'
            key = (scene, task, profile)
            group = groups.setdefault(key, {'scene': scene, 'task': task,
                                            'appearance_profile': profile, 'saved': 0,
                                            'discarded': 0, 'total': 0, 'datasets': 0})
            group['total'] += 1
            group['discarded' if index in discarded else 'saved'] += 1
            dataset_groups.add(key)
        for key in dataset_groups:
            groups[key]['datasets'] += 1
        if status:
            status = dict(status)
            status['scene'] = scene
            status['task'] = task
            if status.get('sonic_init_done') is None:
                inferred = _session_log_init_done(dataset, status.get('simulation_epoch'))
                if inferred is not None:
                    status['sonic_init_done'] = inferred
                    status['sonic_init_source'] = 'session_log'
            status['active'] = bool(status.get('active') and status.get('pid')
                                    and status.get('proc_start_ticks') is not None
                                    and _start_ticks(status['pid']) == status.get('proc_start_ticks'))
            statuses.append(status)
    current = max(statuses, key=lambda item: (item['active'], item.get('started_unix_s', 0)), default=None)
    totals = {key: sum(row[key] for row in scenes.values())
              for key in ('saved', 'discarded', 'total', 'datasets')}
    return {'current': current, 'totals': totals,
            'scenes': sorted(scenes.values(), key=lambda row: row['scene']),
            'groups': sorted(groups.values(), key=lambda row: (row['scene'], row['task'], row['appearance_profile'])),
            'dataset_root': str(root), 'count_definition': 'saved episodes excluding discarded indices'}
