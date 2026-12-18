"""Main leaderboard phase scoring for live physics and recorded observations."""
import builtins
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from types import ModuleType

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parents[1]
PROTOCOL = 'phase-completion-v1-20261203'


@lru_cache(maxsize=None)
def bindings(physical=None):
    """Keep the frozen scorer separate from the collector's older g1_* imports."""
    lock = json.loads((PACKAGE/'source-lock.json').read_text())
    sources = {PACKAGE/row['path']: row['sha256'] for row in lock['files']
               if row['path'].startswith(('vendor/full40/g1_', 'vendor/full40/configs/'))}
    modules = [PACKAGE/'vendor/full40'/(name+'.py') for name in
               ('g1_scoring_copy', 'g1_phase_completion', 'g1_equal_quality', 'g1_task_scoring')]
    if physical:
        tools = ROOT/'runtime/scene-bundles/full40-render-control/runtime_assets/tools'
        pins = json.loads((PACKAGE/'vendor/gripper/scorer-pins.json').read_text())
        observer = PACKAGE/'vendor/gripper/physical/source/robocasa-tools/g1_scoring_observer.py'
        visibility = tools/'g1_contact_visibility.py'
        if physical in ('factory', 'cart'):
            manifest = json.loads((ROOT/'resources/scene-bundles/full40-render-control.json').read_text())
            assets = {ROOT/r['source']: r['sha256'] for r in manifest['code_files']}
        if physical == 'factory':
            # Preserve the migrated industrial part tasks' source-bin predicates.
            observer = tools/'factory_scoring_20261123/g1_scoring_observer.py'
            visibility = observer.with_name('g1_contact_visibility.py')
            sources.update({p: assets[p] for p in (observer, visibility)})
        else:
            for p in (observer, visibility):
                sources[p] = pins['robocasa-tools/'+p.name]
        if physical == 'cart':
            cart = tools/'g1_r10_cart_scoring.py'
            sources[cart] = assets[cart]
            modules.append(cart)
        modules.extend([visibility, observer])

    private = {}

    def local_import(name, *args, **kwargs):
        if name in private:
            return private[name]
        return builtins.__import__(name, *args, **kwargs)

    for path, expected in sources.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Scoring source mismatch: '+str(path))
    for path in modules:
        module = ModuleType(path.stem)
        module.__file__ = str(path)
        module.__dict__['__builtins__'] = dict(vars(builtins), __import__=local_import)
        exec(compile(path.read_bytes(), str(path), 'exec'), module.__dict__)
        private[path.stem] = module
    observer_class = private['g1_scoring_observer'].SceneScoringObserver if physical else None
    return (private['g1_task_scoring'], observer_class,
            {str(p.relative_to(ROOT)): digest for p, digest in sources.items()})


def sample_step(index):
    """Round each 12 Hz timestamp independently to the 500 Hz physics grid."""
    return (2 * index * 500 + 12) // 24


def verdict(snapshot):
    if snapshot.get('official_score') is None or snapshot.get('status') not in ('success', 'failed'):
        return 'REVIEW'
    return 'SUCCESS' if snapshot['success'] else 'FAILURE'


class PhaseScorer:
    def __init__(self, task, start, scoring):
        self.scoring = scoring
        self.scorer = scoring.TaskScorer(task, mode='autonomous')
        self.scorer.start(start)
        self.sealed = None
        self.last = None

    def update(self, observation):
        if self.sealed is not None:
            raise ValueError('Observation after irreversible termination')
        self.last = observation
        state = self.scorer.update(observation)
        if state.get('execution_valid') is False:
            self.sealed = self._snapshot('system_error')
        elif state.get('terminated'):
            self.sealed = self._snapshot('terminated')
        self.ready = state.get('ready_to_finish') and observation.get('terminal') and all(
            p.get('complete') for p in observation['phases'].values())

    def _snapshot(self, reason):
        snap = self.scorer.finish(reason, invalid=self.last.get('valid') is False)
        # The historical archive finalizer checks retained goals at the last
        # observation, including objects that were acquired and later lost.
        for phase in snap['phases']:
            value = self.last['phases'].get(phase['id'])
            phase['complete'] = None if not value or value.get('available') is False else value['complete']
            if value:
                phase['evidence'] = value.get('evidence')
        snap = self.scoring._refresh(snap)
        if any(v.get('required', True) for v in snap.get('unavailable', [])):
            snap['official_score'] = None
        return snap

    def finish(self, at_deadline):
        if self.last is None:
            raise ValueError('Empty leaderboard evidence')
        if self.sealed is None:
            reason = 'completed' if self.ready else 'timeout' if at_deadline else 'archive_end'
            self.sealed = self._snapshot(reason)
        return self.sealed


def replay(episode):
    """Replay explicitly versioned Main observations without a physics runtime."""
    scoring, _, sources = bindings()
    if any(episode['sources'].get(k) != v for k, v in sources.items()):
        raise ValueError('Leaderboard scoring source mismatch')
    scorer = PhaseScorer(episode['task_id'], episode['start_sim_time'], scoring)
    for observation in episode['observations']:
        scorer.update(observation)
    return scorer.finish(episode['at_deadline'])


def compact(report):
    if report.get('protocol') != PROTOCOL or report.get('status') == 'unavailable':
        raise ValueError(report.get('error') or 'Missing leaderboard evidence')
    snap = report['runtime_snapshot']
    status = verdict(snap)
    if report['status'] != status or snap['scoring_version'] != PROTOCOL:
        raise ValueError('Inconsistent leaderboard verdict')
    return dict(protocol=PROTOCOL, status=status, success=snap['success'] if status != 'REVIEW' else None,
                official_score=snap['official_score'], phases=[p['complete'] for p in snap['phases']])
