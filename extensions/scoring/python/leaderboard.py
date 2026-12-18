"""Main leaderboard phase scoring for live physics and recorded observations."""
import builtins
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from types import ModuleType

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parents[1]
PROTOCOL = 'phase-completion-v1-20261203'
OBSERVER_REVISION = 'main-grid-v2'


@lru_cache(maxsize=None)
def bindings(physical=None, *, legacy=False, load_observer=True):
    """Keep the frozen scorer separate from the collector's older g1_* imports."""
    lock = json.loads((PACKAGE/'source-lock.json').read_text())
    sources = {PACKAGE/row['path']: row['sha256'] for row in lock['files']
               if row['path'].startswith(('vendor/full40/g1_', 'vendor/full40/configs/'))}
    modules = [PACKAGE/'vendor/full40'/(name+'.py') for name in
               ('g1_scoring_copy', 'g1_phase_completion', 'g1_equal_quality', 'g1_task_scoring')]
    if physical not in (None, 'main', 'cart', 'factory'):
        raise ValueError('Unknown Main observer binding')
    if physical:
        tools = ROOT/'runtime/scene-bundles/full40-render-control/runtime_assets/tools'
        pins = json.loads((PACKAGE/'vendor/gripper/scorer-pins.json').read_text())
        observer = PACKAGE/'vendor/gripper/physical/source/robocasa-tools/g1_scoring_observer.py'
        visibility = tools/'g1_contact_visibility.py'
        # Factory uses the same pinned observer and contact rules as every
        # other Main task. The collector's source-bin router is online only.
        for p in (observer, visibility):
            sources[p] = pins['robocasa-tools/'+p.name]
        if physical == 'cart':
            manifest = json.loads((ROOT/'resources/scene-bundles/full40-render-control.json').read_text())
            assets = {ROOT/r['source']: r['sha256'] for r in manifest['code_files']}
            cart = tools/'g1_r10_cart_scoring.py'
            sources[cart] = assets[cart]
            if load_observer:
                modules.append(cart)
        if load_observer:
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
        # The archive used Python 3.12 compensated summation. Only the
        # private phase-budget module needs this on older interpreters.
        if path.stem == 'g1_phase_completion' and not legacy:
            module.sum = math.fsum
        module.__dict__['__builtins__'] = dict(vars(builtins), __import__=local_import)
        exec(compile(path.read_bytes(), str(path), 'exec'), module.__dict__)
        private[path.stem] = module
    observer_class = private['g1_scoring_observer'].SceneScoringObserver if physical and load_observer else None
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


def resolve_review(episode, primary, scoring):
    """Re-score verified dense evidence only for a terminal/process conflict."""
    review = episode['review']
    if primary['status'] != 'record_review' or episode.get('observer_revision') != OBSERVER_REVISION:
        raise ValueError('Unexpected full-rate review')
    steps = review['physics_steps']
    start = episode['start_sim_time']
    last = episode['observations'][-1]
    if (type(steps) is not int or steps < 1 or not math.isfinite(start)
            or not math.isclose(last['sim_time'] - start, steps / 500, abs_tol=1e-8, rel_tol=0)
            or review['trajectory_sha256'] != review['reconstruction_sha256']
            or len(bytes.fromhex(review['trajectory_sha256'])) != 32):
        raise ValueError('Review does not cover the recorded episode')
    observations = review['observations']
    if len(observations) != (steps + 24) // 25 + 1:
        raise ValueError('Missing review samples')
    sc = PhaseScorer(episode['task_id'], start, scoring)
    for index, obs in enumerate(observations):
        tick = min(index * 25, steps)
        if (obs['task_id'] != episode['task_id']
                or not math.isclose(obs['sim_time'] - start, tick / 500, abs_tol=1e-8, rel_tol=0)
                or obs['metrics']['capture_calls'] != tick + 1
                or not 0 <= obs['metrics']['max_capture_dt_s'] <= .002000001):
            raise ValueError('Review requires a continuous 500 Hz capture and 20 Hz observations')
        if sc.sealed is None:
            sc.update(obs)
    snap = sc.finish(episode['at_deadline'])
    if snap['status'] != 'record_review':
        return snap
    # A terminal state alone cannot replace a missing process phase. Never
    # convert unavailable evidence, invalid runs or uncertain flags to failures.
    if (snap['execution_valid'] is not True or snap['constraints_ok'] is not True
            or snap['terminal'] is not True or snap['terminated'] is not False
            or any(p['complete'] is None for p in snap['phases'])
            or any(v.get('required', True) for v in snap.get('unavailable', []))):
        return snap
    return scoring.apply_review(snap, dict(
        reviewer='Verified full-rate replay', terminated=True,
        disposition='confirmed_incomplete_execution_at_sealed_archive_end',
        note='Verified physics replay ended with incomplete required process phases.'))


def verified_scoring(episode):
    """Check the actual observer and contact pins even on a CPU-only reader."""
    revision = episode.get('observer_revision')
    if revision not in (None, OBSERVER_REVISION):
        raise ValueError('Unsupported leaderboard observer revision')
    if revision is None:
        scoring, _, sources = bindings(legacy=True)
    else:
        physical = 'cart' if episode['task_id'] == 'R10' else 'main'
        scoring, _, sources = bindings(physical, load_observer=False)
    if any(episode['sources'].get(k) != v for k, v in sources.items()):
        raise ValueError('Leaderboard scoring source mismatch')
    return scoring


def replay(episode):
    """Replay explicitly versioned Main observations without a physics runtime."""
    scoring = verified_scoring(episode)
    scorer = PhaseScorer(episode['task_id'], episode['start_sim_time'], scoring)
    for observation in episode['observations']:
        scorer.update(observation)
    primary = scorer.finish(episode['at_deadline'])
    return resolve_review(episode, primary, scoring) if 'review' in episode else primary


def compact(report):
    if report.get('protocol') != PROTOCOL or report.get('status') == 'unavailable':
        raise ValueError(report.get('error') or 'Missing leaderboard evidence')
    snap = report['runtime_snapshot']
    if report.get('observer_revision') is not None:
        verified_scoring(dict(report, task_id=snap['task_id']))
    status = verdict(snap)
    if report['status'] != status or snap['scoring_version'] != PROTOCOL:
        raise ValueError('Inconsistent leaderboard verdict')
    return dict(protocol=PROTOCOL, status=status, success=snap['success'] if status != 'REVIEW' else None,
                official_score=snap['official_score'], phases=[p['complete'] for p in snap['phases']])
