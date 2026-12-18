"""Auxiliary Main phase evidence; the original outcome remains the stop authority.

The original physical observer is called after every real physics step, with
geometry sampled at its original threshold cadence. No reset/forward/step or
controller is invoked here. This is phase-completion scoring, not a replacement
for the separately versioned terminal-only protocol or a motion-quality trace.
"""
import copy
import builtins
import hashlib
import importlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import types

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = 'installed-main-phase-completion-outcome-tap-v1'


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, row):
    path = Path(path)
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(row, ensure_ascii=False, allow_nan=False, indent=2)+'\n')
    temp.replace(path)


def _bindings(env, scoring_dir):
    """Use only the pinned installed rules, including the factory remap router."""
    folder = Path(scoring_dir).resolve(strict=True)
    lock = json.loads((ROOT/'extensions/scoring/current-source-lock.json').read_text())
    expected, humanoid_sources, camera_assets = {}, {}, set()

    def register(path, digest):
        if '/runtime_assets/tools/' in path:
            expected.setdefault(path.split('/runtime_assets/tools/', 1)[1], set()).add(digest)
        if '/runtime_assets/humanoidbench/' in path:
            humanoid_sources.setdefault(path.split('/runtime_assets/humanoidbench/', 1)[1], set()).add(digest)

    provenance = json.loads((ROOT/'portable/xr1_h01/source-provenance.json').read_text())
    for row in provenance['files']:
        register(row['path'], row['source_sha256'])
    for manifest in ('xr1-h01-741-v1', 'full40-render-control'):
        metadata = json.loads((ROOT/f'resources/scene-bundles/{manifest}.json').read_text())
        for row in metadata['code_files']:
            register(row['path'], row['sha256'])
        for row in metadata['asset_files']:
            if row['path'].endswith('/camera_mounts/wrist_cameras.json'):
                camera_assets.add(row['sha256'])
    for row in lock['files']:
        if row['path'].startswith('configs/'):
            if _sha(folder/row['path']) != row['sha256']:
                raise ValueError('Installed physical rubric/thresholds differ: '+row['path'])
    sys.path.insert(0, str(folder))
    backend = importlib.import_module('g1_factory_scoring_backend')
    observer = backend.module('g1_scoring_observer', env.scene, env.task['id'])
    # The XR1 outcome runtime intentionally retains its original older
    # TaskScorer. Load the CLI's pinned phase core without replacing any of its
    # global g1_* imports. Each module executes its original source bytes with
    # a private import resolver for just its pure scoring dependencies.
    spec = importlib.util.spec_from_file_location('_dojo_stage_sources', ROOT/'extensions/scoring/python/sources.py')
    source_loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source_loader)
    core_folder = source_loader.prepare_main()
    private = {}

    def load(name, path):
        module = types.ModuleType('_dojo_stage_'+name)
        module.__file__ = str(path)
        def local_import(import_name, *args, **kwargs):
            if import_name in private:
                return private[import_name]
            return builtins.__import__(import_name, *args, **kwargs)
        module.__dict__['__builtins__'] = dict(vars(builtins), __import__=local_import)
        exec(compile(path.read_bytes(), str(path), 'exec'), module.__dict__)
        private[name] = module
        return module

    for name in ('g1_scoring_copy', 'g1_phase_completion', 'g1_equal_quality', 'g1_task_scoring'):
        load(name, core_folder/(name+'.py'))
    runtime_path = ROOT/'runtime/scene-bundles/full40-render-control/runtime_assets/tools/g1_scoring_runtime.py'
    if _sha(runtime_path) not in expected['g1_scoring_runtime.py']:
        raise ValueError('Unpinned phase lifecycle source')
    runtime = load('g1_scoring_runtime', runtime_path)
    scoring = private['g1_task_scoring']
    sources = {'phase_core/'+row['path']: row['sha256'] for row in lock['files']
               if row['path'].startswith(('g1_', 'configs/'))}
    sources['phase_core/g1_scoring_runtime.py'] = _sha(runtime_path)
    sources['physical/source-provenance.json'] = _sha(ROOT/'portable/xr1_h01/source-provenance.json')

    def verify_imports():
        for module in list(sys.modules.values()):
            source = getattr(module, '__file__', None)
            if not source:
                continue
            path = Path(source).resolve()
            if path.is_relative_to(folder):
                relative = path.relative_to(folder).as_posix()
                if relative.endswith('.py'):
                    digest = _sha(path)
                    if relative not in expected or digest not in expected[relative]:
                        raise ValueError('Unpinned imported scoring source: '+str(path))
                    sources['physical/'+relative] = digest
            elif getattr(module, '__name__', '').startswith('humanoidbench') and path.suffix == '.py':
                name = module.__name__.replace('.', '/')
                relative = name+'/__init__.py' if path.name == '__init__.py' else name+'.py'
                digest = _sha(path)
                if relative not in humanoid_sources or digest not in humanoid_sources[relative]:
                    raise ValueError('Unpinned imported physical helper: '+str(path))
                sources['physical/'+relative] = digest
        for module in (backend, observer):
            if not Path(module.__file__).resolve().is_relative_to(folder):
                raise ValueError('Foreign scoring module: '+module.__name__)
        for name, module in list(sys.modules.items()):
            if name.endswith('g1_wrist_camera_mounts'):
                digest = _sha(Path(module.MOUNTS)/'wrist_cameras.json')
                if digest not in camera_assets:
                    raise ValueError('Unpinned physical observer camera configuration')
                sources['physical/wrist_cameras.json'] = digest
        # Keep the private materialization alive for scorer config reads.
        assert source_loader._main_workspace is not None
        return dict(sources)

    verify_imports()
    return scoring, observer.SceneScoringObserver, runtime.terminal_review_ready, verify_imports


class StageObserver:
    def __init__(self, env, scoring_dir, output_dir, identity, *, binding_factory=_bindings):
        self.env, self.root, self.identity = env, Path(output_dir), dict(identity)
        scoring, observer_class, self.review_ready, self.verify_sources = binding_factory(env, scoring_dir)
        self.thresholds = scoring.load_thresholds(task_id=env.task['id'])
        self.hz = float(self.thresholds.get('values', self.thresholds).get('sample_hz', 20.))
        if not math.isfinite(self.hz) or self.hz <= 0:
            raise ValueError('Invalid original observation frequency')
        self.scorer = scoring.TaskScorer(env.task['id'], mode='autonomous', thresholds=self.thresholds)
        self.observer = observer_class(env, thresholds=self.thresholds)
        self.observer.start()
        self.verify_sources()
        self.observer.defer_weak_support = env.task['id'] == 'R06'
        self.auto_finish = env.task.get('auto_finish_on_success', True)
        if type(self.auto_finish) is not bool:
            raise ValueError('auto_finish_on_success must be boolean')
        self.origin = float(env.data.time)
        self.scorer.start(self.origin)
        self.events, self.last = [], {}
        self.steps, self.next_sample = 0, -math.inf
        self.finished, self.invalid, self.finish_reason = False, False, None
        self.report = None
        self.observer_cost_s = 0.
        self.stream = (self.root/'stage-events.jsonl').open('x')
        try:
            self._sample()
        except BaseException:
            self.stream.close()
            raise

    def _update(self, observation):
        observation = copy.deepcopy(observation)
        self.events.append(observation)
        self.stream.write(json.dumps(observation, ensure_ascii=False, allow_nan=False)+'\n')
        self.last = observation
        return self.scorer.update(observation)

    def _seal(self, reason, invalid=False):
        if self.finished:
            return
        now = float(self.env.data.time)
        previous = self.scorer.snapshot().get('sim_time')
        if math.isfinite(now) and (previous is None or now >= previous):
            # Original ScoringRuntime.finish advances the clock only: it does
            # not manufacture another physical/geometry sample at shutdown.
            self._update({'sim_time': now})
        else:
            invalid, reason = True, 'system_error'
        self.finish_reason, self.invalid = reason, invalid
        self.scorer.finish(reason, invalid=invalid)
        self.finished = True

    def _sample(self):
        if self.finished:
            return
        now = float(self.env.data.time)
        if now+1e-9 < self.next_sample:
            return
        snapshot = self._update(self.observer.observe())
        self.next_sample = now+1/self.hz
        if snapshot.get('execution_valid') is False:
            self._seal('system_error', True)
        elif snapshot.get('terminated') or snapshot.get('status') == 'failed':
            self._seal('terminated')
        elif self.auto_finish and snapshot.get('ready_to_finish'):
            self._seal('completed')
        elif self.auto_finish and self.review_ready(snapshot):
            self._seal('terminal_pending_review')

    def capture_step(self):
        if self.finished:
            return
        started = time.perf_counter()
        self.steps += 1
        self.observer.capture_step()
        # Same per-physics safety cache gate as ScoringRuntime, without asking
        # its finish() result to alter the independently controlled episode.
        now = float(self.env.data.time)
        system_error = getattr(self.observer, '_system_error', None)
        events = getattr(self.observer, 'events', {})
        fatal = list(events.values()) if isinstance(events, dict) else list(events)
        constraints = getattr(self.observer, 'constraints_ok', None)
        invalid = bool(system_error) or not math.isfinite(now)
        if invalid or fatal or constraints is False:
            observation = copy.deepcopy(self.last)
            observation.update(sim_time=now, fatal_events=copy.deepcopy(fatal))
            if constraints is not None:
                observation['constraints_ok'] = constraints
            observation['constraint_evidence'] = copy.deepcopy(getattr(self.observer, 'constraint_evidence', {}))
            if invalid:
                observation.update(valid=False, system_error=copy.deepcopy(system_error or {
                    'code': 'nonfinite_state', 'message': 'MuJoCo simulation time is nonfinite'}))
            self._update(observation)
            self._seal('system_error' if invalid else 'terminated', invalid)
        else:
            self._sample()
        self.observer_cost_s += time.perf_counter()-started

    def finish(self, reason, terminal_result=None):
        if self.report is not None:
            return self.report
        if not self.finished:
            self._seal({'deadline': 'control_step_limit', 'manual': 'user_stop'}.get(reason, reason),
                       invalid=reason == 'system_error')
        self.stream.close()
        source_hashes = self.verify_sources()
        mapping = json.loads((ROOT/'benchmark/manifests/task-numbering.json').read_text())
        episode_id = '/'.join(str(self.identity.get(k, 'unknown')) for k in ('checkpoint', 'task', 'trial'))
        episode = dict(episode_id=episode_id, task_id=self.env.task['id'],
                       numbering_version=mapping['runtime_version'], start_sim_time=self.origin,
                       observations=self.events, finish_reason=self.finish_reason, invalid=self.invalid)
        path = self.root/'observations.jsonl'
        with path.open('x') as stream:
            stream.write(json.dumps(episode, ensure_ascii=False, allow_nan=False)+'\n')
        report = dict(schema='humanoiddojo-auxiliary-stage-score-v1', protocol=PROTOCOL,
                      status='completed', runtime_snapshot=self.scorer.snapshot(),
                      source_sha256=source_hashes, source_manifest_sha256=_sha(ROOT/'extensions/scoring/current-source-lock.json'),
                      numbering_manifest_sha256=_sha(ROOT/'benchmark/manifests/task-numbering.json'),
                      captured_physics_steps=self.steps, measurement_hz=self.hz,
                      observer_wall_seconds=self.observer_cost_s, evidence='observations.jsonl',
                      event_stream='stage-events.jsonl', terminal_outcome_is_separate=True,
                      terminal_status=(terminal_result or {}).get('status'),
                      motion_quality_trace_captured=False, formal_baseline=False,
                      quality_and_recoverable_diagnostics_complete=False,
                      scope='Phase completion on original outcome-controlled episode; no control or termination authority')
        _write(self.root/'stage-score.json', report)
        self.report = report
        return report


def install_outcome_tap(outcome_module, scoring_dir, *, observer_class=StageObserver):
    """Wrap its public callbacks; return a restore function for the caller.

    Auxiliary exceptions are recorded as unavailable, never promoted to a
    score, and never suppress the original exception/result/termination.
    """
    original = outcome_module.OutcomeMonitor

    class ObservedOutcome(original):
        def __init__(self, env, root, identity, case, asset):
            self._stage = None
            self._stage_error = None
            self._stage_sealed = False
            super().__init__(env, root, identity, case, asset)
            try:
                self._stage = observer_class(env, scoring_dir, root, identity)
            except Exception as error:
                self._stage_failed(error)

        def _stage_failed(self, error):
            self._stage_error = type(error).__name__+': '+str(error)
            try:
                if getattr(self._stage, 'stream', None) is not None:
                    self._stage.stream.close()
                _write(Path(self.root)/'stage-score.json', dict(
                    schema=getattr(observer_class, 'schema', 'humanoiddojo-auxiliary-stage-score-v1'),
                    protocol=getattr(observer_class, 'protocol', PROTOCOL), status='unavailable', error=self._stage_error,
                    terminal_outcome_is_separate=True, formal_baseline=False))
            except Exception:
                pass

        def capture_step(self):
            # The terminal check may raise EpisodeTerminal on the final step;
            # observe it before that original callback without swallowing it.
            if self._stage is not None and self._stage_error is None:
                try:
                    self._stage.capture_step()
                except Exception as error:
                    self._stage_failed(error)
            return super().capture_step()

        def close(self, reason):
            result = super().close(reason)
            if self._stage is not None and self._stage_error is None and not self._stage_sealed:
                try:
                    self._stage.finish(reason, result)
                    self._stage_sealed = True
                except Exception as error:
                    self._stage_failed(error)
            return result

    outcome_module.OutcomeMonitor = ObservedOutcome

    def restore():
        outcome_module.OutcomeMonitor = original
    return restore
