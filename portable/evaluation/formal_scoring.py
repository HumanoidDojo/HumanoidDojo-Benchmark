"""Read-only Main leaderboard observer. The online monitor still controls stopping."""
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

from core import write

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'extensions/scoring/python'))
from leaderboard import (OBSERVER_REVISION, PROTOCOL, PhaseScorer, bindings, compact,
                         resolve_review, sample_step, verdict)


class _HoldSeconds(dict):
    """Remove sub-nanosecond roundoff only at exact 500 Hz boundaries."""

    def __setitem__(self, phase, seconds):
        if math.isfinite(seconds):
            nearest = round(seconds * 500) / 500
            if abs(seconds - nearest) < 1e-9:
                seconds = nearest
        super().__setitem__(phase, seconds)


def start_observer(env, observer):
    view = SimpleNamespace(model=env.model, data=env.data, task=env.task, size=env.size,
                           scene=env.scene, catalog=env.catalog, contact_information_scope='all',
                           magnet=env.magnet, whiteboard=env.whiteboard)
    instance = observer(view).start()
    # Keep the pinned source immutable. Both counters are empty at start.
    instance._durations = _HoldSeconds()
    instance._terminal_durations = _HoldSeconds()
    return instance


class LiveScorer:
    protocol = PROTOCOL
    schema = 'humanoiddojo-main-leaderboard-v1'

    def __init__(self, env, scoring_dir, root, identity):
        self.root, self.identity = Path(root), identity
        if abs(env.model.opt.timestep - .002) > 1e-10:
            raise ValueError('Leaderboard sampling requires 500 Hz physics')
        self.deadline = identity['max_control_steps'] * 10
        self.task = env.task['id']
        physical = 'cart' if self.task == 'R10' else 'main'
        scoring, observer, self.sources = bindings(physical)
        self.observer = start_observer(env, observer)
        self.origin = float(env.data.time)
        self.scorer = PhaseScorer(self.task, self.origin, scoring)
        self.step = self.samples = 0
        self.last_step = -1
        self.stream = (self.root/'stage-events.jsonl').open('x')
        try:
            self._sample()
        except BaseException:
            self.stream.close()
            raise

    def _sample(self, final=False):
        if self.scorer.sealed is not None:
            return
        self.observer.capture_step()
        observation = self.observer.observe_final() if final else self.observer.observe()
        self.stream.write(json.dumps(observation, ensure_ascii=False, allow_nan=False)+'\n')
        self.scorer.update(observation)
        self.last_step = self.step
        self.samples += 1

    def capture_step(self):
        self.step += 1
        if self.step == sample_step(self.samples):
            self._sample(final=self.step == self.deadline)

    def finish(self, reason, outcome):
        if self.step != self.last_step:
            self._sample(final=True)
        self.stream.close()
        at_deadline = self.step >= self.deadline
        snapshot = self.scorer.finish(at_deadline)
        mapping = json.loads((ROOT/'benchmark/manifests/task-numbering.json').read_text())
        episode = dict(episode_id='/'.join(str(self.identity[k]) for k in ('checkpoint', 'task', 'trial')),
                       protocol=PROTOCOL, task_id=self.task, numbering_version=mapping['runtime_version'],
                       observer_revision=OBSERVER_REVISION, start_sim_time=self.origin,
                       at_deadline=at_deadline, sources=self.sources,
                       finish_reason=snapshot['finish_reason'])
        # Copy the recorded observations without retaining a second trace in memory.
        with (self.root/'observations.jsonl').open('x') as out, (self.root/'stage-events.jsonl').open() as events:
            out.write(json.dumps(episode)[:-1]+', "observations": [')
            for i, line in enumerate(events):
                out.write((',' if i else '')+line.rstrip())
            out.write(']}\n')
        report = dict(schema=self.schema, protocol=PROTOCOL, observer_revision=OBSERVER_REVISION,
                      status=verdict(snapshot), runtime_snapshot=snapshot, sources=self.sources,
                      samples=self.samples, scored_step=self.last_step, captured_physics_steps=self.step,
                      measurement_hz=12, stop_reason=reason, online_status=outcome.get('status'),
                      evidence='observations.jsonl', event_stream='stage-events.jsonl', formal_baseline=False)
        write(self.root/'stage-score.json', report)
        return report


def _hash_state(digest, env):
    """Bind review to every physical step, including the contact solver."""
    d = env.data
    for a in (d.qpos, d.qvel, d.ctrl, d.act, d.qacc_warmstart, d.xfrc_applied,
              d.contact.geom, d.contact.efc_address, d.efc_force,
              env.magnet.previous, env.magnet.previous_drag, env.whiteboard.erased):
        digest.update(a.tobytes())


class ReviewedLiveScorer(LiveScorer):
    """Keep actuator controls so only pending episodes need a second pass."""

    def __init__(self, env, scoring_dir, root, identity):
        super().__init__(env, scoring_dir, root, identity)
        self.env = env
        # A deep copy of MjData owns an independent model. Do not call the
        # collector's wrapped env.step(), renderer or policy during review.
        self.initial = copy.deepcopy(env.data)
        self.magnet = copy.deepcopy(env.magnet)
        self.whiteboard = copy.deepcopy(env.whiteboard)
        self.controls = []
        self.trace = hashlib.sha256()
        _hash_state(self.trace, env)

    def capture_step(self):
        self.controls.append(self.env.data.ctrl.copy())
        _hash_state(self.trace, self.env)
        super().capture_step()

    def _reconstruct(self):
        import mujoco
        env = SimpleNamespace(data=self.initial, model=self.initial.model,
                              magnet=self.magnet, whiteboard=self.whiteboard,
                              task=self.env.task, scene=self.env.scene,
                              size=self.env.size, catalog=self.env.catalog)
        observer = start_observer(env, type(self.observer))
        trace = hashlib.sha256()
        _hash_state(trace, env)
        observer.capture_step()
        observations = [observer.observe()]
        for tick, ctrl in enumerate(self.controls, 1):
            # Main requests one RGB observation before each ten 50 Hz actions.
            if (tick - 1) % 100 == 0:
                mujoco.mj_forward(env.model, env.data)
            env.data.ctrl[:] = ctrl
            env.magnet.apply(env.model, env.data)
            mujoco.mj_step(env.model, env.data)
            env.whiteboard.apply(env.model, env.data)
            _hash_state(trace, env)
            observer.capture_step()
            if tick == self.step:
                observations.append(observer.observe_final())
            elif tick % 25 == 0:
                observations.append(observer.observe())
        return dict(physics_steps=self.step, trajectory_sha256=self.trace.hexdigest(),
                    reconstruction_sha256=trace.hexdigest(), observations=observations)

    def finish(self, reason, outcome):
        report = super().finish(reason, outcome)
        primary = report['runtime_snapshot']
        if primary['status'] != 'record_review' or not self.step:
            return report
        if reason in ('manual', 'system_error', 'collection_error'):
            return report
        episode_path = self.root/'observations.jsonl'
        episode = json.loads(episode_path.read_bytes())
        review = self._reconstruct()
        report['review'] = {k: v for k, v in review.items() if k != 'observations'}
        if review['trajectory_sha256'] != review['reconstruction_sha256']:
            report['review']['error'] = 'Reconstructed physics differed. Verdict remains REVIEW.'
        else:
            episode['review'] = review
            snapshot = resolve_review(episode, primary, self.scorer.scoring)
            report.update(status=verdict(snapshot), primary_snapshot=primary,
                          runtime_snapshot=snapshot)
            temp = episode_path.with_suffix('.tmp')
            temp.write_text(json.dumps(episode, ensure_ascii=False, allow_nan=False)+'\n')
            temp.replace(episode_path)
        write(self.root/'stage-score.json', report)
        return report
