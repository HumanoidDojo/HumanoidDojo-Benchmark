"""Native functional termination only; no motion-quality engine or score writer."""
from __future__ import annotations
import math


class EpisodeTerminal(Exception):
    def __init__(self,reason,snapshot):
        super().__init__(reason)
        self.reason=reason;self.snapshot=snapshot


class TaskTerminalMonitor:
    def __init__(self,env):
        from g1_factory_scoring_backend import module
        from g1_scoring_runtime import terminal_review_ready
        scoring=module('g1_task_scoring',env.scene,env.task['id'])
        thresholds=scoring.load_thresholds(task_id=env.task['id'])
        self.scorer=scoring.TaskScorer(env.task['id'],mode='autonomous',thresholds=thresholds)
        self.observer=module('g1_scoring_observer',env.scene,env.task['id']).SceneScoringObserver(env,thresholds=thresholds)
        self.observer.defer_weak_support=env.task['id']=='R06'
        self.env=env;self.review_ready=terminal_review_ready
        self.hz=float(thresholds['values'].get('sample_hz',20));self.next_observation=-math.inf
        self.snapshot=None;self.terminal=None;self.physical_steps=0
        self.observer.start();self.scorer.start(float(env.data.time));self.observe()

    def observe(self):
        self.snapshot=self.scorer.update(self.observer.observe())
        self.next_observation=float(self.env.data.time)+1/self.hz
        if self.snapshot.get('execution_valid') is False:
            raise RuntimeError('Native terminal measurement failed: '+str(self.snapshot.get('system_error')))
        if self.snapshot.get('terminated') or self.snapshot.get('status')=='failed':
            self.terminal=EpisodeTerminal('task_failure',self.snapshot)
        elif self.snapshot.get('ready_to_finish'):
            self.terminal=EpisodeTerminal('goal_complete',self.snapshot)
        elif self.review_ready(self.snapshot):
            self.terminal=EpisodeTerminal('terminal_pending_review',self.snapshot)

    def capture_step(self):
        self.physical_steps+=1;self.observer.capture_step()
        if float(self.env.data.time)+1e-9>=self.next_observation:self.observe()
        if self.terminal:raise self.terminal

    def progress(self):
        phases=(self.snapshot or {}).get('phases',[])
        return dict(completed_phases=sum(p.get('complete') is True for p in phases),total_phases=len(phases),
            terminal_goal=(self.snapshot or {}).get('terminal'),
            terminal_monitor='native functional predicates; quality scoring deferred')
