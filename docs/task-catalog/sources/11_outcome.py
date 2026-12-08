"""Binary end-of-episode adjudication for the four GuoBench G1 + Wuji tasks."""
from collections import deque
from dataclasses import dataclass
import math
import numpy as np

from .original import g1_coffee_observer as coffee
from .original import g1_grill_observer as grill
from .original import g1_oden_observer as oden
from .original import g1_sweep_observer as sweep


@dataclass(frozen=True)
class Outcome:
    success: bool
    reason: str
    physics_steps: int
    sim_time: float


class SweepEnd:
    """Only the brush-driven front entry and the final supported, stable hold."""
    def __init__(self, observer):
        self.obs = observer
        self.previous_ball = None
        self.front_seen = False
        self.entered = False
        self.last_push = -math.inf
        self.hand_seen = {'pan': -math.inf, 'brush': -math.inf}
        self.hold = deque()
        self.held_seconds = self.energy = 0.0

    def tool_control(self, f, now):
        cfg = sweep.CONFIG
        present = {}
        for tool, side in [('pan','left'), ('brush','right')]:
            forces = f['hand_force'][tool]
            if forces[side] > .005 and forces[side] >= .5 * sum(forces.values()):
                self.hand_seen[tool] = now
                present[tool] = True
                continue
            relation = f['control_relation'][tool]
            present[tool] = (now-self.hand_seen[tool] <= cfg['control_dropout_max_s']+1e-9
                and f['control_near_distance'][tool] <= cfg['dropout_distance_m']
                and sum(forces.values()) <= cfg['grasp_force_n']
                and relation['translation_m'] <= cfg['control_pose_translation_m']
                and relation['rotation_rad'] <= cfg['control_pose_rotation_rad']
                and relation['hand_shape_rad'] <= cfg['control_hand_shape_rad'])
        return all(present.values())

    def read(self, dt):
        f = self.obs.measure()
        return self.evaluate(f, dt)

    def evaluate(self, f, dt):
        cfg = sweep.CONFIG
        if not f['termination']['available']:
            raise ValueError('Missing swept-object or balance evidence')
        if self.obs._check_termination(f):
            return self.obs.failure, False
        now = f['time']
        local = np.asarray(f['ball_local'])
        world = np.asarray(f['ball_world'])
        r = f['ball_radius']
        tol = cfg['geometry_tolerance_m']
        controlled = self.tool_control(f, now)
        continuous = (self.previous_ball is not None and dt <= .05
                      and np.linalg.norm(world-self.previous_ball) < .025)
        self.previous_ball = world.copy()
        inside = f['containment_violation_m'] <= tol
        raw_support = f['floor_support_force'] > cfg['support_force_n']
        if raw_support:
            self.obs.last_floor = now
        supported = (raw_support or (now-self.obs.last_floor <= cfg['support_dropout_max_s']+1e-9
                                     and f['floor_distance_m'] <= cfg['support_distance_m']))
        xmin,xmax,ymin,ymax,height = f['table_bounds']
        off_table = not (xmin-.02 <= world[0] <= xmax+.02 and ymin-.02 <= world[1] <= ymax+.02)
        if f['hand_ball_force'] > 1e-5:
            return 'direct_hand_ball_contact', False
        if (world[2] < height-.08 or off_table) and not (inside and supported):
            return 'ball_left_table', False

        if controlled:
            if local[1] < -r:
                self.front_seen = True
            if f['bristle_force'] > 1e-5 and np.linalg.norm(f['ball_world_velocity']) > .001:
                self.last_push = now
            low_front = (-r-tol <= local[1] <= r+tol
                         and abs(local[0])+r <= f['floor_half_width_m']+tol
                         and -tol <= local[2]-r <= cfg['entry_height_max_m'])
            if (self.front_seen and low_front and continuous
                    and now-self.last_push <= cfg['front_contact_window_s']):
                self.entered = True
        if self.entered and local[1] < -r:
            self.entered = False
            self.front_seen = True

        if not (self.entered and controlled and inside and supported and continuous):
            self.hold.clear()
            self.held_seconds = self.energy = 0.0
            return None, False
        energy = dt*f['relative_speed']**2
        self.hold.append((now,dt,energy))
        self.held_seconds += dt
        self.energy += energy
        while self.hold and self.hold[0][0] <= now-cfg['stable_s']+1e-9:
            _, older_dt, older_energy = self.hold.popleft()
            self.held_seconds -= older_dt
            self.energy -= older_energy
        stable = (self.held_seconds+1e-9 >= cfg['stable_s']
                  and math.sqrt(max(0.0,self.energy)/self.held_seconds) <= cfg['relative_speed_max_m_s'])
        return None, stable


class TerminalJudge:
    """Call once per solved native physics step after the episode reset and warmup."""
    def __init__(self, task, model, data, max_control_steps=9000):
        self.task = {'ODEN':'S01','COFFEE':'S04'}.get(task,task)
        observers = {'S01':oden.OdenObserver,'S02':grill.GrillObserver,
                     'S03':sweep.SweepObserver,'S04':coffee.CoffeeObserver}
        if self.task not in observers:
            raise ValueError(f'Unknown five-finger task {task!r}')
        self.dt = float(model.opt.timestep)
        if not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError('Invalid physical timestep')
        substeps = round(.02/self.dt)
        if (type(max_control_steps) is not int or max_control_steps <= 0 or substeps <= 0
                or not math.isclose(substeps*self.dt,.02,abs_tol=1e-10)):
            raise ValueError('Cannot represent the 50 Hz control budget at this timestep')
        self.limit = max_control_steps*substeps
        self.observer = observers[self.task](model,data)
        if self.observer.unavailable:
            raise ValueError(f'Missing physical evidence: {self.observer.unavailable}')
        self.sweep = SweepEnd(self.observer) if self.task == 'S03' else None
        self.previous_time = float(data.time)
        self.steps = 0
        self.result = None

    def _physical_outcome(self, now, dt):
        o = self.observer
        if self.sweep is not None:
            return self.sweep.read(dt)
        c = o.contacts()
        if self.task == 'S04':
            # Hand support distinguishes a drop from a held cube touching the worktop.
            side, _ = o.grasp(c)
            o.check_termination(c,side,now,dt <= coffee.CONFIG['max_observation_gap_s']+1e-9)
            if o.failure:
                return o.failure, False
            inside = o.placement_geometry()['inside_cup']
            supported = c['bottom_support_N'] > coffee.CONFIG['placement']['min_support_force_N']
        else:
            if self.task == 'S01':
                failed = o._check_termination(c,now)
                cfg = oden.CONFIG
            else:
                failed = o._check_failure(c,now)
                cfg = grill.CONFIG
            if failed:
                return o.failure, False
            inside = o.inside()
            supported = c['meat_floor_support_N'] > cfg['placement']['min_support_force_N']
        return None, bool(inside and supported and not c['hand'])

    def step(self):
        if self.result is not None:
            return self.result
        now = float(self.observer.d.time)
        elapsed = now-self.previous_time
        if elapsed == 0:
            return None
        if not math.isfinite(now) or not math.isclose(elapsed,self.dt,rel_tol=1e-7,abs_tol=1e-10):
            raise ValueError('Missing, reordered or invalid physics step; episode cannot be scored')
        reason, success = self._physical_outcome(now,elapsed)
        self.previous_time = now
        self.steps += 1
        if reason:
            self.result = Outcome(False,reason,self.steps,now)
        elif success:
            self.result = Outcome(True,'success',self.steps,now)
        elif self.steps >= self.limit:
            self.result = Outcome(False,'control_step_limit',self.steps,now)
        return self.result

