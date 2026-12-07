"""Reference efficiency measured in real physics steps, independently of wall time."""
from __future__ import annotations
from copy import deepcopy
import math

VERSION='reference-physics-steps-v1'
PHYSICS_DT=.002


def reference_steps(phase):
    """Accept explicit counters or a validated source simulation-clock conversion.

    Nominal video FPS, model calls, frame counts and wall seconds are forbidden.
    """
    n=phase.get('physics_steps');dt=phase.get('physics_timestep_s')
    if not isinstance(n,int) or isinstance(n,bool) or n<1 or dt!=PHYSICS_DT:
        return None
    if phase.get('step_count_source') not in ('executed_physics_counter','validated_simulation_clock'):
        return None
    return n


def converted_reference_phase(phase,physics_dt,*,simulation_clock_verified=False):
    if not simulation_clock_verified or physics_dt!=PHYSICS_DT:
        raise ValueError('Reference requires a verified simulation clock and identical 0.002 s physics timestep')
    seconds=phase.get('duration_s')
    if isinstance(seconds,bool) or not isinstance(seconds,(int,float)) or not math.isfinite(seconds) or seconds<=0:
        raise ValueError('Missing active reference simulation duration')
    steps=round(seconds/physics_dt)
    if steps<1 or not math.isclose(steps*physics_dt,seconds,rel_tol=0,abs_tol=1e-7):
        raise ValueError('Reference phase boundaries do not lie on the physical step grid')
    return {**deepcopy(phase),'physics_steps':steps,'physics_timestep_s':physics_dt,
            'step_count_source':'validated_simulation_clock','efficiency_policy':VERSION}


def install(Base):
    """Preserve every other native quality metric and its penalty thresholds."""
    class StepQuality(Base):
        def __init__(self,*args,**kwargs):
            self._step_counts={};self._last_physics_step=0
            super().__init__(*args,**kwargs)

        def record_physics_step(self,index):
            if type(index) is not int or index!=self._last_physics_step+1:
                raise ValueError('Physics counter must advance once per actual env.step()')
            self._last_physics_step=index
            self._new_context=True

        def _motion(self,sample,p,now,dt,active):
            previous=getattr(p,'efficiency_previous_physics_step',None)
            before=p.duration
            super()._motion(sample,p,now,dt,active)
            elapsed=p.duration-before
            if elapsed>0 and self.mode=='autonomous':
                count=None if previous is None else self._last_physics_step-previous
                if count is None or count<0 or not math.isclose(count*PHYSICS_DT,elapsed,rel_tol=0,abs_tol=1e-7):
                    p.efficiency_steps_unavailable=True
                else:
                    self._step_counts[p.id]=self._step_counts.get(p.id,0)+count
            p.efficiency_previous_physics_step=self._last_physics_step

        def _detail(self,p,key,provisional=None,*,event_limit=None):
            original=super()._detail(p,key,provisional,event_limit=event_limit)
            if key!='timeEfficiency' or self.mode=='teleop' or original['status']=='not_applicable':return original
            if p.reference is None:
                return dict(value=None,status='not_measured',reason='no comparable successful reference trajectory',evidence={},penalties=[])
            baseline=reference_steps(p.reference);actual=None if getattr(p,'efficiency_steps_unavailable',False) else self._step_counts.get(p.id)
            if baseline is None or actual is None or p.start is None:
                return dict(value=None,status='not_measured',reason='reference or actual executed physics-step evidence unavailable',evidence={},penalties=[])
            ratio=actual/baseline;c=self.config['reference'];free=c['time_free_ratio'];zero=c['time_zero_ratio']
            bad=max(0.,min(1.,(ratio-free)/(zero-free)));value=100*(1-bad)
            evidence=dict(actual=actual,reference=baseline,ratio=ratio,units='physics_steps',
                physics_timestep_s=PHYSICS_DT,actual_control_steps=actual/10,reference_control_steps=baseline/10,
                comparison_basis=VERSION,legal_hold_excluded=True,wall_time_excluded=True,
                preparation_excluded=True,provisional=not p.complete,selection=deepcopy(p.reference_match))
            penalties=[] if value>=100 else [dict(sim_time=self.last_time,phase_id=p.id,object_id=p.context.get('object_id'),
                attempt_id=p.context.get('attempt',0),code='reference_physics_steps_excess',value=ratio,threshold=free,amount=100-value)]
            return dict(value=value,status='measured',reason='actual executed physics steps / same-task reference physics steps',evidence=evidence,penalties=penalties)

        def snapshot(self,*,event_limit=None):
            result=super().snapshot(event_limit=event_limit)
            for pid,row in result['phase_quality'].items():
                row['phase_stats'].update(physics_steps=self._step_counts.get(pid),physics_timestep_s=PHYSICS_DT,
                    step_count_source='executed_physics_counter',efficiency_policy=VERSION)
            result['efficiency_step_counter']=dict(policy=VERSION,captured_physics_steps=self._last_physics_step,
                physics_timestep_s=PHYSICS_DT,control_substeps=10)
            return result
    return StepQuality
