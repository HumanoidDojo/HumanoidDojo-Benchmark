"""Compare optimized A05 evaluation with a captured source baseline, no DDS/PICO."""
import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import mujoco
import numpy as np

from check_reference_apartment_scene import make
from g1_a05_benchmark import A05Benchmark, load_config
from g1_a05_measurements import A05Measurements
from g1_benchmark_results import atomic_json


def module(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def compare(a,b):
    assert a.keys()==b.keys(),(a.keys(),b.keys())
    for key in a:
        if a[key] is None or isinstance(a[key],bool):
            assert a[key]==b[key],(key,a[key],b[key])
        else:
            np.testing.assert_allclose(a[key],b[key],rtol=1e-11,atol=1e-12,err_msg=key)


def main(args):
    args.output_dir.mkdir(parents=True,exist_ok=False)
    old_quality=module('old_quality',args.baseline_dir/'g1_a05_quality.py')
    with patch.dict(sys.modules,{'g1_a05_quality':old_quality}):
        old_benchmark=module('old_benchmark',args.baseline_dir/'g1_a05_benchmark.py')
    old_measure=module('old_measure',args.baseline_dir/'g1_a05_measurements.py')
    cfg=load_config();env=make('A05')
    samples=500
    try:
        c=env.robots[0].composite_controller;m,d=c.model,c.data
        samplers=[old_measure.A05Measurements(m,d,c,cfg),A05Measurements(m,d,c,cfg)]
        times=[[],[]]
        for step in range(samples):
            env.sim.step1()
            order=(0,1) if step%2==0 else (1,0)
            for i in order:
                start=time.perf_counter();samplers[i].begin_substep();times[i].append(time.perf_counter()-start)
            env.sim.step2()
            values={}
            for i in order:
                state={key:getattr(d,key).copy() for key in ('qpos','qvel','ctrl')}
                start=time.perf_counter();values[i]=samplers[i].end_substep();times[i][-1]+=time.perf_counter()-start
                for key,value in state.items():np.testing.assert_array_equal(getattr(d,key),value)
            compare(values[0],values[1])
        state=np.empty(mujoco.mj_stateSize(m,mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(m,d,state,mujoco.mjtState.mjSTATE_INTEGRATION)
        toy=int(m.jnt_qposadr[m.joint('task_toy_free').id]);rng=np.random.default_rng(3)
        for step in range(100):
            mujoco.mj_setState(m,d,state,mujoco.mjtState.mjSTATE_INTEGRATION)
            d.qpos[toy:toy+3]=[7.6,11.4,.85]+rng.normal(0,.1,3)
            quat=rng.normal(size=4);d.qpos[toy+3:toy+7]=quat/np.linalg.norm(quat)
            mujoco.mj_forward(m,d)
            for sampler in samplers:sampler.com=d.xipos[sampler.toy].copy()
            compare(samplers[0]._bounds(),samplers[1]._bounds())
    finally:env.close()

    # Replay recorded scalar measurements through both implementations. No
    # original attempt, score, video or task execution is modified or created.
    initial=next(json.loads(line)['initial'] for line in args.metrics.with_name('events.jsonl').read_text().splitlines()
                 if json.loads(line)['event']=='started')
    benches=[old_benchmark.A05Benchmark(cfg),A05Benchmark(cfg)]
    for b in benches:b.start(initial)
    replay_times=[0.,0.]
    with np.load(args.metrics,allow_pickle=False) as records:
        columns=records['columns'].tolist()
        for row in records['values']:
            sample={key:(None if np.isnan(v) else float(v)) for key,v in zip(columns,row)}
            for i,b in enumerate(benches):
                start=time.perf_counter();b.observe(sample);replay_times[i]+=time.perf_counter()-start
    for a,b in zip(benches[0].snapshot()['stages'],benches[1].snapshot()['stages']):
        assert a==b, a['stage']
    old_public=benches[0].public_status();new_public=benches[1].public_status()
    for k in ('stages','stage_index','score','score_valid','elapsed_sim_s','status','reason'):
        assert old_public[k]==new_public[k],k
    # Lightweight public snapshots retain every previous public field/value.
    def without_details(value):
        value=deepcopy(value)
        for s in value['stages']:s.pop('metric_details',None)
        return value
    assert benches[1].public_status()==without_details(benches[1].snapshot())
    us=[]
    for b in benches:
        start=time.perf_counter()
        for _ in range(3000):b.public_status()
        us.append((time.perf_counter()-start)/3000*1e6)
    report=dict(status='passed',native_measurements_compared=samples,random_oriented_bounds_compared=100,
        measurement_values_equivalent=True,measurement_does_not_write_physics=True,
        scalar_replay_source=str(args.metrics.resolve()),scalar_replay_score_and_stage_details_identical=True,
        replay_cpu_s_before_after=replay_times,
        measurement_ms_per_control_before_after=[float(np.mean(t)*10000) for t in times],
        public_snapshot_us_before_after=us,public_fields_identical=True,
        baseline_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.baseline_dir.glob('*.py')},
        live_SONIC_PICO_tested=False)
    atomic_json(args.output_dir/'report.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-dir',type=Path,required=True)
    parser.add_argument('--metrics',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    main(parser.parse_args())
