"""Real H05 physics/evaluation integration with explicit synthetic policies.

No DDS, PICO, RTX, GUI or trained policy. Commands only hold the initialized
pose for 100 ms; none of these fixtures attempts to solve a manipulation task.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent


def _hold(context):
    command = np.zeros(225)
    motors = command[:215].reshape(43, 5)
    motors[:, 0] = context.env.data.qpos[context.adapter.qa]
    motors[:29, 2:4] = [100., 5.]
    motors[:29, 4] = context.env.data.qfrc_bias[context.adapter.va[:29]]
    context.step(command, nstep=round(.1/context.env.model.opt.timestep))


def claimed_success(context):
    _hold(context)
    return {'task_success': True, 'fixture': 'synthetic false success claim'}


def voluntary_abort(context):
    from g1_humanoidbench_eval import PolicyFailure
    _hold(context)
    raise PolicyFailure('合成策略主动放弃；验证有效失败分类')


def system_fault(context):
    _hold(context)
    raise RuntimeError('synthetic inference exception; invalid trial')


def keyboard_interrupt(context):
    _hold(context)
    raise KeyboardInterrupt


def altered_physics(context):
    _hold(context)
    context.env.model.body_mass[context.env.model.body('g1_pelvis').id] += .1
    return {'task_success': True, 'fixture': 'synthetic integrity violation'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    expected = [('claimed_success', 0, 'FAIL', 0.), ('voluntary_abort', 0, 'FAIL', 0.),
                ('system_fault', 1, 'ERROR', None), ('altered_physics', 1, 'ERROR', None),
                ('keyboard_interrupt', 130, 'FAIL', 0.)]
    for name, exit_code, status, score in expected:
        folder = args.output_dir/name
        command = [sys.executable, str(HERE/'g1_humanoidbench_eval.py'),
            '--scene', 'reference_apartment', '--task', 'H05', '--episodes', '1',
            '--randomization-seed', '20261101', '--policy-runner',
            'check_g1_scoring_eval_pipeline:'+name, '--no-scoring-panel', '--output-dir', str(folder)]
        env = dict(os.environ, MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', LIBGL_ALWAYS_SOFTWARE='1')
        process = subprocess.run(command, cwd=HERE, env=env, text=True, capture_output=True, timeout=180)
        (args.output_dir/(name+'.log')).write_text(process.stdout+process.stderr)
        assert process.returncode == exit_code, (name, process.returncode, process.stderr)
        report = json.loads((folder/'results.json').read_text())
        result = report['results'][0]
        assert result['status'] == status, result
        assert result['scoring']['official_score'] == score, result
        assert result['scoring']['lifecycle'] == 'finished'
        stored = json.loads((folder/'scoring/episodes/reference_apartment_H05_0000.json').read_text())
        assert stored['official_score'] == score
        assert stored['case_id'] == result['case_id']
        if name == 'voluntary_abort':
            assert any(e['code']=='policy_abort' for e in stored['fatal_events'])
        if name == 'keyboard_interrupt':
            assert result['interrupted'] is True
            assert report['summary']['run_complete'] is False
            assert report['summary']['interrupted_count'] == 1
            assert any(e['code']=='takeover' for e in stored['fatal_events'])
            run = json.loads((folder/'run.json').read_text())
            assert run['status'] == 'interrupted'
            assert run['scoring_panel_diagnostics']['flushed']
            assert run['scoring_panel_diagnostics']['ok']
            assert 'Traceback' not in process.stderr
        if name == 'altered_physics':
            assert stored['integrity_check']['valid'] is False
        if score is None:
            assert stored['valid'] is False
        else:
            assert result['task_success'] is False
        rows.append({'fixture': name, 'status': status, 'official_score': score,
                     'sim_seconds': result.get('sim_seconds'), 'case_id': result['case_id']})
        print(name, 'PASS', flush=True)
    report = {'passed': True, 'real_mujoco_physics': True, 'synthetic_policies': True,
              'trained_policy_or_dds_tested': False, 'results': rows}
    (args.output_dir/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
