"""Fresh SONIC-compatible spatial resets for an existing evaluation policy.

--initialize-only saves checked initial states without loading a policy.
--policy-runner module:function receives EvaluationContext. The shared atlas
observer determines success from physics evidence; a runner's claimed success
is retained as a diagnostic and cannot override missing stages or violations.
"""
import argparse
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time
import uuid

import numpy as np

from g1_spatial_case_io import atomic_json, save_case
from g1_spatial_randomization import SpatialRandomizer, SpatialRandomizationError
from g1_scene_appearance import add_appearance_argument, apply_mujoco as apply_scene_appearance
from g1_scoring_runtime import resolve_execution_limits, add_scoring_arguments, resolve_scoring_timeout, ScoringRuntime
from g1_factory_scoring_backend import module as scoring_module
from factory_scoring_20261123 import uses_updated_scoring

HERE = Path(__file__).resolve().parent


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--humanoidbench-root', type=Path,
                   default=Path(os.environ.get('HUMANOIDBENCH_ROOT', '/home/wbc/projects/humanoidbench')))
    p.add_argument('--sonic-root', type=Path,
                   default=Path(os.environ.get('SONIC_ROOT', '/home/wbc/Psi0/third_party/GR00T-WholeBodyControl')))
    p.add_argument('--scene', choices=('reference_apartment', 'office', 'retail', 'factory'))
    p.add_argument('--task', help='One task, e.g. H01; omitted selects all matching tasks')
    p.add_argument('--episodes', type=int, default=20)
    p.add_argument('--randomization-seed', type=int)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--initialize-only', action='store_true',
                   help='Check/save fresh initial states; no task execution or success scores')
    p.add_argument('--policy-runner', help='Existing policy callback module:function; receives EvaluationContext')
    p.add_argument('--policy-config', type=Path, help='JSON configuration passed to the policy runner')
    p.add_argument('--quality-reference-policy', choices=('strict', 'dataset_trajectories'), default='strict',
                   help='strict: captured-clip/initial-pose reference; dataset_trajectories: selected demonstration pool median')
    p.add_argument('--visualize', action=argparse.BooleanOptionalAction, default=None,
                   help='Override runtime.visualize for this run (SONIC: third-person simulation window)')
    p.add_argument('--spatial-randomization', action=argparse.BooleanOptionalAction, default=True,
                   help='Seeded spatial samples; disable only for a separately labelled nominal evaluation')
    p.add_argument('--max-sim-seconds', type=float,
                   help='Legacy explicit time limit; omitted means 9000 control steps')
    add_appearance_argument(p)
    add_scoring_arguments(p)
    return p


def physics_fingerprint(model):
    digest = hashlib.sha256()
    for name in ('body_mass', 'body_inertia', 'body_iquat', 'body_ipos',
                 'jnt_range', 'jnt_limited', 'dof_damping', 'dof_armature', 'dof_frictionloss',
                 'geom_friction', 'geom_solref', 'geom_solimp', 'actuator_gainprm',
                 'actuator_biasprm', 'actuator_biastype', 'actuator_ctrlrange', 'actuator_forcerange'):
        digest.update(np.asarray(getattr(model, name)).tobytes())
    # R10 hand/cargo friction lives on explicit contact pairs rather than on
    # geoms. Include it in the existing policy physics-integrity check too.
    # All arrays are empty for models without pairs, preserving their hashes.
    for name in ('pair_geom1', 'pair_geom2', 'pair_dim', 'pair_friction',
                 'pair_solref', 'pair_solreffriction', 'pair_solimp', 'pair_margin', 'pair_gap'):
        digest.update(np.asarray(getattr(model, name)).tobytes())
    digest.update(repr((model.opt.timestep, int(model.opt.integrator), int(model.opt.solver),
                        int(model.opt.iterations))).encode())
    return digest.hexdigest()


class PolicyFailure(RuntimeError):
    pass


class EvaluationFinished(Exception):
    """Raised by context.step when the evidence observer seals the attempt."""


class EvaluationContext:
    """The policy owns inference; step preserves motor PD and observes evidence."""
    def __init__(self, env, adapter, case, output_dir, max_sim_seconds, scoring=None, policy_config=None):
        self.env, self.adapter, self.case = env, adapter, case
        self.task = copy.deepcopy(env.task)
        self.output_dir = Path(output_dir)
        self.max_sim_seconds = None if getattr(scoring, 'max_control_steps', None) is not None else max_sim_seconds
        self.initial_time = float(env.data.time)
        self.command = None
        self.scoring = scoring
        self.policy_config = copy.deepcopy(policy_config or {})
        self.policy_diagnostics = {}

    @property
    def completed_control_steps(self):
        return getattr(self.scoring, 'completed_control_steps', 0)

    def step(self, command=None, *, nstep=1):
        if type(nstep) is not int or nstep < 1:
            raise ValueError('nstep must be a positive integer')
        if command is not None:
            self.command = np.asarray(command, dtype=float)
        if self.command is None:
            raise ValueError('A SONIC motor command is required for the first step')
        if (getattr(self.scoring, 'max_control_steps', None) is not None and
                not self.scoring.active and not self.scoring.finished):
            raise ValueError('Start scoring before counted execution')
        for _ in range(nstep):
            if self.scoring and self.scoring.finished:
                raise EvaluationFinished('Task scoring has sealed this attempt')
            if self.max_sim_seconds is not None and self.env.data.time-self.initial_time >= self.max_sim_seconds:
                raise PolicyFailure('evaluation time limit reached')
            self.adapter.apply_command(self.command)
            self.env.step()
            if self.scoring:
                self.scoring.capture_step()
                self.scoring.tick()
            try:
                self.adapter.check()
            except RuntimeError as exc:
                if 'lost balance' in str(exc):
                    raise PolicyFailure(str(exc)) from exc
                raise
            if self.scoring and self.scoring.finished:
                raise EvaluationFinished('Task scoring has sealed this attempt')
        return self.env.observation()

    def mark_takeover(self, reason='人工介入自主试验'):
        if self.scoring:
            self.scoring.fail({'code':'takeover','message':str(reason),
                               'evidence':{'sim_time':float(self.env.data.time)}})
        raise PolicyFailure(str(reason))


def summarize(results, *, initialize_only, planned_attempts=None):
    executed = [r for r in results if r['status'] in ('PASS', 'FAIL')]
    successes = [r for r in executed if r['task_success']]
    summary = dict(scope='initial-state validation only' if initialize_only else 'atlas physics observer with user-provided policy runner',
                attempts=len(results), initialized=sum(r.get('case_id') is not None for r in results),
                initialization_failures=sum(r['status'] == 'INITIALIZATION_FAILED' for r in results),
                system_errors=sum(r['status'] == 'ERROR' for r in results),
                executed_attempts=len(executed), successes=len(successes),
                success_rate=len(successes)/len(executed) if executed else None,
                successful_time_mean_s=float(np.mean([r['sim_seconds'] for r in successes])) if successes else None,
                fall_count=sum(any(e.get('code')=='fall' for e in r.get('scoring',{}).get('fatal_events',[])) for r in executed))
    summary['planned_attempts'] = planned_attempts
    summary['interrupted_count'] = sum(bool(r.get('interrupted')) for r in results)
    summary['run_complete'] = (len(results) == planned_attempts and not summary['interrupted_count']
                               if planned_attempts is not None else None)
    groups={}
    for row in executed:
        groups.setdefault(row['task_id'],[]).append(row)
    summary['task_equal_weight_success_rate'] = (float(np.mean([
        np.mean([r['task_success'] for r in rows]) for rows in groups.values()])) if groups else None)
    summary['tasks_evaluated'] = len(groups)
    summary['score_pending_count'] = sum(r.get('scoring',{}).get('official_score') is None for r in executed)
    summary['review_count'] = sum(r['status']=='REVIEW' for r in results)
    summary['invalid_count'] = sum(r['status'] in ('ERROR','INVALID','INITIALIZATION_FAILED','INTERRUPTED') for r in results)
    summary['invalid_rate'] = summary['invalid_count']/len(results) if results else None
    summary['success_rate_all_attempts'] = len(successes)/len(results) if results and not initialize_only else None
    scores=[r['scoring']['official_score'] for r in executed if r.get('scoring',{}).get('official_score') is not None]
    summary['mean_available_official_score'] = float(np.mean(scores)) if scores else None
    summary['mean_official_score_all_valid'] = (float(np.mean(scores)) if executed and len(scores)==len(executed) else None)
    summary['task_equal_weight_official_score'] = (float(np.mean([
        np.mean([r['scoring']['official_score'] for r in rows]) for rows in groups.values()
    ])) if executed and len(scores)==len(executed) else None)
    from g1_task_scoring import load_rubric
    expected_task_ids = {t['id'] for t in load_rubric()['tasks']}
    summary['benchmark_task_count'] = len(expected_task_ids)
    summary['benchmark_task_score'] = (summary['task_equal_weight_official_score']
        if set(groups) == expected_task_ids and summary['run_complete'] is not False
        and not summary['invalid_count'] and not summary['review_count'] else None)
    summary['benchmark_40_task_score'] = (summary['task_equal_weight_official_score']
        if len(groups)==40 and summary['run_complete'] is not False
        and not summary['invalid_count'] and not summary['review_count'] else None)
    summary['difficulty']={}
    for difficulty in ('低','中','高','困难'):
        rows=[r for r in executed if r.get('scoring',{}).get('difficulty')==difficulty]
        summary['difficulty'][difficulty]={'valid_attempts':len(rows),
            'success_rate':float(np.mean([r['task_success'] for r in rows])) if rows else None}
    phase_groups = {}
    metric_groups = {}
    for row in executed:
        for phase in row.get('scoring', {}).get('phases', []):
            phase_groups.setdefault(phase['id'], []).append(phase)
        for key, metric in row.get('scoring', {}).get('motion_quality', {}).get('metric_details', {}).items():
            if isinstance(metric, dict) and metric.get('value') is not None:
                metric_groups.setdefault(key, []).append(metric['value'])
    summary['phase_completion'] = {key: {'attempts': len(phases),
        'completed': sum(p.get('complete') is True for p in phases),
        'completion_rate': sum(p.get('complete') is True for p in phases)/len(phases)}
        for key, phases in phase_groups.items()}
    summary['available_quality_metrics'] = {key: {'measured_count': len(values), 'mean': float(np.mean(values))}
                                           for key, values in metric_groups.items()}
    latency = [v for r in results for v in r.get('policy_diagnostics', {}).get('client', {}).get('latency_seconds', [])]
    summary['policy_latency_ms'] = ({'count': len(latency), 'mean': float(np.mean(latency)*1000),
                                     'p95': float(np.percentile(latency, 95)*1000)} if latency else None)
    return summary


def _scored_outcome(snapshot):
    status = snapshot.get('status')
    if snapshot.get('valid') is not True:
        return 'INVALID', None
    if snapshot.get('terminated') or status in ('failed','failure'):
        return 'FAIL', False
    if snapshot.get('terminal') is True and snapshot.get('constraints_ok') is True and snapshot.get('phases') and all(
            p.get('complete') is True for p in snapshot.get('phases',[])):
        return 'PASS', True
    if status in ('record_review','review','pending_judgement','pending_phases'):
        return 'REVIEW', None
    return 'FAIL', False


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.episodes < 1:
        p.error('--episodes must be positive')
    if args.randomization_seed is not None and args.randomization_seed < 0:
        p.error('--randomization-seed must be nonnegative')
    if args.max_sim_seconds is not None and (not np.isfinite(args.max_sim_seconds) or args.max_sim_seconds <= 0):
        p.error('--max-sim-seconds must be positive and finite')
    if args.scoring_timeout is not None and (not np.isfinite(args.scoring_timeout) or args.scoring_timeout <= 0):
        p.error('--scoring-timeout must be positive and finite')
    try:
        execution_limits = resolve_execution_limits(args.max_control_steps, args.max_sim_seconds, args.scoring_timeout)
    except ValueError as exc:
        p.error(str(exc))
    if not 0 <= args.scoring_port <= 65535:
        p.error('--scoring-port must be in [0,65535]')
    if bool(args.initialize_only) == bool(args.policy_runner):
        p.error('Choose --initialize-only or provide --policy-runner module:function')
    root = args.humanoidbench_root.resolve()
    sys.path.insert(0, str(root))
    from humanoidbench.env import SceneEnv
    from humanoidbench.tasks import catalog
    from g1_humanoidbench_bridge import SonicAdapter
    from g1_humanoidbench_tasks import configure
    from g1_humanoidbench_camera_mounts import attach_camera_mounts

    run_policy = None
    policy_config = json.loads(args.policy_config.read_text()) if args.policy_config else {}
    if not isinstance(policy_config, dict):
        p.error('--policy-config must contain a JSON object')
    if args.visualize is not None:
        runtime = policy_config.setdefault('runtime', {})
        if not isinstance(runtime, dict):
            p.error('policy config runtime must contain a JSON object')
        runtime['visualize'] = args.visualize
    if args.policy_runner:
        module_name, separator, function = args.policy_runner.partition(':')
        if not separator or not module_name or not function:
            p.error('--policy-runner must be module:function')
        run_policy = getattr(importlib.import_module(module_name), function)
        if not callable(run_policy):
            p.error('--policy-runner must resolve to a callable')
    selections = [(scene, row['id']) for row in catalog() for scene in row['scenes']
                  if scene in ('reference_apartment','office','retail','factory')
                  and (not args.scene or scene == args.scene) and (not args.task or row['id'] == args.task)]
    if not selections:
        p.error('No tasks match the selected scene/task')
    task_limits = {task: dict(execution_limits) for _, task in selections}
    reported_max_sim_seconds = execution_limits['max_sim_seconds']
    run_seed = args.randomization_seed
    if run_seed is None:
        run_seed = int(np.random.SeedSequence().entropy)
    sequence = np.random.SeedSequence(run_seed)
    order_rng = np.random.default_rng(sequence.spawn(1)[0])
    order_rng.shuffle(selections)
    task_seeds = sequence.spawn(len(selections))
    output = (args.output_dir or HERE/'spatial-evaluation'/
              (time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        p.error('Output directory is not empty; choose a new directory to preserve prior results')
    output.mkdir(parents=True, exist_ok=True)
    if args.policy_config or args.visualize is not None:
        atomic_json(output/'policy_config.json', policy_config)
    run_info = dict(master_seed=run_seed, episodes_per_task=args.episodes,
                initialize_only=args.initialize_only, task_order=selections, policy_runner=args.policy_runner,
                max_sim_seconds=reported_max_sim_seconds, task_limits=task_limits,
                max_control_steps=execution_limits['max_control_steps'], limit_mode=execution_limits['limit_mode'],
                planned_attempts=len(selections)*args.episodes,
                cameras_appearance_dynamics_randomized=False,
                appearance_profile=getattr(args, 'appearance_profile', 'original'), scene_appearance={})
    run_info.update(spatial_randomization_enabled=args.spatial_randomization,
                    evaluation_protocol='fixed_number_of_attempts_no_success_filtering',
                    scoring_mode='autonomous',
                    policy_config_sha256=hashlib.sha256(json.dumps(policy_config, sort_keys=True).encode()).hexdigest())
    quality_reference_bank = None
    quality_config = None
    if not args.initialize_only:
        from g1_motion_quality import load_config, load_reference_bank
        quality_config = load_config(args.motion_quality_config)
        atomic_json(output/'motion_quality_config.json', quality_config)
        if args.quality_reference_policy == 'dataset_trajectories':
            from g1_dataset_reference import build_dataset_reference_bank
            print(f'正在建立示范轨迹比较基准: {args.quality_reference}', flush=True)
            quality_reference_bank = build_dataset_reference_bank(args.quality_reference, quality_config,
                                                                  progress=lambda line: print(line, flush=True))
            if not quality_reference_bank:
                p.error('The selected dataset contains no successful sealed demonstration trajectories')
        else:
            quality_reference_bank = load_reference_bank(args.quality_reference)
        atomic_json(output/'quality_reference_bank.json', quality_reference_bank)
        run_info['quality_reference_bank'] = {
            'source': str(args.quality_reference), 'count': len(quality_reference_bank),
            'comparison_policy': args.quality_reference_policy,
            'demonstration_count': sum(r.get('reference_count', 1) for r in quality_reference_bank),
            'snapshot_path': str(output/'quality_reference_bank.json'),
            'sha256': hashlib.sha256((output/'quality_reference_bank.json').read_bytes()).hexdigest(),
            'policy': 'frozen_at_run_start; no references added during evaluation'}
        run_info['motion_quality_config_sha256'] = quality_config['config_sha256']
    run_info['status'] = 'starting'
    atomic_json(output/'run.json', run_info)
    print(f'评估输出: {output}', flush=True)
    results = []
    panel = None
    interrupted = False
    try:
        if not args.initialize_only:
            from g1_scoring_panel import ScoringPanel
            panel = ScoringPanel(output, port=args.scoring_port, open_browser=args.scoring_open_browser,
                                 enabled=args.scoring_panel)
            run_info['scoring_panel_url'] = panel.url
            atomic_json(output/'run.json', run_info)
        for (scene, task), seed_sequence in zip(selections, task_seeds):
            max_sim_seconds = task_limits[task]['max_sim_seconds']
            scoring_timeout = task_limits[task]['scoring_timeout']
            loading_started = time.monotonic()
            print(f'正在加载 MuJoCo 场景: {scene} / {task}；仿真窗口将在模型连接后打开。', flush=True)
            with SceneEnv(scene, robot=True, task=task) as env:
                configure(env)
                attach_camera_mounts(env, appearance_profile=getattr(args, 'appearance_profile', 'original'))
                appearance = apply_scene_appearance(env, getattr(args, 'appearance_profile', 'original'))
                run_info['scene_appearance'][f'{scene}/{task}'] = appearance
                atomic_json(output/'run.json', run_info)
                adapter = SonicAdapter(env, args.sonic_root)
                sampler = SpatialRandomizer(env, seed=int(seed_sequence.generate_state(1, dtype=np.uint64)[0]),
                                            enabled=args.spatial_randomization)
                print(f'场景加载完成，耗时 {time.monotonic()-loading_started:.1f} 秒。', flush=True)
                run_info['status'] = 'running'
                atomic_json(output/'run.json', run_info)
                for index in range(args.episodes):
                    print(f'准备回合 {index+1}/{args.episodes}: {scene} / {task}', flush=True)
                    result = dict(scene=scene, task_id=task, episode_index=index,
                                  status='ERROR', task_success=None, case_id=None,
                                  appearance_profile=getattr(args, 'appearance_profile', 'original'),
                                  scene_appearance=copy.deepcopy(appearance))
                    folder = output/'attempts'/f'{scene}_{task}_{index:04d}'
                    folder.mkdir(parents=True, exist_ok=True)
                    fingerprint = None
                    scoring = None
                    context = None
                    try:
                        manifest = sampler.reset(adapter=adapter)
                        manifest['controller'] = adapter.provenance
                        summary = save_case(env, manifest, output)
                        result.update(case_id=summary['case_id'], spatial_randomization=summary)
                        if args.initialize_only:
                            result.update(status='INITIALIZED', sim_seconds=float(env.data.time), completed_control_steps=context.completed_control_steps if context else 0)
                        else:
                            fingerprint = physics_fingerprint(env.model)
                            scoring = ScoringRuntime(env, output, panel=panel, mode='autonomous',
                                thresholds_path=args.scoring_thresholds,
                                motion_quality_config=(scoring_module(
                                    'g1_motion_quality', scene, task).load_config()
                                    if not args.motion_quality_config and uses_updated_scoring(scene, task)
                                    else quality_config), quality_reference=args.quality_reference,
                                quality_reference_bank=quality_reference_bank,
                                timeout_s=scoring_timeout, max_control_steps=execution_limits['max_control_steps'],
                                episode_id=f'{scene}_{task}_{index:04d}', case=manifest)
                            context = EvaluationContext(env, adapter, manifest, folder, max_sim_seconds, scoring,
                                                        policy_config=policy_config)
                            scoring.start()
                            try:
                                outcome = run_policy(context)
                            except EvaluationFinished:
                                outcome = {'stopped_by':'atlas_observer'}
                            if max_sim_seconds is not None and env.data.time-context.initial_time > max_sim_seconds+env.model.opt.timestep:
                                raise PolicyFailure('evaluation time limit reached')
                            if not isinstance(outcome, dict):
                                raise ValueError('Policy runner must return a diagnostic dictionary')
                            if env.data.time <= context.initial_time:
                                snapshot = scoring.finish('no_execution', invalid=True)
                            else:
                                scoring.tick(force=True)
                                snapshot = scoring.finish('policy_returned')
                            task_status, task_success = _scored_outcome(snapshot)
                            result.update(policy_result=outcome, task_success=task_success,
                                          status=task_status, scoring=snapshot,
                                          sim_seconds=float(env.data.time), completed_control_steps=context.completed_control_steps if context else 0)
                    except KeyboardInterrupt:
                        interrupted = True
                        result.update(status='INTERRUPTED', task_success=None, interrupted=True,
                                      interruption_reason='keyboard_interrupt', sim_seconds=float(env.data.time), completed_control_steps=context.completed_control_steps if context else 0)
                        if scoring:
                            # Preserve an already sealed outcome. An interruption of
                            # an active policy is the same takeover as closing its UI.
                            snapshot = (scoring.finalize() if scoring.finished else
                                scoring.fail({'code': 'takeover', 'message': '用户按 Ctrl+C 中断自主评估',
                                              'evidence': {'sim_time': float(env.data.time)}}))
                            task_status, task_success = _scored_outcome(snapshot)
                            result.update(scoring=snapshot, status=task_status, task_success=task_success)
                    except SpatialRandomizationError as exc:
                        result.update(status='INITIALIZATION_FAILED', error=str(exc), initialization=exc.manifest)
                    except PolicyFailure as exc:
                        snapshot = None
                        if scoring:
                            if any(text in str(exc) for text in ('lost balance', 'evaluation time limit', 'scoring time limit')):
                                snapshot = scoring.finish_exception(exc)
                            else:
                                snapshot = scoring.fail({'code':'policy_abort',
                                    'message':'自主策略主动结束任务：'+str(exc),
                                    'evidence':{'exception_type':'PolicyFailure'}})
                        result.update(status='FAIL', task_success=False, failure_reason=str(exc),
                                      sim_seconds=float(env.data.time), completed_control_steps=context.completed_control_steps if context else 0)
                        if snapshot:
                            task_status, task_success = _scored_outcome(snapshot)
                            result.update(scoring=snapshot, status=task_status, task_success=task_success)
                    except Exception as exc:
                        result.update(status='ERROR', error=f'{type(exc).__name__}: {exc}')
                        if scoring:
                            result.update(scoring=scoring.finish_exception(exc))
                    if context is not None:
                        result['policy_diagnostics'] = copy.deepcopy(context.policy_diagnostics)
                    if fingerprint is not None and physics_fingerprint(env.model) != fingerprint:
                        result.update(status='ERROR', task_success=None,
                                      error='Policy runner changed the fixed physics/controller model parameters')
                        if scoring:
                            result['scoring'] = scoring.invalidate_integrity(result['error'])
                        atomic_json(folder/'result.json', result)
                        results.append(result)
                        atomic_json(output/'results.json', dict(
                            summary=summarize(results, initialize_only=args.initialize_only,
                                              planned_attempts=run_info['planned_attempts']), results=results))
                        raise RuntimeError(result['error'])
                    atomic_json(folder/'result.json', result)
                    results.append(result)
                    report = dict(summary=summarize(results, initialize_only=args.initialize_only,
                                                   planned_attempts=run_info['planned_attempts']), results=results)
                    atomic_json(output/'results.json', report)
                    print(scene, task, index, result['status'], result.get('error', ''), flush=True)
                    if interrupted:
                        raise KeyboardInterrupt
        run_info['status'] = 'finished'
    except KeyboardInterrupt:
        interrupted = True
        run_info.update(status='interrupted', interruption_reason='keyboard_interrupt')
        report = dict(summary=summarize(results, initialize_only=args.initialize_only,
                                       planned_attempts=run_info['planned_attempts']), results=results)
        report['summary']['run_complete'] = False
        atomic_json(output/'results.json', report)
        print(f'已收到 Ctrl+C，评估已停止；保存 {len(results)}/{run_info["planned_attempts"]} 条回合记录。', flush=True)
    finally:
        if panel:
            panel.close()
            run_info['scoring_panel_diagnostics'] = panel.diagnostics
        atomic_json(output/'run.json', run_info)
    if interrupted:
        return 130
    print(report['summary'], flush=True)
    return 1 if any(r['status'] in ('ERROR', 'INVALID', 'INITIALIZATION_FAILED') for r in results) else 0


if __name__ == '__main__':
    # Policy callbacks import these public exception/context types by module
    # name. Keep their identity identical when this file is the CLI __main__.
    sys.modules.setdefault('g1_humanoidbench_eval', sys.modules[__name__])
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('已收到 Ctrl+C，评估已停止。', flush=True)
        raise SystemExit(130)
