"""Persistent A05 results outside reset directories; no trajectory export."""
import hashlib
import json
from pathlib import Path
import time
import uuid

import numpy as np


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


class BenchmarkResults:
    def __init__(self, output_dir, config, provenance):
        self.run_id = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())+'_'+uuid.uuid4().hex[:8]
        self.root = Path(output_dir).resolve()/'benchmark'/self.run_id
        self.root.mkdir(parents=True, exist_ok=False)
        self.config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        tools = Path(__file__).resolve().parent
        implementation = [tools/name for name in ('g1_a05_benchmark.py', 'g1_a05_measurements.py',
            'g1_a05_quality.py', 'g1_benchmark_results.py', 'g1_sonic_demo.py')]
        implementation += [tools.parent/'robocasa/robocasa/environments/g1_reference_apartment_scene.py',
                           tools.parent/'robosuite/robosuite/controllers/g1_sonic_controller.py']
        atomic_json(self.root/'config.json', dict(config=config, config_sha256=self.config_hash,
                    provenance=provenance, trajectory_export=False,
                    implementation_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                           for p in implementation if p.is_file()}))
        self.count = 0
        self.results = {}

    def allocate(self):
        self.count += 1
        return f'{self.count:06d}'

    def started(self, benchmark, provenance):
        directory = self.root/'attempts'/benchmark.attempt_id
        benchmark.result_path = str(directory/'result.json')
        atomic_json(directory/'result.json', {**benchmark.snapshot(), 'config_sha256': self.config_hash,
                                             'provenance': provenance})

    def save(self, benchmark, *, provenance=None, measurement_timing=None):
        if not benchmark.terminal:
            return None
        attempt = benchmark.attempt_id
        if attempt in self.results:
            return self.results[attempt]
        directory = self.root/'attempts'/attempt
        directory.mkdir(parents=True, exist_ok=True)
        result = benchmark.snapshot()
        result.update(config_sha256=self.config_hash, provenance=provenance,
                      measurement_timing=measurement_timing)
        result['result_path'] = str(directory/'result.json')
        # Terminal saving happens outside physical stepping, including NPZ
        # compression. Scalar metrics are sufficient for audit/score review.
        with (directory/'metrics.npz.tmp').open('wb') as stream:
            np.savez_compressed(stream, columns=np.array(benchmark.metric_columns or [], dtype=str),
                values=np.asarray(benchmark.metrics, dtype=float).reshape(
                    (-1, len(benchmark.metric_columns))) if benchmark.metric_columns else np.empty((0, 0)))
        (directory/'metrics.npz.tmp').replace(directory/'metrics.npz')
        event_path = directory/'events.jsonl'
        event_path.write_text(''.join(json.dumps(event, ensure_ascii=False, allow_nan=False)+'\n'
                                      for event in benchmark.events))
        atomic_json(directory/'result.json', result)
        self.results[attempt] = result
        self._summary()
        return result

    def _summary(self):
        results = list(self.results.values())
        valid = [r for r in results if r['status'] in ('SUCCEEDED', 'FAILED')]
        success = [r for r in valid if r['task_success']]
        n = len(valid)
        times = [r['elapsed_sim_s'] for r in success]
        def rate(predicate):
            return sum(bool(predicate(r)) for r in valid)/n if n else None
        scores = [r['score'] for r in valid if r['score_valid']]
        summary = dict(run_id=self.run_id, config_sha256=self.config_hash,
            completed_attempts=len(results), valid_attempts=n, successes=len(success),
            system_aborts=sum(r['status'] == 'ABORTED_SYSTEM' for r in results),
            success_rate=rate(lambda r: r['task_success']),
            mean_score=float(np.mean(scores)) if scores else None,
            score_unavailable_attempts=sum(not r['score_valid'] for r in valid),
            stage_pass_rates={s: rate(lambda r, i=i: r['stages'][i]['passed'])
                              for i, s in enumerate(('approach', 'grasp_lift', 'carry', 'place', 'release_stable'))},
            first_grasp_success_rate=rate(lambda r: r['first_grasp_success']),
            drop_rate=rate(lambda r: r['reason'] == 'object_on_floor'),
            fall_rate=rate(lambda r: r['reason'] == 'robot_fall'),
            mean_regrasp_count=float(np.mean([r['regrasp_count'] for r in valid])) if valid else None,
            mean_walk_distance_m=float(np.mean([r['walk_distance_m'] for r in valid])) if valid else None,
            successful_time_median_s=float(np.median(times)) if times else None,
            successful_time_p90_s=float(np.percentile(times, 90)) if times else None,
            attempts=[dict(attempt_id=r['attempt_id'], status=r['status'], reason=r['reason'],
                           score=r['score'], result_path=r['result_path']) for r in results])
        atomic_json(self.root/'summary.json', summary)


class BenchmarkEpisodeLinks:
    """Dataset metadata only; benchmark results survive discarded/partial clips."""
    def __init__(self, exporter):
        self.exporter = exporter
        self.latest = None
        self.bindings = {}
        self.terminals = {}
        self.last_saved_episode = None
        original = exporter.save_episode
        def save(*args, **kwargs):
            index = int(exporter.episode_buffer['episode_index'])
            count = int(exporter.episode_buffer.get('size', 0))
            value = original(*args, **kwargs)
            self.last_saved_episode = index
            if index in self.bindings:
                binding = self.bindings[index]
                binding.update(frame_count=count,
                    discarded=index in exporter.meta.info.get('discarded_episode_indices', []))
                self._write(index)
            return value
        exporter.save_episode = save

    def observe(self, packet):
        benchmark = packet.get('benchmark')
        if not isinstance(benchmark, dict) or not benchmark.get('attempt_id'):
            self.latest = None
            return
        self.latest = benchmark
        key = (benchmark.get('run_id'), benchmark['attempt_id'])
        if benchmark.get('status') in ('SUCCEEDED', 'FAILED', 'ABORTED_SYSTEM'):
            if self.terminals.get(key) == benchmark:
                return
            self.terminals[key] = benchmark
            path = self.exporter.meta.root/'meta/benchmark_results'/f'{key[0]}_{key[1]}.json'
            atomic_json(path, benchmark)
            for index, binding in self.bindings.items():
                if (binding['run_id'], binding['attempt_id']) == key:
                    binding['benchmark_result'] = benchmark
                    self._write(index)

    def frame(self, episode, appended, epoch, recording_started=False):
        if not appended or self.latest is None:
            return
        benchmark = self.latest
        key = (benchmark.get('run_id'), benchmark['attempt_id'])
        binding = self.bindings.get(episode)
        if binding is None:
            binding = self.bindings[episode] = dict(episode_index=int(episode), run_id=key[0],
                attempt_id=key[1], simulation_epoch=epoch,
                recording_start_elapsed_s=benchmark.get('elapsed_sim_s'),
                result_path=benchmark.get('result_path'),
                coverage='partial_or_unverified', accepted_expert=False)
        binding['recording_end_elapsed_s'] = benchmark.get('elapsed_sim_s')
        binding['benchmark_result'] = self.terminals.get(key)

    def _write(self, episode):
        binding = self.bindings[episode]
        # Reset/stop PUB messages may be missed. A previously linked local
        # result remains available independently of transport and video save.
        if binding.get('benchmark_result') is None and binding.get('result_path'):
            try:
                result = json.loads(Path(binding['result_path']).read_text())
                if ((result.get('run_id'), result.get('attempt_id')) ==
                        (binding['run_id'], binding['attempt_id']) and
                        result.get('status') in ('SUCCEEDED', 'FAILED', 'ABORTED_SYSTEM')):
                    binding['benchmark_result'] = result
            except (OSError, ValueError):
                pass
        atomic_json(self.exporter.meta.root/'meta/benchmark_episodes'/f'episode_{episode:06d}.json',
                    self.bindings[episode])
