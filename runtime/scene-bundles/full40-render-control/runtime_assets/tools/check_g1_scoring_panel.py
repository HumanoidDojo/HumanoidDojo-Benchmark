"""CPU-only scoring dashboard regression. All snapshots are labelled fixtures.

No MuJoCo, DDS, ONNX, GUI or robot action is launched. The actual TaskScorer and
apply_review are used; temporary HTTP servers and writer processes are owned by
this test and closed. Results are UI/persistence verification, not task success.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from g1_scoring_panel import ScoringPanel, _Store, demo_snapshot
from g1_task_scoring import TaskScorer


def request(url, path='', value=None, origin=None):
    headers = {'Content-Type': 'application/json'}
    if origin:
        headers['Origin'] = origin
    req = Request(url.rstrip('/') + path, data=None if value is None else
                  json.dumps(value).encode(), headers=headers)
    try:
        with urlopen(req, timeout=3) as response:
            payload = response.read()
            return response.status, json.loads(payload) if 'json' in response.headers.get('Content-Type', '') else payload.decode()
    except HTTPError as error:
        return error.code, json.loads(error.read())


def wait_for(predicate, timeout=8):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            result = predicate()
            if result:
                return result
        except (OSError, ValueError):
            pass
        time.sleep(.02)
    raise AssertionError('Timed out waiting for dashboard condition')


def fixture(episode_id, *, ended=False, fatal=False, complete=False):
    scorer = TaskScorer('H01')
    scorer.start(0.)
    scorer.update({'sim_time': .5, 'terminal': complete, 'constraints_ok': True,
        'phases': {p['id']: {'complete': complete, 'evidence': {'fixture': True, 'sample': 1}}
                   for p in scorer.snapshot()['phases']},
        'fatal_events': [{'code': 'fixture_fall', 'message': '合成失败事件，非机器人执行'}] if fatal else []})
    row = scorer.finish('user_stop') if ended else scorer.snapshot()
    row.update(episode_id=episode_id, fixture=True, scene='reference_apartment',
               mode='TEST_FIXTURE / 非机器人执行')
    return row


def check_frontend_render(root):
    """Exercise actual page JS with a tiny document stub, without a browser.

    This checks values/escaping/form payloads, not pixels or responsive layout.
    """
    script = r'''
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const input=JSON.parse(fs.readFileSync(0,'utf8'));
const html=fs.readFileSync(input.html,'utf8');
let script=html.split('<script>')[1].split('</script>')[0];
script=script.replace('refresh();setInterval(refresh,500);','');
const nodes=new Map();
function node(selector){if(!nodes.has(selector))nodes.set(selector,{innerHTML:'',textContent:'',hidden:false,className:'',addEventListener(){}});return nodes.get(selector)}
let payload=null;
const sandbox={console,document:{querySelector:node,activeElement:null},setInterval(){},
  FIXTURE:input.complete,FAILED:input.failed,TIMELINE:[{kind:'phase',phase_id:'fixture-phase',complete:true,sim_time:.5}],
  fetch:async (_url,options)=>{payload=JSON.parse(options.body);return {ok:true,json:async()=>({history:[{}],latest:{result:input.complete}})}}};
vm.createContext(sandbox);new vm.Script(script).runInContext(sandbox);
vm.runInContext('render(FIXTURE,null,TIMELINE)',sandbox);
assert.match(node('#detail').innerHTML,/正式成绩<\/label><strong>—<\/strong>/);
assert.match(node('#detail').innerHTML,/阶段 fixture-phase：已完成/);
assert.match(node('#detail').innerHTML,/id="review-form"/);
assert.equal(node('#demo').hidden,false);assert.equal(node('#calibration').hidden,false);
vm.runInContext('render({...FIXTURE,lifecycle:"running",terminal:true},null)',sandbox);
assert.doesNotMatch(node('#detail').innerHTML,/id="review-form"/);
assert.match(node('#detail').innerHTML,/尚未结束/);
vm.runInContext('render(FAILED,null)',sandbox);
assert.match(node('#detail').innerHTML,/正式成绩<\/label><strong>0\.0<\/strong>/);
assert.match(node('#detail').innerHTML,/合成失败事件/);
vm.runInContext('render({...FIXTURE,task_name:"<img src=x onerror=alert(1)>"},null)',sandbox);
assert.match(node('#detail').innerHTML,/&lt;img/);assert.doesNotMatch(node('#detail').innerHTML,/<img src=x/);
sandbox.FORM={querySelectorAll:()=>[{value:'0',dataset:{phase:input.complete.phases[0].id,part:'F'}},
  {value:'',dataset:{phase:input.complete.phases[0].id,part:'B'}}],
  elements:{reviewer:{value:'DOM回归'},note:{value:'合成数据，不是实测'}},reset(){}};
vm.runInContext('saveReview({preventDefault(){},currentTarget:FORM})',sandbox).then(()=>{
  assert.equal(payload.phases[input.complete.phases[0].id].F,0);
  assert.equal(Object.hasOwn(payload.phases[input.complete.phases[0].id],'B'),false);
  assert.equal(payload.episode_id,input.complete.episode_id);
  console.log(JSON.stringify({actual_page_javascript:true,null_vs_zero:true,
    lifecycle_gates_review:true,candidate_fixture_banners:true,transition_timeline:true,
    xss_escaped:true,blank_quality_omitted_zero_preserved:true,browser_pixels_checked:false}));
}).catch(e=>{console.error(e);process.exitCode=1});
'''
    payload = {'html': str(Path(__file__).with_name('scoring_panel') / 'index.html'),
               'complete': fixture('fixture-dom-complete', ended=True, complete=True),
               'failed': fixture('fixture-dom-failed', ended=True, fatal=True)}
    run = subprocess.run(['node', '-e', script], input=json.dumps(payload), text=True,
                         capture_output=True, timeout=10)
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    (root / 'frontend-render-report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('/tmp/g1-scoring-panel-validation'))
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checks, measurements = {}, {}
    frontend = check_frontend_render(args.output_dir)
    checks['actual_page_javascript_values_review_gating_escaping_payload'] = True
    with tempfile.TemporaryDirectory(prefix='g1-panel-check-') as temporary:
        root = Path(temporary)
        panel = ScoringPanel(root / 'active')
        try:
            assert panel.url and panel.url.startswith('http://127.0.0.1:')
            assert request(panel.url, '/')[0] == 200
            assert '不是机器人实测' in request(panel.url, '/')[1]
            checks['loopback_html_and_explicit_fixture_warning'] = True
            running = fixture('fixture-running', complete=True)
            assert panel.publish(running)
            latest = wait_for(lambda: request(panel.url, '/api/latest')[1].get('snapshot'))
            assert latest['episode_id'] == running['episode_id']
            assert latest['official_score'] is None and latest['lifecycle'] == 'running'
            # Goal terminal is not episode final: review must remain closed.
            code, _ = request(panel.url, '/api/reviews', {'episode_id': running['episode_id'], 'phases': {}})
            assert code == 400
            checks['goal_terminal_does_not_end_episode_or_open_review'] = True
            assert request(panel.url, '/api/control', {})[0] == 404
            assert request(panel.url, '/api/episodes/..%2Fsecret')[0] == 400
            assert request(panel.url, '/api/reviews', {}, origin='http://external.invalid')[0] == 403
            checks['no_robot_route_path_traversal_or_cross_origin_review'] = True

            timings = []
            for index in range(700):
                row = copy.deepcopy(running)
                row['metrics'] = {'fixture_frame': index}
                row['sim_time'] = index / 500
                begin = time.perf_counter()
                assert panel.publish(row)
                timings.append((time.perf_counter() - begin) * 1000)
            measurements['publish_calls'] = len(timings)
            measurements['publish_p50_ms'] = statistics.median(timings)
            measurements['publish_p99_ms'] = sorted(timings)[int(len(timings) * .99)]
            measurements['publish_max_ms'] = max(timings)
            # Queuing has no wait, disk or HTTP call; tolerate loaded CI hosts.
            assert measurements['publish_p99_ms'] < 20
            checks['nonblocking_burst_max_one_live_queue'] = panel._pending.maxsize == 1

            # Consecutive reset boundaries must preserve every terminal even
            # when a new running snapshot immediately replaces the live slot.
            for index in range(30):
                ended = fixture(f'fixture-terminal-{index:02d}', ended=True, fatal=index == 0)
                assert panel.publish(ended)
                assert panel.publish(fixture(f'fixture-next-{index:02d}'))
            final = fixture('fixture-final', ended=True, complete=True)
            assert panel.publish(final)
            wait_for(lambda: request(panel.url, '/api/latest')[1].get('snapshot', {}).get('episode_id') == 'fixture-final')
            history = request(panel.url, '/api/history')[1]['episodes']
            identities = {row['episode_id'] for row in history}
            assert all(f'fixture-terminal-{index:02d}' in identities for index in range(30))
            assert 'fixture-final' in identities
            checks['thirty_back_to_back_terminal_records_preserved'] = True

            source_path = root / 'active' / 'scoring' / 'episodes' / 'fixture-final.json'
            original = source_path.read_bytes()
            phase_id = final['phases'][0]['id']
            code, reviewed = request(panel.url, '/api/reviews', {'episode_id': 'fixture-final',
                'phases': {phase_id: {'F': 80}}, 'reviewer': '自动回归测试', 'note': '合成界面数据，不是实测'})
            assert code == 200, reviewed
            assert reviewed['latest']['result']['phases'][0]['F'] == 80
            assert reviewed['latest']['result']['phases'][0]['B'] is None
            code, reviewed = request(panel.url, '/api/reviews', {'episode_id': 'fixture-final',
                'phases': {phase_id: {'B': 90}}, 'reviewer': '自动回归测试', 'note': '补充合成B'})
            assert code == 200 and len(reviewed['history']) == 2
            assert reviewed['latest']['result']['phases'][0]['F'] == 80
            assert reviewed['latest']['result']['phases'][0]['B'] == 90
            assert source_path.read_bytes() == original
            assert reviewed['latest']['result']['official_score'] is None  # Other phases unknown.
            checks['actual_apply_review_partial_quality_history_and_source_unchanged'] = True
            assert request(panel.url, '/api/reviews', {'episode_id': 'fixture-final',
                'phases': {phase_id: {'F': 101}}})[0] == 400
            code, reviewed = request(panel.url, '/api/reviews', {'episode_id': 'fixture-terminal-00',
                'phases': {}, 'terminated': False})
            assert code == 400
            source = request(panel.url, '/api/episodes/fixture-terminal-00')[1]['snapshot']
            assert source['official_score'] == 0 and source['fatal_events'][0]['code'] == 'fixture_fall'
            checks['fatal_failure_and_valid_zero_cannot_be_erased'] = True
            checks['quality_range_rejection'] = True
        finally:
            assert panel.close(), panel.diagnostics
        writer = json.loads((root / 'active' / 'scoring' / 'writer.json').read_text())
        assert writer['active'] is False and writer['ended'] is True
        assert panel.publish(final) is False
        assert panel.close() is True
        checks['close_flushes_and_is_idempotent'] = True

        # Durable status/phase events deduplicate cumulative source events and
        # omit per-frame metrics. This is tested without coalescing transport.
        store = _Store(root / 'events')
        row = fixture('fixture-events')
        row['events'] = [{'kind': 'phase_completed', 'phase_id': 'fixture-phase'},
                         {'kind': 'metric_sample', 'value': 1}]
        store.publish(row)
        before = len(store.events(row['episode_id']))
        for index in range(10):
            row['sim_time'] = index + 2
            store.publish(row)
        events = store.events(row['episode_id'])
        assert len(events) == before and not any(e['kind'] == 'metric_sample' for e in events)
        checks['transition_events_deduplicate_and_omit_metric_samples'] = True

        # With HTTP disabled, the same isolated writer still persists records.
        silent = ScoringPanel(root / 'without-http', enabled=False)
        assert silent.url is None
        assert silent.publish(fixture('fixture-no-http', ended=True))
        assert silent.close(), silent.diagnostics
        assert (root / 'without-http' / 'scoring' / 'episodes' / 'fixture-no-http.json').exists()
        checks['disabled_http_keeps_async_scoring_files'] = True

        # Terminal SIGINT also reaches the writer. It must remain available
        # until the parent publishes its final result and closes the pipe.
        interrupted = ScoringPanel(root / 'sigint-worker', enabled=False)
        try:
            os.kill(interrupted._process.pid, signal.SIGINT)
            assert interrupted.publish(fixture('fixture-sigint', ended=True))
        finally:
            assert interrupted.close(), interrupted.diagnostics
        assert interrupted.diagnostics['ok']
        assert (root / 'sigint-worker/scoring/episodes/fixture-sigint.json').exists()
        checks['sigint_worker_preserves_final_snapshot_and_flushes'] = True

        # Writer failure never escapes to the physics caller.
        invalid_root = root / 'file-not-directory'
        invalid_root.write_text('fixture')
        broken = ScoringPanel(invalid_root)
        assert broken.url is None and not broken.diagnostics['ok']
        assert broken.publish(final) is False
        assert broken.close() is False
        checks['startup_failure_is_diagnostic_not_control_exception'] = True
        dead = ScoringPanel(root / 'terminated-worker', enabled=False)
        dead._process.terminate()
        dead._process.join(2)
        wait_for(lambda: not dead.diagnostics['ok'])
        assert dead.publish(final) is False
        dead.close()
        checks['runtime_worker_death_is_diagnostic_not_control_exception'] = True

        # Standalone reads finished run files and outlives the publisher above.
        process = subprocess.Popen([sys.executable, str(Path(__file__).with_name('g1_scoring_panel.py')),
            '--run-dir', str(root / 'active')], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            line = process.stdout.readline().strip()
            url = line.split('http://', 1)[-1]
            assert line.startswith('评分历史面板: http://127.0.0.1:')
            url = 'http://' + url
            latest = request(url, '/api/latest')[1]
            assert latest['snapshot']['episode_id'] == 'fixture-final' and not latest['connected']
            assert len(request(url, '/api/history')[1]['episodes']) >= 31
            assert process.poll() is None
            checks['standalone_views_ended_run_after_publisher_exit'] = True
        finally:
            process.terminate()
            process.wait(timeout=5)

        demo = demo_snapshot()
        assert demo['fixture'] is True and demo['official_score'] is None
        assert '不是实测' in demo['mode']
        checks['demo_uses_real_schema_with_explicit_synthetic_label'] = True
    report = {'kind': 'scoring_panel_cpu_regression', 'fixture_only': True,
              'robot_execution_tested': False, 'checks': checks, 'measurements': measurements,
              'frontend_render': frontend,
              'source_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                  for name in ('g1_scoring_panel.py', 'run_g1_scoring_panel.sh', 'check_g1_scoring_panel.py')},
              'html_sha256': hashlib.sha256((Path(__file__).with_name('scoring_panel') / 'index.html').read_bytes()).hexdigest(),
              'all_passed': all(checks.values())}
    destination = args.output_dir / 'report.json'
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print('报告: ' + str(destination))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
