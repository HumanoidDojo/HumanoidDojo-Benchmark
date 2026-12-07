"""Offline collector-status, dataset-accounting and dashboard regression.

Uses labelled temporary metadata, a local HTTP server and the actual page JS.
Does not import a simulator, read production datasets or launch a robot.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
from urllib.request import urlopen

from g1_collection_status import CollectionStatus, _read, _write, collection_overview
from g1_scoring_panel import HTML_PATH, _Store, _make_server


def frontend_check(payload):
    script = r'''
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const input=JSON.parse(fs.readFileSync(0,'utf8'));
let script=fs.readFileSync(input.html,'utf8').split('<script>')[1].split('</script>')[0];
script=script.replace('refresh();setInterval(refresh,500);','');
const nodes=new Map();function node(key){if(!nodes.has(key))nodes.set(key,{innerHTML:'',addEventListener(){}});return nodes.get(key)}
const sandbox={document:{querySelector:node},setInterval(){},DATA:input.data};
vm.createContext(sandbox);new vm.Script(script).runInContext(sandbox);
vm.runInContext('renderCollection(DATA)',sandbox);
assert.match(node('#collection-totals').innerHTML,/已保存 3 条/);
assert.match(node('#collection-totals').innerHTML,/已丢弃 2 条 · 总计 5 条/);
assert.match(node('#collection-totals').innerHTML,/H01/);
assert.match(node('#collection-totals').innerHTML,/正午/);
sandbox.DATA.current={...input.data.current,active:true,recording_state:'recording',collection_paused:true,sonic_init_done:true,task:'<img src=x>',dataset:'/fixture/dataset'};
vm.runInContext('renderCollection(DATA)',sandbox);
assert.match(node('#collection').innerHTML,/采集暂停/);
assert.match(node('#collection').innerHTML,/暂停期间不追加帧/);
assert.doesNotMatch(node('#collection').innerHTML,/正在采集/);
assert.match(node('#collection').innerHTML,/Init Done：已完成/);
assert.match(node('#collection').innerHTML,/&lt;img src=x&gt;/);
sandbox.DATA.current.collection_paused=false;
vm.runInContext('renderCollection(DATA)',sandbox);
assert.match(node('#collection').innerHTML,/正在采集/);
sandbox.DATA.current={...sandbox.DATA.current,recording_state:'finished',decision:'discarded',sonic_init_done:false};
vm.runInContext('renderCollection(DATA)',sandbox);
assert.match(node('#collection').innerHTML,/本回合已结束/);assert.match(node('#collection').innerHTML,/已丢弃/);
assert.match(node('#collection').innerHTML,/Init Done：未完成/);
sandbox.DATA.current=null;vm.runInContext('renderCollection(DATA)',sandbox);
assert.match(node('#collection').innerHTML,/导出器未运行/);
assert.match(node('#collection-totals').innerHTML,/已保存 3 条/);
assert.equal(vm.runInContext('typeof qualityReason',sandbox),'function');
sandbox.Q={phase_quality:{'H01-01':{metric_details:{pathEconomy:{reason:'没有可比参考'}}}}};
assert.match(vm.runInContext('qualityReason(Q,"pathEconomy",{})',sandbox),/没有可比参考/);
sandbox.S={task_id:'H01',phases:[]};sandbox.Q={phase_quality:{'H01-01':{reference_match:{policy:'dataset_trajectories',reference_count:7,aggregation:'median',source_dataset:'/fixture',scope:'full_scoring_episode_linked_to_saved_demo'}}}};
assert.match(vm.runInContext('referenceTable(S,Q)',sandbox),/参考 7 条 · 聚合 中位数/);
console.log(JSON.stringify({collection_states:true,pause_not_recording:true,init_done:true,totals:true,xss_escaped:true,quality_missing_and_median_reference_preserved:true}));
'''
    result = subprocess.run(['node', '-e', script], input=json.dumps(payload),
                            text=True, capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        default=Path('/tmp/g1-collection-status-validation'))
    args = parser.parse_args()
    checks = {}
    with tempfile.TemporaryDirectory(prefix='g1-collection-check-') as temporary:
        root = Path(temporary)
        datasets = root/'datasets'
        dataset = datasets/'live-fixture'
        status = CollectionStatus(dataset)
        status.boundary('epoch-1', 'running', 0, sonic_init_done=False,
                        scene='reference_apartment', task='H01', appearance_profile='original')
        assert _read(status.path)['sonic_init_done'] is False
        status.boundary('epoch-1', 'running', 0, sonic_init_done=True)
        assert _read(status.path)['sonic_init_done'] is True
        status.boundary('epoch-1', 'running', 0, sonic_init_done=False)
        assert _read(status.path)['sonic_init_done'] is True
        original = status.path.read_bytes()
        status.boundary('epoch-1', 'running', 0, sonic_init_done=True)
        assert status.path.read_bytes() == original
        checks['same_epoch_init_done_updates_and_sticks_without_redundant_writes'] = True
        status.recording('recording', 0)
        status.paused(True)
        assert _read(status.path)['recording_state'] == 'recording'
        assert _read(status.path)['collection_paused'] is True
        status.paused(False)
        status.recording('need_to_save', 0)
        assert _read(status.path)['recording_state'] == 'saving'
        status.saved(0, False)
        assert _read(status.path)['decision'] == 'saved'
        status.boundary('epoch-2', 'waiting', 1, sonic_init_done=False)
        row = _read(status.path)
        assert row['recording_state'] == 'idle' and row['decision'] is None
        assert row['sonic_init_done'] is False and row['episode_index'] == 1
        checks['pause_preserves_segment_and_epoch_resets_decision_and_init'] = True
        status.recording('recording', 1)
        status.saved(1, True)
        assert _read(status.path)['decision'] == 'discarded'
        _write(dataset/'meta/info.json', {'total_episodes': 2, 'discarded_episode_indices': [1, 1, 9]})
        deferred = datasets/'deferred-fixture'
        _write(deferred/'meta/info.json', {'total_episodes': 3, 'discarded_episode_indices': [2]})
        _write(deferred/'meta/scene_recording/source.json', {'scene': 'reference_apartment',
            'task': 'H01', 'appearance_policy': 'random_per_reset', 'appearance_profile': 'original'})
        _write(deferred/'meta/deferred_render.json', {'episodes': {
            '0': {'appearance_profile': 'midday'}, '1': {'appearance_profile': 'evening'}}})
        overview = collection_overview(datasets)
        assert overview['totals'] == {'saved': 3, 'discarded': 2, 'total': 5, 'datasets': 2}
        groups = {row['appearance_profile']: row for row in overview['groups']}
        assert groups['original']['total'] == 2 and groups['original']['discarded'] == 1
        assert groups['midday']['saved'] == 1 and groups['evening']['saved'] == 1
        assert groups['unknown']['discarded'] == 1
        assert overview['current']['active'] is True
        checks['live_packet_metadata_and_deferred_actual_episode_appearance_totals'] = True
        # Corrupt and incomplete metadata cannot invent counts or break valid totals.
        _write(datasets/'bad-fixture/meta/info.json', {'total_episodes': 'invalid'})
        _write(datasets/'bad-fixture/meta/scene_recording/source.json', {'scene': 'office'})
        _write(datasets/'partial-fixture/meta/info.json', {'total_episodes': 0})
        assert collection_overview(datasets)['totals'] == overview['totals']
        checks['corrupt_and_incomplete_datasets_excluded'] = True
        status.close()
        assert collection_overview(datasets)['current']['active'] is False
        row = _read(status.path)
        row.update(active=True, proc_start_ticks=-1)
        _write(status.path, row)
        assert collection_overview(datasets)['current']['active'] is False
        checks['closed_or_reused_pid_never_claims_active'] = True
        prior = os.environ.get('G1_DATASET_ROOT')
        os.environ['G1_DATASET_ROOT'] = str(datasets)
        try:
            store = _Store(root/'panel')
        finally:
            if prior is None:
                os.environ.pop('G1_DATASET_ROOT', None)
            else:
                os.environ['G1_DATASET_ROOT'] = prior
        server = _make_server(store, 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f'http://127.0.0.1:{server.server_port}/api/collection', timeout=3) as response:
                payload = json.load(response)
            assert payload['dataset_root'] == str(datasets.resolve())
            assert payload['totals'] == overview['totals']
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
        checks['actual_collection_http_endpoint_and_configurable_dataset_root'] = True
        frontend = frontend_check({'html': str(HTML_PATH), 'data': payload})
    report = {'kind': 'collection_status_offline_regression', 'fixture_only': True,
              'robot_execution_tested': False, 'checks': checks, 'frontend': frontend,
              'all_passed': all(checks.values()) and all(frontend.values())}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
