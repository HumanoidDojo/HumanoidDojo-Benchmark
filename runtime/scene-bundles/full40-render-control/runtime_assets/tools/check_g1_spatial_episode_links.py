"""Check spatial case/episode metadata with temporary files and a fake writer.

No simulator, DDS, GUI, SONIC process, or hardware is started. The fake writer
models only the native exporter's append/save/discard buffer lifecycle.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from g1_sonic_data_exporter import SpatialRandomizationEpisodeLinks


class FakeExporter:
    def __init__(self, root):
        self.meta = SimpleNamespace(root=root, info={})
        self.episode_buffer = {'episode_index': 0, 'size': 0}
        self.saved = []

    def add_frame(self, frame):
        if frame is not None:
            self.episode_buffer['size'] += 1

    def save_episode(self):
        index = self.episode_buffer['episode_index']
        count = self.episode_buffer['size']
        if count <= 0:
            raise ValueError('Cannot save an empty fake episode')
        self.saved.append(dict(episode_index=index, frame_count=count))
        self.episode_buffer = {'episode_index': index + 1, 'size': 0}

    def save_episode_as_discarded(self):
        self.meta.info.setdefault('discarded_episode_indices', []).append(
            self.episode_buffer['episode_index'])
        self.save_episode()


def make_case(source, case_id, seed):
    folder = source / case_id
    folder.mkdir(parents=True)
    state = folder / 'initial_state.npz'
    np.savez_compressed(state, qpos=np.arange(12, dtype=float),
                        qvel=np.zeros(10), time=np.array(0.))
    manifest = dict(case_id=case_id, episode_seed=seed, config_sha256='a' * 64,
                    initial_state_sha256=hashlib.sha256(state.read_bytes()).hexdigest())
    path = folder / 'manifest.json'
    path.write_text(json.dumps(manifest), encoding='utf-8')
    return dict(case_id=case_id, episode_seed=seed, profile='fixture_spatial_v1',
                manifest_path=str(path), initial_state_path=str(state),
                config_sha256=manifest['config_sha256'])


def expect_value_error(callback):
    try:
        callback()
    except ValueError:
        return
    raise AssertionError('Expected ValueError')


def run_checks():
    checks = []
    with tempfile.TemporaryDirectory(prefix='g1-spatial-episode-links-') as temporary:
        root = Path(temporary)
        dataset = root / 'dataset'
        exporter = FakeExporter(dataset)
        active = ['epoch-a']
        links = SpatialRandomizationEpisodeLinks(exporter, lambda: active[0])

        def observe(epoch, case):
            links.observe(dict(simulation_epoch=epoch, spatial_randomization=case))

        def record(index):
            path = dataset / 'meta/spatial_randomization' / f'episode_{index:06d}.json'
            return json.loads(path.read_text(encoding='utf-8'))

        def save(case, epoch):
            active[0] = epoch
            observe(epoch, case)
            index = exporter.episode_buffer['episode_index']
            exporter.add_frame({})
            exporter.save_episode()
            return record(index)

        first = make_case(root / 'source', 'case-a', 17)
        second = make_case(root / 'source', 'case-b', 19)
        observe('epoch-a', first)
        assert not links.bindings
        exporter.add_frame(None)
        assert not links.bindings
        exporter.add_frame({})
        assert links.bindings[0]['spatial_randomization'] == first
        checks.append('bind_only_after_successful_append')

        # Simulate a new case packet arriving before the previous save. Even
        # changing the active epoch early must not relabel the buffered clip.
        observe('epoch-b', second)
        active[0] = 'epoch-b'
        exporter.save_episode_as_discarded()
        old = record(0)
        assert old['simulation_epoch'] == 'epoch-a'
        assert old['spatial_randomization'] == first
        assert old['discarded'] and old['frame_count'] == 1
        checks.append('new_case_cannot_overwrite_old_discarded_episode')

        assert old['evidence_available']
        for kind, source_key in (('manifest', 'manifest_path'),
                                 ('initial_state', 'initial_state_path')):
            relative = Path(old[f'dataset_{kind}_path'])
            assert not relative.is_absolute() and '..' not in relative.parts
            content = (dataset / relative).read_bytes()
            assert content == Path(first[source_key]).read_bytes()
            assert hashlib.sha256(content).hexdigest() == old[f'dataset_{kind}_sha256']
        checks.append('portable_byte_exact_evidence_and_hashes')

        exporter.add_frame({})
        exporter.add_frame({})
        exporter.save_episode()
        current = record(1)
        assert current['simulation_epoch'] == 'epoch-b'
        assert current['spatial_randomization'] == second
        assert not current['discarded'] and current['frame_count'] == 2
        checks.append('saved_episode_uses_its_own_epoch_and_case')

        active[0] = 'epoch-late'
        late = make_case(root / 'source', 'case-late', 23)
        exporter.add_frame({})
        observe('epoch-late', late)
        exporter.save_episode()
        assert record(2)['spatial_randomization'] == late
        checks.append('late_metadata_matches_same_epoch')

        active[0] = 'epoch-without-case'
        exporter.add_frame({})
        exporter.save_episode()
        assert not (dataset / 'meta/spatial_randomization/episode_000003.json').exists()
        checks.append('missing_case_does_not_inherit_previous_metadata')

        active[0] = 'epoch-cross'
        cross = make_case(root / 'source', 'case-cross', 29)
        observe(active[0], cross)
        exporter.add_frame({})
        active[0] = 'another-epoch'
        expect_value_error(lambda: exporter.add_frame({}))
        assert exporter.episode_buffer['size'] == 1
        exporter.save_episode()
        assert record(4)['simulation_epoch'] == 'epoch-cross'
        checks.append('cross_epoch_append_rejected_before_writer')
        expect_value_error(lambda: observe('epoch-cross', dict(cross, case_id='replacement')))
        checks.append('case_change_within_epoch_rejected')

        missing = make_case(root / 'source', 'case-missing', 31)
        Path(missing['initial_state_path']).unlink()
        missing_record = save(missing, 'epoch-missing')
        assert not missing_record['evidence_available']
        assert 'FileNotFoundError' in missing_record['evidence_reason']
        checks.append('missing_evidence_preserves_episode_save')

        wrong = make_case(root / 'source', 'case-wrong', 37)
        path = Path(wrong['manifest_path'])
        manifest = json.loads(path.read_text())
        path.write_text(json.dumps(dict(manifest, case_id='wrong-case')))
        wrong_record = save(wrong, 'epoch-wrong')
        assert not wrong_record['evidence_available']
        assert 'does not match' in wrong_record['evidence_reason']
        checks.append('manifest_identity_mismatch_preserves_episode_save')

        tampered = make_case(root / 'source', 'case-tampered', 41)
        Path(tampered['initial_state_path']).write_bytes(b'tampered state')
        tampered_record = save(tampered, 'epoch-tampered')
        assert not tampered_record['evidence_available']
        assert 'SHA256' in tampered_record['evidence_reason']
        checks.append('tampered_initial_state_preserves_episode_save')

        # The first case is already copied. Modified source evidence must not
        # overwrite data referenced by the earlier discarded episode.
        path = Path(first['manifest_path'])
        original = path.read_bytes()
        path.write_text(json.dumps(dict(json.loads(original), changed=True)))
        conflict = save(first, 'epoch-a')
        assert not conflict['evidence_available']
        assert 'Conflicting' in conflict['evidence_reason']
        assert (dataset / old['dataset_manifest_path']).read_bytes() == original
        checks.append('saved_case_evidence_is_immutable')

        assert len(exporter.saved) == 9
    return dict(status='passed', checks=checks, check_count=len(checks),
                saved_mock_episodes=9, hardware_started=False, physics_executed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        help='Optional new directory for report.json; fixtures always use a temporary directory')
    args = parser.parse_args()
    if args.output_dir is not None and args.output_dir.exists():
        parser.error('--output-dir must not already exist')
    report = run_checks()
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f"PASS: {report['check_count']} spatial episode-link checks; "
          f"{report['saved_mock_episodes']} mock episodes; no DDS/GUI")


if __name__ == '__main__':
    main()
