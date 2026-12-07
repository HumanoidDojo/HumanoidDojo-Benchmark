"""Small metadata projection fixtures; no real dataset or renderer is used."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from g1_dataset_subset_metadata import copy_subset_metadata


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False) + '\n')


def inventory(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob('*') if path.is_file()}


class SubsetMetadataTests(unittest.TestCase):
    def fixture(self, directory):
        source, target = Path(directory)/'source', Path(directory)/'subset'
        write_json(source/'meta/info.json', {'total_episodes': 2, 'total_videos': 0,
                                            'discarded_episode_indices': [1]})
        write_json(target/'meta/info.json', {'total_episodes': 1, 'total_videos': 0})
        write_json(source/'scene_state/episode_000000.jsonl',
                   {'snapshot': {'epoch': 'original-producer-epoch'}})
        status = {'schema_version': 1, 'dataset': '/original/session/dataset',
                  'active': False, 'simulation_state': 'stopped', 'episode_index': 1,
                  'decision': 'discarded', 'simulation_epoch': 'original-producer-epoch'}
        write_json(source/'meta/collection_status.json', status)
        (source/'meta/camera_client_latency.jsonl').write_text('{"latency_ms": 4.0}\n')
        return source, target, status

    def test_collection_status_is_archived_without_becoming_active_subset_state(self):
        with tempfile.TemporaryDirectory() as directory:
            source, target, status = self.fixture(directory)
            before = inventory(source)
            # Production filtering already archives the source meta directory.
            # The projection must also accept an identical pre-existing archive.
            original = source/'meta/collection_status.json'
            archived = target/'provenance/source_meta/collection_status.json'
            archived.parent.mkdir(parents=True)
            archived.write_bytes(original.read_bytes())
            audit = copy_subset_metadata(source, target, {0: 0})
            self.assertEqual(audit['status'], 'complete')
            self.assertFalse((target/'meta/collection_status.json').exists())
            self.assertEqual(archived.read_bytes(), original.read_bytes())
            self.assertEqual(json.loads(archived.read_text()), status)
            self.assertEqual(inventory(source), before)
            self.assertFalse((target/'meta/camera_client_latency.jsonl').exists())
            self.assertEqual((target/'provenance/source_meta/camera_client_latency.jsonl').read_bytes(),
                             (source/'meta/camera_client_latency.jsonl').read_bytes())
            scopes = {row['path']: row['scope'] for row in audit['global_capture_scope']}
            self.assertIn('not the active state of the cleaned subset',
                          scopes['provenance/source_meta/collection_status.json'])
            self.assertIn('not active subset statistics',
                          scopes['provenance/source_meta/camera_client_latency.jsonl'])

    def test_unknown_metadata_still_requires_explicit_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            source, target, _ = self.fixture(directory)
            write_json(source/'meta/unreviewed_metadata.json', {'active': True})
            before = inventory(source)
            with self.assertRaisesRegex(ValueError, 'Unsupported auxiliary metadata'):
                copy_subset_metadata(source, target, {0: 0})
            self.assertEqual(inventory(source), before)
            self.assertFalse((target/'meta/collection_status.json').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
