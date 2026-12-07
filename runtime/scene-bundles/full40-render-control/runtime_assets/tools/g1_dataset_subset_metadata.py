"""Project auxiliary dataset associations without changing captured evidence.

The caller owns the transactional destination, Parquet/state files and core
LeRobot/deferred/source metadata. Only explicit dataset-episode association
fields are projected here. Producer epochs, task stages, spatial case IDs and
sealed quality trace/result/reference bytes retain their original identities.
"""
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import shutil

CORE_META = {'info.json', 'episodes.jsonl', 'episodes_stats.jsonl', 'tasks.jsonl',
             'stats.json', 'deferred_render.json', 'scene_recording'}
GLOBAL_META = {'cameras.json', 'tactile.json', 'modality.json', 'camera_client_latency.jsonl',
               'collection_status.json'}
EXTRA_META = {'motion_quality', 'spatial_randomization', 'simulation_sessions.jsonl',
              'benchmark_episodes', 'benchmark_results', 'latency_annotations',
              'episode_render', 'subset_provenance'}
QUALITY_FILES = {'binding.json', 'trace.jsonl', 'result.json', 'reference.json',
                 'runtime_reference_candidate.json', 'complete.json', 'trace_complete.json'}


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _safe(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'Unsafe dataset-relative metadata reference: {relative}')
    value = (root / relative).resolve()
    if not value.is_relative_to(root):
        raise ValueError(f'Metadata reference escapes dataset: {relative}')
    return value


def _episode(path):
    match = re.fullmatch(r'episode_(\d+)\.json', path.name)
    if match is None:
        raise ValueError(f'Unsupported episode metadata filename: {path}')
    return int(match.group(1))


def copy_subset_metadata(source: Path, dest: Path, mapping: dict[int, int]) -> dict:
    """Copy retained auxiliary evidence and derive explicit new associations.

    ``dest`` must already contain its final core meta/info.json. Paths written
    into associations are dataset-relative, so a later atomic directory rename
    cannot make them stale. The caller archives original metadata separately.
    Unknown layouts/references fail closed; this never modifies ``source``.
    """
    source, dest = Path(source).resolve(), Path(dest).resolve()
    if source == dest or dest.is_relative_to(source) or source.is_relative_to(dest):
        raise ValueError('Subset source and destination must be separate directories')
    if (not mapping or any(type(k) is not int or type(v) is not int or k < 0 or v < 0
                           for k, v in mapping.items())
            or set(mapping.values()) != set(range(len(mapping)))):
        raise ValueError('Mapping requires old integer indices to unique contiguous new indices')
    mapping = dict(sorted(mapping.items()))
    src_info, dst_info = _read(source / 'meta/info.json'), _read(dest / 'meta/info.json')
    if (any(old >= int(src_info['total_episodes']) for old in mapping)
            or int(dst_info['total_episodes']) != len(mapping)):
        raise ValueError('Subset mapping disagrees with source/destination episode counts')
    if set(mapping) & set(src_info.get('discarded_episode_indices', [])):
        raise ValueError('Subset must not retain an explicitly discarded episode')
    if int(src_info.get('total_videos', 0)) or any((source / 'videos').rglob('*.mp4')):
        raise ValueError('This metadata projection accepts unrendered raw datasets only')
    unknown = {path.name for path in (source / 'meta').iterdir()} - CORE_META - GLOBAL_META - EXTRA_META
    if unknown:
        raise ValueError(f'Unsupported auxiliary metadata must be audited explicitly: {sorted(unknown)}')
    for path in (source / 'meta').rglob('*'):
        if path.is_symlink():
            raise ValueError(f'Symlinked source metadata is unsupported: {path}')
    audit = {'schema_version': 1, 'kind': 'dataset-subset-metadata-projection',
             'source_dataset': str(source), 'destination_scope': 'dataset_root_relative',
             'old_to_new': {str(k): v for k, v in mapping.items()},
             'copied_immutable': [], 'projected_associations': [], 'dropped': [],
             'global_capture_scope': [], 'issues': [], 'reference_eligibility_promoted': False}
    claimed = set()

    def copy(origin, relative):
        origin = Path(origin).resolve()
        if not origin.is_relative_to(source) or not origin.is_file():
            raise ValueError(f'Cannot copy external/missing metadata evidence: {origin}')
        target = _safe(dest, relative)
        sha = _sha(origin)
        if target.exists():
            if not target.is_file() or _sha(target) != sha:
                raise FileExistsError(f'Destination evidence differs: {target}')
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origin, target)
        if _sha(target) != sha:
            raise ValueError('Metadata evidence changed during copy')
        audit['copied_immutable'].append({'source': origin.relative_to(source).as_posix(),
                                        'path': Path(relative).as_posix(), 'sha256': sha,
                                        'size': target.stat().st_size})
        return sha

    def write(relative, value, origin):
        target = _safe(dest, relative)
        if target.exists():
            raise FileExistsError(f'Projected association already exists: {target}')
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        audit['projected_associations'].append({'path': Path(relative).as_posix(),
            'sha256': _sha(target), 'source': Path(origin).relative_to(source).as_posix(),
            'source_sha256': _sha(origin)})

    def provenance(origin, old):
        return {'schema_version': 1, 'source_dataset': str(source),
                'source_dataset_episode_index': old, 'dataset_episode_index': mapping[old],
                'source_association_path': origin.relative_to(source).as_posix(),
                'source_association_sha256': _sha(origin),
                'evidence_identity': 'captured producer/task/epoch identifiers remain unchanged'}

    def linked(origin, old):
        value = _read(origin)
        if value.get('episode_index') != old:
            raise ValueError(f'Episode filename/content association mismatch: {origin}')
        if value.get('discarded') is True:
            raise ValueError(f'Retained association contradicts discarded selection: {origin}')
        value['episode_index'] = mapping[old]
        value['subset_projection'] = provenance(origin, old)
        return value

    for name in sorted(GLOBAL_META):
        origin = source / 'meta' / name
        if origin.is_file():
            if name in {'camera_client_latency.jsonl', 'collection_status.json'}:
                relative = Path('provenance/source_meta') / name
                copy(origin, relative)
                audit['global_capture_scope'].append({'path': relative.as_posix(),
                    'scope': ('archived original collection-session diagnostics; not the active state of the cleaned subset'
                              if name == 'collection_status.json' else
                              'archived original full capture-session diagnostics; not active subset statistics')})
            else:
                copy(origin, Path('meta') / name)

    # Recover each kept producer epoch independently of session event indices.
    epoch_to_old = defaultdict(list)
    for old in mapping:
        with (source / 'scene_state' / f'episode_{old:06d}.jsonl').open() as stream:
            first = json.loads(next(stream))
        epoch = first['snapshot']['epoch']
        epoch_to_old[epoch].append(old)

    quality = source / 'meta/motion_quality'
    if quality.exists():
        if {path.name for path in quality.iterdir()} != {'episodes'}:
            raise ValueError('Unsupported motion_quality metadata layout')
        for folder in sorted((quality / 'episodes').iterdir()):
            if not folder.is_dir() or not re.fullmatch(r'\d{6}', folder.name):
                raise ValueError(f'Unsupported quality episode folder: {folder}')
            old = int(folder.name)
            if old not in mapping:
                audit['dropped'].append(folder.relative_to(source).as_posix())
                continue
            names = {path.name for path in folder.iterdir()}
            if names - QUALITY_FILES or 'binding.json' not in names:
                raise ValueError(f'Unsupported/missing quality evidence files: {folder}')
            binding_path = folder / 'binding.json'
            original_binding = _read(binding_path)
            if 'binding_sha256' in original_binding:
                protected = deepcopy(original_binding)
                original_digest = protected.pop('binding_sha256')
                if original_digest != _digest(protected):
                    raise ValueError(f'Original quality binding digest mismatch: {folder}')
            binding = linked(binding_path, old)
            relative = Path('meta/motion_quality/episodes') / f'{mapping[old]:06d}'
            for key, filename in (('trace', 'trace.jsonl'), ('result', 'result.json')):
                if key + '_sha256' in binding:
                    declared = binding.get(key + '_path')
                    if declared != filename or not (folder / filename).is_file():
                        raise ValueError(f'Unsupported/missing quality {key} reference: {folder}')
                    if _sha(folder / filename) != binding[key + '_sha256']:
                        raise ValueError(f'Quality {key} evidence hash mismatch: {folder}')
            if (folder / 'result.json').is_file() and (folder / 'trace.jsonl').is_file():
                result_evidence = _read(folder / 'result.json').get('trace', {})
                if (result_evidence.get('complete') is not True
                        or result_evidence.get('sha256') != _sha(folder / 'trace.jsonl')):
                    raise ValueError(f'Quality result does not seal its copied trace: {folder}')
            if (folder / 'reference.json').is_file():
                reference = _read(folder / 'reference.json')
                content = deepcopy(reference)
                digest = content.pop('reference_sha256', None)
                if digest is None or _digest(content) != digest:
                    raise ValueError(f'Quality reference content hash mismatch: {folder}')
                if reference.get('episode_index') != old or reference.get('trace', {}).get('path') != 'trace.jsonl':
                    raise ValueError(f'Unsupported quality reference association: {folder}')
                if _sha(folder / 'trace.jsonl') != reference['trace'].get('sha256'):
                    raise ValueError(f'Quality reference trace hash mismatch: {folder}')
                if binding.get('reference_sha256') not in (None, digest):
                    raise ValueError('Quality binding/reference digest disagreement')
                if bool(binding.get('reference_eligible')) != bool(reference.get('eligible')):
                    raise ValueError('Quality binding/reference eligibility disagreement')
                binding['immutable_reference_episode_index'] = old
                binding['immutable_reference_source_dataset'] = reference.get('source_dataset')
                if reference.get('eligible'):
                    from g1_motion_quality import load_reference_bank
                    load_reference_bank(folder / 'reference.json')
            for name in sorted(names - {'binding.json'}):
                copy(folder / name, relative / name)
            binding['dataset'] = '.'
            binding['dataset_path_scope'] = 'dataset_root_relative'
            binding['dataset_episode_path'] = relative.as_posix()
            # Only this association is derived. Original reference/trace/result
            # hashes and eligibility are kept; old identifiers in immutable
            # evidence are expressly documented instead of silently rewritten.
            binding.pop('binding_sha256', None)
            binding['binding_sha256'] = _digest(binding)
            write(relative / 'binding.json', binding, binding_path)

    spatial = source / 'meta/spatial_randomization'
    if spatial.exists():
        for origin in sorted(spatial.iterdir()):
            if origin.name == 'cases':
                continue
            if not origin.is_file():
                raise ValueError(f'Unsupported spatial metadata: {origin}')
            old = _episode(origin)
            if old not in mapping:
                audit['dropped'].append(origin.relative_to(source).as_posix())
                continue
            value = linked(origin, old)
            for kind in ('manifest', 'initial_state'):
                key = 'dataset_' + kind + '_path'
                relative = value.get(key)
                if relative is None:
                    if value.get('evidence_available') is True:
                        raise ValueError('Spatial evidence declared available without a local path')
                    continue
                path = _safe(source, relative)
                if not Path(relative).is_relative_to('meta/spatial_randomization/cases'):
                    raise ValueError('Spatial evidence must stay under its cases directory')
                digest = value.get('dataset_' + kind + '_sha256')
                if not digest or _sha(path) != digest:
                    raise ValueError('Spatial case evidence hash mismatch')
                if Path(relative).as_posix() not in claimed:
                    copy(path, relative)
                    claimed.add(Path(relative).as_posix())
            write(Path('meta/spatial_randomization') / f'episode_{mapping[old]:06d}.json', value, origin)

    # Latency event IDs/frame indices/time bounds are per trajectory, not dataset
    # episode indices. They stay untouched; only the explicit outer link changes.
    for relative_dir in (Path('latency_annotations'), Path('meta/latency_annotations')):
        folder = source / relative_dir
        if not folder.exists():
            continue
        for origin in sorted(folder.iterdir()):
            old = _episode(origin)
            if old not in mapping:
                audit['dropped'].append(origin.relative_to(source).as_posix())
                continue
            value = linked(origin, old)
            if value.get('video_files'):
                raise ValueError('Unexpected pre-render video paths in latency annotations')
            value['data_file'] = dst_info.get('data_path',
                'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet').format(
                    episode_chunk=mapping[old] // int(dst_info.get('chunks_size', 1000)),
                    episode_index=mapping[old])
            _safe(dest, value['data_file'])
            write(relative_dir / f'episode_{mapping[old]:06d}.json', value, origin)

    benchmark_keys = set()
    folder = source / 'meta/benchmark_episodes'
    if folder.exists():
        for origin in sorted(folder.iterdir()):
            old = _episode(origin)
            if old not in mapping:
                audit['dropped'].append(origin.relative_to(source).as_posix())
                continue
            value = linked(origin, old)
            benchmark_keys.add((value.get('run_id'), value.get('attempt_id')))
            write(Path('meta/benchmark_episodes') / f'episode_{mapping[old]:06d}.json', value, origin)
    folder = source / 'meta/benchmark_results'
    if folder.exists():
        for origin in sorted(folder.iterdir()):
            if not origin.is_file() or origin.suffix != '.json':
                raise ValueError(f'Unsupported benchmark result: {origin}')
            value = _read(origin)
            if (value.get('run_id'), value.get('attempt_id')) in benchmark_keys:
                copy(origin, Path('meta/benchmark_results') / origin.name)
            else:
                audit['dropped'].append(origin.relative_to(source).as_posix())

    sessions = source / 'meta/simulation_sessions.jsonl'
    if sessions.exists():
        target = dest / 'meta/simulation_sessions.jsonl'
        if target.exists():
            raise FileExistsError(target)
        output = []
        for number, line in enumerate(sessions.read_text().splitlines(), 1):
            if not line.strip():
                continue
            value = json.loads(line)
            old_indices = epoch_to_old.get(value.get('epoch'), [])
            if not old_indices:
                continue
            original_index = value.get('episode_index')
            new_indices = [mapping[index] for index in old_indices]
            value['episode_index'] = new_indices[0] if len(new_indices) == 1 else None
            value['dataset_episode_indices'] = new_indices
            value['subset_projection'] = {'source_line_1based': number,
                'source_record_episode_index': original_index,
                'source_dataset_episode_indices': old_indices,
                'association_rule': 'saved scene snapshot epoch; event counter is not assumed to name a saved clip'}
            output.append(value)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n' for row in output))
        audit['projected_associations'].append({'path': 'meta/simulation_sessions.jsonl',
            'source_sha256': _sha(sessions), 'sha256': _sha(target), 'retained_rows': len(output),
            'association_rule': 'epoch-based; original event episode counter preserved separately'})

    render = source / 'meta/episode_render'
    if render.exists():
        if {path.name for path in render.iterdir()} - {'capture_jobs'}:
            raise ValueError('Unexpected RGB/publication state in unrendered source')
        jobs = render / 'capture_jobs'
        if jobs.exists():
            for origin in sorted(jobs.iterdir()):
                old = _episode(origin)
                if old not in mapping:
                    audit['dropped'].append(origin.relative_to(source).as_posix())
                    continue
                value = linked(origin, old)
                if value.get('status') != 'pending' or value.get('render_started') is not False:
                    raise ValueError('Only untouched manual pending render jobs may be projected')
                value['raw_dataset'] = value['video_dataset'] = '.'
                value['dataset_path_scope'] = 'dataset_root_relative'
                write(Path('meta/episode_render/capture_jobs') / f'episode_{mapping[old]:06d}.json', value, origin)

    audit['status'] = 'complete'
    audit['copied_immutable_count'] = len(audit['copied_immutable'])
    audit['projected_association_count'] = len(audit['projected_associations'])
    return audit
