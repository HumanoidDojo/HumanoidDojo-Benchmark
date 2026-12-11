"""Read-only CPU acceptance of the four existing 30 Hz Real datasets.

Checks every numeric frame and fully decodes every video. Optional native data
converter comparison uses unchanged original sources with private output paths.
No split, resampling, model training, scoring or hardware interface is started.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

TASKS = ('drawer_pick_toy','kneel_pick_toy_to_basket',
         'place_cushion_on_chair','throw_trash_long_dis')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def finite_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Nonfinite metadata value')
    if isinstance(value, dict):
        for item in value.values(): finite_json(item)
    if isinstance(value, list):
        for item in value: finite_json(item)


def dataset_path(root, template, **fields):
    relative = Path(template.format(**fields))
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Unsafe dataset metadata path')
    return root/relative


def check_episode(table, episode, info, offset, task_ids):
    """Validate original fields directly; return arrays without changing them."""
    import numpy as np
    import pyarrow as pa
    n = len(table)
    if n != episode['length'] or n <= 0:
        raise ValueError('Episode length differs from metadata')
    arrays = {}
    for name in table.column_names:
        column = table[name]
        dtype = column.type
        while pa.types.is_list(dtype) or pa.types.is_fixed_size_list(dtype):
            dtype = dtype.value_type
        if pa.types.is_integer(dtype) or pa.types.is_floating(dtype) or pa.types.is_boolean(dtype):
            value = np.asarray(column.to_pylist())
            if column.null_count or value.dtype.kind not in 'biuf' or not np.isfinite(value).all():
                raise ValueError('Missing/nonfinite numeric column: '+name)
            arrays[name] = value
    for name, width in [('observation.state',46),('action',78)]:
        if arrays[name].shape != (n,width):
            raise ValueError('Native state/action width differs: '+name)
        if table[name].type.value_type != pa.float32():
            raise ValueError('Expected original float32 storage: '+name)
    for name in ['frame_index','episode_index','index','task_index']:
        if table[name].type != pa.int64():
            raise ValueError('Expected original int64 storage: '+name)
    if table['timestamp'].type != pa.float32():
        raise ValueError('Expected original float32 timestamps')
    def equal(name, expected):
        if not np.array_equal(arrays[name].reshape(-1), expected):
            raise ValueError('Original index invariant differs: '+name)
    equal('frame_index',np.arange(n))
    equal('episode_index',np.full(n,episode['episode_index']))
    equal('index',np.arange(offset,offset+n))
    task = arrays['task_index'].reshape(-1)
    if len(np.unique(task)) != 1 or int(task[0]) not in task_ids:
        raise ValueError('Invalid original task index')
    if episode['tasks'] != [task_ids[int(task[0])]]:
        raise ValueError('Episode instruction differs from original task table')
    if not np.allclose(arrays['timestamp'].reshape(-1),np.arange(n)/info['fps'],rtol=0,atol=1e-5):
        raise ValueError('Original 30 Hz frame/timestamp alignment differs')
    return dict(frames=n,numeric_columns=list(arrays),
                state_sha256=hashlib.sha256(np.ascontiguousarray(arrays['observation.state'],dtype=np.float32).tobytes()).hexdigest(),
                action_sha256=hashlib.sha256(np.ascontiguousarray(arrays['action'],dtype=np.float32).tobytes()).hexdigest())


def check_video(job, ffmpeg, ffprobe):
    from fractions import Fraction
    command = [ffprobe,'-v','error','-select_streams','v:0','-show_entries',
               'stream=width,height,codec_name,avg_frame_rate,nb_frames','-of','json',str(job['path'])]
    probe = subprocess.run(command,check=True,capture_output=True,text=True)
    streams = json.loads(probe.stdout)['streams']
    if len(streams) != 1:
        raise ValueError('Expected one original ego video stream')
    stream = streams[0]
    if (stream['width'],stream['height']) != (640,480) or Fraction(stream['avg_frame_rate']) != 30:
        raise ValueError('Original video dimensions/frequency differ')
    command = [ffmpeg,'-nostdin','-v','error','-xerror','-hwaccel','none','-threads','1','-i',str(job['path']),
               '-map','0:v:0','-an','-sn','-dn','-vsync','0','-f','null','-',
               '-progress','pipe:1','-nostats']
    result = subprocess.run(command,capture_output=True,text=True,timeout=600)
    if result.returncode or result.stderr.strip():
        raise ValueError('Full video decode failed: '+str(job['path'])+' '+result.stderr[-1000:])
    counts = [int(line.split('=',1)[1].strip()) for line in result.stdout.splitlines() if line.startswith('frame=')]
    if not counts or counts[-1] != job['frames']:
        raise ValueError('Decoded frame count differs from numeric episode: '+str(job['path']))
    declared = stream.get('nb_frames')
    if declared not in (None,'N/A') and int(declared) != job['frames']:
        raise ValueError('Video metadata frame count differs')
    return dict(task=job['task'],episode=job['episode'],frames_decoded=counts[-1],
                codec=stream['codec_name'],width=640,height=480,fps=30,full_decode=True,
                video_sha256=job['sha256'])


def converter_child(args, output):
    source = args.convert_child.resolve(strict=True)
    sys.path.insert(0,str(source.parent))
    spec = importlib.util.spec_from_file_location('original_real_data_converter',source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (output/'data').mkdir()
    module.SOURCE = args.dataset_root
    module.JOB = output
    if args.converter_base:
        module.BASE = args.converter_base.resolve(strict=True)
    module.INPUTS = {}
    result = module.build('real',30)
    canonical = module.BASE/'dataset_v4_clear/dex/gripper/H05/30hz/meta/info.json'
    write(output/'converter-run.json',dict(status='passed',source=str(source),source_sha256=sha(source),
          path_bindings=dict(SOURCE=str(args.dataset_root),JOB=str(output),BASE=str(module.BASE)),result=result,
          canonical_state_info_sha256=sha(canonical),
          input_files=len(module.INPUTS),input_manifest=module.INPUTS,
          hardware_connected=False,model_imported=False,source_modified=False))


def converter_sources(before, after, provenance):
    """Allow relocated independent references, while retaining original hashes."""
    pins = {Path(row['path']).name: row for row in provenance['files']
            if str(row['path']).endswith(('real_job/prepare_data.py','real_job/common.py'))}
    original = Path(before).resolve(strict=True)
    candidate = Path(after).resolve(strict=True)
    if original.samefile(candidate):
        raise ValueError('Converter reference must be a separate original source copy')
    for path in [original,candidate,original.parent/'common.py',candidate.parent/'common.py']:
        if sha(path) != pins[path.name]['sha256']:
            raise ValueError('Converter/common source differs from original hash pin: '+str(path))
    return original,candidate,pins


def compare_converters(args, output):
    original,candidate,pins = converter_sources(args.converter_before,args.converter_after,
                                               read(args.converter_provenance))
    for label,source in [('before',original),('after',candidate)]:
        command = [sys.executable,'-I','-B',str(Path(__file__).absolute()),'--dataset-root',str(args.dataset_root),
                   '--output',str(output/label),'--convert-child',str(source)]
        if args.converter_base:
            command.extend(['--converter-base',str(args.converter_base)])
        environment = dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',
                           OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with (output/(label+'.log')).open('w') as log:
            result = subprocess.run(command,env=environment,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError('Original data converter failed: '+label)
    before,after = output/'before/data/real_30hz',output/'after/data/real_30hz'
    original_run = read(output/'before/converter-run.json')
    candidate_run = read(output/'after/converter-run.json')
    original_inputs = original_run['input_manifest']
    candidate_inputs = candidate_run['input_manifest']
    admitted_inputs = {row['path']:{k:row[k] for k in ['bytes','sha256']}
                       for row in read(output/'input-identities.json')}
    if original_inputs != candidate_inputs or original_inputs != admitted_inputs:
        raise ValueError('Converter input identity differs from the audited original dataset')
    if original_run['canonical_state_info_sha256'] != candidate_run['canonical_state_info_sha256']:
        raise ValueError('Original canonical state field resource differs between converter runs')
    left = {str(p.relative_to(before)):p for p in before.rglob('*') if p.is_file()}
    right = {str(p.relative_to(after)):p for p in after.rglob('*') if p.is_file()}
    if set(left) != set(right):
        raise ValueError('Original/candidate converter file sets differ')
    checks = []
    def canonical(value, root):
        if isinstance(value,str) and (value == str(root) or value.startswith(str(root)+os.sep)):
            return '$PRIVATE_OUTPUT'+value[len(str(root)):]
        if isinstance(value,list):return [canonical(item,root) for item in value]
        if isinstance(value,dict):return {k:canonical(v,root) for k,v in value.items()}
        return value
    for name,p in sorted(left.items()):
        q = right[name]
        if p.is_symlink() or q.is_symlink():
            equal = p.is_symlink() and q.is_symlink() and p.resolve() == q.resolve()
            mode = 'same_original_video_symlink'
        elif p.suffix == '.json':
            a,b = read(p),read(q)
            if name == 'prepared.json':
                a['prepared_at']=b['prepared_at']='$WALL_CLOCK_ONLY'
            equal = canonical(a,output/'before') == canonical(b,output/'after')
            mode = 'exact_json_except_explicit_private_prefix_and_prepared_wall_clock'
        else:
            equal = sha(p) == sha(q)
            mode = 'exact_file_sha256'
        if not equal:
            raise ValueError('Original/candidate converted content differs: '+name)
        checks.append(dict(path=name,equal=True,comparison=mode))
    result = dict(status='passed',original_converter_sha256=pins['prepare_data.py']['sha256'],
                  common_sha256=pins['common.py']['sha256'],provenance_sha256=sha(args.converter_provenance),
                  files=len(checks),checks=checks,episodes=200,fps=30,state_dim=46,action_dim=78,
                  original_input_identities_unchanged=True,
                  canonical_state_info_sha256=original_run['canonical_state_info_sha256'],
                  split_changed=False,resampling=False,scope='Unchanged original native V4 real data converter vs restored source, same interpreter and Dataset.v4 input; only SOURCE/JOB paths rebound to private outputs.')
    write(output/'converter-comparison.json',result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,choices=range(1,5),default=2)
    parser.add_argument('--ffmpeg',default=shutil.which('ffmpeg'))
    parser.add_argument('--ffprobe',default=shutil.which('ffprobe'))
    parser.add_argument('--converter-before',type=Path)
    parser.add_argument('--converter-after',type=Path)
    parser.add_argument('--converter-provenance',type=Path)
    parser.add_argument('--converter-base',type=Path,
                        help='Explicit resource root containing dataset_v4_clear/dex/gripper/H05/30hz/meta/info.json; otherwise preserve original BASE')
    parser.add_argument('--convert-child',type=Path,help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.dataset_root = args.dataset_root.resolve(strict=True)
    output = args.output.absolute()
    protected = [args.dataset_root,Path(__file__).resolve().parent]
    protected.extend(p.resolve().parent for p in [args.converter_before,args.converter_after,args.convert_child] if p)
    if output.exists() or output.is_symlink() or any(output.resolve().is_relative_to(p) or p.is_relative_to(output.resolve()) for p in protected):
        parser.error('Output must be new and separate from the original dataset')
    output.mkdir(parents=True)
    if args.convert_child:
        converter_child(args,output)
        return
    if not args.ffmpeg or not args.ffprobe:
        parser.error('Explicit installed CPU ffmpeg and ffprobe are required')
    converter_options = [args.converter_before,args.converter_after,args.converter_provenance]
    if any(converter_options) and not all(converter_options):
        parser.error('Provide all three converter comparison arguments')
    import numpy as np
    import pyarrow
    import pyarrow.parquet as pq
    identities,stats,video_jobs,snapshots = [],[],[],{}
    def bind(path):
        path = Path(path)
        value = dict(path=str(path.relative_to(args.dataset_root)),bytes=path.stat().st_size,sha256=sha(path))
        identities.append(value);snapshots[str(path)]=(path.stat().st_size,path.stat().st_mtime_ns)
        return value
    names = None
    for task in TASKS:
        root = args.dataset_root/task/'30hz'
        if (root/'UPDATING').exists() or (root.parent/'UPDATING').exists():
            raise ValueError('Original data update is in progress')
        info = read(root/'meta/info.json')
        if info['fps'] != 30 or info['total_episodes'] != 50 or info['total_tasks'] != 1:
            raise ValueError('Expected original four tasks × fifty episodes at 30 Hz')
        for path in sorted((root/'meta').iterdir()):
            if path.is_file():
                bind(path)
                for value in (lines(path) if path.suffix == '.jsonl' else [read(path)]): finite_json(value)
        features = info['features']
        if (features['observation.state']['shape'],features['action']['shape']) != ([46],[78]):
            raise ValueError('Original Real state46/action78 metadata differs')
        ordered = (features['observation.state']['names'],features['action']['names'])
        if names is None:names=ordered
        if ordered != names or len(ordered[0]) != 46 or len(ordered[1]) != 78:
            raise ValueError('Original Real state/action field ordering differs between tasks')
        task_ids = {row['task_index']:row['task'] for row in lines(root/'meta/tasks.jsonl')}
        episodes = lines(root/'meta/episodes.jsonl')
        if sorted(row['episode_index'] for row in episodes) != list(range(50)):
            raise ValueError('Original episode IDs are incomplete/duplicated')
        offset = 0
        for episode in episodes:
            index = episode['episode_index'];chunk = index//info['chunks_size']
            parquet = dataset_path(root,info['data_path'],episode_chunk=chunk,episode_index=index)
            identity = bind(parquet)
            check = check_episode(pq.read_table(parquet),episode,info,offset,task_ids)
            video = dataset_path(root,info['video_path'],episode_chunk=chunk,episode_index=index,video_key='observation.images.ego_view')
            video_identity = bind(video)
            video_jobs.append(dict(task=task,episode=index,path=video,frames=check['frames'],sha256=video_identity['sha256']))
            stats.append(dict(task=task,episode=index,parquet_sha256=identity['sha256'],**check))
            offset += check['frames']
        if offset != info['total_frames'] or info['total_videos'] != 50:
            raise ValueError('Original task frame/video totals differ')
        print(json.dumps(dict(task=task,episodes=50,numeric_frames_checked=offset,status='passed')),flush=True)
    videos = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(check_video,job,args.ffmpeg,args.ffprobe) for job in video_jobs]
        for future in as_completed(futures):
            videos.append(future.result())
            if len(videos)%20 == 0:print(json.dumps(dict(videos_fully_decoded=len(videos),of=200)),flush=True)
    for path,identity in snapshots.items():
        p=Path(path)
        if (p.stat().st_size,p.stat().st_mtime_ns) != identity:
            raise ValueError('Original dataset changed during read-only audit: '+path)
    write(output/'input-identities.json',sorted(identities,key=lambda row:row['path']))
    write(output/'episodes.json',stats)
    write(output/'videos.json',sorted(videos,key=lambda row:(row['task'],row['episode'])))
    conversion = compare_converters(args,output) if all(converter_options) else None
    result = dict(schema='humanoiddojo-real-four-task-data-acceptance-v1',status='passed',
          dataset_root=str(args.dataset_root),tasks=list(TASKS),episodes=200,frames=sum(row['frames'] for row in stats),
          fps=30,state_dim=46,action_dim=78,state_names=names[0],action_names=names[1],all_numeric_finite=True,
          all_numeric_fields_checked=True,video_count=len(videos),video_frames_fully_decoded=sum(row['frames_decoded'] for row in videos),
          all_videos_fully_cpu_decoded=True,input_identities_sha256=sha(output/'input-identities.json'),
          episode_checks_sha256=sha(output/'episodes.json'),video_checks_sha256=sha(output/'videos.json'),
          converter_comparison=None if conversion is None else {k:v for k,v in conversion.items() if k!='checks'},
          python=sys.version,numpy=np.__version__,pyarrow=pyarrow.__version__,
          ffmpeg_version=subprocess.run([args.ffmpeg,'-version'],capture_output=True,text=True,check=True).stdout.splitlines()[0],
          ffprobe_version=subprocess.run([args.ffprobe,'-version'],capture_output=True,text=True,check=True).stdout.splitlines()[0],
          source_sha256=sha(Path(__file__)),original_data_write_operations=False,original_source_write_operations=False,
          hardware_connected=False,model_imported=False,gpu_used=False,scoring_performed=False,
          split_changed=False,resampling=False,training_accepted=False,
          scope='All existing four-task 30 Hz numeric frames and videos, with optional unchanged native converter parity; no model/training, hardware, or Real scoring acceptance.')
    write(output/'verification.json',result)
    print(json.dumps(dict(status='passed',episodes=200,frames=result['frames'],videos_fully_decoded=len(videos),hardware_connected=False)),flush=True)


if __name__ == '__main__':
    main()
