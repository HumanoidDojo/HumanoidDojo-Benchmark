"""Durable H02 render -> continuous view -> verified A800 upload -> training.

Nothing starts unless --run is passed. This program never starts a renderer.
It waits for the already authorised renderer identity, publishes an independently
validated training view, and invokes the separately deployed idempotent runner.
Partial outputs are preserved and never silently replaced or deleted.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
AUDIT = Path('/home/wbc/文档/ChatGPT/导航部署/output/H02-visibility-audit-20261107')
JOB_ID = 'H02_head48_20261107'
SOURCE = HERE/'datasets/H02_bowl_to_sink_server_head48_clean'
TRAINING = HERE/'training-staging/H02_bowl_to_sink_server_head48_contiguous_en'
REMOTE_JOB = '/gaozt-test1/guoerxin/groot/jobs/H02_head48_20261107'
REMOTE_FINAL = '/gaozt-test1/guoerxin/groot/datasets/H02_bowl_to_sink_server_head48_contiguous_en'
REMOTE_STAGING = '/gaozt-test1/guoerxin/groot/datasets/.H02_bowl_to_sink_server_head48_contiguous_en.uploading-20261107'
PROMPT = 'Pick up the bowl from the table and place it in the kitchen sink.'
MANIFEST = 'provenance/upload_manifest.json'
EXPECTED = {'episodes': 111, 'frames': 53729, 'videos': 333, 'parents': 48}


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temporary.open('w') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
        stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def process_identity(pid):
    try:
        fields = Path(f'/proc/{int(pid)}/stat').read_text().rsplit(')', 1)[1].split()
        return None if fields[0] == 'Z' else fields[19]
    except (OSError, ValueError, IndexError):
        return None


def same_process(identity):
    if not identity or not identity.get('pid') or identity.get('start_ticks') is None:
        return False
    current = process_identity(identity['pid'])
    return current is not None and str(current) == str(identity['start_ticks'])


@contextmanager
def exclusive(path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another pipeline process owns '+str(path)) from exc
        yield


def safe_relative(root, relative):
    rel = Path(relative)
    if rel.is_absolute() or '..' in rel.parts or not relative:
        raise ValueError('Unsafe manifest relative path: '+relative)
    result = root/rel
    if not result.resolve().is_relative_to(root.resolve()):
        raise ValueError('Manifest path escapes root')
    return result


def verify_manifest(root):
    root = Path(root)
    manifest = read(root/MANIFEST)
    if manifest.get('hash') != 'sha256' or not isinstance(manifest.get('files'), dict):
        raise ValueError('Unsupported upload manifest')
    actual = set()
    for path in root.rglob('*'):
        if path.is_symlink():
            raise ValueError('Symlink in upload dataset: '+str(path))
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    expected = set(manifest['files']) | {MANIFEST}
    if actual != expected:
        raise ValueError(f'Manifest file-set differs: missing={sorted(expected-actual)}, extra={sorted(actual-expected)}')
    total = 0
    for relative, record in manifest['files'].items():
        path = safe_relative(root, relative)
        if (path.stat().st_size != record['size_bytes'] or sha(path) != record['sha256']):
            raise ValueError('Upload manifest digest/size mismatch: '+relative)
        total += path.stat().st_size
    return {'manifest_sha256': sha(root/MANIFEST), 'file_count': len(manifest['files']), 'byte_count': total}


def verify_training(root, source):
    """Hash every upload file and compare every measured row with its parent."""
    import numpy as np
    import pyarrow.parquet as pq
    root, source = Path(root), Path(source)
    verified = verify_manifest(root)
    info, original_info = read(root/'meta/info.json'), read(source/'meta/info.json')
    episodes, links = rows(root/'meta/episodes.jsonl'), rows(root/'meta/episode_sources.jsonl')
    report = read(root/'provenance/cleaning_report.json')
    if ({'episodes': info['total_episodes'], 'frames': info['total_frames'], 'videos': info['total_videos']}
            != {k: EXPECTED[k] for k in ['episodes', 'frames', 'videos']}):
        raise ValueError('Training view totals differ from authorised 111/53729/333')
    if len(episodes) != EXPECTED['episodes'] or len(links) != EXPECTED['episodes']:
        raise ValueError('Training episode metadata is incomplete')
    if read(root/'meta/render_status.json').get('status') != 'complete':
        raise ValueError('Training camera publications are incomplete')
    if rows(root/'meta/tasks.jsonl') != [{'task_index': 0, 'task': PROMPT}]:
        raise ValueError('English task metadata differs')
    for field in ['source_unchanged', 'all_measured_state_action_columns_identical',
                  'new_segment_is_not_claimed_as_an_independent_success']:
        if report.get(field) is not True:
            raise ValueError('Source value-preservation report failed: '+field)
    if report.get('gaps_crossed_by_output_segments') != 0 or report.get('excluded_short_frames') != 0:
        raise ValueError('Unexpected crossed gaps or excluded frames')
    canonical = read(source/'meta/clean_plan.json')
    origin_by_source = {(Path(e['source_dataset']).name, e['source_episode_index']): e for e in canonical['episodes']}
    canonical_segments = rows(source/'meta/training_segments_plan.jsonl')
    expected_boundaries = {(s['parent_episode_index'], s['start_frame_inclusive'], s['end_frame_exclusive']) for s in canonical_segments}
    actual_boundaries, parents, epochs, cache = set(), set(), set(), {}
    offset = 0
    for new, (episode, link) in enumerate(zip(episodes, links)):
        if episode['episode_index'] != new or link['episode_index'] != new or episode['tasks'] != [PROMPT]:
            raise ValueError('Episode index or English task association differs')
        old = link['parent_clean_episode_index']; parents.add(old)
        origin_key = (Path(link['parent_source']['source_dataset']).name,
                      link['parent_source']['source_episode_index'])
        origin = origin_by_source[origin_key]
        if not link.get('parent_epoch') or link['parent_epoch'] != origin['parent_epoch']:
            raise ValueError('A segment is missing its canonical parent epoch')
        epochs.add(link['parent_epoch'])
        if link.get('parent_outcome') != 'success' or link.get('segment_outcome') != 'not_independently_assessed':
            raise ValueError('Segment success must not be inferred from parent success')
        start, end = link['parent_frame_start_inclusive'], link['parent_frame_end_exclusive']
        actual_boundaries.add((old, start, end))
        path = root/info['data_path'].format(episode_index=new, episode_chunk=new//info['chunks_size'])
        table = pq.read_table(path)
        if old not in cache:
            original = source/original_info['data_path'].format(episode_index=old, episode_chunk=old//original_info['chunks_size'])
            if sha(original) != link['parent_parquet_sha256']:
                raise ValueError('Parent Parquet changed after training-view generation')
            cache[old] = pq.read_table(original)
        parent = cache[old].slice(start, end-start)
        measured = [k for k in table.column_names if k not in {'episode_index', 'frame_index', 'index', 'timestamp'}]
        if not table.select(measured).equals(parent.select(measured)):
            raise ValueError(f'Measured state/action differs from parent: segment {new}')
        count = end-start
        if (count < 40 or count != episode['length'] or count != table.num_rows
                or table['episode_index'].to_pylist() != [new]*count
                or table['frame_index'].to_pylist() != list(range(count))
                or table['index'].to_pylist() != list(range(offset, offset+count))
                or set(table['task_index'].to_pylist()) != {0}):
            raise ValueError('Segment indices, task_index or minimum horizon mismatch')
        sim = np.asarray(table['observation.scene.sim_time_s'].to_numpy(), dtype=float)
        if not np.isfinite(sim).all() or np.any(np.diff(sim) > .1+1e-8) or np.any(np.diff(sim) < -1e-6):
            raise ValueError('Output segment crosses a clock gap')
        for key in table.column_names:
            if not np.isfinite(np.asarray(table[key].to_pylist(), dtype=float)).all():
                raise ValueError('Nonfinite measured training values')
        clock = table['timestamp'].to_numpy()
        expected_clock = (np.arange(count)/info['fps']).astype(clock.dtype)
        if not np.array_equal(clock, expected_clock):
            raise ValueError('Segment timestamp clock differs')
        publication = read(root/f'meta/render_publications/episode_{new:06d}.json')
        if publication['status'] != 'complete' or publication['parquet_sha256'] != sha(path):
            raise ValueError('Segment publication does not seal its Parquet')
        for camera in ['ego_view', 'left_wrist', 'right_wrist']:
            record = publication['videos'][camera]
            video = safe_relative(root, record['relative_path'])
            if record['frame_count'] != count or sha(video) != record['sha256']:
                raise ValueError('Segment video publication hash/count mismatch')
        offset += count
    if (actual_boundaries != expected_boundaries or len(parents) != 48 or len(epochs) != 48
            or offset != EXPECTED['frames'] or len(list((root/'videos').rglob('*.mp4'))) != 333):
        raise ValueError('Canonical boundaries, unique parents, epochs or video count mismatch')
    for path, digest in report['original_files_sha256'].items():
        if sha(path) != digest:
            raise ValueError('Original data/video changed: '+path)
    return dict(verified, status='passed', expected=EXPECTED, unique_parent_epochs=len(epochs),
                source_values_exact=True, source_unchanged=True, gap_crossings=0)


# This same standard-library-only verifier runs on A800. Ownership metadata and
# receipts live in the job directory, never inside the manifest-covered dataset.
REMOTE_CODE = r'''
import fcntl,hashlib,json,os,pathlib,sys,time
a=json.loads(sys.argv[1]); job=pathlib.Path(a['job'])
if not (job/'start_runner.py').is_file():raise ValueError('Authorised remote runner is not deployed')
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def write(p,v):
 t=p.with_name(p.name+'.'+str(os.getpid())+'.tmp')
 with t.open('w') as f:f.write(json.dumps(v,indent=2)+'\n');f.flush();os.fsync(f.fileno())
 t.replace(p)
def verify(root):
 mp=root/'provenance/upload_manifest.json'
 if sha(mp)!=a['manifest_sha256']:raise ValueError('Remote manifest identity differs')
 m=read(mp)
 if m.get('hash')!='sha256':raise ValueError('Unsupported remote manifest')
 actual=set()
 for p in root.rglob('*'):
  if p.is_symlink():raise ValueError('Remote dataset contains symlink')
  if p.is_file():actual.add(p.relative_to(root).as_posix())
 expected=set(m['files'])|{'provenance/upload_manifest.json'}
 if actual!=expected:raise ValueError('Remote file set differs: missing='+repr(sorted(expected-actual))+' extra='+repr(sorted(actual-expected)))
 total=0
 for rel,r in m['files'].items():
  p=pathlib.Path(rel)
  if p.is_absolute() or '..' in p.parts:raise ValueError('Unsafe remote manifest path')
  p=root/p
  if p.stat().st_size!=r['size_bytes'] or sha(p)!=r['sha256']:raise ValueError('Remote hash/size mismatch: '+rel)
  total+=p.stat().st_size
 return {'passed':True,'status':'passed','root':a['final'],'manifest_sha256':sha(mp),'expected_files':len(m['files']),'verified_files':len(m['files']),'verified_bytes':total,'errors':[],'extra_files':[],'verified_unix_s':time.time()}
with (job/'upload.lock').open('a+') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 final=pathlib.Path(a['final']);stage=pathlib.Path(a['staging']);owner=job/'upload-owner.json'
 claim={k:a[k] for k in ['job_id','manifest_sha256','final','staging']}
 if owner.exists() and read(owner)!=claim:raise ValueError('Remote upload ownership differs; refusing overwrite')
 receipt_path=job/'upload-verification.json'
 if receipt_path.exists() and read(receipt_path).get('manifest_sha256')!=a['manifest_sha256']:raise ValueError('Remote receipt belongs to another manifest')
 if a['action']=='prepare':
  if final.exists():
   receipt=verify(final);print(json.dumps({'status':'already_committed','receipt':receipt}))
  else:
   if stage.exists() and any(stage.iterdir()) and not owner.exists():raise ValueError('Unowned partial remote upload; refusing overwrite')
   if not owner.exists():
    with owner.open('x') as f:json.dump(claim,f);f.flush();os.fsync(f.fileno())
   stage.mkdir(parents=True,exist_ok=True);print(json.dumps({'status':'upload_required'}))
 elif a['action']=='commit':
  if final.exists():receipt=verify(final)
  else:
   if not owner.exists() or read(owner)!=claim:raise ValueError('Upload ownership missing')
   receipt=verify(stage)
   if final.exists():raise ValueError('Final destination appeared during verification')
   os.rename(stage,final)
  receipt['job_id']=a['job_id'];write(job/'upload-verification.json',receipt);print(json.dumps(receipt))
 else:raise ValueError('Unsupported upload operation')
'''


class Pipeline:
    def __init__(self, args):
        self.args = args
        self.job = args.job_dir.resolve()
        self.source, self.training = args.source.resolve(), args.training.resolve()
        self.stage = self.training.with_name('.'+self.training.name+'.building-'+JOB_ID)
        self.config = {'job_id': JOB_ID, 'source': str(self.source), 'training': str(self.training),
            'render_pid': args.render_pid, 'render_start_ticks': str(args.render_start_ticks),
            'ssh_host': args.ssh_host, 'remote_job': args.remote_job,
            'remote_final': args.remote_final, 'remote_staging': args.remote_staging,
            'expected': EXPECTED, 'action_horizon': 40}
        self.config_sha = hashlib.sha256(json.dumps(self.config, sort_keys=True).encode()).hexdigest()
        self.state_path = self.job/'state.json'
        self.state = read(self.state_path) if self.state_path.exists() else {'steps': {}}
        if self.state.get('config_sha256', self.config_sha) != self.config_sha:
            raise ValueError('Existing pipeline job has another configuration')
        if self.state.get('status') == 'failed' and not args.resume:
            raise ValueError('Prior pipeline failed; inspect logs then use --resume for completed-step recovery')

    def save(self, **updates):
        self.state.update(updates, config=self.config, config_sha256=self.config_sha,
                          pid=os.getpid(), start_ticks=process_identity(os.getpid()), updated_unix_s=time.time())
        atomic(self.state_path, self.state)

    def event(self, event, **detail):
        self.job.mkdir(parents=True, exist_ok=True)
        value = {'time_unix_s': time.time(), 'event': event, **detail}
        with (self.job/'events.jsonl').open('a') as stream:
            stream.write(json.dumps(value, ensure_ascii=False)+'\n'); stream.flush(); os.fsync(stream.fileno())
        print(json.dumps(value, ensure_ascii=False), flush=True)

    def step(self, name, step_status, **detail):
        self.state.setdefault('steps', {})[name] = {**detail, 'status': step_status, 'updated_unix_s': time.time()}
        self.save(stage=name, status='running' if step_status != 'failed' else 'failed')
        self.event('step_'+step_status, step=name, **detail)

    def sleep(self):
        self.save()
        time.sleep(self.args.poll_seconds)

    def ssh(self, command, *, timeout=120):
        argv = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=7', self.args.ssh_host,
                shlex.join([str(x) for x in command])]
        try:
            result = subprocess.run(argv, check=True, capture_output=True, text=True,
                                    stdin=subprocess.DEVNULL, timeout=timeout)
        except subprocess.CalledProcessError as exc:
            self.event('ssh_command_failed', returncode=exc.returncode, stderr=(exc.stderr or '')[-8000:])
            raise
        return json.loads(result.stdout)

    def remote_upload(self, action, manifest):
        value = {'action': action, 'job_id': JOB_ID, 'job': self.args.remote_job,
                 'staging': self.args.remote_staging, 'final': self.args.remote_final,
                 'manifest_sha256': manifest['manifest_sha256']}
        return self.ssh(['python3', '-c', REMOTE_CODE, json.dumps(value)], timeout=1800)

    def validate_training(self, root):
        # The durable supervisor itself needs only the standard library. The
        # recorded data-collection interpreter owns Arrow/NumPy validation.
        command = [str(self.args.python), str(Path(__file__).resolve()),
                   '--validate-training', str(root), '--source', str(self.source)]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        return json.loads(result.stdout)

    def wait_render(self):
        self.step('render', 'waiting', authorised_pid=self.args.render_pid,
                  authorised_start_ticks=str(self.args.render_start_ticks), starts_another_renderer=False)
        last = None
        while True:
            path = self.source/'meta/render_job.json'
            render = read(path)
            atomic(self.job/'render-state.json', render)
            status = render.get('status')
            if status in {'failed', 'error', 'cancelled', 'stopped'}:
                raise RuntimeError('Existing renderer failed: '+json.dumps(render, ensure_ascii=False))
            if status == 'complete':
                info = read(self.source/'meta/info.json')
                if (info['total_episodes'] != 48 or info['total_frames'] != 53729 or info['total_videos'] != 144
                        or read(self.source/'meta/render_status.json')['status'] != 'complete'):
                    raise ValueError('Renderer reported completion without 48/53729/144 verified publications')
                self.step('render', 'complete', total_episodes=48, total_videos=144)
                return
            expected = {'pid': self.args.render_pid, 'start_ticks': str(self.args.render_start_ticks)}
            if not same_process(expected):
                raise RuntimeError('Authorised renderer exited or PID changed before completion; no replacement will be started')
            if int(render.get('pid', -1)) != self.args.render_pid or int(render.get('workers', 0)) != 1:
                raise ValueError('Render job belongs to another process or worker configuration')
            snapshot = json.dumps(render, sort_keys=True)
            if snapshot != last:
                self.event('render_progress', render_status=render); last = snapshot
            self.sleep()

    def command(self, argv, phase):
        """Log a durable child identity; a surviving identical child is awaited."""
        digest = hashlib.sha256(json.dumps(argv).encode()).hexdigest()
        prior = self.state.get('active_command')
        if same_process(prior):
            if prior.get('argv_sha256') != digest:
                raise ValueError('A different prior child is still running')
            self.event('waiting_existing_child', child=prior)
            while same_process(prior):
                self.sleep()
            return  # Caller verifies the resulting output before accepting it.
        with (self.job/(phase+'.log')).open('ab', buffering=0) as log:
            log.write(('\nCOMMAND '+shlex.join(argv)+'\n').encode())
            child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, close_fds=True)
            identity = {'pid': child.pid, 'start_ticks': process_identity(child.pid),
                        'argv_sha256': digest, 'phase': phase, 'argv': argv}
            self.save(active_command=identity)
            while child.poll() is None:
                self.sleep()
            self.save(active_command=None)
            if child.returncode:
                raise RuntimeError(f'{phase} exited {child.returncode}; see {self.job/(phase+".log")}')

    def build_training(self):
        self.step('training_view', 'running', destination=str(self.training))
        if self.training.exists():
            result = self.validate_training(self.training)
            self.step('training_view', 'complete', reused_verified_existing=True, **result)
            return result
        claim_path = self.job/'training-stage-owner.json'
        claim = {'config_sha256': self.config_sha, 'stage': str(self.stage), 'final': str(self.training)}
        if claim_path.exists() and read(claim_path) != claim:
            raise ValueError('Training stage belongs to another configuration')
        if self.stage.exists():
            if not claim_path.exists():
                raise ValueError('Unowned partial training view; refusing overwrite')
            if same_process(self.state.get('active_command')):
                prior = self.state['active_command']
                self.event('waiting_existing_training_child', child=prior)
                while same_process(prior):
                    self.sleep()
            if not (self.stage/MANIFEST).is_file():
                raise ValueError('Owned training stage is partial and its builder has exited; preserved for inspection, not overwritten')
        else:
            if not claim_path.exists():
                atomic(claim_path, claim)
            self.stage.parent.mkdir(parents=True, exist_ok=True)
            self.command([str(self.args.python), str(HERE/'prepare_H02_training_view.py'),
                          '--source', str(self.source), '--output-dir', str(self.stage),
                          '--min-frames', '40', '--video-workers', '3'], 'training_view')
        result = self.validate_training(self.stage)
        if self.training.exists():
            raise FileExistsError('Final training view appeared; refusing overwrite')
        self.stage.rename(self.training)
        atomic(self.job/'training-validation.json', result)
        self.step('training_view', 'complete', **result)
        return result

    def upload(self, verified):
        self.step('upload', 'running', manifest_sha256=verified['manifest_sha256'])
        # The runner legitimately creates statistics after the immutable upload
        # receipt. A resumed supervisor must reattach through that receipt and
        # job state, not reapply a pre-training no-extra-files rule to live data.
        query = '''import json,pathlib,sys
j=pathlib.Path(sys.argv[1]);r=j/'upload-verification.json';s=j/'state.json'
print(json.dumps({'receipt':json.loads(r.read_text()) if r.exists() else None,
 'state':json.loads(s.read_text()) if s.exists() else None}))'''
        retries = 0
        while True:
            try:
                existing = self.ssh(['python3', '-c', query, self.args.remote_job], timeout=30)
                break
            except (subprocess.SubprocessError, OSError, ValueError) as exc:
                retries += 1
                delay = min(60, self.args.poll_seconds*min(retries, 2))
                self.save(remote_poll_error=str(exc), remote_next_retry_delay_s=delay)
                self.event('upload_state_query_temporarily_failed', error=str(exc), retry_in_s=delay)
                time.sleep(delay)
        receipt, remote_state = existing.get('receipt'), existing.get('state') or {}
        started_statuses = {'waiting_gpus', 'smoke_running', 'smoke_validating', 'formal_waiting_gpus',
                            'formal_running', 'formal_validating', 'completed', 'failed'}
        if receipt and remote_state.get('status') in started_statuses:
            self.check_receipt(receipt, verified)
            atomic(self.job/'upload-verification.json', receipt)
            self.step('upload', 'complete', reused_verified_receipt_for_existing_job=True, **receipt)
            self.event('reattaching_without_reupload', remote_status=remote_state['status'])
            return
        remote = self.remote_upload('prepare', verified)
        if remote['status'] != 'already_committed':
            ssh_command = shlex.join(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=7'])
            rsync_path = shlex.join(['flock', '-n', self.args.remote_job+'/upload.lock', 'rsync'])
            self.command(['rsync', '--archive', '--partial', '--checksum', '--protect-args',
                          '--rsync-path', rsync_path, '-e', ssh_command, str(self.training)+'/',
                          self.args.ssh_host+':'+self.args.remote_staging+'/'], 'upload')
        receipt = self.remote_upload('commit', verified)
        self.check_receipt(receipt, verified)
        atomic(self.job/'upload-verification.json', receipt)
        self.step('upload', 'complete', **receipt)

    def check_receipt(self, receipt, verified):
        if (receipt.get('passed') is not True or receipt.get('manifest_sha256') != verified['manifest_sha256']
                or receipt.get('expected_files') != verified['file_count']
                or receipt.get('verified_files') != verified['file_count']
                or receipt.get('verified_bytes') != verified['byte_count']
                or receipt.get('root') != self.args.remote_final or receipt.get('errors') or receipt.get('extra_files')):
            raise ValueError('Remote upload receipt does not match verified local payload')

    def monitor_runner(self):
        self.step('remote_training', 'running')
        last, start_resolved, failures = None, False, 0
        missing_identity_polls, startup_grace = 0, 0
        entered_training = {'smoke_running', 'smoke_validating', 'formal_waiting_gpus',
                            'formal_running', 'formal_validating'}
        read_code = '''import json,pathlib,sys
p=pathlib.Path(sys.argv[1]);s=json.loads(p.read_text());pid=s.get('runner_pid');ticks=s.get('runner_start_ticks')
alive=False
if pid and ticks:
 try:
  f=pathlib.Path('/proc/'+str(int(pid))+'/stat').read_text().rsplit(')',1)[1].split()
  alive=f[0]!='Z' and str(f[19])==str(ticks)
 except (OSError,ValueError,IndexError):pass
print(json.dumps({'state':s,'runner_identity_alive':alive}))'''
        while True:
            try:
                snapshot = self.ssh(['python3', '-c', read_code, self.args.remote_job+'/state.json'], timeout=30)
                remote = snapshot['state']
                started_this_poll = False
                if not start_resolved and remote.get('status') not in {'completed', 'failed'}:
                    if snapshot['runner_identity_alive']:
                        self.event('reconnected_existing_remote_runner', runner_pid=remote.get('runner_pid'))
                    elif remote.get('status') in entered_training:
                        # Once any training stage has begun, a dead runner is a
                        # failed execution, never permission to start it again.
                        self.event('existing_training_runner_identity_missing', remote_state=remote)
                    else:
                        # start_runner owns the authoritative remote lock, full
                        # PID/ticks/cmdline checks and late-stage restart refusal.
                        # A lost SSH reply is safe to retry through this same
                        # idempotent entry point; it cannot start a second job.
                        response = self.ssh(['python', self.args.remote_job+'/start_runner.py'], timeout=30)
                        atomic(self.job/'remote-start.json', response)
                        self.event('remote_runner_start_response', response=response)
                        started_this_poll, startup_grace = True, 1
                    start_resolved = True
                if remote.get('status') not in {'completed', 'failed'}:
                    if snapshot['runner_identity_alive']:
                        missing_identity_polls, startup_grace = 0, 0
                    elif started_this_poll:
                        pass  # This state/proc snapshot predates the starter.
                    elif startup_grace:
                        startup_grace -= 1
                    else:
                        missing_identity_polls += 1
                        self.event('remote_runner_identity_not_live', successful_proc_checks=missing_identity_polls,
                                   runner_pid=remote.get('runner_pid'), runner_start_ticks=remote.get('runner_start_ticks'))
                        if missing_identity_polls >= 2:
                            atomic(self.job/'remote-state.json', remote)
                            self.save(remote_state=remote, remote_runner_identity_alive=False,
                                      remote_runner_lost=True)
                            self.step('remote_training', 'failed', error='PriorRunnerLost: two successful remote proc checks found the runner identity dead; no automatic training restart')
                            raise RuntimeError('PriorRunnerLost: remote runner died while state remained '+str(remote.get('status')))
                failures = 0
            except (subprocess.SubprocessError, OSError, ValueError) as exc:
                failures += 1
                delay = min(60, self.args.poll_seconds*min(failures, 2))
                self.save(remote_poll_error=str(exc), remote_consecutive_poll_failures=failures,
                          remote_next_retry_delay_s=delay)
                self.event('remote_poll_temporarily_failed', error=str(exc), retry_in_s=delay)
                time.sleep(delay); continue
            atomic(self.job/'remote-state.json', remote)
            self.save(remote_state=remote, remote_poll_error=None, remote_consecutive_poll_failures=0,
                      remote_runner_identity_alive=snapshot['runner_identity_alive'])
            status = remote.get('status')
            snapshot = json.dumps(remote, sort_keys=True)
            if snapshot != last:
                self.event('remote_progress', remote=remote); last = snapshot
            if status == 'failed':
                raise RuntimeError('A800 runner failed: '+json.dumps(remote, ensure_ascii=False))
            if status == 'completed':
                self.step('remote_training', 'complete', remote_state=remote)
                self.save(status='complete', stage='complete', final_checkpoint=remote.get('final_checkpoint'))
                self.event('pipeline_complete', final_checkpoint=remote.get('final_checkpoint'))
                return
            self.sleep()

    def run(self):
        if self.state.get('status') == 'complete':
            self.event('already_complete', final_checkpoint=self.state.get('final_checkpoint')); return
        self.save(status='running', error=None)
        self.event('pipeline_started', config=self.config)
        try:
            self.wait_render()
            result = self.build_training()
            self.upload(result)
            self.monitor_runner()
        except BaseException as exc:
            self.save(status='failed', error=f'{type(exc).__name__}: {exc}')
            self.event('pipeline_failed', error=f'{type(exc).__name__}: {exc}', stage=self.state.get('stage'))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='Start the reviewed durable pipeline; otherwise only print its configuration')
    parser.add_argument('--validate-training', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--resume', action='store_true', help='Resume a reviewed failed job without replacing partial datasets')
    parser.add_argument('--job-dir', type=Path, default=AUDIT/'pipeline')
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--training', type=Path, default=TRAINING)
    parser.add_argument('--python', type=Path, default=Path('/home/wbc/Psi0/third_party/GR00T-WholeBodyControl/.venv_data_collection/bin/python'))
    parser.add_argument('--render-pid', type=int, default=619874)
    parser.add_argument('--render-start-ticks', default='116602068')
    parser.add_argument('--ssh-host', default='A800')
    parser.add_argument('--remote-job', default=REMOTE_JOB)
    parser.add_argument('--remote-final', default=REMOTE_FINAL)
    parser.add_argument('--remote-staging', default=REMOTE_STAGING)
    parser.add_argument('--poll-seconds', type=int, default=30)
    args = parser.parse_args()
    if args.validate_training:
        print(json.dumps(verify_training(args.validate_training, args.source), ensure_ascii=False)); return
    if args.poll_seconds < 1 or args.poll_seconds > 60:
        parser.error('--poll-seconds must be between 1 and 60')
    pipeline = Pipeline(args)
    if not args.run:
        print(json.dumps({'execution': 'not_started', 'config': pipeline.config,
                          'training_stage': str(pipeline.stage), 'job_dir': str(pipeline.job)},
                         ensure_ascii=False, indent=2)); return
    with exclusive(pipeline.job/'pipeline.lock'):
        # Reload under the lock; another process may have completed since parse.
        pipeline = Pipeline(args)
        pipeline.run()


if __name__ == '__main__':
    main()
