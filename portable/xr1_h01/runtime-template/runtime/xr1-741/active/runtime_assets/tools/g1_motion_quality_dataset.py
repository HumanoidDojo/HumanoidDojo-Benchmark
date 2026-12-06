"""Bind quality evidence to frames actually saved by the native collector.

Per-frame methods only update bounded summaries. A private worker copies sealed
evidence after successful episode save. Only fully covered phases of a valid
successful collection can become references; discarded captures never do.
This module imports
no controller, simulator, DDS, camera, or GPU package.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import queue
import shutil
import threading
import time
import uuid


def _atomic(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def _hash(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def _finite(value):
    try:return not isinstance(value,bool) and math.isfinite(float(value))
    except (ValueError,TypeError):return False


class MotionQualityEpisodeLinks:
    """Install on one exporter, before any frame is appended.

    ``observe(packet)`` receives producer motion_quality path summaries.
    ``frame(episode, appended, epoch, sim_time)`` must run once per actual append
    decision. ``close()`` flushes this worker after all native saves complete.
    Failures are explicit per-episode diagnostics and never change raw data.
    """
    def __init__(self, exporter, *, queue_size=128):
        self.exporter=exporter
        self.root=Path(exporter.meta.root).resolve()
        self.fps=float(exporter.fps)
        if not _finite(self.fps) or self.fps<=0:raise ValueError('Invalid collection fps')
        self.sources={};self.bindings={};self.saved={};self.errors=[]
        self._lock=threading.RLock();self._queued=set();self._retry=set();self._closed=False
        self._jobs=queue.Queue(maxsize=queue_size)
        self._worker=threading.Thread(target=self._work,name='motion-quality-dataset',daemon=True)
        self._worker.start()
        original=exporter.save_episode
        def save_episode(*args,**kwargs):
            index=int(exporter.episode_buffer['episode_index'])
            count=int(exporter.episode_buffer.get('size',0))
            result=original(*args,**kwargs)
            if count:
                with self._lock:
                    binding=deepcopy(self.bindings.pop(index,{}))
                    binding.update(schema_version=1,episode_index=index,native_frame_count=count,
                        discarded=index in exporter.meta.info.get('discarded_episode_indices',[]),
                        saved_unix_s=time.time(),dataset=str(self.root),fps=self.fps)
                    self.saved[index]=binding
                self._enqueue(index)
            return result
        exporter.save_episode=save_episode

    def observe(self, packet):
        if self._closed or not isinstance(packet,dict):return
        source=packet.get('motion_quality')
        epoch=packet.get('simulation_epoch',packet.get('epoch'))
        if epoch is None or not isinstance(source,dict):return
        with self._lock:
            previous=self.sources.get(epoch)
            self.sources[epoch]=deepcopy(source)
            retry=[i for i,b in self.saved.items() if b.get('epoch')==epoch]
        if source.get('sealed') and source!=previous:
            for index in retry:self._enqueue(index)

    def frame(self, episode, appended, epoch, sim_time):
        if self._closed or not appended:return
        episode=int(episode)
        with self._lock:
            b=self.bindings.setdefault(episode,{'epoch':epoch,'frame_count':0,
                'clip_start':None,'clip_end':None,'max_frame_gap_s':0.,'invalid_time_count':0,
                'nonincreasing_time_count':0,'cross_epoch':False,'gap_intervals':[],
                'gap_interval_overflow':False})
            b['frame_count']+=1
            if epoch!=b['epoch']:b['cross_epoch']=True
            if not _finite(sim_time):
                b['invalid_time_count']+=1;return
            stamp=float(sim_time)
            if b['clip_start'] is None:b['clip_start']=stamp
            if b['clip_end'] is not None:
                gap=stamp-b['clip_end']
                b['max_frame_gap_s']=max(b['max_frame_gap_s'],gap)
                if gap<=0:b['nonincreasing_time_count']+=1
                if gap>1.5/self.fps+1e-9:
                    if len(b['gap_intervals'])<4096:b['gap_intervals'].append([b['clip_end'],stamp])
                    else:b['gap_interval_overflow']=True
            b['clip_end']=stamp

    def _enqueue(self,index):
        with self._lock:
            if self._closed:return
            if index in self._queued:
                self._retry.add(index);return
            self._queued.add(index)
            try:self._jobs.put_nowait(index)
            except queue.Full:
                self._queued.discard(index)
                self.errors.append({'episode_index':index,'error':'quality_evidence_queue_full'})

    def _work(self):
        while True:
            index=self._jobs.get()
            try:
                if index is None:return
                with self._lock:
                    binding=deepcopy(self.saved[index]);source=deepcopy(self.sources.get(binding.get('epoch')))
                self._publish(index,binding,source)
            except Exception as exc:
                record={'schema_version':1,'status':'failed','episode_index':index,
                    'reference_eligible':False,'raw_data_preserved':True,'error':f'{type(exc).__name__}: {exc}'}
                with self._lock:self.errors.append(record)
                try:_atomic(self._folder(index)/'binding.json',record)
                except Exception:pass
            finally:
                with self._lock:
                    self._queued.discard(index)
                    again=index in self._retry
                    self._retry.discard(index)
                self._jobs.task_done()
                if again:self._enqueue(index)

    def _folder(self,index):
        return self.root/'meta/motion_quality/episodes'/f'{index:06d}'

    def _publish(self,index,binding,source):
        folder=self._folder(index)
        record={**binding,'source':source,'status':'pending','reference_eligible':False}
        if not source or not source.get('trace_path') or not source.get('result_path'):
            record['reason']='保存帧尚无对应的质量证据来源';_atomic(folder/'binding.json',record);return
        trace=Path(source['trace_path']);result_path=Path(source['result_path'])
        if not trace.is_file() or not result_path.is_file():
            record['reason']='质量轨迹尚未封存；不生成参考轨迹';_atomic(folder/'binding.json',record);return
        result_bytes=result_path.read_bytes();result=json.loads(result_bytes)
        evidence=result.get('trace',{})
        if evidence.get('complete') is not True:
            record['reason']='质量轨迹封存不完整';_atomic(folder/'binding.json',record);return
        from g1_motion_quality_io import read_trace
        header,samples,events,final=read_trace(trace)
        if (result.get('task_id')!=source.get('task_id') or header.get('task_id')!=source.get('task_id')
                or result.get('episode_id')!=source.get('episode_id')
                or (header.get('epoch') is not None and header['epoch']!=binding.get('epoch'))):
            raise ValueError('Quality task/episode/epoch does not match actual saved frames')
        digest=_hash(trace)
        if not evidence.get('sha256') or evidence['sha256']!=digest:
            raise ValueError('Sealed quality trace SHA256 mismatch')
        # Validate actual saved table rows independently of the callback count.
        import pyarrow.parquet as pq
        info=json.loads((self.root/'meta/info.json').read_text())
        parquet=self.root/info.get('data_path','data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet').format(
            episode_chunk=index//int(info.get('chunks_size',1000)),episode_index=index)
        rows=pq.read_metadata(parquet).num_rows
        complete=(binding.get('frame_count')==binding['native_frame_count']==rows
            and not binding.get('cross_epoch') and not binding.get('invalid_time_count')
            and not binding.get('nonincreasing_time_count') and binding.get('clip_start') is not None
            and not binding.get('gap_interval_overflow'))
        folder.mkdir(parents=True,exist_ok=True)
        target=folder/'trace.jsonl'
        if target.exists():
            if _hash(target)!=digest:raise ValueError('Existing quality evidence must never be overwritten')
        else:
            temporary=target.with_name(target.name+'.'+uuid.uuid4().hex+'.tmp')
            try:
                shutil.copyfile(trace,temporary)
                if _hash(temporary)!=digest:raise ValueError('Quality trace changed while copying')
                temporary.replace(target)
            finally:
                if temporary.exists():temporary.unlink()
        copied_result=folder/'result.json'
        if copied_result.exists() and copied_result.read_bytes()!=result_bytes:
            raise ValueError('Existing quality result must never be overwritten')
        if not copied_result.exists():
            temporary=copied_result.with_name('result.json.'+uuid.uuid4().hex+'.tmp')
            temporary.write_bytes(result_bytes);temporary.replace(copied_result)
        from g1_motion_quality import build_reference_from_trace,_digest
        if header.get('scoring_backend') == 'factory_scoring_20261123.g1_motion_quality':
            from factory_scoring_20261123.g1_motion_quality import build_reference_from_trace, _digest
        outcome=result.get('outcome',final.get('outcome',{}))
        reference=build_reference_from_trace(target,clip_start=binding.get('clip_start'),
            clip_end=binding.get('clip_end'),coverage_tolerance_s=1./self.fps,
            epoch=binding.get('epoch'),episode_index=index,collected=binding.get('clip_start') is not None,
            discarded=binding['discarded'],outcome=outcome,source_dataset=str(self.root))
        for pid,phase in list(reference['phases'].items()):
            if any(low<phase['end_sim_time']-1e-9 and high>phase['start_sim_time']+1e-9
                   for low,high in binding.get('gap_intervals',[])):
                reference['excluded_phases'][pid]='saved collection has a sampling gap within this phase'
                reference['phases'].pop(pid)
        partial=bool(reference.get('excluded_phases'))
        reasons=[]
        if not complete:reasons.append('实际采集帧绑定不完整或存在时间缺口')
        if partial:reasons.append('仅完整覆盖且无采集缺口的阶段可作参考；其余阶段明确排除')
        if binding['discarded']:reasons.append('该录制段已丢弃')
        if result.get('mode')!='teleop':reasons.append('来源并非遥操作数采')
        reference['eligible']=bool(reference['eligible'] and reference['phases'] and complete and result.get('mode')=='teleop')
        reference['collection_coverage']={'complete':complete,'partial':partial,'frame_count':rows,
            'maximum_allowed_frame_gap_s':1.5/self.fps,'max_frame_gap_s':binding.get('max_frame_gap_s'),
            'coverage_tolerance_s':1./self.fps,'gap_intervals':binding.get('gap_intervals',[]),
            'reference_scope':'complete_phases_only','reasons':reasons}
        reference['trace']['path']='trace.jsonl'
        reference.pop('reference_sha256',None);reference['reference_sha256']=_digest(reference)
        _atomic(folder/'reference.json',reference)
        candidate=Path(source.get('reference_path') or '')
        if candidate.is_file():
            _atomic(folder/'runtime_reference_candidate.json',json.loads(candidate.read_text()))
        record.update(status='complete',evidence_complete=True,collection_complete=complete,
            partial=partial,reference_eligible=reference['eligible'],reasons=reasons,
            trace_path='trace.jsonl',trace_sha256=digest,result_path='result.json',
            result_sha256=hashlib.sha256(result_bytes).hexdigest(),reference_path='reference.json',
            reference_sha256=reference['reference_sha256'],parquet_rows=rows,
            completed_unix_s=time.time())
        _atomic(folder/'binding.json',record)

    def close(self,timeout=10.):
        if self._closed:return not self._worker.is_alive()
        # Recheck pending sources once at cleanup, including a seal that reached
        # disk before the collector received its last producer heartbeat.
        with self._lock:indices=list(self.saved)
        for index in indices:self._enqueue(index)
        deadline=time.monotonic()+timeout
        while self._jobs.unfinished_tasks and time.monotonic()<deadline:time.sleep(.01)
        self._closed=True
        try:self._jobs.put_nowait(None)
        except queue.Full:return False
        self._worker.join(timeout=max(0.,deadline-time.monotonic()))
        return not self._worker.is_alive()
