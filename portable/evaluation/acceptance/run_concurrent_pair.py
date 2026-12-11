"""Supervise two independent original Main episodes on one host.

No renderer/model/controller settings change. The outer helpers receive the
same immutable request and keep separate directories and native sockets/caches.
This concurrent acceptance topology is explicitly not a performance baseline.
"""
import argparse
import csv
import ctypes
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent

# The existing outer helper has a finally block but no SIGTERM handler. Install
# one in its own interpreter without modifying that helper or any worker.
CHILD_WRAPPER = '''import ctypes,os,runpy,signal,sys
helper,parent=sys.argv[1],int(sys.argv[2])
def terminate(*_): raise KeyboardInterrupt('Concurrent supervisor requested cleanup')
signal.signal(signal.SIGTERM,terminate)
signal.signal(signal.SIGINT,terminate)
libc=ctypes.CDLL(None,use_errno=True)
if libc.prctl(1,signal.SIGTERM,0,0,0)!=0: raise OSError(ctypes.get_errno(),'PR_SET_PDEATHSIG')
if os.getppid()!=parent: raise KeyboardInterrupt('Concurrent supervisor already exited')
sys.argv=[helper]+sys.argv[3:]
runpy.run_path(helper,run_name='__main__')
'''
OOM = re.compile(r'CUDA(?: error)?: out of memory|CUDA_ERROR_OUT_OF_MEMORY|VK_ERROR_OUT_OF_DEVICE_MEMORY|OutOfMemoryError|RESOURCE_EXHAUSTED[^\n]*(?:memory|allocat)|GPU memory allocation failed',re.I)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path=Path(path);temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def proc(pid):
    try:
        text=Path(f'/proc/{pid}/stat').read_text(errors='replace');parts=text.rsplit(')',1)[1].split()
        return dict(pid=int(pid),state=parts[0],ppid=int(parts[1]),start_ticks=parts[19])
    except (FileNotFoundError,ProcessLookupError,PermissionError):
        return None


class OwnedProcesses:
    """Track process identities; adopted children are descendants of this subreaper."""
    def __init__(self):
        self.entries={};self.lock=threading.Lock();self.supervisor=os.getpid()
    def add(self,pid,label,reason):
        current=proc(pid)
        if current:
            with self.lock:self.entries[pid]=dict(current,label=label,ownership=reason)
    def scan(self):
        table={}
        for name in os.listdir('/proc'):
            if name.isdigit():
                current=proc(int(name))
                if current:table[int(name)]=current
        with self.lock:
            changed=True
            while changed:
                changed=False
                for pid,current in table.items():
                    if pid in self.entries and self.entries[pid]['start_ticks']==current['start_ticks']:continue
                    parent=self.entries.get(current['ppid']);parent_current=table.get(current['ppid'])
                    if parent and parent_current and parent['start_ticks']==parent_current['start_ticks']:
                        self.entries[pid]=dict(current,label=parent['label'],ownership='verified descendant')
                        changed=True
                    elif current['ppid']==self.supervisor:
                        # With PR_SET_CHILD_SUBREAPER, an otherwise orphaned
                        # renderer/simulator is adopted here even after setsid.
                        self.entries[pid]=dict(current,label='adopted_or_monitor',ownership='direct child of isolated supervisor/subreaper')
                        changed=True
    def matching(self,pid):
        current=proc(pid)
        with self.lock:entry=self.entries.get(pid)
        return bool(entry and current and current['start_ticks']==entry['start_ticks'])
    def alive(self):
        with self.lock:entries=list(self.entries.values())
        return [entry for entry in entries if self.matching(entry['pid']) and (proc(entry['pid']) or {}).get('state')!='Z']
    def signal(self,entry,signum,events):
        if self.matching(entry['pid']):
            try:
                os.kill(entry['pid'],signum)
                events.append(dict(pid=entry['pid'],start_ticks=entry['start_ticks'],signal=signum,ownership=entry['ownership']))
            except ProcessLookupError:pass


def subreaper(enabled, previous=None):
    libc=ctypes.CDLL(None,use_errno=True)
    if enabled:
        original=ctypes.c_int()
        if libc.prctl(37,ctypes.byref(original),0,0,0)!=0 or libc.prctl(36,1,0,0,0)!=0:
            raise OSError(ctypes.get_errno(),'Cannot establish isolated child-subreaper cleanup')
        return original.value
    if libc.prctl(36,int(previous),0,0,0)!=0:
        raise OSError(ctypes.get_errno(),'Cannot restore child-subreaper setting')


def number(value):
    try:return float(value.strip())
    except ValueError:return None


def gpu_snapshot():
    sample=dict(status='ok',gpus=[],compute_processes=[],queries={})
    commands={
        'global':['nvidia-smi','--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],
        'compute':['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv,noheader,nounits']}
    for name,command in commands.items():
        try:
            result=subprocess.run(command,text=True,capture_output=True,timeout=5)
            sample['queries'][name]=dict(status='ok' if result.returncode==0 else 'error',returncode=result.returncode,error=result.stderr.strip() or None)
            if result.returncode:continue
            for row in csv.reader(io.StringIO(result.stdout)):
                row=[value.strip() for value in row]
                if not row:continue
                if name=='global':
                    if len(row)!=6:raise ValueError('Unexpected global nvidia-smi row: '+repr(row))
                    sample['gpus'].append(dict(index=int(row[0]),uuid=row[1],name=row[2],used_mib=number(row[3]),total_mib=number(row[4]),utilization_percent=number(row[5])))
                else:
                    if len(row)!=4:raise ValueError('Unexpected compute nvidia-smi row: '+repr(row))
                    sample['compute_processes'].append(dict(gpu_uuid=row[0],pid=int(row[1]),process_name=row[2],used_mib=number(row[3])))
        except (OSError,subprocess.SubprocessError,ValueError) as error:
            sample['queries'][name]=dict(status='error',error=type(error).__name__+': '+str(error))
    good=sum(row['status']=='ok' for row in sample['queries'].values())
    sample['status']='ok' if good==2 else ('partial' if good else 'unavailable')
    return sample


class MemoryMonitor:
    def __init__(self,output,tracker,provider=None):
        self.output=output;self.tracker=tracker;self.provider=provider or gpu_snapshot
        self.stop_event=threading.Event();self.thread=None;self.peaks=dict(gpus={},compute_processes={})
        self.samples=0;self.errors=[]
    def run(self):
        with (self.output/'gpu-memory.jsonl').open('x') as journal:
            while not self.stop_event.is_set():
                started=time.monotonic()
                try:sample=self.provider()
                except Exception as error:sample=dict(status='unavailable',error=type(error).__name__+': '+str(error),gpus=[],compute_processes=[])
                sample.update(sample=self.samples,wall_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),monotonic_s=started)
                self.samples+=1
                for row in sample.get('gpus',[]):
                    value=row.get('used_mib');key=row['uuid']
                    if value is not None and value>self.peaks['gpus'].get(key,{}).get('observed_peak_mib_at_1s_sampling',-1):
                        self.peaks['gpus'][key]=dict(uuid=key,index=row.get('index'),observed_peak_mib_at_1s_sampling=value)
                for row in sample.get('compute_processes',[]):
                    row['owned_process']=self.tracker.matching(row['pid'])
                    current=proc(row['pid']);row['proc_start_ticks']=current['start_ticks'] if current else None
                    key=f"{row['gpu_uuid']}:{row['pid']}:{row['proc_start_ticks']}";value=row.get('used_mib')
                    if value is not None and value>self.peaks['compute_processes'].get(key,{}).get('observed_peak_mib_at_1s_sampling',-1):
                        self.peaks['compute_processes'][key]=dict(row,observed_peak_mib_at_1s_sampling=value)
                if sample.get('status')!='ok':self.errors.append(dict(sample=sample['sample'],status=sample.get('status'),error=sample.get('error'),queries=sample.get('queries')))
                sample['query_elapsed_s']=time.monotonic()-started
                journal.write(json.dumps(sample,sort_keys=True)+'\n');journal.flush()
                self.stop_event.wait(max(0,1-(time.monotonic()-started)))
    def start(self):
        self.thread=threading.Thread(target=self.run,name='readonly-gpu-memory',daemon=True);self.thread.start()
    def stop(self):
        self.stop_event.set()
        if self.thread:self.thread.join(timeout=12)
        return dict(samples=self.samples,sample_interval_target_s=1,observed_peaks=self.peaks,errors=self.errors,
                    monitor_stopped=self.thread is None or not self.thread.is_alive(),
                    limitation='Observed peaks at nominal 1-second sampling; subsecond peaks may be missed. Global memory includes ToDesk and unrelated contexts.',
                    readonly=True)


class PairInterrupted(Exception):
    def __init__(self,signum):
        self.signum=signum;super().__init__('Interrupted by signal '+str(signum))


def cleanup(processes,tracker,grace):
    events=[];tracker.scan()
    for side,process in processes.items():
        if process.poll() is None:
            with tracker.lock:entry=tracker.entries.get(process.pid)
            if entry:tracker.signal(entry,signal.SIGTERM,events)
    deadline=time.monotonic()+grace
    while any(process.poll() is None for process in processes.values()) and time.monotonic()<deadline:
        tracker.scan();time.sleep(.05)
    tracker.scan()
    for entry in tracker.alive():tracker.signal(entry,signal.SIGTERM,events)
    deadline=time.monotonic()+3
    while tracker.alive() and time.monotonic()<deadline:
        tracker.scan();time.sleep(.05)
    for entry in tracker.alive():tracker.signal(entry,signal.SIGKILL,events)
    for process in processes.values():
        try:process.wait(timeout=5)
        except subprocess.TimeoutExpired:pass
    tracker.scan()
    # Reap only adopted children with known start identities, never another
    # supervisor's or the user's processes.
    with tracker.lock:entries=list(tracker.entries.values())
    for entry in entries:
        current=proc(entry['pid'])
        if current and current['ppid']==os.getpid() and current['start_ticks']==entry['start_ticks']:
            try:os.waitpid(entry['pid'],os.WNOHANG)
            except ChildProcessError:pass
    remaining=tracker.alive()
    return dict(clean=not remaining,signal_events=events,remaining=remaining,
                identity_guard='PID + /proc start ticks, verified descendant chain or subreaper adoption')


def oom_evidence(output):
    for side in ['before','after']:
        for path in [output/f'{side}.log',output/side/'renderer.log',output/side/'simulation.log']:
            if not path.is_file():continue
            with path.open('rb') as stream:
                stream.seek(max(0,path.stat().st_size-65536));text=stream.read().decode(errors='replace')
            match=OOM.search(text)
            if match:return dict(side=side,path=str(path),match=match.group(0))
    return None


def run_pair(request,isaac_python,before_receipt,before_socket,after_receipt,after_socket,output,wall_timeout,
             *,episode_helper=None,sample_provider=None,cleanup_grace=75,startup_allowance=1200):
    output=Path(output);request=Path(request)
    if read(request).get('max_control_steps')!=9000:
        raise ValueError('Concurrent Main acceptance requires the original 9000 control steps / 180 simulated seconds')
    for path in [Path(before_receipt),Path(after_receipt)]:
        if not path.is_file():raise ValueError('Missing policy receipt: '+str(path))
    for path in [Path(before_socket),Path(after_socket)]:
        if not path.is_socket():raise ValueError('Policy socket is not ready: '+str(path))
    before_stat,after_stat=os.stat(before_socket),os.stat(after_socket)
    if (before_stat.st_dev,before_stat.st_ino)==(after_stat.st_dev,after_stat.st_ino):
        raise ValueError('Two independent upstream policy sockets are required')
    if wall_timeout<=0:raise ValueError('wall-timeout must be positive')
    helper=Path(episode_helper) if episode_helper else HERE/'run_forwarded_episode.py'
    output.mkdir(parents=True,exist_ok=False)
    previous=subreaper(True);tracker=OwnedProcesses();monitor=MemoryMonitor(output,tracker,sample_provider)
    processes={};logs=[];started=time.monotonic();code=0
    report=dict(schema='humanoiddojo-independent-concurrent-main-pair-v1',status='starting',
        topology='Two independent native renderer/simulation episodes concurrently sharing this host; separate workers, sockets, caches and output directories',
        performance_baseline=False,formal_baseline=False,original_simulated_seconds=180,
        concurrency_scope='Independent back-to-back launches without a barrier. Once one side exits, the remaining side runs alone; this does not claim two renderers run throughout both episodes.',
        exit_time_resolution='Exit timestamps are observations at supervisor polling/cleanup, not exact kernel process-exit times',
        request=str(request),request_sha256=hashlib.sha256(request.read_bytes()).hexdigest(),
        simulation_python=sys.executable,isaac_python=str(isaac_python),
        episode_wall_timeout_s=wall_timeout,supervisor_wall_timeout_s=wall_timeout+startup_allowance,
        startup_wall_allowance_s=startup_allowance,barrier_added=False,render_profile_changed=False,
        episode_helper=str(helper),episode_helper_sha256=hashlib.sha256(helper.read_bytes()).hexdigest(),runs={})
    write(output/'pair.json',report)
    try:
        monitor.start()
        for side,receipt,sock in [('before',before_receipt,before_socket),('after',after_receipt,after_socket)]:
            command=[sys.executable,'-I','-B','-c',CHILD_WRAPPER,str(helper),str(os.getpid()),
                '--request',str(request),'--policy-receipt',str(receipt),'--policy-socket',str(sock),
                '--isaac-python',str(isaac_python),'--output',str(output/side),'--wall-timeout',str(wall_timeout)]
            log=(output/f'{side}.log').open('w');logs.append(log)
            process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            processes[side]=process;tracker.add(process.pid,side,'outer helper created by this supervisor')
            report['runs'][side]=dict(pid=process.pid,command=command,output=str(output/side),
                launched_wall_offset_s=time.monotonic()-started,
                launched_wall_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                completion_wall_offset_s=None,exit_observed_wall_utc=None)
        report['status']='running';write(output/'pair.json',report)
        deadline=started+wall_timeout+startup_allowance
        while True:
            tracker.scan()
            evidence=oom_evidence(output)
            if evidence:
                report['oom_evidence']=evidence;raise RuntimeError('Owned episode reported out of memory: '+evidence['side'])
            done=True
            for side,process in processes.items():
                result=process.poll();report['runs'][side]['returncode']=result
                if result is None:done=False;continue
                if report['runs'][side]['completion_wall_offset_s'] is None:
                    report['runs'][side]['completion_wall_offset_s']=time.monotonic()-started
                    report['runs'][side]['exit_observed_wall_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
                if result:raise RuntimeError(f'{side} outer helper failed with return code {result}')
                outcome=read(output/side/'result.json')
                if outcome.get('status')!='completed' or not outcome.get('local_workers_stopped'):
                    raise RuntimeError(side+' did not report completed execution and worker cleanup')
            if done:report['status']='completed';break
            if time.monotonic()>deadline:raise TimeoutError('Explicit supervisor outer wall limit; simulated limits remained unchanged')
            time.sleep(.1)
    except PairInterrupted as error:
        report.update(status='interrupted',error=str(error),signal=error.signum);code=128+error.signum
    except BaseException as error:
        report.update(status='error',error=type(error).__name__+': '+str(error));code=2
    finally:
        report['memory_monitor']=monitor.stop()
        report['cleanup']=cleanup(processes,tracker,cleanup_grace)
        for side,process in processes.items():
            report['runs'][side]['returncode']=process.returncode
            if process.returncode is not None and report['runs'][side]['completion_wall_offset_s'] is None:
                report['runs'][side]['completion_wall_offset_s']=time.monotonic()-started
                report['runs'][side]['exit_observed_wall_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
                report['runs'][side]['exit_observed_during_cleanup']=True
        for log in logs:log.close()
        report['elapsed_wall_s']=time.monotonic()-started
        with tracker.lock:report['owned_process_identities']=list(tracker.entries.values())
        if not report['cleanup']['clean']:
            report['status']='error';report['cleanup_error']='Owned processes remain';code=2
        write(output/'pair.json',report)
        subreaper(False,previous)
    return code,report


def main(argv=None,*,episode_helper=None,sample_provider=None,cleanup_grace=75,startup_allowance=1200):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['request','isaac-python','before-receipt','before-socket','after-receipt','after-socket','output']:
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--wall-timeout',type=float,default=7200)
    args=parser.parse_args(argv)
    previous={}
    def interrupted(signum,_frame):raise PairInterrupted(signum)
    for signum in [signal.SIGTERM,signal.SIGINT]:previous[signum]=signal.signal(signum,interrupted)
    try:
        code,report=run_pair(args.request,args.isaac_python,args.before_receipt,args.before_socket,
            args.after_receipt,args.after_socket,args.output,args.wall_timeout,episode_helper=episode_helper,
            sample_provider=sample_provider,cleanup_grace=cleanup_grace,startup_allowance=startup_allowance)
        print(json.dumps({key:report[key] for key in ['status','elapsed_wall_s','cleanup']},indent=2),flush=True)
        return code
    finally:
        for signum,handler in previous.items():signal.signal(signum,handler)


if __name__=='__main__':
    raise SystemExit(main())
