"""Headless optimized Isaac observation services for the formal evaluation worker."""
from pathlib import Path
import os
import subprocess
import time
import uuid

from fullspeed import file_sha,read,write
from gpu_slots import verify_renderer_card


HERE=Path(__file__).resolve().parent
PROGRAM=HERE/'figure_renderer_optimized.py'
FLEET=HERE.parents[1]/'offline_eval_20261202/renderer_fleet_20261202'


def profile():
    return dict(algorithm='buffered-usd-adaptive-isaac-v1',renderer=str(PROGRAM),renderer_sha256=file_sha(PROGRAM),
                scene_updates_sha256=file_sha(HERE/'scene_updates.py'),maximum_instances=2,
                admission='measured-dual-v2')


def assigned_grant(q,worker,card):
    path=FLEET/'handoffs'/(card['uuid']+'.json')
    if not path.is_file():return None
    record=read(path); job=q.snapshot()['jobs'].get(record['key'],{});lease=job.get('lease') or {}
    if record['worker']!=worker or record['uuid']!=card['uuid']:return None
    if lease.get('token')!=record['token'] or lease.get('worker')!=worker or lease['expires']<=time.time():
        return None
    # An atomic receipt prevents a completed handoff being reused on the next loop.
    path.replace(path.with_name(record['token']+'.consumed.json'))
    return record['key'],record['token']


def transfer_unstarted_grant(root,worker,policy_plan):
    from scene_queue import Queue,TTL
    q=Queue(root)
    parts=Path(policy_plan).resolve().relative_to(q.root/'attempts').parts
    if len(parts)!=5 or parts[3:]!=('service','policy-plan.json'):
        raise ValueError('Unexpected policy plan for worker handoff')
    checkpoint,scene,old_token=parts[:3]
    key=f'{checkpoint}/{scene}'
    with q.edit() as data:
        job=data['jobs'][key];lease=job.get('lease') or {};now=time.time()
        if (job.get('model_pause') or lease.get('worker')!=worker or lease.get('token')!=old_token
                or lease.get('expires',0)<=now):return
        uid,=lease['device_uuids']
        token=uuid.uuid4().hex
        write(FLEET/'handoffs'/(uid+'.json'),dict(key=key,token=token,worker=worker,uuid=uid,previous=old_token,reason='rolling_lanes'))
        lease.update(token=token,heartbeat=now,expires=now+TTL)


def second_capacity(total,free,footprint):
    # Use the loaded task's native footprint, with headroom for a different camera stage.
    estimate=max(4096,footprint+512)
    reserve=max(1536,round(estimate*.25))
    return dict(total_mib=total,free_mib=free,primary_mib=footprint,second_budget_mib=estimate,
                reserve_mib=reserve,dual_allowed=free>=estimate+reserve)


def _mib_report(gpu,primary_pid):
    query=subprocess.check_output(['nvidia-smi','-i',str(gpu['index']),'--query-gpu=memory.total,memory.free','--format=csv,noheader,nounits'],text=True,timeout=4)
    total,free=map(int,query.strip().split(','))
    raw=subprocess.check_output(['nvidia-smi','-i',str(gpu['index']),'--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=4)
    owned=[]
    for line in raw.splitlines():
        fields=[v.strip() for v in line.split(',')]
        if len(fields)==2 and fields[0]==str(primary_pid) and fields[1].isdigit():owned.append(int(fields[1]))
    if not owned:return None
    # RTX can report the same graphics/compute allocation twice.
    return second_capacity(total,free,max(owned))


class RenderPool:
    def __init__(self,config,checkpoint,component,cache,ipc,card,launch,environment,probe):
        self.config=config;self.component=component;self.cache=cache;self.ipc=Path(ipc);self.card=card
        self.launch=launch;self.environment=environment;self.probe=probe
        self.checkpoint=checkpoint['id'];self.disabled=FLEET/'single_on_oom'/(self.checkpoint+'.json')
        self.slots=[];self.available=0;self.checked=0.;self.pending_since=0.;self.second_used=False
        self.active_cases={}
        self.secondary_failed=False;self.memory=None;self.last_state=None;self.prestart=False
        self._launch(0)
        hint=FLEET/'memory_hints'/(component.parent.name+'.json')
        if hint.is_file() and not self.probe and not self.disabled.is_file():
            prior=read(hint)
            if prior['checkpoint']==self.checkpoint and prior['uuid']==card['uuid']:
                sample=prior['measurement']
                self.memory=second_capacity(sample['total_mib'],sample['free_mib'],sample['primary_mib'])
                if self.memory['dual_allowed']:
                    self.prestart=True;self._launch(1)
        self._report('starting_primary')

    def _launch(self,slot):
        label='isaac' if slot==0 else 'isaac-1'
        # A socket per slot means observations and USD stages are never shared across services.
        address=self.ipc/label
        output=self.component/label;output.mkdir()
        runtime=self.environment(self.cache/label)
        runtime.pop('PYTHONPATH',None)
        runtime.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=self.card['uuid'])
        launcher=[self.config['isaac_python'],'-B','-u',PROGRAM]
        if self.config.get('rolling_task_lanes'):
            launcher=[self.config['sim_python'],'-B','-u',HERE/'task_render_proxy.py','--isaac-python',self.config['isaac_python']]
        command=[*launcher,'--socket',address,'--output',output,
                 '--gpu',self.card['index'],'--physics-gpu',0,'--batch-dir',self.config['batch_dir'],
                 '--assets-manifest',self.config['assets_manifest']]
        process=self.launch(command,runtime,label)
        self.slots.append((address,output,process))
        self.pending_since=time.monotonic()

    def _report(self,state):
        if self.last_state==state:return
        self.last_state=state
        write(self.component/'renderer-pool.json',dict(algorithm='buffered-usd-adaptive-isaac-v1',checkpoint=self.checkpoint,
              card=self.card['index'],uuid=self.card['uuid'],updated=time.time(),state=state,ready_instances=self.available,
              memory=self.memory,instances=[dict(slot=i,pid=s[2].pid,output=str(s[1])) for i,s in enumerate(self.slots)]))

    @property
    def ready(self):return self.available>=(2 if self.prestart and not self.secondary_failed else 1)

    def route(self,trial):
        slot=int(trial)%self.available
        if slot:self.second_used=True
        return self.slots[slot][0]

    def route_case(self,key,task,tail):
        # Keep a task on a renderer that already has its native USD stage.
        # Concentrate the last few trials so another renderer can take the
        # following task. Otherwise spread homogeneous work across both.
        def load(slot):
            tasks=[name for index,name in self.active_cases.values() if index==slot]
            same=tasks.count(task)
            foreign=len(tasks)-same
            return foreign,(-same if tail or foreign else len(tasks)),slot
        slot=min(range(self.available),key=load)
        self.active_cases[key]=(slot,task)
        return self.route(slot)

    def release_case(self,key):
        del self.active_cases[key]

    def _disable_on_oom(self):
        for log in [self.component/'policy.log',self.component/'isaac-1.log']:
            if not log.is_file():continue
            with log.open('rb') as f:
                f.seek(max(0,log.stat().st_size-50000));tail=f.read().lower()
            if any(k in tail for k in (b'out of memory',b'out_of_memory',b'erroroutofdevicememory',b'error out of device memory')):
                write(self.disabled,dict(checkpoint=self.checkpoint,observed=time.time(),service=str(self.component),cause='runtime out of memory'))
                return

    def check(self,policy):
        primary=self.slots[0]
        if policy.poll() is not None or primary[2].poll() is not None:
            if len(self.slots)>1:self._disable_on_oom()
            raise RuntimeError(f'Policy or primary Isaac exited; see {self.component}')
        if not self.available:
            if primary[0].is_socket():
                verify_renderer_card(primary[1]/'kit.log',self.card)
                self.available=1;self._report('primary_ready')
            return
        now=time.monotonic()
        if len(self.slots)>1:
            if self.secondary_failed:return
            address,output,process=self.slots[1]
            client_failure=(self.component/'secondary-render-failure.json').is_file()
            if client_failure or process.poll() is not None or (self.available<2 and now-self.pending_since>480):
                self._disable_on_oom()
                # Secondary clients retain a registered primary connection for same-packet retry.
                self.secondary_failed=True;self.available=1;self._report('single_secondary_unavailable')
                if process.poll() is None:process.terminate()
            elif self.available<2 and address.is_socket():
                verify_renderer_card(output/'kit.log',self.card);self.available=2;self._report('dual_ready')
            return
        if self.probe or now-self.checked<10:return
        self.checked=now
        if self.disabled.is_file():
            self._report('single_after_oom');return
        # A new policy and an empty USD stage understate steady VRAM. Wait for real requests and the loaded task.
        stats=self.component/'policy-stats.json'
        native=primary[1]/'native-renderer.json'
        runtime=read(native) if native.is_file() else dict(output=str(primary[1]),pid=primary[2].pid)
        if not (Path(runtime['output'])/'stats.json').is_file() or not stats.is_file():return
        try:
            if read(stats).get('real_requests',0)<8:return
            value=_mib_report(self.card,runtime['pid'])
        except (OSError,ValueError,subprocess.SubprocessError):return
        if not value:return
        self.memory=value
        if not value['dual_allowed']:
            self._report('single_vram');return
        self._launch(1);self._report('starting_second')
