"""Keep physics clients connected across native Isaac task changes and restarts."""
import argparse
import json
import os
from pathlib import Path
from queue import Empty,Queue
import signal
import socket
import subprocess
import sys
from threading import Thread
import time
import uuid

from fullspeed import file_sha,read,write
from gpu_slots import verify_renderer_card
from native_worker import stop


class NativeRenderer:
    def __init__(self,args):
        self.args=args
        self.address=args.socket.with_name(args.socket.name+'-native')
        self.child=None
        self.starts=0
        self.task=None
        self.clients={}
        self.models={}

    def start(self):
        self.close_native()
        self.address.unlink(missing_ok=True)
        out=self.args.output if self.starts==0 else self.args.output/f'restart-{self.starts}'
        out.mkdir(parents=True,exist_ok=True)
        here=Path(__file__).resolve().parent
        argv=[sys.executable,'-B',str(here/'scene_worker.py'),'exec',str(os.getpid()),
              self.args.isaac_python,'-B','-u',str(here/'figure_renderer_optimized.py'),
              '--socket',str(self.address),'--output',str(out),'--gpu',str(self.args.gpu),
              '--physics-gpu',str(self.args.physics_gpu),'--batch-dir',str(self.args.batch_dir),
              '--assets-manifest',str(self.args.assets_manifest)]
        self.child=subprocess.Popen(argv)
        self.starts+=1
        write(self.args.output/'native-renderer.json',dict(pid=self.child.pid,starts=self.starts,output=str(out)))
        deadline=time.monotonic()+300
        while not self.address.is_socket():
            if self.child.poll() is not None:raise RuntimeError(f'Native Isaac exited during startup: {out}')
            if time.monotonic()>=deadline:raise TimeoutError('Native Isaac startup')
            time.sleep(.1)
        verify_renderer_card(out/'kit.log',dict(index=self.args.gpu,uuid=os.environ['CUDA_VISIBLE_DEVICES']))

    def disconnect(self):
        for connection in self.clients.values():connection.close()
        self.clients.clear()

    def close_native(self):
        self.disconnect()
        if self.child is not None:stop(self.child)
        self.child=None
        self.task=None

    def register(self,request):
        # The collector unlinks its temporary MJB following READY. An open
        # descriptor pins exactly those bytes for re-registration, with no copy.
        model=open(str(request['model_path']),'rb')
        try:
            path=f'/proc/{os.getpid()}/fd/{model.fileno()}'
            if file_sha(path)!=str(request['model_sha']):raise ValueError('Registered physics model changed')
            task=json.loads(str(request['settings']))['task_id']
            key=uuid.uuid4().hex
            self.models[key]=(task,model,dict(request,model_path=path))
        except BaseException:
            model.close()
            raise
        return dict(status='READY',key=key,pid=self.child.pid)

    def release(self,key):
        if key in self.clients:self.clients.pop(key).close()
        if key in self.models:self.models.pop(key)[1].close()

    def render(self,key,packet):
        from isaac_transport import receive,send
        task,_,registration=self.models[key]
        if self.task!=task:
            self.disconnect()
            self.task=task
        for attempt in range(2):
            try:
                if self.child.poll() is not None:raise EOFError('Native Isaac exited')
                if key not in self.clients:
                    connection=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
                    self.clients[key]=connection
                    connection.settimeout(240)
                    connection.connect(str(self.address))
                    send(connection,**registration)
                    ready=receive(connection)
                    if str(ready.get('status'))!='READY':raise ValueError(str(ready.get('error',ready)))
                client=self.clients[key]
                send(client,**packet)
                reply=receive(client)
                if 'error' in reply:raise ValueError(str(reply['error']))
                if int(reply['sequence'])!=int(packet['sequence']) or float(reply['sim_time'])!=float(packet['sim_time']):
                    raise ValueError('Native Isaac returned a different physical state')
                return reply
            except (EOFError,OSError):
                if attempt:raise
                print(f'Reopening native Isaac to render the same {task} state',flush=True)
                self.start()
                self.task=task

    def close(self):
        self.close_native()
        for key in list(self.models):self.release(key)
        self.address.unlink(missing_ok=True)


def choose_render_task(tasks, current, has_current_clients, now, keep_until, last_render):
    """Choose a ready task in arrival order, with a short window for the warm task."""
    foreign = next((task for task in tasks if task != current), None)
    if foreign is None:
        return current, 0.
    if not has_current_clients or now >= keep_until:
        return foreign, 0.
    if current in tasks:
        return current, 0.
    # Switching an Office or Retail USD can cost seconds. Only wait briefly
    # for an in-flight observation from a client of the current stage.
    delay = min(keep_until, last_render + .12) - now
    return (None, delay) if delay > 0 else (foreign, 0.)


def dispatch_observations(args, native, incoming):
    service = args.output.parent
    machine_file = service / "machine.json"
    machine = read(machine_file) if machine_file.is_file() else {}
    exact_stages = (service.name == "service" and service.parents[1].name in {"O", "R"}
                    and machine.get("rolling_task_lanes")
                    and machine.get("cross_task_render_affinity", True))
    pending = []
    arrivals = []
    next_check = keep_until = last_render = 0.
    take_slices = False
    while True:
        if not pending and not arrivals:
            arrivals.append(incoming.get())
        while len(arrivals) < 8:
            try:arrivals.append(incoming.get_nowait())
            except Empty:break
        for op, key, request, future in arrivals:
            try:
                if op == "render":
                    pending.append((native.models[key][0], key, request, future))
                elif op == "release":
                    native.release(key)
                else:
                    future.set_result(native.register(request))
            except Exception as exc:
                if future is not None:future.set_exception(exc)
        arrivals.clear()
        if not pending:
            continue
        now = time.monotonic()
        if exact_stages and now >= next_check:
            pool_file = service / "renderer-pool.json"
            pool = read(pool_file) if pool_file.is_file() else {}
            take_slices = pool.get("ready_instances") == 1
            next_check = now + 1.
        if take_slices:
            tasks = [entry[0] for entry in pending]
            active = any(model[0] == native.task for model in native.models.values())
            task, delay = choose_render_task(tasks, native.task, active, now, keep_until, last_render)
            if delay > 0:
                try:
                    arrivals.append(incoming.get(timeout=delay))
                except Empty:
                    pass
                continue
            ready = [entry for entry in pending if entry[0] == task]
            pending = [entry for entry in pending if entry[0] != task]
        else:
            ready = sorted(pending, key=lambda entry: (entry[0] != native.task, entry[0]))
            pending = []
        for task, key, request, future in ready:
            try:
                previous = native.task
                started = time.monotonic()
                future.set_result(native.render(key, request))
                last_render = time.monotonic()
                if previous != task:
                    keep_until = last_render + min(2., last_render - started)
            except Exception as exc:
                future.set_exception(exc)


def main():
    p=argparse.ArgumentParser()
    for name in ('socket','output','batch-dir','assets-manifest'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--isaac-python',required=True)
    p.add_argument('--gpu',type=int,required=True);p.add_argument('--physics-gpu',type=int,required=True)
    args=p.parse_args()
    sys.path.insert(0,str(args.batch_dir))
    from render_server import Handler,Server
    def terminate(*_):raise SystemExit(0)
    signal.signal(signal.SIGTERM,terminate)
    native=NativeRenderer(args);queue=Queue()
    try:
        native.start()
        with Server(str(args.socket),Handler) as server:
            server.queue=queue
            Thread(target=server.serve_forever,daemon=True).start()
            dispatch_observations(args, native, queue)
    finally:
        native.close()
        args.socket.unlink(missing_ok=True)


if __name__=='__main__':main()
