"""Each physical GPU independently leases one scene and hosts that scene's policy and Isaac renderer."""
from collections import Counter,deque
from contextlib import ExitStack
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
from threading import Event, Thread
import time

from fullspeed import read, write, digest, file_sha
from native_worker import paths, stop
from scene_queue import LeaseLost, case_keys, RULE_HASH
from gpu_slots import DeviceInUse, inventory, reserve_devices, selected_cards, verify_renderer_card

HERE=Path(__file__).resolve().parent


def mixed_render_command(command):
    """Select the shared scene renderer and task routing for every formal weight."""
    original = HERE / "figure_renderer_optimized.py"
    if str(original) not in command or "--output" not in command:
        return command
    output = Path(command[command.index("--output") + 1])
    slot = output if output.parent.name == "service" else output.parent
    if slot.name not in ("isaac", "isaac-1") or slot.parent.name != "service":
        return command
    attempt = slot.parent.parent
    scene = attempt.parent.name
    service = HERE.parents[1] / "offline_eval_20261202"
    config = read(service / "config.json")
    if (scene not in {"H", "I", "O", "R", "G"}
            or attempt.parents[2] != Path(config["queue_root"]) / "attempts"
            or not config.get("evaluation_defaults", {}).get("cross_task_render_affinity", True)):
        return command
    speed = service / "policy_speed_20261202"
    renderer = original
    if scene == "H":
        apartment = speed / "apartment_render_20261202"
        if (apartment / "ready.json").is_file():
            renderer = apartment / "apartment_native.py"
            version = apartment / "v3"
            rollout = version / "rollout.json"
            if rollout.is_file() and not (slot / "apartment-active-fallback.json").is_file():
                scope = read(rollout)
                if (attempt.name == scope["verified_attempt"] or
                        (scope["default"] and attempt.name not in scope["running_v2_attempts"])):
                    renderer = version / "apartment_native.py"
    elif scene == "I":
        factory = speed / "industry_render_v2_20261202"
        if (factory / "ready.json").is_file() and not (slot / "factory-render-fallback.json").is_file():
            renderer = factory / "factory_native.py"
    elif scene in {"O", "R"}:
        resident = service / "cross_task_speed_20261202/pi05_office_retail_20261203"
        if (resident / "enabled.json").is_file() and not (slot / "pi05-resident-fallback").exists():
            renderer = resident / "figure_renderer_optimized.py"
    router = service / "cross_task_speed_20261202/code-v1/native_route_entry.py"
    index = command.index(str(original))
    return command[:index] + [str(router), str(renderer)] + command[index + 1:]


def child(command,env,log,cwd=None):
    # Any direct child terminates if the owning machine worker disappears.
    prefix=[sys.executable,"-B",str(Path(__file__).resolve()),"exec",str(os.getpid())]
    return subprocess.Popen(prefix+list(map(str,command)),env=env,cwd=cwd,stdout=log,stderr=subprocess.STDOUT)


def environment(cache):
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1",OMP_NUM_THREADS="1",
             MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",OMNI_KIT_ACCEPT_EULA="YES",
             HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    for var,sub in (("HOME","home"),("TMPDIR","tmp"),("XDG_CACHE_HOME","xdg"),("XDG_CONFIG_HOME","config"),("XDG_DATA_HOME","data")):
        path=cache/sub;path.mkdir(parents=True,exist_ok=True);env[var]=str(path)
    return env


def gpu_sample(ids):
    try:
        fields="--query-gpu=index,utilization.gpu,memory.used"
        raw=subprocess.check_output(["nvidia-smi","-i",",".join(map(str,sorted(ids))),fields,
                                     "--format=csv,noheader,nounits"],text=True,timeout=3)
        rows=[line.split(",") for line in raw.splitlines()]
        pairs=[(float(u),float(m)) for i,u,m in rows if int(i) in ids]
        return (sum(u for u,_ in pairs)/len(pairs),sum(m for _,m in pairs)/1024) if pairs else (None,None)
    except (OSError,ValueError,subprocess.SubprocessError):return None,None


def policy_setup(config,ck,tasks,plan,component,cache,gpu):
    spec=ck["spec"];backend=ck["backend"]
    cfg=dict(settings=dict(groups={"scene":list(tasks)},models={backend:{**spec,"groups":{"scene":spec}}}),
             tasks={k:{"prompt":v["prompt"]} for k,v in tasks.items()},sources=[],metadata=[],weights=[])
    if "H06" in cfg["tasks"]:cfg["tasks"]["H06"]["prompt"]="Place the cup on the living room side table."
    by_path={r["path"]:r for r in plan["inputs"]}
    for item in ck["required_files"]:
        path=item["path"] if isinstance(item,dict) else item
        cfg["weights"].append(by_path[path])
    write(component/"policy-plan.json",cfg)
    batch=Path(config["batch_dir"])
    env=environment(cache/"policy")
    if backend=="pi05":
        source=Path(spec["source"]);native=Path(spec["native_runtime"])
        env.update(PYTHONPATH=os.pathsep.join(map(str,[source/"src",source/"packages/openpi-client/src",native/"external/lerobot",batch])),
                   OPENPI_DATA_HOME=str(native/"cache"),XLA_PYTHON_CLIENT_PREALLOCATE="false",JAX_PLATFORMS="cuda",
                   JAX_COMPILATION_CACHE_DIR=str(cache/"jax"),TOKENIZERS_PARALLELISM="false",WANDB_MODE="disabled")
    else:
        from common import policy_environment
        env={**policy_environment(spec),**env}
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=str(gpu))
    program=batch/"policy_server.py"
    if spec.get("gripper_recipe")=="dex3_v3":
        program=HERE.parents[1]/"offline_eval_20261202/gripper4_runtime_20261203/gripper_server.py"
    env["GUOBENCH_HAS_GRIPPER_QUEUE"]="1"
    return [spec["python"],"-B","-u",program,"--plan",component/"policy-plan.json",
            "--model",backend,"--group","scene","--batch-size",str(config.get("policy_batch_size",config.get("parallel_trials",8))),"--batch-wait","2.0",
            "--stats",component/"policy-stats.json","--gpu","0"],env


def run_lanes(cases,start,finish,check,*,width=8,publish=None):
    pending=deque(cases)
    free=deque(range(width))
    active={}
    try:
        while pending or active:
            check()
            added=False
            while pending and free:
                case=pending.popleft()
                slot=free.popleft()
                proc,log,target=start(case,slot)
                active[slot]=(case,proc,log,target)
                added=True
            if added and publish:publish(active)
            closed=False
            for slot,(case,proc,log,target) in list(active.items()):
                if proc.poll() is None:continue
                log.close()
                del active[slot]
                if proc.returncode:raise RuntimeError(f"Trial interrupted ({proc.returncode}): {target}")
                finish(case,target)
                free.append(slot)
                closed=True
            if closed and publish:publish(active)
            if active and not closed:time.sleep(.2)
    finally:
        for _,proc,log,_ in active.values():
            stop(proc)
            log.close()


def run_scene(plan,scene,attempt,missing,policy_gpu,render_gpu,check,commit,*,probe_controls=None,case_output_root=None):
    if plan["checkpoint"]["spec"].get("evaluation_recipe")=="v4_20weights_20261205":
        sys.path.insert(0,str(HERE.parents[1]/"offline_eval_20261202"))
        from v4_20weights_20261205.driver import run_scene as run_v4
        return run_v4(plan,scene,attempt,missing,policy_gpu,render_gpu,check,commit,probe_controls=probe_controls,case_output_root=case_output_root)
    if scene=="D":
        sys.path.insert(0,str(HERE.parents[1]/"offline_eval_20261202/fivefinger_newS01_r03_20261203"))
        from terminal_only.driver import run_scene as run_wuji
        return run_wuji(plan,scene,attempt,missing,policy_gpu,render_gpu,check,commit,probe_controls=probe_controls,case_output_root=case_output_root)
    ck,config=plan["checkpoint"],dict(plan["config"])
    width=config.setdefault("parallel_trials",8)
    refill=config.setdefault("cross_task_refill",True)
    max_width=16 if config.get("policy_batch_size") in (2,8) else 8
    target=config.get('parallel_trials_per_gpu')
    if not probe_controls and type(target) is int and 1<=target<=64:
        max_width=max(max_width,target)
    if type(width) is not int or not 1<=width<=max_width or type(refill) is not bool:
        raise ValueError("Invalid parallel_trials or cross_task_refill")
    config["rolling_task_lanes"]=width if refill else 0
    paths(config)
    if not isinstance(policy_gpu,dict) or not isinstance(render_gpu,dict):
        cards={c["index"]:c for c in inventory()}
        policy_gpu=cards[policy_gpu] if isinstance(policy_gpu,int) else policy_gpu
        render_gpu=cards[render_gpu] if isinstance(render_gpu,int) else render_gpu
    tasks=read(config["assets_manifest"])["tasks"]
    tasks={k:tasks[k] for k in sorted({c.split("/")[0] for c in missing})}
    component=attempt/"service";component.mkdir(parents=True,exist_ok=False)
    cache=component/"cache"
    cfg=component/"machine.json";ckfile=component/"checkpoint.json"
    write(cfg,config);write(ckfile,ck)
    with tempfile.TemporaryDirectory(prefix="gbscene-",dir="/dev/shm") as ipc, ExitStack() as cleanup:
        policy_sock=Path(ipc)/"policy";render_sock=Path(ipc)/"isaac"
        def launch(cmd,env,label,cwd=None):
            f=cleanup.enter_context((component/(label+".log")).open("ab"))
            proc=child(cmd,env,f,cwd);cleanup.callback(stop,proc);return proc
        argv,env=policy_setup(config,ck,tasks,plan,component,cache,policy_gpu["uuid"])
        env["GUOBENCH_ROLLING_LANES"]="8"
        env["GUOBENCH_ISAAC_POOL_REV"]="3"
        policy=launch(argv+["--socket",policy_sock],env,"policy",ck["spec"].get("source"))
        from render_pool import RenderPool
        pool=RenderPool(config,ck,component,cache,ipc,render_gpu,launch,environment,probe_controls)
        write(component/"gpu-placement.json",dict(policy=policy_gpu,renderer=render_gpu,
              policy_visible=policy_gpu["uuid"],kit_gpu=render_gpu["index"],physx_cuda_gpu=0,renderer_visible=render_gpu["uuid"],renderer_mode="adaptive-optimized"))
        def healthy():
            check()
            pool.check(policy)
        timeout=time.monotonic()+1800
        while not (policy_sock.is_socket() and pool.ready):
            healthy()
            if time.monotonic()>timeout:raise TimeoutError(f"Service initialization timed out: {component}")
            time.sleep(.3)
        remaining=Counter(key.split("/",1)[0] for key in missing)
        def start_trial(key,slot):
            name,idx=key.split("/")
            target=(case_output_root if case_output_root is not None else attempt)/name/idx
            args=[config["sim_python"],"-B","-u",HERE/"collect_trial.py","--config",cfg,
                  "--checkpoint",ckfile,"--task",name,"--trial",int(idx),"--output",target,
                  "--policy-socket",policy_sock,"--max-control-steps",probe_controls or plan["max_control_steps"]]
            if probe_controls:args+=["--smoke"]
            client_env=environment(cache/f"lane-{slot}")
            tail=remaining[name]<=min(8,width) and any(n for task,n in remaining.items() if task!=name)
            client_env.update(GUOBENCH_RENDER_SOCKET=str(pool.route_case(key,name,tail)),CUDA_VISIBLE_DEVICES="")
            case=tasks[name]["cases"][int(idx)];frozen=plan["cases"][key]
            if file_sha(case["manifest"])!=frozen["manifest_sha256"] or case["sha256"]!=frozen["initial_sha256"]:
                raise ValueError("Frozen reset input changed: "+key)
            log=(component/(name+"-"+idx+".log")).open("ab")
            try:return child(args,client_env,log),log,target
            except BaseException:log.close();raise
        def finish_trial(key,target):
            path=target/"outcome.json"
            result=read(path);capture=read(target/"collection.json")
            if (capture["status"]!="COLLECTED" or capture["trajectory_manifest_sha256"]!=file_sha(target/"trajectory/manifest.json")
                    or result["rules_sha256"]!=RULE_HASH):raise RuntimeError(f"Unsealed trial: {target}")
            commit(key,path)
            pool.release_case(key)
            remaining[key.split("/",1)[0]]-=1
        def publish(active):
            write(component/'lanes.json',dict(capacity=width,cross_task_refill=refill,
                slots=[dict(slot=slot,case=value[0],pid=value[1].pid) for slot,value in sorted(active.items())]))
        groups=[missing] if refill else [[key for key in missing if key.startswith(task+'/')] for task in tasks]
        for cases in groups:
            run_lanes(cases,start_trial,finish_trial,healthy,width=width,publish=publish)


def work(q,args,policy_card,render_card):
    task_service=HERE.parents[1]/'offline_eval_20261202/task_workers_8479'
    task_pool=(q.root==HERE.parents[1]/'queues/outcome_v1' and not args.once
               and args.worker_id.startswith(('offline-eight-gpu/gpu','baidu-4090-2/gpu'))
               and policy_card['uuid']==render_card['uuid'] and (task_service/'enabled').is_file())
    if task_pool:
        sys.path.insert(0,str(task_service))
        from partition_guard import declare_worker
        from task_worker import run_available_task
        declare_worker(args.worker_id)
    while True:
        from render_pool import assigned_grant
        grant=assigned_grant(q,args.worker_id,policy_card)
        if grant is None:grant=q.claim(args.worker_id,policy_card=policy_card,render_card=render_card)
        if not grant:
            if args.once:return
            if task_pool:
                try:
                    if run_available_task(q,policy_card,args.worker_id):continue
                except Exception as exc:
                    print(f"{args.worker_id} released a task: {exc}",file=sys.stderr,flush=True)
            time.sleep(3);continue
        key,token=grant
        ck,scene=key.split("/")
        stop_heart=Event();errors=[]
        def heart():
            history=deque()
            try:
                while not stop_heart.is_set():
                    now=time.monotonic();u,m=gpu_sample({policy_card["index"],render_card["index"]})
                    if u is not None:history.append((now,u))
                    while history and now-history[0][0]>100:history.popleft()
                    q.heartbeat(key,token,dict(gpu=u,memory=m,gpu_avg=sum(v for _,v in history)/len(history) if history else None))
                    stop_heart.wait(5)
            except Exception as exc:errors.append(exc)
        def check():
            if errors:raise errors[0]
        th=Thread(target=heart,daemon=True);th.start()
        try:
            data=q.snapshot()
            spec=data["checkpoints"][ck];plan=read(spec["path"])
            if digest(plan)!=spec["digest"]:raise ValueError("Registered plan changed")
            if spec.get("scene")!=scene or plan.get("scene")!=scene:
                raise ValueError(f"Scene {scene} differs from this checkpoint's registered training scene")
            manifest=plan["config"]["assets_manifest"]
            if file_sha(manifest)!=next(r["sha256"] for r in plan["inputs"] if r["path"]==manifest):
                raise ValueError("Registered scene manifest changed")
            from runtime_admission import effective_plan
            plan=effective_plan(plan,spec)
            from render_pool import profile
            plan["config"]["isaac_optimization"]=profile()
            if run_scene.__module__==__name__:
                plan["config"]["rolling_task_lanes"]=plan["config"]["parallel_trials"] if plan["config"]["cross_task_refill"] else 0
                plan["config"]["render_routing"]="task_affinity"
            attempt=q.root/"attempts"/ck/scene/token
            write(attempt/'effective-plan.json',plan)
            missing=[case for case in case_keys(scene) if case not in data["jobs"][key]["results"]]
            run_scene(plan,scene,attempt,missing,policy_card,render_card,
                      check,lambda case,path:q.commit(key,token,case,path))
            # An input correction can retire a result that was complete when
            # this lease began. Give those cases a fresh attempt directory.
            current=q.snapshot()['jobs'][key]
            if (current.get('lease') or {}).get('token')==token and len(current['results'])<len(case_keys(scene)):
                q.release(key,token)
        except BaseException as exc:
            delay=30 if isinstance(exc,Exception) and not args.once else 0
            try:q.release(key,token,f"{type(exc).__name__}: {exc}",retry_delay=delay)
            except LeaseLost:pass
            if not isinstance(exc,Exception) or args.once:raise
            print(f"{args.worker_id} released {key}: {type(exc).__name__}: {exc}",file=sys.stderr,flush=True)
        finally:
            stop_heart.set();th.join(timeout=6)
        if args.once:return


def start_workers(q,args):
    def terminate(*unused):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,terminate)
    has_single=args.policy_gpu is not None or args.render_gpu is not None
    if args.gpus is not None and has_single:
        raise ValueError("Use either --gpus or the explicit single-worker GPU options")
    cards=inventory()
    mask=os.environ.get("CUDA_VISIBLE_DEVICES")
    prefix=args.worker_id or socket.gethostname()
    if has_single:
        p=args.policy_gpu if args.policy_gpu is not None else args.render_gpu
        r=args.render_gpu if args.render_gpu is not None else p
        chosen={c["index"]:c for c in selected_cards(cards,list(dict.fromkeys((p,r))),mask)}
        args.worker_id=args.worker_id or f"{prefix}/gpu{p}"
        # A targeted operator hold leaves this GPU available for renderer validation.
        hold = q.root / "operator_gpu_holds" / (chosen[p]["uuid"] + ".json")
        while hold.is_file():
            resume = hold.with_suffix(".resume.json")
            if resume.is_file():
                instruction = read(resume)
                program = HERE.parents[1] / "offline_eval_20261202/renderer_pilot_gpu0_gpu4_20261202/pilot_worker.py"
                if instruction["scope"] != read(hold)["scope"] or file_sha(program) != instruction["files"]["pilot_worker.py"]:
                    raise ValueError("Held worker resume record differs from its reviewed program")
                os.execv(sys.executable, [sys.executable, "-B", "-u", str(program), str(q.root), args.worker_id, str(p), str(r)])
            time.sleep(0.5)
        try:
            with reserve_devices(chosen.values()):work(q,args,chosen[p],chosen[r])
        except DeviceInUse as exc:
            print(f"{args.worker_id}: GPU {exc} already has an evaluation worker",file=sys.stderr,flush=True)
        return
    selected=selected_cards(cards,args.gpus,mask)
    scheduled={c["index"]:0.0 for c in selected}
    slots={}
    backoff={i:3 for i in scheduled}
    failed={}
    try:
        while scheduled or slots:
            now=time.monotonic()
            for i,when in list(scheduled.items()):
                if now<when:continue
                del scheduled[i]
                command=[sys.executable,"-B","-u",HERE/"scene_queue.py","worker","--root",q.root,
                         "--worker-id",f"{prefix}/gpu{i}","--policy-gpu",i,"--render-gpu",i]
                if args.once:command.append("--once")
                slots[i]=child(command,dict(os.environ),None),now
            for i,(proc,started) in list(slots.items()):
                rc=proc.poll()
                if rc is None:continue
                del slots[i]
                if rc and args.once:failed[i]=rc
                elif rc:
                    delay=3 if now-started>=120 else backoff[i]
                    print(f"GPU {i} worker exited ({rc}); restarting in {delay}s",file=sys.stderr,flush=True)
                    scheduled[i]=now+delay;backoff[i]=min(delay*2,60)
            if slots or scheduled:time.sleep(.5)
        if failed:raise RuntimeError(f"GPU worker exit codes: {failed}")
    finally:
        for proc,_ in slots.values():stop(proc)


if __name__=="__main__":
    if sys.argv[1]!="exec":raise SystemExit("Use scene_queue.py worker")
    import ctypes
    if ctypes.CDLL(None,use_errno=True).prctl(1,signal.SIGTERM,0,0,0)!=0:raise OSError("prctl")
    if os.getppid()!=int(sys.argv[2]):raise SystemExit(125)
    from device_policy import enforce_launch
    enforce_launch(list(sys.argv[3:]),int(sys.argv[2]))
    # Existing trials keep running; only newly created collection processes wait at a requested handoff.
    if any(Path(arg).name=="collect_trial.py" for arg in sys.argv[3:8]):
        parent=int(sys.argv[2])
        fleet=HERE.parents[1]/"offline_eval_20261202/renderer_fleet_20261202"
        for control in (fleet,fleet.parent/"rolling_lanes_20261202",fleet.parent/"policy_speed_20261202"):
            gate=control/"drains"/(str(parent)+".json")
            if gate.is_file():
                ticks=Path(f"/proc/{parent}/stat").read_text().rsplit(")",1)[1].split()[19]
                if read(gate)["start_ticks"]==ticks:
                    heartbeat=control/"heartbeat.json"
                    while gate.is_file() and os.getppid()==parent:
                        if not heartbeat.is_file() or time.time()-heartbeat.stat().st_mtime>90:break
                        time.sleep(.35)
    # A legacy long-lived worker reads this launcher afresh on its next
    # policy start. Its previous lease has ended and this policy has no socket
    # or trials yet. Let the supervisor relaunch it with the current scheduler.
    if ("--plan" in sys.argv[3:] and any(Path(arg).name in ("policy_server.py","gripper_server.py") for arg in sys.argv[3:])
            and (os.environ.get("GUOBENCH_HAS_GRIPPER_QUEUE")!="1" or os.environ.get("GUOBENCH_ROLLING_LANES")!="8"
                 or os.environ.get("GUOBENCH_ISAAC_POOL_REV")!="3")):
        parent=os.getppid()
        owner=Path(f"/proc/{parent}/cmdline").read_bytes().split(b"\0")
        if (os.fsencode(HERE/"scene_queue.py") in owner and b"worker" in owner and b"--policy-gpu" in owner
                and b"--root" in owner and b"--worker-id" in owner and owner[owner.index(b"--worker-id")+1].startswith(b"offline-eight-gpu/gpu")):
            from render_pool import transfer_unstarted_grant
            root=os.fsdecode(owner[owner.index(b"--root")+1])
            worker=os.fsdecode(owner[owner.index(b"--worker-id")+1])
            policy_plan=sys.argv[sys.argv.index("--plan")+1]
            sys.path.insert(0,str(HERE.parents[1]/"offline_eval_20261202/gripper4_runtime_20261203"))
            from queue_boundary import pending_before_grant
            if not pending_before_grant(root,worker,policy_plan):
                transfer_unstarted_grant(root,worker,policy_plan)
            print("Refreshing queue worker at weight boundary before starting any trials",flush=True)
            os.kill(parent,signal.SIGTERM)
            while os.getppid()==parent:time.sleep(.2)
            raise SystemExit(75)
    command=sys.argv[3:]
    if all(flag in command for flag in ('--model','--plan','--stats','--batch-wait')):
        service=Path(command[command.index('--stats')+1]).parent
        if service.name=='service' and service.is_relative_to(HERE.parents[1]/'queues/outcome_v1/attempts'):
            ck=read(service/'checkpoint.json')['id']
            defaults=read(HERE.parents[1]/'offline_eval_20261202/config.json')['evaluation_defaults']
            requested=defaults.get('policy_batch_wait_seconds_by_checkpoint',{}).get(ck)
            if requested is not None:
                if not isinstance(requested,(float,int)) or not 0<requested<=2:
                    raise ValueError('Invalid operator policy batch wait')
                command[command.index('--batch-wait')+1]=str(requested)
    if '--plan' in command and os.environ.get('GUOBENCH_TASK_RULE')!='formal-task-plan-device-v4':
        split=HERE.parents[1]/'offline_eval_20261202/task_workers_8479'
        if (split/'enabled').is_file():
            sys.path.insert(0,str(split))
            from partition_guard import upgrade_new_helper
            upgrade_new_helper(command)
    if all(flag in command for flag in ("--model","--plan","--stats")):
        stats_dir=Path(command[command.index("--stats")+1]).parent
        borrow_dir=HERE.parents[1]/"offline_eval_20261202/pi05_borrow"
        if (stats_dir.name=="service" and len(stats_dir.parents)>3
                and stats_dir.parents[3]==HERE.parents[1]/"queues/outcome_v1/attempts"
                and (borrow_dir/"enabled").is_file()):
            sys.path.insert(0,str(borrow_dir))
            from borrow_manager import official_start
            official_start(os.environ.get("CUDA_VISIBLE_DEVICES",""))
            from borrow_service import ensure_started
            ensure_started()
    speed=HERE.parents[1]/"offline_eval_20261202/policy_speed_20261202"
    targeted=speed/"xiaomi_pi_render"
    fast_mixed=speed/"fastwam_mixed"
    if "--model" in command and "--plan" in command:
        family=command[command.index("--model")+1]
        index=next((n for n,v in enumerate(command) if Path(v).name=="policy_server.py"),None)
        enabled=speed/"enabled.json"
        if index is not None and family in ("FastWAM","pi05","XR-1","Psi0","Xiaomi-Robotics-1") and enabled.is_file() and family in read(enabled):
            # Only a new policy process can adopt this version; existing simulation sockets stay live.
            implementation=speed/"fastwam_graph" if family=="FastWAM" and (speed/"fastwam_graph/ready.json").is_file() else speed
            if "--stats" in command and (targeted/"ready.json").is_file():
                stats=Path(command[command.index("--stats")+1])
                if family=="Xiaomi-Robotics-1" or (family=="pi05" and stats.parents[3].name=="pi05_H_36"):
                    implementation=targeted
                elif family=="FastWAM" and stats.parents[3].name=="FastWAM_H_38" and (fast_mixed/"ready.json").is_file():
                    implementation=fast_mixed
            command=command[:index]+[str(implementation/"serve_optimized.py")]+command[index:]
    elif "--output" in command and (targeted/"ready.json").is_file():
        index=next((n for n,v in enumerate(command) if Path(v).name=="task_render_proxy.py"),None)
        output=Path(command[command.index("--output")+1])
        if index is not None and output.parent.name=="service":
            if output.parents[3].name=="pi05_H_36":
                command=command[:index]+[str(targeted/"render_task_slices.py")]+command[index:]
            elif output.parents[3].name=="FastWAM_H_38" and (fast_mixed/"ready.json").is_file():
                command=command[:index]+[str(fast_mixed/"render_task_slices.py")]+command[index:]
    cross=HERE.parents[1]/"offline_eval_20261202/cross_task_speed_20261202"
    selection=cross/"active.json"
    command=mixed_render_command(command)
    if selection.is_file() and "--stats" in command and "--model" in command:
        if command[command.index("--model")+1]=="FastWAM":
            service=Path(command[command.index("--stats")+1]).parent
            attempt=service.parent
            key=attempt.parents[1].name+"/"+attempt.parent.name
            i=next((n for n,v in enumerate(command) if Path(v)==fast_mixed/"serve_optimized.py"),None)
            if i is not None and key in read(selection)["stream_weights"]:
                command[i]=str(cross/"code-v1/serve_fast_stream.py")
        elif command[command.index("--model")+1]=="Xiaomi-Robotics-1":
            stream=cross/"xiaomi_stream_20261202"
            attempt=Path(command[command.index("--stats")+1]).parent.parent
            key=attempt.parents[1].name+"/"+attempt.parent.name
            i=next((n for n,v in enumerate(command) if Path(v)==targeted/"serve_optimized.py"),None)
            if i is not None and (stream/"settings.json").is_file() and key in read(stream/"settings.json")["weights"]:
                command[i]=str(stream/"serve_xiaomi_stream.py")
    if str(HERE/"collect_trial.py") in command[:5] and "--smoke" not in command:
        service=Path(command[command.index("--config")+1]).parent
        camera_config=service/"fleet-camera-config.json"
        if camera_config.is_file():
            command[command.index("--config")+1]=str(camera_config)
        marker=service/"psi0-16-host.json"
        if marker.is_file():
            handoff=read(marker)
            parent=os.getppid()
            if parent==handoff["host_pid"] and service.parent.name==handoff["token"]:
                ticks=Path(f"/proc/{parent}/stat").read_text().rsplit(")",1)[1].split()[19]
                if ticks==handoff["host_ticks"]:
                    # The new scheduler owns future cases on these warm services.
                    # Old simulation processes already passed exec and finish normally.
                    sys.path.insert(0,str(HERE.parents[1]/"offline_eval_20261202/psi0_16_lanes"))
                    from live_lanes import hold_original_slot
                    hold_original_slot(service,handoff)
                    if os.getppid()!=parent:raise SystemExit(125)
    formal_collectors=(HERE/'collect_trial.py',HERE.parents[1]/'offline_eval_20261202/fivefinger_newS01_r03_20261203/terminal_only/collect_trial.py')
    if any(str(p) in command[:5] for p in formal_collectors) and '--smoke' not in command:
        target=Path(command[command.index('--output')+1])
        if len(target.parents)>4 and target.parents[4]==HERE.parents[1]/'queues/outcome_v1/attempts':
            split=HERE.parents[1]/'offline_eval_20261202/task_workers_8479'
            if (split/'enabled').exists():
                sys.path.insert(0,str(split))
                from split_tasks import enter_collector
                if not enter_collector(command):raise SystemExit(0)
                if (split/'enable-gpu64').is_file():
                    from device_capacity import enter
                    enter(command)
    os.execvpe(command[0],command,os.environ)
