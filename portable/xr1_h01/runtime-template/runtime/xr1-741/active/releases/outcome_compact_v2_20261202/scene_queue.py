"""One independent training-scene evaluation per checkpoint (10 tasks x 20 trials)."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import os
from pathlib import Path
import re
import socket
import sys
import time
import uuid

from fullspeed import read, write, digest, file_sha, case_seed
from task_partition import partition_plan

SCENES = dict(H="Apartment", O="Office", I="Industry", R="Retail")
STATES = ("SUCCESS", "FAILURE", "REVIEW", "INVALID")
RULES = Path(__file__).resolve().parent / "outcome_rules_v1" / "terminal_only_rules.json"
RULE_HASH = "48336beb68bc2951af511b15a8aeebecd03e9fe9e38043c550f6db85674c7be5"
RULE_ID = "humanoiddojo-outcome-only-40-v1-h03-o04-stable-table-20261208"
TTL = 120
PAUSED_UNTIL = 253402214400.0


def apply_dispatch_policy(data):
    policy=data.get('dispatch_policy')
    if not policy:return
    paused=set(policy.get('paused_backends',()))
    priority={family:i for i,family in enumerate(policy.get('priority_backends',()))}
    deferred=set(policy.get('deferred_backends',()))
    preferred_scenes=set(policy.get('priority_scenes',()))
    deferred_scenes=set(policy.get('deferred_scenes',()))
    records=data['checkpoints']
    for record in records.values():
        if 'backend' not in record:record['backend']=read(record['path'])['checkpoint']['backend']
    for job in data['jobs'].values():
        family=records[job['checkpoint']]['backend']
        if family in paused and not job['finished']:
            job.setdefault('model_pause',dict(backend=family,since=policy['changed_at'],previous_retry_after=job.get('retry_after',0)))
            job['retry_after']=PAUSED_UNTIL
        elif job.get('model_pause'):
            pause=job.pop('model_pause')
            if job.get('retry_after')==PAUSED_UNTIL:job['retry_after']=pause['previous_retry_after']
    # Checkpoints are appended at registration and keep their original FIFO position.
    fifo={checkpoint:i for i,checkpoint in enumerate(records)}
    def order(entry):
        job=entry[1]
        ck=job['checkpoint']
        family=records[ck]['backend']
        tier=len(priority)+1 if family in deferred else priority.get(family,len(priority))
        return job['scene'] in deferred_scenes,tier,job['scene'] not in preferred_scenes,fifo[ck]
    data['jobs']=dict(sorted(data['jobs'].items(),key=order))


GRIPPER_TASKS = ("I01", "H04", "O02", "R05")

def case_keys(scene):
    if scene == "D":
        return [f"S{task:02d}/{trial:02d}" for task in range(1,5) for trial in range(20)]
    if scene == "G":
        return [f"{task}/{trial:02d}" for task in GRIPPER_TASKS for trial in range(20)]
    return [f"{scene}{task:02d}/{trial:02d}" for task in range(1, 11) for trial in range(20)]


def checkpoint_scene(checkpoint, override=None):
    aliases={"reference_apartment":"H","apartment":"H","office":"O","industry":"I","factory":"I","retail":"R",
             "公寓":"H","办公室":"O","工业":"I","工厂":"I","超市":"R","零售":"R"}
    def explicit(text):
        if not text:return None
        s=str(text).strip()
        if s.upper() in SCENES or s.upper() in ("G","D"):return s.upper()
        if s.lower() in aliases:return aliases[s.lower()]
        raise ValueError(f"Unknown scene {text!r}; expected H/O/I/R or a scene name")
    def hints(text):
        s=str(text or "")
        found=set(re.findall(r"(?<![a-z0-9])([hoir])(?:0[1-9]|10)(?!\d)",s,re.I))
        result={ch.upper() for ch in found}
        for word,key in aliases.items():
            if re.search(r"(?<![a-z])"+re.escape(word)+r"(?=v\d|[^a-z]|$)",s,re.I):result.add(key)
        return result
    spec=checkpoint.get("spec",{})
    declared={v for v in (explicit(override),explicit(checkpoint.get("eval_scene")),
                          explicit(spec.get("eval_scene"))) if v}
    if len(declared)>1:raise ValueError("Conflicting declared training scenes")
    # The generic model recipe and the directory containing adapter source code can name another scene.
    primary=hints(spec.get("training_asset_id"))|hints(spec.get("training_group"))
    candidates=primary or (hints(checkpoint.get("id"))|hints(checkpoint.get("display_name")))
    if spec.get("evaluation_recipe")=="v4_20weights_20261205":
        expected=("S01","S02","S03","S04") if declared=={"D"} else GRIPPER_TASKS if declared=={"G"} else ()
        if not expected or tuple(spec.get("evaluation_tasks",()))!=expected or checkpoint["backend"] not in ("FastWAM","Xiaomi-Robotics-1","pi05","GR00T"):
            raise ValueError("Invalid v4 hand evaluation contract")
        return next(iter(declared))
    if declared == {"D"}:
        if tuple(spec.get("evaluation_tasks",())) != ("S01","S02","S03","S04") or checkpoint["backend"] not in ("Psi0","XR-1"):
            raise ValueError("A Wuji checkpoint needs its four native training tasks")
        return "D"
    if declared == {"G"}:
        if tuple(spec.get("evaluation_tasks", ())) != GRIPPER_TASKS or checkpoint["backend"] not in ("Psi0", "XR-1"):
            raise ValueError("A gripper checkpoint needs its four native training tasks")
        return "G"
    if declared:
        scene=next(iter(declared))
        if candidates and scene not in candidates:raise ValueError(f"Declared {scene} conflicts with training metadata {sorted(candidates)}")
        return scene
    if len(candidates)!=1:
        raise ValueError(f"Checkpoint {checkpoint['id']} needs one explicit training scene (--scene H/O/I/R)")
    return candidates.pop()


def totals(rows):
    counts = Counter(rows)
    s, f, r, i = (counts[k] for k in STATES)
    adjudicated, eligible = s + f, s + f + r
    return dict(zip(STATES, (s, f, r, i)), adjudicated=adjudicated,
                adjudicated_fraction=adjudicated / eligible if eligible else None,
                success_rate=s / adjudicated if adjudicated else None,
                success_interval=[s / eligible, (s + r) / eligible] if eligible else None)


class LeaseLost(RuntimeError):
    pass


class Queue:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.state = self.root / "queue.json"

    @contextmanager
    def edit(self):
        # flock is held only for a metadata transaction, never for simulation.
        import fcntl
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "queue.lock").open("a+b") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX)
            # GPFS emulates flock locally on these two clients; POSIX record locks are shared.
            fcntl.lockf(fd, fcntl.LOCK_EX)
            data = self.snapshot() if self.state.is_file() else dict(
                version=1, ruleset=RULE_ID, rules_sha256=RULE_HASH, checkpoints={}, jobs={})
            yield data
            write(self.state, data)

    def snapshot(self):
        data = read(self.state)
        if data["version"] != 1 or data["rules_sha256"] != RULE_HASH:
            raise ValueError("Queue format or scoring rules differ")
        return data

    def register(self, spec):
        ck = spec["checkpoint"]["id"]
        scene = checkpoint_scene(spec["checkpoint"],spec.get("scene"))
        spec = dict(spec,scene=scene)
        if "cases" in spec and set(spec["cases"])!=set(case_keys(scene)):
            raise ValueError("A scoped plan must contain exactly the cases for its training group")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", ck):
            raise ValueError("Invalid checkpoint ID")
        ident = digest(spec)
        partition = partition_plan(spec, ident)
        with self.edit() as data:
            old = data["checkpoints"].get(ck)
            if old and old["digest"]==ident:
                job = data["jobs"].get(f"{ck}/{scene}")
                if job is not None and partition is not None:
                    job["task_partition"] = partition
                return
            if old:
                before=read(old["path"])
                if old.get("scene") or digest(before)!=old["digest"] or not self.is_scope_reduction(before,spec,scene):
                    raise ValueError("This checkpoint ID already identifies a different immutable plan")
                related=[(k,j) for k,j in data["jobs"].items() if j["checkpoint"]==ck]
                if any(j["lease"] and j["lease"]["expires"]>time.time() for _,j in related):
                    raise ValueError("This checkpoint has an active scene lease")
                for k,j in related:
                    if j["scene"]==scene:continue
                    if j["attempts"] or j["results"]:
                        data.setdefault("retired_jobs",{})[k]=dict(job=j,plan=old["path"],digest=old["digest"])
                    del data["jobs"][k]
            path = self.root / "plans" / f"{ck}-{ident[:16]}.json"
            write(path, spec)
            data["checkpoints"][ck] = dict(digest=ident, path=str(path),scene=scene,backend=spec["checkpoint"]["backend"],
                                           color=old["color"] if old else len(data["checkpoints"]),
                                           label=spec["checkpoint"].get("display_name", ck))
            key=f"{ck}/{scene}"
            if key not in data["jobs"]:
                data["jobs"][key] = dict(checkpoint=ck, scene=scene, results={}, lease=None,
                                         attempts=0, first_started=None, finished=None, recent_error=None)
            if partition is not None:
                data["jobs"][key]["task_partition"] = partition
            apply_dispatch_policy(data)

    @staticmethod
    def is_scope_reduction(before,after,scene):
        varying={"scene","cases","inputs"}
        if "scene" in before or {k:v for k,v in before.items() if k not in varying}!={k:v for k,v in after.items() if k not in varying}:
            return False
        prior_cases=before.get("cases",{})
        if set(prior_cases)!={k for s in SCENES for k in case_keys(s)}:return False
        if {k:prior_cases[k] for k in case_keys(scene)}!=after.get("cases"):return False
        old_inputs={r["path"]:r for r in before.get("inputs",[])}
        return all(old_inputs.get(r["path"])==r for r in after.get("inputs",[]))

    def claim(self, worker, now=None, *, policy_card=None, render_card=None):
        now = time.time() if now is None else now
        host = socket.gethostname()
        from device_policy import claim_allowed
        if not claim_allowed(host,(policy_card,render_card)):return None
        uuids = {c["uuid"] for c in (policy_card, render_card) if c is not None}
        def next_job(data):
            for job in data["jobs"].values():
                lease = job["lease"]
                if lease and lease["expires"] > now:
                    if lease["worker"] == worker:
                        raise ValueError(f"Worker ID is already active: {worker}")
                    if uuids.intersection(lease.get("device_uuids", ())):
                        return None
            for key, job in data["jobs"].items():
                old = job["lease"]
                if job.get("model_pause"):continue
                if data["checkpoints"][job["checkpoint"]].get("scene")!=job["scene"]:continue
                from runtime_admission import admission
                if admission(data['checkpoints'][job['checkpoint']],job['checkpoint']) is None:continue
                if job["finished"] or job.get("retry_after",0)>now or (old and old["expires"] > now):
                    continue
                return key
            return None
        # Idle GPUs poll without rewriting queue.json. Recheck availability under the shared lock.
        if not self.state.exists() or next_job(self.snapshot()) is None:
            return None
        with self.edit() as data:
            key = next_job(data)
            if key is None: return None
            job = data["jobs"][key]
            lease = dict(worker=worker, host=host, token=uuid.uuid4().hex,
                         since=now, expires=now + TTL, heartbeat=now, metrics={},
                         policy_gpu=policy_card["index"] if policy_card is not None else None,
                         render_gpu=render_card["index"] if render_card is not None else None,
                         device_uuids=sorted(uuids))
            job.update(lease=lease, attempts=job["attempts"]+1, first_started=job["first_started"] or now)
            return key, lease["token"]

    @staticmethod
    def owned(data, key, token, now):
        job = data["jobs"].get(key)
        if not job:raise LeaseLost(key)
        lease = job["lease"]
        if not lease or lease["token"] != token or lease["expires"] <= now:
            raise LeaseLost(key)
        return job

    def heartbeat(self, key, token, metrics):
        with self.edit() as data:
            now = time.time()
            self.owned(data, key, token, now)["lease"].update(
                heartbeat=now, expires=now + TTL, metrics=metrics)

    def commit(self, key, token, case, path):
        path = Path(path).resolve()
        service=Path(__file__).resolve().parents[2]/'offline_eval_20261202/task_workers_8479'
        if self.root==service.parents[1]/'queues/outcome_v1' and (service/'central-results-enabled').is_file():
            capture=read(path.parent/'collection.json')
            if capture.get('status')!='COLLECTED' or capture.get('stop_reason') in ('manual','collection_error',None) or capture.get('error'):
                raise ValueError('Interrupted physics cannot be registered as a formal outcome')
            if str(service) not in sys.path:sys.path.insert(0,str(service))
            from result_broker import CENTRAL, request
            if socket.gethostname()!=CENTRAL:
                return request(self,key,token,case,path)
        result = read(path)
        ck, scene = key.split("/")
        task, trial = case.split("/")
        destination = self.root / "attempts" / ck / scene / token / task / trial
        if (not path.is_relative_to(destination) or case not in case_keys(scene)
                or result.get("status") not in STATES or result.get("rules_sha256") != RULE_HASH
                or result.get("smoke_test") is not False or result.get("formal_denominator")!=1
                or result.get("max_control_steps")!=9000
                or (result.get("checkpoint"), result.get("task"), result.get("trial")) != (ck, task, int(trial))):
            raise ValueError("Wrong identity, rules, verdict or attempt path")
        with self.edit() as data:
            now = time.time()
            job = self.owned(data, key, token, now)
            if case not in job["results"]:
                job["results"][case] = dict(status=result["status"], path=str(path), at=now)
            if len(job["results"]) == len(case_keys(scene)):
                job.update(finished=now, lease=None)

    def release(self, key, token, error=None, *, retry_delay=0):
        with self.edit() as data:
            job = data["jobs"].get(key)
            if not job:raise LeaseLost(key)
            if job["finished"]:
                return
            now=time.time()
            self.owned(data,key,token,now).update(lease=None,recent_error=error,retry_after=now+retry_delay if retry_delay else 0)


def freeze_plan(config_path, ck_path, scene_override=None):
    from fullspeed import freeze
    config, checkpoint = read(config_path), read(ck_path)
    scene=checkpoint_scene(checkpoint,scene_override)
    config.setdefault("outcome_protocol", RULE_ID)
    if config["outcome_protocol"]!=RULE_ID:
        raise ValueError("Configuration selects a different scoring protocol")
    if checkpoint["backend"]=="Psi0":
        directory=Path(config["data_root"])/"runtime/guobench/evalue/office_8"
        config["batch_dir"]=config.get("policy_batch_dirs",{}).get("Psi0",str(directory))
    elif checkpoint["backend"] in config.get("policy_batch_dirs",{}):
        config["batch_dir"]=config["policy_batch_dirs"][checkpoint["backend"]]
    assets_path = config["assets_manifest"]
    assets = read(assets_path)["tasks"]
    if file_sha(RULES) != RULE_HASH or read(RULES)["ruleset_id"] != RULE_ID:
        raise ValueError("Scoring rules differ from the supplied release")
    if checkpoint["backend"] not in ("pi05", "Psi0"):
        raise ValueError("No admitted policy adapter for this backend")
    inputs = {}
    def check(path, expected=None):
        path = str(path)
        if path not in inputs:
            inputs[path] = freeze(path)
        if expected and inputs[path]["sha256"] != expected:
            raise ValueError(f"Input checksum mismatch: {path}")
        return inputs[path]["sha256"]
    check(assets_path)
    cases = {}
    for key in case_keys(scene):
        task, trial = key.split("/")
        asset = assets[task]
        if len(asset["cases"]) != 20:
            raise ValueError(f"{task} needs 20 initial states")
        if trial == "00":
            check(asset["model"], asset["model_sha256"])
        c = asset["cases"][int(trial)]
        check(c["path"], c["sha256"])
        cases[key] = dict(seed=case_seed(config["master_seed"], task, int(trial)),
                          initial_sha256=c["sha256"], manifest_sha256=check(c["manifest"]))
    for entry in checkpoint["required_files"]:
        if isinstance(entry, dict):
            check(entry["path"], entry["sha256"])
        else:
            check(entry)
    return dict(config=config, checkpoint=checkpoint,scene=scene,cases=cases,inputs=list(inputs.values()),
                ruleset=RULE_ID, rules_sha256=RULE_HASH, max_control_steps=9000, control_hz=50,
                trials_per_scene=200, trajectory_fps=12)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("enqueue", "monitor", "worker"):
        p = sub.add_parser(action)
        p.add_argument("--root", type=Path, required=True)
        if action == "enqueue":
            p.add_argument("--config", type=Path, required=True)
            p.add_argument("--checkpoint", type=Path, required=True)
            p.add_argument("--scene",help="Training scene for a checkpoint with an ambiguous label (H/O/I/R)")
        elif action == "monitor":
            p.add_argument("--once", action="store_true")
            p.add_argument("--interval", type=float, default=2)
            p.add_argument("--width", type=int)
            p.add_argument("--color", choices=("always","never","auto"), default="auto")
        else:
            p.add_argument("--worker-id", help="Worker name, or prefix when multiple GPU workers are launched")
            p.add_argument("--gpus", nargs="+", type=int, help="Independent GPU IDs from nvidia-smi (default: all available cards)")
            p.add_argument("--policy-gpu", type=int, help="Use one worker on this GPU")
            p.add_argument("--render-gpu", type=int, help="Explicit single-worker render GPU (defaults to policy GPU)")
            p.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    q = Queue(args.root)
    if args.action == "enqueue":
        plan = freeze_plan(args.config, args.checkpoint,args.scene)
        q.register(plan)
        print(plan["checkpoint"]["id"],SCENES[plan["scene"]],"10 tasks x 20 trials")
    elif args.action == "monitor":
        from queue_ui import monitor
        monitor(q, args)
    else:
        from scene_worker import start_workers
        start_workers(q,args)


if __name__ == "__main__":
    main()
