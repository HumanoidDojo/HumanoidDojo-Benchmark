"""Replay sealed FastWAM H episodes with the named stage-scoring release."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import sys
import time
import traceback
from types import SimpleNamespace

import mujoco
import numpy as np
import zstandard as zstd

HERE = Path(__file__).resolve().parent
ROOT = Path('/gaozt-test1/guoerxin/guobench/evalue/benchmark_stage_20261203_183048/results/trajectory_v4_16weights_20261205/source')
SOURCE = Path("/gaozt-test1/guoerxin/guobench/evalue/benchmark_stage_20261203_183048/source")
sys.path.insert(0, '/gaozt-test1/guoerxin/guobench/evalue/benchmark_stage_20261203_183048/results/trajectory_v4_16weights_20261205/runtime/reader_cp312')
from trajectory_archive import NativeSnapshot, TrajectoryReader
from g1_scoring_observer import SceneScoringObserver
from g1_task_scoring import TaskScorer, _refresh
from g1_phase_completion import VERSION
from humanoidbench.deformable import flex_id
from camera_contract import archived_camera_id

def plain(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, set):
        return sorted(v)
    raise TypeError(type(v).__name__)

def jsonout(path, obj):
    temp = path.with_suffix(path.suffix + "." + str(os.getpid()) + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, default=plain, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)

def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()

def sealed_log(path):
    with path.open("rb") as source, zstd.ZstdDecompressor().stream_reader(source) as raw, io.BufferedReader(raw) as buffered:
        for line in buffered:
            yield json.loads(line)

def check_evidence(path, meta, outcome, end):
    change_rows = 0
    active = set()
    prev = -1
    events = meta["contact_events"]
    contactfile = path / events["path"]
    assert digest(contactfile) == events["sha256"]
    for global_step, added, removed in sealed_log(contactfile):
        assert prev < global_step <= meta["integrated_physics_steps"]
        for pair in removed:
            active.remove(tuple(pair))
        for pair in added:
            key = tuple(pair)
            assert key not in active
            active.add(key)
        change_rows += 1
        prev = global_step
    assert change_rows == events["change_records"]
    assert events["evaluated_states"] == meta["integrated_physics_steps"] + 1
    n = gap = 0
    prev = -1
    footer = None
    for row in sealed_log(path.parent / outcome["evidence"]):
        if "step" not in row:
            assert "final" in row and footer is None
            footer = row["final"]
            continue
        s = row["step"]
        assert footer is None and (s == 0 if n == 0 else prev <= s <= end)
        assert abs(s * .002 - row["at_s"]) < 1e-7
        if n:
            gap = max(gap, s - prev)
        n += 1
        prev = s
    assert prev == end and footer is not None and all(footer[k] == outcome[k] for k in ("status","physics_step","rules_sha256","binding_sha256"))
    return dict(contact_changes=change_rows, contact_physics_states=events["evaluated_states"], physical_evidence_rows=n,
                physical_evidence_max_gap_steps=gap, physical_evidence_sha256=digest(path.parent / outcome["evidence"]))

def stage_snapshot(observer, scorer, observed, step, reason):
    # The observation at the selected time owns retained phases and measurement availability.
    snap = scorer.finish(reason, invalid=observed.get("valid") is False) if reason else scorer.snapshot()
    for p in snap["phases"]:
        v = observed["phases"].get(p["id"])
        if not v or v.get("available") is False:
            p["complete"] = None
        else:
            p["complete"] = v["complete"]
        if v:
            p["evidence"] = v["evidence"]
    snap = _refresh(snap)
    unavailable = [v for v in snap.get("unavailable", []) if v.get("required", True)]
    return dict(scored_step=step, reason=reason, status=snap["status"], success=snap["success"],
                replay_score=snap["official_score"] if not unavailable else None, process_score=snap["process_score"],
                known_process_score=snap["known_process_score"], terminal=snap["terminal"], constraints_ok=snap["constraints_ok"],
                execution_valid=snap["execution_valid"], required_missing=unavailable, events=snap["fatal_events"],
                phase=[dict(id=p["id"], name=p["name"], budget=p["budget"], complete=p["complete"], score=p["score"],
                            first_time_s=p.get("completed_sim_time"), last_evidence=p.get("evidence")) for p in snap["phases"]],
                terminal_evidence=snap.get("terminal_evidence"))

def run_episode(row):
    tid, trial = row["task"],row["trial"]
    key = tid + "_" + trial
    dest = HERE / "episodes" / (key + ".json")
    audit_path = HERE / "kinematics" / (key + ".npz")
    if dest.exists() and audit_path.exists():
        existing=json.loads(dest.read_bytes())
        if existing.get("manifest_sha256")==row["manifest_sha256"] and existing.get("scoring_version")==VERSION:
            return key,"existing"
    started=time.monotonic()
    path=ROOT/row["trajectory"]
    r=TrajectoryReader(path)
    m=r.manifest
    src=m["task_spec"]
    old=json.loads((path.parent/"outcome.json").read_bytes())
    binding=json.loads((path.parent/"outcome_binding.json").read_bytes())
    assert m["schema"]=="guobench-replay-frame-physics-v2" and m["complete"] and m["mujoco_version"]==mujoco.__version__=="3.3.1"
    assert digest(path/"manifest.json")==row["manifest_sha256"]
    assert digest(path/"model.mjb")==m["model_sha256"]==row["model_sha256"]
    assert m["case"]["task"]==src["task"]["id"]==tid==binding["task"]==old["task"]
    assert str(m["case"]["episode_seed"])==str(row["case_episode_seed_decimal"]) and int(old["trial"])==int(trial)
    assert str(old["seed"])==str(row["run_seed_decimal"]) and binding["model_sha256"] in (m["model_sha256"],src["model_sha256"])
    end=row["end_scored_step"]
    assert m["integrated_physics_steps"]==row["end_global_step"]==end+row["boundary_global_step"]
    archive=check_evidence(path,m,old,end)
    model=mujoco.MjModel.from_binary_path(str(path/"model.mjb"))
    data=mujoco.MjData(model)
    env=SimpleNamespace(model=model,data=data,task=src["task"],size=src["size"],scene=src["scene"],
                        catalog=src["interaction_catalog"],contact_information_scope="all")
    native=NativeSnapshot()
    kinds={v:k for k,v in m["kinds"].items()}
    phases={v:k for k,v in m["phases"].items()}
    model_arrays=[]
    offset=0
    for field in m["state_schema"]:
        to=offset+field["bytes"]
        if field["name"].startswith("model."):
            model_arrays.append((offset,to,field["dtype"],field["shape"],getattr(model,field["name"][6:])))
        offset=to
    count=m["frames"]
    objects=src["task"]["objects"]
    bids=[model.body(n).id for n in objects]
    rigid=[flex_id(model,n)<0 for n in objects]
    gsteps=np.zeros(count,dtype=np.int64)
    ktimes=np.zeros(count,dtype=np.float64)
    vel=np.zeros((count,len(objects),6),dtype=np.float64)
    refs=np.full((count,len(objects),2),np.nan)
    poses=np.empty((count,len(objects),7),dtype=np.float64)
    cams=np.empty((count,12),dtype=np.float64)
    native_sha=hashlib.sha256()
    camera_id=archived_camera_id(model,m)
    obs=sc=None
    n=regular=total=0
    last_step=-1
    fatal=None
    first_success=None
    firsthits={}
    seen_required={}
    for rec in r.frames():
        total+=1
        raw=rec["state"]
        native_sha.update(raw)
        phase=phases[rec["phase"]]
        kind=kinds[rec["kind"]]
        if phase!="scored":
            assert kind=="initial" and total==1
            continue
        for a,b,dt,shape,dst in model_arrays:
            dst[...]=np.frombuffer(memoryview(raw)[a:b],dtype=dt).reshape(shape)
        native.restore(model,data,raw[offset:])
        g,step=int(rec["global_step"]),int(rec["scored_step"])
        assert step>last_step and g==row["boundary_global_step"]+step and abs(data.time-g*model.opt.timestep)<1e-6
        if kind in ("boundary","physics"):
            assert step==(2*regular*500+12)//24
            regular+=1
        elif kind!="terminal":
            raise ValueError(kind)
        if obs is None:
            assert kind=="boundary" and step==0
            obs=SceneScoringObserver(env).start()
            sc=TaskScorer(tid,mode="autonomous")
            sc.start(float(data.time))
        obs.capture_step()
        cur=obs.observe_final() if step==end else obs.observe()
        # The first irreversible failure seals the scoring state. Still restore and observe the entire archive.
        if fatal is None:
            state=sc.update(cur)
            for pid,v in cur["phases"].items():
                if v.get("available") and v.get("complete"):
                    firsthits.setdefault(pid,step)
            for v in cur.get("unavailable",[]):
                if v.get("required",True):
                    seen_required.setdefault(v["code"],step)
            if state.get("execution_valid") is False or state.get("terminated"):
                fatal=stage_snapshot(obs,sc,cur,step,"system_error" if state.get("execution_valid") is False else "terminated")
            elif first_success is None and state.get("ready_to_finish"):
                first_success=step
        gsteps[n]=g
        ktimes[n]=data.time
        poses[n,:,:3]=data.xpos[bids]
        poses[n,:,3:]=data.xquat[bids]
        cams[n,:3]=data.cam_xpos[camera_id]
        cams[n,3:]=data.cam_xmat[camera_id].reshape(9)
        for j,bid in enumerate(bids):
            mujoco.mj_objectVelocity(model,data,mujoco.mjtObj.mjOBJ_BODY,bid,vel[n,j],0)
            v=obs._state_cache.get(objects[j])
            if v and v.get("velocity_available") and rigid[j]:
                refs[n,j]=[v["v"],v["w"]]
        n+=1
        last_step=step
    assert total==row["archive_records"]==count and regular==m["replay_frames"]==row["replay_frames"]
    assert end==last_step==old["physics_step"] and g==row["end_global_step"]
    assert kind==("terminal" if row["extra_terminal_anchor"] else "physics")
    end_context=dict(kind=kind,phase=phase,global_step=g,scored_step=step,terminal=cur.get("terminal"),
                     observed_phases={k:v.get("complete") if v.get("available") else None for k,v in cur["phases"].items()})
    if fatal is None:
        ready=state.get("ready_to_finish") and cur.get("terminal") and all(cur["phases"][p].get("complete") for p in cur["phases"])
        reason="completed" if ready else "timeout" if end*model.opt.timestep >= old["deadline_s"]-1e-7 else "archive_end"
        result=stage_snapshot(obs,sc,cur,step,reason)
    else:
        result=fatal
    with audit_path.with_suffix(".npz.part").open("wb") as f:
        np.savez(f,global_step=gsteps[:n],sim_time=ktimes[:n],pose=poses[:n],camera=cams[:n],velocity=vel[:n],observer_speed=refs[:n],objects=np.array(objects))
    os.replace(audit_path.with_suffix(".npz.part"),audit_path)
    out=dict(task=tid,trial=trial,run_seed=row["run_seed_decimal"],case_id=row["case_id"],case_seed=row["case_episode_seed_decimal"],
             trajectory=row["trajectory"],manifest_sha256=row["manifest_sha256"],model_sha256=row["model_sha256"],
             initial_sha256=binding.get("initial_sha256"),binding_sha256=old["binding_sha256"],
             scoring_version=VERSION,rubric_sha256=state["rubric_sha256"],archive_outcome=old["status"],
             archive_ruleset=old["ruleset"],archive_binding_valid=old.get("binding_valid"),
             archive_initialization_valid=old.get("initialization_valid"),archive_evidence=archive,
             decoded_raw_bytes_sha256=native_sha.hexdigest(),declared_stream_sha256=m.get("decoded_state_stream_sha256"),
             regular_frames=regular,physical_records=total,first_stage_hits=firsthits,first_success_in_replay=first_success,
             required_missing_first_seen=seen_required,archive_end=end_context,result=result,host=socket.gethostname(),
             elapsed_s=round(time.monotonic()-started,3))
    jsonout(dest,out)
    return key,result["status"]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,default=22)
    ap.add_argument("--cases",nargs="*")
    args=ap.parse_args()
    index=json.loads((HERE/"replay-index.json").read_bytes())
    pins=json.loads((HERE/"scorer-pins.json").read_bytes())
    assert VERSION=="phase-completion-v1-20261203" and all(digest(SOURCE/n)==h for n,h in pins.items())
    rows=index["rows"]
    assert len(rows)==200 and sum(r["replay_frames"] for r in rows)==312352
    if args.cases:
        rows=[r for r in rows if r["task"]+"/"+r["trial"] in set(args.cases)]
    for d in ("episodes","kinematics","errors"):
        (HERE/d).mkdir(exist_ok=True)
    # Interleave tasks to exercise all object bindings before the longest tails.
    rows=sorted(rows,key=lambda r:(int(r["trial"]),r["task"]))
    failed=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run_episode,r):r for r in rows}
        for done in as_completed(futures):
            r=futures[done];key=r["task"]+"_"+r["trial"]
            try:
                print(*done.result(),flush=True)
            except Exception:
                msg=traceback.format_exc()
                jsonout(HERE/"errors"/(key+".json"),dict(case=key,error=msg))
                print("ERROR",key,msg.splitlines()[-1],flush=True)
                failed.append(key)
    if failed:raise SystemExit(2)

if __name__=="__main__":
    main()

