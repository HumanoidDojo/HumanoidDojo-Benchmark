"""Validate every selected v3 episode and prepare private native model inputs."""
from pathlib import Path
import collections,json,os,shutil,sys
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from common import BASE,JOB,read,write,sha,now

SOURCE=Path('/gaozt-test1/guoerxin/guobench/dataset_v4_clear/machingV2')
INPUTS={}
def bind(path):
    path=Path(path)
    if not path.resolve().is_relative_to(SOURCE.resolve()):raise ValueError("Input outside v3 "+str(path))
    key=str(path.relative_to(SOURCE))
    current={"bytes":path.stat().st_size,"sha256":sha(path)}
    if key in INPUTS and INPUTS[key]!=current:raise ValueError("Source changed during preparation "+key)
    INPUTS[key]=current
    return current
def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
def matrix(table,key,width):
    x=np.asarray(table[key].to_pylist(),dtype=np.float32).reshape(len(table),width)
    if not np.isfinite(x).all():raise ValueError("Nonfinite "+key)
    return x
def statistics(a,quantiles=True):
    x=np.asarray(a,dtype=np.float64)
    d={"min":x.min(0).tolist(),"max":x.max(0).tolist(),"mean":x.mean(0).tolist(),"std":x.std(0).tolist(),"count":[len(x)]}
    if quantiles:d.update(q01=np.quantile(x,.01,axis=0).tolist(),q99=np.quantile(x,.99,axis=0).tolist())
    return d
def modality(hand):
    widths=[("left_leg",6),("right_leg",6),("waist",3),("left_arm",7),("right_arm",7),("left_hand",hand),("right_hand",hand),("projected_gravity",3)]
    state={};start=0
    for name,width in widths:state[name]={"start":start,"end":start+width,"original_key":"observation.state"};start+=width
    return {"state":state,"action":{"motion_token":{"start":0,"end":64,"original_key":"action"},"left_hand_joints":{"start":64,"end":64+hand,"original_key":"action"},"right_hand_joints":{"start":64+hand,"end":64+2*hand,"original_key":"action"}},"video":{"ego_view":{"original_key":"observation.images.ego_view"}},"annotation":{"human.task_description":{"original_key":"task_index"}}}
def build(category,fps):
    name=category+"_"+str(fps)+"hz";destination=JOB/"data"/name
    if (destination/"prepared.json").exists():return read(destination/"prepared.json")
    destination.mkdir(exist_ok=False)
    for folder in ["meta","data/chunk-000","videos/chunk-000/observation.images.ego_view","arrays"]:(destination/folder).mkdir(parents=True)
    if category=="five-finger":roots=[SOURCE/"dex/five-finger"/t/(str(fps)+"hz") for t in ["S01","S02","S03","S04"]];sd,ad,shape=72,104,[2,1,24,32]
    elif category=="gripper":roots=[SOURCE/"dex/gripper"/(str(fps)+"hz")];sd,ad,shape=46,78,[2,1,3,11]
    else:roots=[p if (p/"meta/info.json").exists() else p/"30hz" for p in sorted(SOURCE.iterdir()) if p.is_dir()];sd,ad,shape=46,78,None
    source_groups=[];records=[];episode_stats=[];states=[];actions=[];tasks=[];task_ids={};video_jobs=[];offset=0
    canonical_names=read(BASE/"dataset_v4_clear/dex/gripper/H05/30hz/meta/info.json")["features"]["observation.state"]["names"][:43]
    for root in roots:
        if (root/"UPDATING").exists() or (root.parent/"UPDATING").exists():raise RuntimeError("Dataset update in progress")
        info=read(root/"meta/info.json");assert info["fps"]==fps
        for path in sorted((root/"meta").glob("*")):
            if path.is_file():bind(path)
        instructions={int(r["task_index"]):r["task"] for r in lines(root/"meta/tasks.jsonl")}
        source_episodes=lines(root/"meta/episodes.jsonl")
        assert len(source_episodes)==info["total_episodes"]
        contract=read(root/"meta/tactile_contract.json") if shape else None
        if shape:
            assert contract["shape"]==shape and contract["side_order"]==["left","right"]
            valid=np.asarray(contract["valid_mask"],bool).reshape(shape)
        group_count=0
        for episode in source_episodes:
            old=int(episode["episode_index"]);index=len(records);chunk=old//info.get("chunks_size",1000)
            parquet=root/info["data_path"].format(episode_index=old,episode_chunk=chunk)
            bind(parquet);table=pq.read_table(parquet);n=len(table);assert n==episode["length"] and n>0
            frame=np.asarray(table["frame_index"]).reshape(-1);np.testing.assert_array_equal(frame,np.arange(n))
            timestamp=np.asarray(table["timestamp"],np.float32).reshape(-1);np.testing.assert_allclose(timestamp,np.arange(n)/fps,rtol=0,atol=1e-5)
            old_tasks=np.asarray(table["task_index"]).reshape(-1);assert len(set(old_tasks.tolist()))==1
            instruction=instructions[int(old_tasks[0])]
            if instruction not in task_ids:task_ids[instruction]=len(tasks);tasks.append({"task_index":len(tasks),"task":instruction})
            task_id=task_ids[instruction]
            if category=="real":
                if "observation.state" in table.column_names and info["features"]["observation.state"]["shape"]==[46]:
                    s=matrix(table,"observation.state",46);a=matrix(table,"action",78)
                    assert info["features"]["observation.state"]["names"][:43]==canonical_names
                elif "states" in table.column_names:
                    s=matrix(table,"states",43);a=matrix(table,"action",78)
                    np.testing.assert_array_equal(a[:,64:],np.concatenate([matrix(table,"teleop.left_hand_joints",7),matrix(table,"teleop.right_hand_joints",7)],axis=1))
                else:
                    names=info["features"]["observation.state"]["names"];order=[names.index(k) for k in canonical_names]
                    s=matrix(table,"observation.state",43)[:,order]
                    a=np.concatenate([matrix(table,"action.motion_token",64),matrix(table,"teleop.left_hand_joints",7),matrix(table,"teleop.right_hand_joints",7)],axis=1)
                if s.shape[1]==43:s=np.concatenate([s,matrix(table,"observation.projected_gravity",3)],axis=1)
            else:s=matrix(table,"observation.state",sd);a=matrix(table,"action",ad)
            assert s.shape==(n,sd) and a.shape==(n,ad)
            np.testing.assert_allclose(np.linalg.norm(s[:,-3:],axis=1),1,rtol=0,atol=.04)
            camera=[k for k,v in info["features"].items() if v.get("dtype")=="video"];assert len(camera)==1
            video=root/info["video_path"].format(episode_index=old,episode_chunk=chunk,video_key=camera[0])
            identity=bind(video)
            target=destination/"videos/chunk-000/observation.images.ego_view"/("episode_%06d.mp4"%index);target.symlink_to(video)
            values={"observation.state":s.tolist(),"action":a.tolist(),"timestamp":timestamp,"frame_index":np.arange(n,dtype=np.int64),"episode_index":np.full(n,index,np.int64),"index":np.arange(offset,offset+n,dtype=np.int64),"task_index":np.full(n,task_id,np.int64)}
            arraydir=destination/"arrays"/("%06d"%index);arraydir.mkdir()
            for key,array in [("state",s),("action",a),("timestamp",timestamp)]:np.save(arraydir/(key+".npy"),array,allow_pickle=False)
            stats={"observation.state":statistics(s,False),"action":statistics(a,False)}
            if shape:
                touch=matrix(table,"observation.tactile.tacmap",int(np.prod(shape))).reshape(n,*shape)
                assert touch.min()>=0 and touch.max()<=1 and np.all(touch[:,~valid]==0)
                values["observation.tactile.tacmap"]=touch.reshape(n,-1).tolist()
                np.save(arraydir/"tactile.npy",touch,allow_pickle=False)
                stats["observation.tactile.tacmap"]=statistics(touch.reshape(n,-1),False)
                write(arraydir/"contract.json",contract)
            types=[pa.field("observation.state",pa.list_(pa.float32(),sd)),pa.field("action",pa.list_(pa.float32(),ad)),pa.field("timestamp",pa.float32())]
            types.extend(pa.field(k,pa.int64()) for k in ["frame_index","episode_index","index","task_index"])
            if shape:types.append(pa.field("observation.tactile.tacmap",pa.list_(pa.float32(),int(np.prod(shape)))))
            pq.write_table(pa.table(values,schema=pa.schema(types)),destination/"data/chunk-000"/("episode_%06d.parquet"%index),compression="zstd")
            for key in ["timestamp","frame_index","episode_index","index","task_index"]:stats[key]=statistics(np.asarray(values[key]).reshape(n,1),False)
            episode_stats.append({"episode_index":index,"stats":stats})
            records.append({"episode_index":index,"length":n,"tasks":[instruction],"task_index":task_id,"source_dataset":str(root),"source_episode":old,"source_parquet":str(parquet),"source_video":str(video),"start":offset,"end":offset+n,"array_directory":str(arraydir),"video":str(target)})
            video_jobs.append({"source":str(video),"source_sha256":identity["sha256"],"bytes":identity["bytes"],"frames":n,"fps":fps,"link":str(target)})
            states.append(s);actions.append(a);offset+=n;group_count+=n
            if index%20==0:print("PREPARE",name,index,offset,flush=True)
        assert group_count==info["total_frames"]
        source_groups.append({"source":str(root),"episodes":len(source_episodes),"frames":group_count})
    expected={"five-finger":200,"gripper":195,"real":200}[category];assert len(records)==expected
    all_state=np.concatenate(states);all_action=np.concatenate(actions)
    merged={"observation.state":statistics(all_state),"action":statistics(all_action)}
    features={"observation.state":{"dtype":"float32","shape":[sd],"names":None},"action":{"dtype":"float32","shape":[ad],"names":None},"observation.images.ego_view":{"dtype":"video","shape":[480,640,3],"names":["height","width","channels"],"video_info":{"video.fps":fps,"video.codec":"h264","video.pix_fmt":"yuv420p","video.is_depth_map":False,"has_audio":False}}}
    features.update({k:{"dtype":"float32" if k=="timestamp" else "int64","shape":[1],"names":None} for k in ["timestamp","frame_index","episode_index","index","task_index"]})
    if shape:features["observation.tactile.tacmap"]={"dtype":"float32","shape":[int(np.prod(shape))],"names":None};write(destination/"meta/tactile_contract.json",read(Path(records[0]["array_directory"])/"contract.json"))
    metadata={"codebase_version":"v2.1","robot_type":"g1_sonic_wuji20" if sd==72 else "g1_sonic_dex3","fps":fps,"total_episodes":len(records),"total_frames":offset,"total_tasks":len(tasks),"total_videos":len(records),"total_chunks":1,"chunks_size":1000,"splits":{"train":"0:"+str(len(records))},"data_path":"data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet","video_path":"videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4","features":features}
    write(destination/"meta/info.json",metadata);write(destination/"meta/stats.json",merged);write(destination/"meta/modality.json",modality(20 if sd==72 else 7))
    for name,rows in [("episodes.jsonl",[{"episode_index":r["episode_index"],"length":r["length"],"tasks":r["tasks"]} for r in records]),("tasks.jsonl",tasks),("episodes_stats.jsonl",episode_stats)]:
        (destination/"meta"/name).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
    write(destination/"episodes.json",records);write(destination/"video_jobs.json",video_jobs)
    result={"passed":True,"category":category,"fps":fps,"episodes":len(records),"frames":offset,"state_dim":sd,"action_dim":ad,"tactile_shape":shape,"tasks":tasks,"sources":source_groups,"prepared_at":now()}
    write(destination/"prepared.json",result);return result
def main():
    if (JOB/"validation/data_ready.json").exists():raise FileExistsError("Data release already sealed")
    results=[build(cat,fps) for cat,fps in [("real",30)]]
    write(JOB/"source/input_manifest.json",INPUTS)
    write(JOB/"validation/data_ready.json",{"passed":True,"source_root":str(SOURCE),"source_manifest_sha256":sha(JOB/"source/input_manifest.json"),"input_files":len(INPUTS),"datasets":results,"checked_at":now()})
    print("ALL_DATA_READY",now(),flush=True)
if __name__=="__main__":main()
