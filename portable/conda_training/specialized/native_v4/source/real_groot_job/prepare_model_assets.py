"""Compute native horizon-aware Xiaomi statistics from every selected episode."""
from pathlib import Path
import os,time
import numpy as np
from common import JOB,read,write,now
def run():
    while not (JOB/"validation/data_ready.json").exists():time.sleep(3)
    for name in ["five-finger_30hz","gripper_30hz","real_30hz"]:
        root=JOB/"data"/name
        if (root/"xiaomi_stats.json").exists():continue
        episodes=read(root/"episodes.json");means=[];stds=[]
        arrays=[np.load(Path(r["array_directory"])/"action.npy",mmap_mode="r") for r in episodes]
        for offset in range(30):
            values=np.concatenate([a[offset:] for a in arrays if len(a)>offset]).astype(np.float64)
            means.append(values.mean(0).tolist());stds.append(values.std(0).tolist())
        state=read(root/"meta/stats.json")["observation.state"]
        write(root/"xiaomi_stats.json",{"mean":means,"std":stds,"q01":state["q01"],"q99":state["q99"],"episodes":len(episodes),"frames":sum(r["length"] for r in episodes),"horizon":30,"computed_at":now()})
        print("XIAOMI_STATISTICS_READY",name,flush=True)
if __name__=="__main__":run()
