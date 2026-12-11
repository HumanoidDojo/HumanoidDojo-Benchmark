"""Indexed immutable episode arrays and exact current-frame decoding."""
from collections import OrderedDict
from pathlib import Path
import bisect,os,random
import numpy as np
from common import read

class Frames:
    def __init__(self,root):
        self.root=Path(root);self.info=read(self.root/"meta/info.json")
        self.episodes=read(self.root/"episodes.json")
        self.ends=[r["end"] for r in self.episodes]
        self.stats=read(self.root/"meta/stats.json");self._arrays=OrderedDict()
    def __len__(self):return self.ends[-1]
    def locate(self,index):
        if not 0<=index<len(self):raise IndexError(index)
        ep=bisect.bisect_right(self.ends,index);return ep,index-self.episodes[ep]["start"]
    def array(self,ep,key):
        cache=(ep,key)
        if cache not in self._arrays:
            self._arrays[cache]=np.load(Path(self.episodes[ep]["array_directory"])/(key+".npy"),mmap_mode="r",allow_pickle=False)
            while len(self._arrays)>24:self._arrays.popitem(last=False)
        self._arrays.move_to_end(cache);return self._arrays[cache]
    def image(self,ep,frame):
        import importlib.util
        if importlib.util.find_spec("av") is None:
            from torchcodec.decoders import VideoDecoder
            decoder=VideoDecoder(self.episodes[ep]["video"],num_ffmpeg_threads=1,device="cpu")
            frame=decoder.get_frame_at(frame).data.permute(1,2,0).numpy()
            return np.ascontiguousarray(frame)
        import av
        path=self.episodes[ep]["video"];fps=self.info["fps"]
        with av.open(path) as container:
            stream=container.streams.video[0];stream.thread_type="NONE";stream.codec_context.thread_count=1
            when=frame/fps;container.seek(int(when/float(stream.time_base)),stream=stream,backward=True,any_frame=False)
            for image in container.decode(stream):
                if abs(float(image.pts*image.time_base)-when)<.45/fps:return image.to_ndarray(format="rgb24")
        raise IOError("Cannot decode aligned frame "+str((path,frame)))
    def sample(self,index,horizon,decode=True):
        ep,frame=self.locate(index);record=self.episodes[ep];indices=np.minimum(frame+np.arange(horizon),record["length"]-1)
        result={"state":np.array(self.array(ep,"state")[frame],copy=True),"actions":np.array(self.array(ep,"action")[indices],copy=True),"action_is_pad":frame+np.arange(horizon)>=record["length"],"episode":ep,"frame":frame,"prompt":record["tasks"][0]}
        if (Path(record["array_directory"])/"tactile.npy").exists():result["tactile"]=np.array(self.array(ep,"tactile")[frame],copy=True)
        if decode:result["image"]=self.image(ep,frame)
        return result
    def __getstate__(self):
        state=self.__dict__.copy();state["_arrays"]=OrderedDict();return state

def worker_seed(worker):
    import torch
    seed=torch.initial_seed()%2**32;random.seed(seed);np.random.seed(seed)

def sample_positions(frames):
    output=[];tasks=set()
    for record in frames.episodes:
        task=record["task_index"]
        if task not in tasks:output.append(record["start"]);tasks.add(task)
    return output


def contact_positions(frames,tail=0):
    chosen={}
    for record in frames.episodes:
        task=record["task_index"]
        if task in chosen:continue
        ep=record["episode_index"]
        values=np.asarray(frames.array(ep,"tactile"))
        valid_length=len(values)-tail
        if valid_length<=0:continue
        sums=values[:valid_length].reshape(valid_length,-1).sum(1)
        frame=int(sums.argmax())
        if sums[frame]>0:chosen[task]=record["start"]+frame
    if not chosen:raise ValueError("No real contact frame in tactile input")
    return list(chosen.values())
