"""Full-frame SONIC sampling with native Xiaomi prompt, augmentation and collation."""
from pathlib import Path
import sys,copy,numpy as np,torch
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from inputs import Frames,worker_seed
from common import read,write
from torch.utils.data import Dataset,DataLoader,DistributedSampler
from lightning import LightningDataModule
from recovery_support import RankStatefulLoader
from sampling import BalancedSampler,DeterministicDataset
from mibot.data.datasets.json_dataset import JsonDataset
from mibot.data.collate.custom_collate import CustomCollate
from mibot.utils.io import normalize_quantile

class Data(Dataset):
    def __init__(self,spec):
        self.spec=spec;self.frames=Frames(spec["view"]);self.stats=read(Path(spec["view"])/"xiaomi_stats.json")
        self.mean=np.asarray(self.stats["mean"],np.float32);self.std=np.asarray(self.stats["std"],np.float32)
        self.q01=np.asarray(self.stats["q01"],np.float32)[None];self.q99=np.asarray(self.stats["q99"],np.float32)[None]
    def __len__(self):return len(self.frames)
    def __getitem__(self,index):
        d=self.frames.sample(index,30);valid=~d["action_is_pad"]
        action=(d["actions"]-self.mean)/(self.std+1e-6)
        state=normalize_quantile(d["state"][None],self.q01,self.q99)
        from scripts.data.locomanilab_sonic_to_xr1_json import PROMPT_TEMPLATE
        turns=[{"from":"human","value":PROMPT_TEMPLATE.format(task=d["prompt"])+" /no_cot"},{"from":"gpt","value":"<cot></cot>"},{"from":"human","value":"Robot state: <state>"},{"from":"gpt","value":"".join("<a_%d>"%i for i in range(int(valid.sum())))+"<score>"}]
        messages=JsonDataset._messages(turns,JsonDataset._augment(self,[Image.fromarray(d["image"])]))
        mask=np.broadcast_to(valid[:,None],action.shape).astype(np.int32).copy()
        result={"messages":messages,"action":torch.from_numpy(np.ascontiguousarray(action)),"action_mask":torch.from_numpy(mask),"state":torch.from_numpy(np.ascontiguousarray(state)),"vlm_action_target":torch.from_numpy(np.ascontiguousarray(action[:valid.sum()])),"vlm_action_mask":torch.from_numpy(mask[:valid.sum()]),"vlm_action_actual_length":int(valid.sum())}
        if self.spec["tactile"]:
            result["tactile"]=torch.from_numpy(d["tactile"]);result["tactile_frame_index"]=int(d["frame"])
        return result

class Module(LightningDataModule):
    def __init__(self,spec,resume_checkpoint=None):super().__init__();self.spec=spec;self.resume_checkpoint=resume_checkpoint;self.collate_fn=CustomCollate();self.train_set=None
    def setup(self,stage=None):
        if self.train_set is None:self.train_set=Data(self.spec)
    def train_dataloader(self):
        self.setup();sampler=BalancedSampler(self.train_set,self.spec["seed"],global_batch=64,num_replicas=torch.distributed.get_world_size(),rank=torch.distributed.get_rank())
        return RankStatefulLoader(DeterministicDataset(self.train_set,self.spec["seed"]),resume_checkpoint=self.resume_checkpoint,batch_size=4,sampler=sampler,num_workers=4,prefetch_factor=4,persistent_workers=True,pin_memory=True,collate_fn=self.collate_fn,worker_init_fn=worker_seed)
