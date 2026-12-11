"""Four-task, all-episode sampling with deterministic resume and augmentation."""
import math
import random
import numpy as np
import torch


def episode_ranges(dataset):
    while not hasattr(dataset, 'frames'):
        dataset = getattr(dataset, 'dataset', getattr(dataset, '_dataset', None))
        assert dataset is not None
    result=[]
    for i,r in enumerate(dataset.frames.episodes):
        start=int(dataset.valid_starts[i]) if hasattr(dataset,'valid_starts') else r['start']
        length=int(dataset.valid_lengths[i]) if hasattr(dataset,'valid_lengths') else r['length']
        result.append((r['task_index'],start,length))
    assert len({r[0] for r in result})==4
    return result


class DeterministicDataset(torch.utils.data.Dataset):
    """Keep native augmentations, deriving their RNG from the committed sample ID."""
    def __init__(self,dataset,seed):self.dataset=dataset;self.seed=seed
    def __len__(self):return len(self.dataset)
    def __getitem__(self,key):
        if not isinstance(key,tuple):return self.dataset[key]
        index,epoch,position=key
        seed=(self.seed+1000003*epoch+9176*position)%2**32
        states=random.getstate(),np.random.get_state(),torch.get_rng_state()
        try:
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            return self.dataset[int(index)]
        finally:
            random.setstate(states[0]);np.random.set_state(states[1]);torch.set_rng_state(states[2])


class BalancedIterator:
    def __init__(self,order,epoch,rank,replicas,offset):
        self.order=order;self.epoch=epoch;self.rank=rank;self.replicas=replicas;self.cursor=offset
    def __iter__(self):return self
    def __next__(self):
        if self.cursor>=len(self.order):raise StopIteration
        pos=self.cursor+self.rank
        self.cursor+=self.replicas
        if pos>=len(self.order):raise StopIteration
        return int(self.order[pos]),self.epoch,pos
    def state_dict(self):return {'epoch':self.epoch,'cursor':self.cursor}
    def load_state_dict(self,value):
        assert value['epoch']==self.epoch
        self.cursor=value['cursor']


class BalancedSampler(torch.utils.data.Sampler):
    def __init__(self,dataset,seed,global_batch=128,num_replicas=1,rank=0,micro_batch=4,auto_epoch=False):
        self.dataset=dataset;self.seed=seed;self.quantum=global_batch
        self.num_replicas=num_replicas;self.rank=rank;self.micro=micro_batch
        self.epoch=0;self.offset=0;self.auto_epoch=auto_epoch
        ranges=episode_ranges(dataset)
        self.tasks=[]
        for task in sorted({r[0] for r in ranges}):
            self.tasks.append(np.concatenate([np.arange(start,start+n,dtype=np.int64) for t,start,n in ranges if t==task]))
        self.per_task=math.ceil(max(map(len,self.tasks))/(global_batch//4))*(global_batch//4)
        self.total_size=self.per_task*4
        assert self.total_size%global_batch==0
        self.num_samples=self.total_size//num_replicas
    def order(self,epoch):
        rng=np.random.default_rng(self.seed+epoch)
        columns=[]
        for indices in self.tasks:
            chosen=rng.permutation(indices)
            columns.append(np.resize(chosen,self.per_task))
        order=np.stack(columns,axis=1).reshape(-1,self.quantum)
        for block in order:rng.shuffle(block)
        return order.reshape(-1)
    def __iter__(self):
        epoch=self.epoch;offset=self.offset
        if self.auto_epoch:self.epoch+=1;self.offset=0
        return BalancedIterator(self.order(epoch),epoch,self.rank,self.num_replicas,offset)
    def __len__(self):return (self.total_size-self.offset)//self.num_replicas
    def set_epoch(self,epoch):self.epoch=int(epoch)
    def set_epoch_offset(self,epoch):self.set_epoch(epoch)
    def set_resume_batch_offset(self,batches):self.offset=int(batches)*self.micro*8
    def clear_resume_batch_offset(self):self.offset=0
    def set_step(self,step):
        batches=self.total_size//self.quantum
        self.epoch=step//batches;self.offset=(step%batches)*self.quantum
    def state_dict(self):return {'epoch':self.epoch,'offset':self.offset,'seed':self.seed,'size':self.total_size}
    def load_state_dict(self,state):
        assert state['seed']==self.seed and state['size']==self.total_size
        self.epoch=state['epoch'];self.offset=state['offset']
