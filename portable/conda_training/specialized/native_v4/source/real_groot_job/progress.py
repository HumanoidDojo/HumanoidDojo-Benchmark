"""Atomic finite-loss progress records shared by native training backends."""
import json,math,os,time
from pathlib import Path
from common import now,write
class Progress:
    def __init__(self,output,target,model,group):
        self.output=Path(output);self.target=target;self.model=model;self.group=group
        self.started=time.monotonic();self.last=0
    def update(self,step,loss,**extra):
        loss=float(loss)
        if not math.isfinite(loss):raise FloatingPointError("Nonfinite loss at "+str(step))
        if step<self.last:raise ValueError("Progress went backwards")
        self.last=step
        value={"step":int(step),"loss":loss,"target_steps":self.target,"elapsed_training_seconds":time.monotonic()-self.started,"time":now(),"model":self.model,"group":self.group,**extra}
        write(self.output/"progress.json",value)
        with (self.output/"progress.jsonl").open("a") as log:log.write(json.dumps(value,allow_nan=False)+"\n")
        print("TRAIN_PROGRESS "+json.dumps(value),flush=True)
