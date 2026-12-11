"""Atomic finite-loss progress records shared by native training backends."""
import json,math,os,time
from pathlib import Path
from common import now,write
class Progress:
    def __init__(self,output,target,model,group):
        self.output=Path(output);self.target=target;self.model=model;self.group=group
        previous=json.loads((self.output/"progress.json").read_text()) if (self.output/"progress.json").exists() else {}
        self.elapsed_before=previous.get("elapsed_training_seconds",0.);self.started=time.monotonic();self.last=previous.get("step",0)
    def update(self,step,loss,**extra):
        loss=float(loss)
        if not math.isfinite(loss):raise FloatingPointError("Nonfinite loss at "+str(step))
        if step<self.last:raise ValueError("Progress went backwards")
        self.last=step
        value={"step":int(step),"loss":loss,"target_steps":self.target,"elapsed_training_seconds":self.elapsed_before+time.monotonic()-self.started,"time":now(),"model":self.model,"group":self.group,**extra}
        write(self.output/"progress.json",value)
        shared=os.environ.get("GB_SHARED_REPORT_DIR")
        if shared:
            report=Path(shared);report.mkdir(parents=True,exist_ok=True);write(report/"progress.json",value)
            with (report/"progress.jsonl").open("a") as stream:stream.write(json.dumps(value,allow_nan=False)+chr(10))
        with (self.output/"progress.jsonl").open("a") as log:log.write(json.dumps(value,allow_nan=False)+"\n")
        print("TRAIN_PROGRESS "+json.dumps(value),flush=True)
