"""Shared paths, atomic records, and immutable experiment specifications."""
from pathlib import Path
import datetime,hashlib,json,os
BASE=Path("/gaozt-test1/guoerxin/guobench")
JOB=Path(__file__).resolve().parent
PORTS=[5313,6598,25924,27167,29100,37463,48655,59130,62617]
MODELS={"FastWAM":{"batch":128,"micro":16,"accum":1,"horizon":32,"fps":50,"directory":"FastWAM"},
"XiaomiXR1":{"batch":64,"micro":4,"accum":2,"horizon":30,"fps":30,"directory":"Xiaomi-Robotics-1"},
"pi05":{"batch":128,"micro":16,"accum":1,"horizon":16,"fps":50,"directory":"pi05"},
"GR00T":{"batch":128,"micro":4,"accum":4,"horizon":40,"fps":50,"directory":"GR00T-N1.7-3B"}}
GROUPS={"gripper_tactile":{"category":"gripper","tactile":True,"episodes":195,"state":46,"action":78,"shape":[2,1,3,11]},
"fivefinger_tactile":{"category":"five-finger","tactile":True,"episodes":200,"state":72,"action":104,"shape":[2,1,24,32]},
"fivefinger_no_tactile":{"category":"five-finger","tactile":False,"episodes":200,"state":72,"action":104,"shape":[2,1,24,32]},
"real_robot":{"category":"real","tactile":False,"episodes":160,"state":46,"action":78,"shape":None}}
def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec="seconds")
def read(path):
    return json.loads(Path(path).read_text())
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name("."+path.name+"."+str(os.getpid())+".tmp")
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    os.chmod(temporary,0o664)
    os.replace(temporary,path)
def sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024**2),b""):digest.update(block)
    return digest.hexdigest()
def specification(model,group):
    value={**MODELS[model],**GROUPS[group],"model":model,"group":group,"steps":40000,"seed":292285}
    if group=="real_robot":value["fps"]=30
    value["view"]=str(JOB/"data"/(value["category"]+"_"+str(value["fps"])+"hz"))
    return value
