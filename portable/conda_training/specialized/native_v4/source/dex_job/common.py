"""Shared paths, atomic records, and immutable experiment specifications."""
from pathlib import Path
import datetime,hashlib,json,os
BASE=Path("/gaozt-test1/guoerxin/guobench")
JOB=Path(__file__).resolve().parent
PORTS=[5313,6598,25924,27167,37463,48655,59130,62617]
MODELS={"FastWAM":{"batch":128,"micro":16,"accum":1,"horizon":32,"fps":50,"directory":"FastWAM"},
"XiaomiXR1":{"batch":64,"micro":4,"accum":2,"horizon":30,"fps":30,"directory":"Xiaomi-Robotics-1"},
"pi05":{"batch":128,"micro":16,"accum":1,"horizon":16,"fps":50,"directory":"pi05"},
"GR00T":{"batch":128,"micro":4,"accum":4,"horizon":64,"fps":50,"directory":"GR00T-N1.7-3B"}}
GROUPS={"gripper_tactile":{"category":"gripper","tactile":True,"episodes":200,"state":46,"action":78,"shape":[2,1,3,11]},
"fivefinger_tactile":{"category":"five-finger","tactile":True,"episodes":200,"state":72,"action":104,"shape":[2,1,24,32]},
"fivefinger_no_tactile":{"category":"five-finger","tactile":False,"episodes":200,"state":72,"action":104,"shape":[2,1,24,32]},
"gripper_no_tactile":{"category":"gripper","tactile":False,"episodes":200,"state":46,"action":78,"shape":[2,1,3,11]}}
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
    value["checkpoint_interval"]=5000
    value["source_root"]=str(BASE/"dataset_v4_clear/dex")
    value["architecture"]="Bench2Dex_post_DiT_residual"
    value["view"]=str(JOB/"data"/(value["category"]+"_"+str(value["fps"])+"hz"))
    return value
