"""Checked single-experiment entry for the persistent nine-host training queue."""
from pathlib import Path
import argparse,fcntl,json,os,shutil,subprocess,sys,tempfile,time
from common import BASE,JOB,MODELS,GROUPS,specification,read,write,sha,now

def command(spec,output,steps):
    code=JOB/{"FastWAM":"fastwam","XiaomiXR1":"xiaomi","GR00T":"groot","pi05":"pi05"}[spec["model"]]/"train.py"
    tail=[str(code),"--group",spec["group"],"--output",str(output),"--steps",str(steps)]
    if spec["model"]=="FastWAM":
        py=BASE/"models/FastWAM/.venv/bin/python"
        return [str(py),"-B","-m","accelerate.commands.launch","--config_file",str(BASE/"models/FastWAM/scripts/accelerate_configs/accelerate_zero1_ds.yaml"),"--num_processes","8","--main_process_port","29795",*tail]
    if spec["model"]=="pi05":return [str(BASE/"models/pi05/external/openpi/.venv/bin/python"),"-B",*tail]
    py=BASE/"models/Xiaomi-Robotics-1/runtime-python" if spec["model"]=="XiaomiXR1" else BASE/"models/XR-1/.venv/bin/python"
    return [str(py),"-B","-m","torch.distributed.run","--standalone","--nnodes=1","--nproc_per_node=8",*tail]

def environment(spec,output):
    env=os.environ.copy()
    for key in ["HTTP_PROXY","HTTPS_PROXY","ALL_PROXY","http_proxy","https_proxy","all_proxy","PSI_SMOKE","BENCHMARK_ONLY","TRAIN_STEPS","GLOBAL_BATCH_SIZE","RESUME_CKPT"]:env.pop(key,None)
    folder={"FastWAM":"fastwam","XiaomiXR1":"xiaomi","GR00T":"groot","pi05":"pi05"}[spec["model"]]
    env.update(CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",WANDB_MODE="disabled",NO_ALBUMENTATIONS_UPDATE="1",MAX_LENGTH="20000",MLP_WORKER_NUM="1",PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    env["TMPDIR"]=tempfile.mkdtemp(prefix="gb16-",dir="/tmp")
    env["XDG_CACHE_HOME"]=str(output/"cache");env["TORCH_EXTENSIONS_DIR"]=str(output/"cache/torch_extensions");env["TRITON_CACHE_DIR"]=str(output/"cache/triton");env["HF_DATASETS_CACHE"]=str(output/"cache/hf_datasets")
    paths=[JOB/folder,JOB,JOB/"common"]
    runtime=BASE/"deps/a800_n1.7_20261105/ffmpeg6"
    env["LD_PRELOAD"]=str(runtime/"lib/libstdc++.so.6");env["LD_LIBRARY_PATH"]=str(runtime/"lib")+":"+env.get("LD_LIBRARY_PATH","")
    if spec["model"]=="FastWAM":
        paths.extend([BASE/"models/FastWAM/src",BASE/"models/FastWAM"])
        env.update(DIFFSYNTH_SKIP_DOWNLOAD="true",DIFFSYNTH_MODEL_BASE_PATH=str(BASE/"models/FastWAM/checkpoints"))
    elif spec["model"]=="XiaomiXR1":
        old=BASE/"jobs/xiaomi_xr1_oden50_40k_20261130/code/xr1";paths.extend([old,old/"scripts/data"])
        env["HF_HOME"]="/gaozt-test1/projects/xr1_locomanilab/hf"
        env["CUDA_HOME"]=str(BASE/"models/Xiaomi-Robotics-1/cuda-12.8");env["PATH"]=env["CUDA_HOME"]+"/bin:"+env["PATH"];env["TORCH_CUDA_ARCH_LIST"]="8.0+PTX"
    elif spec["model"]=="GR00T":
        paths.extend([BASE/"jobs/oden_wuji104_newstore50_groot17_40k_20261129_8gpu/code",BASE/"Isaac-GR00T/.venv_shared_backup/lib/python3.12/site-packages"])
        env["HF_HUB_CACHE"]=str(BASE/"models/hub")
    else:
        repo=BASE/"models/pi05/external/openpi"
        if spec["tactile"]:paths.insert(0,JOB/"pi05/overlay")
        paths.extend([repo/"src",repo])
        env.update(XLA_PYTHON_CLIENT_PREALLOCATE="false",XLA_PYTHON_CLIENT_MEM_FRACTION="0.90",OPENPI_DATA_HOME=str(output/"cache/openpi"),JAX_COMPILATION_CACHE_DIR=str(output/"jax_cache"))
        env["LD_LIBRARY_PATH"]="/usr/local/cuda-13.0/compat:"+env["LD_LIBRARY_PATH"]
        token=output/"cache/openpi/big_vision/paligemma_tokenizer.model";token.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(BASE/"models/pi05/cache/big_vision/paligemma_tokenizer.model",token)
    env["PYTHONPATH"]=":".join(map(str,paths))
    return env

def check(spec,queue_id,run_id,steps):
    assert queue_id and run_id
    state=read(JOB/"queue/state.json")
    record=next(x for x in state["jobs"] if x["id"]==queue_id)
    assert record["model"]==spec["model"] and record["group"]==spec["group"]
    assert run_id==record["run_id"]
    ready=read(JOB/"validation/data_ready.json");assert ready["passed"]
    assert ready["source_manifest_sha256"]==sha(JOB/"source/input_manifest.json")
    for name,value in read(JOB/"source/input_manifest.json").items():
        path=BASE/"Dataset.v3"/name
        if not path.is_file() or path.stat().st_size!=value["bytes"] or sha(path)!=value["sha256"]:raise ValueError("v3 source changed "+name)
    dataset=read(Path(spec["view"])/"prepared.json")
    assert dataset["passed"] and dataset["episodes"]==spec["episodes"] and dataset["state_dim"]==spec["state"] and dataset["action_dim"]==spec["action"]
    if steps==40000:assert read(JOB/"validation/cache_ready.json")["passed"]
    if spec["model"]=="XiaomiXR1":assert read(Path(spec["view"])/"xiaomi_stats.json")["episodes"]==spec["episodes"]
    return record

def main():
    p=argparse.ArgumentParser();p.add_argument("--model",choices=MODELS,required=True);p.add_argument("--group",choices=GROUPS,required=True);p.add_argument("--queue-id",required=True);p.add_argument("--run-id",required=True);p.add_argument("--output",type=Path);p.add_argument("--steps",type=int,choices=[100,40000],default=40000)
    flags=p.add_mutually_exclusive_group();flags.add_argument("--check",action="store_true");flags.add_argument("--start",action="store_true");a=p.parse_args()
    spec=specification(a.model,a.group);output=a.output or BASE/"alt"/spec["directory"]/"dex_real16_20261204"/a.group/a.run_id
    result={"specification":spec,"output":str(output),"command":command(spec,output,a.steps),"training_started":False}
    if a.check or a.start:record=check(spec,a.queue_id,a.run_id,a.steps);result["checks_passed"]=True
    if not a.start:print(json.dumps(result,indent=2));return
    assert record["status"] in ["preparing","starting","running"]
    native_output=BASE/"alt"/spec["directory"]/"dex_real16_20261204"/a.group/a.run_id
    expected=native_output if a.steps==40000 else JOB/"validation"/a.queue_id/a.run_id/"smoke100"
    assert output.resolve()==expected.resolve()
    if output.exists():raise FileExistsError("Preserve this attempt and allocate a fresh run ID")
    if subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True).strip():raise RuntimeError("GPUs occupied")
    gpus=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.total,memory.used","--format=csv,noheader,nounits"],text=True).splitlines()
    assert len(gpus)==8 and all(int(row.split(",")[1])>=75000 and int(row.split(",")[2])<1500 for row in gpus)
    if shutil.disk_usage(JOB).free<150*1024**3:raise OSError("Shared disk reserve below 150 GiB")
    output.mkdir(parents=True,exist_ok=False)
    env=environment(spec,output)
    write(output/"launch_config.json",{**result,"queue_id":a.queue_id,"run_id":a.run_id,"training_steps":a.steps,"created_at":now(),"runtime_tmp":env["TMPDIR"]})
    native=command(spec,output,a.steps)
    if spec["model"]=="FastWAM":
        prepare=[str(BASE/"models/FastWAM/.venv/bin/python"),"-B",str(JOB/"fastwam/train.py"),"--group",a.group,"--output",str(output),"--steps",str(a.steps),"--text-only"]
        subprocess.run(prepare,env=env,check=True)
    child=subprocess.Popen(native,env=env,cwd=BASE/"models/FastWAM" if spec["model"]=="FastWAM" else JOB,start_new_session=True)
    write(output/"process.json",{"pid":child.pid,"command":native,"started_at":now()})
    rc=child.wait()
    if rc:raise SystemExit(rc)
    proof=read(output/"result.json");assert proof["passed"] and proof["step"]==a.steps
    for source,name in [(Path(spec["view"])/"meta/stats.json","normalization.json"),(Path(spec["view"])/"meta/modality.json","modality.json")]:shutil.copy2(source,output/name)
    if spec["tactile"]:shutil.copy2(Path(spec["view"])/"meta/tactile_contract.json",output/"tactile_contract.json")
    write(output/"exit.json",{"exit_code":0,"step":a.steps,"finished_at":now()})
if __name__=="__main__":main()
