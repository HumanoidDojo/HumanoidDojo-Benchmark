"""Build source-hash-addressed, frame-identical all-intra videos in disjoint shards."""
from pathlib import Path
from itertools import zip_longest
from fractions import Fraction
import argparse,fcntl,importlib.util,json,os,subprocess,sys,tempfile,time
from common import BASE,JOB,PORTS,read,write,sha,now
FF=BASE/"deps/a800_n1.7_20261105/ffmpeg6/bin/ffmpeg"
PROBE=FF.with_name("ffprobe")
def environment():
    env=os.environ.copy();lib=str(FF.parent.parent/"lib");env["LD_LIBRARY_PATH"]=lib+":"+env.get("LD_LIBRARY_PATH","");env["LD_PRELOAD"]=lib+"/libstdc++.so.6";return env
def metadata(path):
    return json.loads(subprocess.check_output([str(PROBE),"-v","error","-select_streams","v:0","-show_streams","-of","json",str(path)],text=True,env=environment()))["streams"][0]
def verify(source,cache,expected):
    import av
    with av.open(str(source)) as original,av.open(str(cache)) as rebuilt:
        count=0
        for left,right in zip_longest(original.decode(video=0),rebuilt.decode(video=0)):
            if left is None or right is None:raise ValueError("Decoded frame count differs")
            assert left.width==right.width and left.height==right.height
            assert Fraction(left.pts)*left.time_base==Fraction(right.pts)*right.time_base
            assert Fraction(left.duration)*left.time_base==Fraction(right.duration)*right.time_base
            if left.to_ndarray(format="rgb24").tobytes()!=right.to_ndarray(format="rgb24").tobytes():raise ValueError("RGB frames differ")
            count+=1
    assert count==expected
    return {"passed":True,"frames":count,"rgb_exact":True,"timestamps_exact":True,"frame_duration_exact":True,"decoder":"PyAV"}
def run(port):
    os.nice(12)
    while not (JOB/"validation/data_ready.json").exists():time.sleep(3)
    jobs=[r for p in sorted((JOB/"data").glob("*/video_jobs.json")) for r in read(p)]
    unique={x["source_sha256"]:x for x in jobs}
    assigned=sorted(unique)[PORTS.index(port)::len(PORTS)]
    root=JOB/"cache/videos";root.mkdir(parents=True,exist_ok=True)
    slot=Path("/tmp")/("guobench-cache-"+str(os.getuid())+".lock")
    with slot.open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        decoder=subprocess.Popen([str(BASE/"models/XR-1/.venv/bin/python"),"-B","-u",str(JOB/"source/validate_hand_video.py"),"XR1"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1,env=environment())
        for done,digest in enumerate(assigned):
            item=unique[digest];source=Path(item["source"]);target=root/(digest+".mp4");receipt=target.with_suffix(".json")
            if receipt.exists() and target.exists():
                proof=read(receipt);assert proof["source_sha256"]==digest and proof["cache_sha256"]==sha(target) and proof["verification"]["passed"]
            else:
                assert sha(source)==digest
                if __import__("shutil").disk_usage(root).free<500*1024**3:raise OSError("Shared cache reserve below 500 GiB")
                started=time.monotonic();meta=metadata(source)
                with tempfile.TemporaryDirectory(prefix="gb-intra-",dir="/tmp") as tmpdir:
                    temp=Path(tmpdir)/"video.mp4"
                    args=[str(FF),"-v","error","-threads","1","-i",str(source),"-map","0:v:0","-an","-c:v","libx264","-threads","2","-preset","ultrafast","-qp","0","-g","1","-keyint_min","1","-bf","0","-pix_fmt",meta["pix_fmt"],"-fps_mode","passthrough"]
                    for key,flag in [("color_range","-color_range"),("color_space","-colorspace"),("color_transfer","-color_trc"),("color_primaries","-color_primaries")]:
                        if meta.get(key) not in (None,"unknown","unspecified"):args.extend([flag,meta[key]])
                    num,den=map(int,meta["time_base"].split("/"))
                    if num!=1:args.extend(["-enc_time_base",meta["time_base"]])
                    args.extend(["-video_track_timescale",str(den),"-movflags","+faststart","-f","mp4","-y",str(temp)])
                    subprocess.run(args,env=environment(),check=True,timeout=300)
                    new=metadata(temp)
                    for key in ["width","height","pix_fmt","time_base","start_pts","avg_frame_rate","nb_frames","color_range","color_space","color_transfer","color_primaries"]:assert meta.get(key)==new.get(key),key
                    assert new["has_b_frames"]==0
                    equality=verify(source,temp,item["frames"])
                    decoder.stdin.write(json.dumps({"source":str(source),"cache":str(temp),"frames":item["frames"],"width":meta["width"],"height":meta["height"]})+"\n");decoder.stdin.flush()
                    while True:
                        line=decoder.stdout.readline()
                        if not line:raise RuntimeError("Torchcodec cache verifier exited")
                        if line.startswith("HAND_VALID "):break
                    second=json.loads(line[len("HAND_VALID "):])
                    if not second.get("ok"):raise ValueError(second)
                    equality["torchcodec"]=second
                    sig=sha(temp);size=temp.stat().st_size;stage=root/("."+digest+"."+str(os.getpid())+".tmp")
                    __import__("shutil").copyfile(temp,stage);assert sha(stage)==sig;os.chmod(stage,0o444);os.replace(stage,target)
                    proof={"source":str(source),"source_sha256":digest,"cache_sha256":sig,"bytes":size,"encoding":"libx264-qp0-g1-bf0-v1","verification":equality,"created_at":now(),"container_duration_ts":{"source":meta.get("duration_ts"),"cache":new.get("duration_ts")},"acceptance":"exact decoded RGB, frame count, PTS, frame duration and dimensions in both PyAV and native Torchcodec; container duration header may be rounded"}
                    write(receipt,proof)
                time.sleep(max(0,(2*item["bytes"]+2*size)/(64*1024**2)-(time.monotonic()-started)))
            write(JOB/"validation"/("cache-"+str(port)+".json"),{"status":"building","done":done+1,"total":len(assigned),"port":port,"time":now()})
        decoder.stdin.close();decoder.wait(timeout=60)
        write(JOB/"validation"/("cache-"+str(port)+".json"),{"status":"ready","done":len(assigned),"total":len(assigned),"port":port,"time":now()})
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--port",type=int,choices=PORTS,required=True);a=parser.parse_args()
    try:run(a.port)
    except BaseException as error:
        write(JOB/"validation"/("cache-"+str(a.port)+".json"),{"status":"failed","error":repr(error),"port":a.port,"time":now()});raise
