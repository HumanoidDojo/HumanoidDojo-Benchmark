"""Passive diagnostics for an explicitly selected, authorized PICO ADB device.

Never initialize another XRoboToolkit SDK client: the PC service replaces the
existing feedback subscriber. Use SONIC's in-process --pose-trace for SDK timing.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--adb',type=Path,required=True)
    p.add_argument('--serial',required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--live-seconds',type=float,default=0,
                   help='Collect live logcat without creating an SDK subscriber (maximum 60 seconds)')
    p.add_argument('--packet-trace',action='store_true',
                   help='Capture only PICO TCP 63901 and local SDK 60061 traffic (requires sudo tcpdump)')
    args=p.parse_args()
    if not 0<=args.live_seconds<=60:p.error('live-seconds must be in [0,60]')
    if args.packet_trace and not args.live_seconds:p.error('packet-trace requires live-seconds > 0')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    commands={
        'state':['get-state'],
        'device_time':['shell','date','+%s.%N'],
        'device_uptime':['shell','cat','/proc/uptime'],
        'android_version':['shell','getprop','ro.build.version.release'],
        'packages':['shell','pm','list','packages','xrobot'],
        'client_version':['shell','dumpsys','package','com.xrobotoolkit.client'],
        'client_pid':['shell','pidof','com.xrobotoolkit.client'],
        'wifi_address':['shell','ip','-4','addr','show','wlan0'],
        'client_files':['shell','ls','-la','/sdcard/Android/data/com.xrobotoolkit.client/files'],
        'logcat':['logcat','-d','-b','main,system,crash','-v','epoch'],
    }
    metadata={}
    for name,cmd in commands.items():
        start=time.time()
        path=args.output_dir/(name+'.log')
        with path.open('w') as stream:
            try:
                result=subprocess.run([str(args.adb),'-s',args.serial,*cmd],stdout=stream,
                    stderr=subprocess.PIPE,text=True,timeout=45 if name=='logcat' else 15)
                metadata[name]=dict(start_unix_s=start,end_unix_s=time.time(),
                    returncode=result.returncode,stderr=result.stderr,bytes=path.stat().st_size)
            except subprocess.TimeoutExpired:
                metadata[name]=dict(start_unix_s=start,end_unix_s=time.time(),error='timeout',bytes=path.stat().st_size)
        print(name,json.dumps(metadata[name]),flush=True)
        (args.output_dir/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    if args.live_seconds:
        observe_live(args,metadata)


def observe_live(args,metadata):
    adb=[str(args.adb),'-s',args.serial]
    packet_process=None
    packet_errors=None
    if args.packet_trace:
        packet_errors=(args.output_dir/'tcpdump.log').open('w')
        packet_process=subprocess.Popen(['sudo','-n','timeout','--signal=INT',str(args.live_seconds+10),
            'tcpdump','-i','any','-U','-s','0','-Z','wbc','-w',str(args.output_dir/'pico_sdk.pcap'),
            '(host 172.16.20.90 and tcp port 63901) or (host 127.0.0.1 and tcp port 60061)'],
            stdout=subprocess.DEVNULL,stderr=packet_errors)
        time.sleep(.3)
        if packet_process.poll() is not None:
            packet_errors.close()
            raise RuntimeError('Packet capture failed; see tcpdump.log')
    with (args.output_dir/'live_logcat.log').open('w') as stream, \
         (args.output_dir/'live_logcat.stderr').open('w') as errors:
        logcat=None
        try:
            logcat=subprocess.Popen([*adb,'logcat','-b','main,system,crash','-v','epoch','-T','1'],
                                   stdout=stream,stderr=errors)
            start=time.monotonic()
            print('Passive headset log capture; use SONIC --pose-trace for SDK timestamps',flush=True)
            while time.monotonic()-start<args.live_seconds:
                if logcat.poll() is not None:
                    raise RuntimeError('Live logcat exited early; see live_logcat.stderr')
                time.sleep(min(.1,max(0,args.live_seconds-(time.monotonic()-start))))
            metadata['live']=dict(mode='passive',duration_s=time.monotonic()-start,
                sdk_subscriber_created=False)
        finally:
            if logcat is not None:
                logcat.terminate()
                try:logcat.wait(timeout=5)
                except subprocess.TimeoutExpired:logcat.kill();logcat.wait()
            if packet_process is not None:
                # The bounded timeout owns tcpdump, so only this capture ends.
                metadata['packet_capture_returncode']=packet_process.wait(timeout=args.live_seconds+15)
                packet_errors.close()
            (args.output_dir/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
        before=time.time()
        device=subprocess.check_output([*adb,'shell','date','+%s.%N'],text=True,timeout=10).strip()
        metadata['device_time_after']=dict(start_unix_s=before,end_unix_s=time.time(),value=device)
        (args.output_dir/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
        print('Live observation complete:',json.dumps(metadata['live']),flush=True)


if __name__=='__main__':main()
