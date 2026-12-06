"""Refuse competing compute; explicit desktop exceptions are bounded and recorded."""
import csv
import io
from pathlib import Path
import subprocess


def check_gpu(gpu_uuid=None, desktop_processes=()):
    allowed = set(desktop_processes)
    if not allowed <= {'/opt/todesk/bin/ToDesk_Session'}:
        raise ValueError('Only the recognized desktop sharing process can be exempted')
    output = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name,used_memory',
                                      '--format=csv,noheader,nounits'],text=True)
    admitted = []
    for values in csv.reader(io.StringIO(output)):
        if not values:continue
        uuid,pid,name,memory = (x.strip() for x in values)
        if gpu_uuid is not None and uuid != gpu_uuid:continue
        if name not in allowed:
            raise RuntimeError('GPU has another compute process; no services started: '+name)
        exe = Path('/proc')/pid/'exe'
        try:
            resolved = str(exe.resolve(strict=True))
        except PermissionError:
            # Desktop sharing may run as root. Only read this explicitly admitted
            # process's executable link; lack of passwordless access fails closed.
            resolved = subprocess.check_output(['sudo','-n','readlink',str(exe)],text=True).strip()
        if resolved != name or int(memory) > 1024:
            raise RuntimeError('Desktop process identity or memory budget differs')
        admitted.append(dict(gpu_uuid=uuid,pid=int(pid),name=name,memory_mib=int(memory)))
    return admitted
