"""Find competing XRoboToolkit feedback clients without opening the SDK.

This PC service stops the previous feedback subscription when another SDK
client connects. A mapped SDK alone is insufficient evidence: also require an
established client socket to the service's TCP port.
"""
import os
from pathlib import Path


SERVICE_PORT = 60061
SDK_LIBRARY = 'libPXREARobotSDK.so'


def _service_client_inodes(proc):
    inodes = set()
    for family in ('tcp', 'tcp6'):
        try:
            lines = (proc/'net'/family).read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            fields = line.split()
            if len(fields) <= 9 or fields[3] != '01':  # TCP_ESTABLISHED
                continue
            try:
                local_port = int(fields[1].rsplit(':', 1)[1], 16)
                remote_port = int(fields[2].rsplit(':', 1)[1], 16)
            except (ValueError, IndexError):
                continue
            if remote_port == SERVICE_PORT and local_port != SERVICE_PORT:
                inodes.add(fields[9])
    return inodes


def _sdk_libraries(entry):
    try:
        lines = (entry/'maps').read_text().splitlines()
    except OSError:
        return []
    libraries = set()
    for line in lines:
        fields = line.split(maxsplit=5)
        if len(fields) == 6:
            path = fields[5].removesuffix(' (deleted)')
            if Path(path).name == SDK_LIBRARY:
                libraries.add(path)
    return sorted(libraries)


def pico_sdk_clients(proc=Path('/proc'), exclude_pids=()):
    """Return other same-user SDK clients as ``{pid: process_metadata}``.

    Read only procfs. Do not import/initialize the SDK, connect to the service,
    or signal any process. Unreadable and disappearing entries are skipped.
    Metadata includes argv, start time, uid, SDK paths and connected inodes.
    """
    # Keep this import local so the launcher's process checks can call us too.
    from g1_sonic_instances import process_table

    proc = Path(proc)
    inodes = _service_client_inodes(proc)
    if not inodes:
        return {}
    excluded = {os.getpid(), *exclude_pids}
    try:
        table = process_table(proc)
    except OSError:
        return {}
    clients = {}
    for pid, row in table.items():
        if pid in excluded or row['uid'] != os.getuid():
            continue
        entry = proc/str(pid)
        libraries = _sdk_libraries(entry)
        if not libraries:
            continue
        owned = set()
        try:
            for fd in (entry/'fd').iterdir():
                try:
                    target = os.readlink(fd)
                except OSError:
                    continue
                if target.startswith('socket:[') and target.endswith(']'):
                    inode = target[8:-1]
                    if inode in inodes:
                        owned.add(inode)
        except OSError:
            continue
        if owned:
            clients[pid] = {**row, 'sdk_libraries': libraries,
                            'socket_inodes': sorted(owned)}
    return clients


def _program_name(argv):
    name = Path(argv[0]).name
    if name.startswith('python'):
        for arg in argv[1:4]:
            if arg.endswith('.py'):
                return f'{name}/{Path(arg).name}'
    return name


def check_pico_sdk_clients(proc=Path('/proc'), exclude_pids=()):
    """Refuse a new SDK subscription that would displace an existing client."""
    clients = pico_sdk_clients(proc, exclude_pids)
    if clients:
        detail = '、'.join(f'PID {pid}（{_program_name(row["argv"])}）'
                          for pid, row in sorted(clients.items()))
        raise RuntimeError(
            f'检测到其他 XRoboToolkit SDK 客户端：{detail}。'
            '当前 PC 服务只保留最后一个 SDK 客户端的反馈连接，新客户端会中断旧客户端的数据。'
            '请关闭 RobotLinuxDemo/Unity 演示或其他 SDK 客户端后，重新启动遥操作。')
