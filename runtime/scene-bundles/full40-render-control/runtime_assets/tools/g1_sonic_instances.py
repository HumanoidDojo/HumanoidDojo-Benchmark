"""Inspect and explicitly restart this project's simulation processes on Linux."""
import os
import json
from pathlib import Path
import signal
import time

HERE = Path(__file__).resolve().parent
LAUNCHERS = {'g1_humanoidbench_teleop.py', 'g1_sonic_demo.py'}
CHILDREN = {'g1_sonic_dds_worker.py', 'g1_sonic_pico.py',
            'g1_humanoidbench_isaac.py', 'g1_humanoidbench_mujoco_cameras.py',
            'g1_capture_stream.py'}


def process_table(proc=Path('/proc')):
    result = {}
    for entry in proc.iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            # comm can contain spaces and parentheses; fields after its last ')'
            # start at field 3 (state). starttime is field 22.
            fields = (entry/'stat').read_text().rsplit(')', 1)[1].split()
            argv = [os.fsdecode(a) for a in (entry/'cmdline').read_bytes().split(b'\0') if a]
            if not argv or fields[0] == 'Z':
                continue
            result[int(entry.name)] = {'argv': argv, 'ppid': int(fields[1]),
                                       'start': fields[19], 'uid': entry.stat().st_uid}
            try:
                result[int(entry.name)]['cwd'] = os.readlink(entry/'cwd')
            except OSError:
                pass
        except (OSError, ValueError, IndexError):
            continue
    return result


def script_matches(row, path):
    for arg in row['argv'][:4]:
        candidate = Path(arg)
        if candidate.name != path.name:
            continue
        if not candidate.is_absolute():
            if 'cwd' not in row:
                continue
            candidate = Path(row['cwd'])/candidate
        if candidate.resolve() == path:
            return True
    return False


def project_script(row, names):
    return any(script_matches(row, HERE/name) for name in names)


def conflicts(table):
    return {pid: row for pid, row in table.items()
            if Path(row['argv'][0]).name == 'g1_deploy_onnx_ref'
            or any(Path(arg).name == 'run_sim_loop.py' for arg in row['argv'][:4])}


def project_policy(row, sonic_root):
    """Recognize only this install's original or cached CPU controller on lo."""
    if row['argv'][1:2] != ['lo']:
        return False
    executable = Path(row['argv'][0]).resolve()
    root = Path(sonic_root).resolve()
    if executable == root/'gear_sonic_deploy/target/release/g1_deploy_onnx_ref':
        return True
    cache = HERE/'sonic_cpu_backend/build'
    if executable.name != 'g1_deploy_onnx_ref' or not executable.is_relative_to(cache):
        return False
    try:
        metadata = json.loads((executable.parent/'backend.json').read_text())
        return Path(metadata['source_root']).resolve() == root
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _option(argv, name, default):
    for index, arg in enumerate(argv):
        if arg.startswith(name+'='):
            return arg.split('=', 1)[1]
        if arg == name and index+1 < len(argv):
            return argv[index+1]
    return default


def pico_senders(table, sonic_root, port):
    """Only recognize the local wrapper or the configured upstream manager."""
    upstream = Path(sonic_root).resolve()/'gear_sonic/scripts/pico_manager_thread_server.py'
    result = {}
    for pid, row in table.items():
        if pid == os.getpid() or row['uid'] != os.getuid():
            continue
        local = project_script(row, {'g1_sonic_pico.py'})
        known_upstream = script_matches(row, upstream)
        default_port = '15556' if local else '5556'
        if (local or known_upstream) and _option(row['argv'], '--port', default_port) == str(port):
            result[pid] = row
    return result


def tcp_port_owners(port, proc=Path('/proc')):
    """Read IPv4/IPv6 LISTEN sockets, then map their inodes to process FDs.

    Ignore TIME_WAIT and connected client sockets. An occupied port with hidden
    owner FDs is still reported; no process is killed based only on its port.
    """
    inodes = set()
    for name in ('tcp', 'tcp6'):
        try:
            lines = (proc/'net'/name).read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            fields = line.split()
            if len(fields) > 9 and fields[3] == '0A' and int(fields[1].rsplit(':', 1)[1], 16) == port:
                inodes.add(fields[9])
    owners = set()
    if inodes:
        for entry in proc.iterdir():
            if not entry.name.isdecimal():
                continue
            try:
                for fd in (entry/'fd').iterdir():
                    try:
                        link = os.readlink(fd)
                    except OSError:
                        continue
                    if link.startswith('socket:[') and link[8:-1] in inodes:
                        owners.add(int(entry.name))
            except OSError:
                continue
    return bool(inodes), owners


def check_pico_port(port):
    busy, owners = tcp_port_owners(port)
    if busy:
        detail = ', '.join(str(pid) for pid in sorted(owners)) or 'not visible'
        raise RuntimeError(f'PICO input port {port} is already in use (owner PID {detail}). '
                           'Use --restart-existing for an old PICO sender from this project; '
                           'otherwise close the sender in its original terminal.')


def _start_time(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return fields[19] if fields[0] != 'Z' else None
    except (OSError, ValueError, IndexError):
        return None


def _alive(pid, row):
    return _start_time(pid) == row['start']


def _signal(pid, row, sig):
    if _alive(pid, row):
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass


def _wait(rows, timeout):
    deadline = time.monotonic()+timeout
    while any(_alive(pid, row) for pid, row in rows.items()):
        if time.monotonic() >= deadline:
            return
        time.sleep(.1)


def prepare_simulation(sonic_root, restart=False, pico_port=None):
    """Fail early, or stop verified local instances when explicitly requested.

    Do not stop unrelated SONIC controllers or upstream run_sim_loop.py jobs.
    Existing project launchers receive SIGINT so their normal finally blocks
    can save reports and close DDS/PICO/renderers before replacement starts.
    """
    table = process_table()
    roots = {pid: row for pid, row in table.items()
             if pid != os.getpid() and row['uid'] == os.getuid()
             and project_script(row, LAUNCHERS)}
    occupied = {**roots, **conflicts(table)}
    senders = pico_senders(table, sonic_root, pico_port) if pico_port is not None else {}
    if not restart and not occupied:
        stale = {pid: row for pid, row in senders.items()
                 if project_script(row, {'g1_sonic_pico.py'})
                 and (row['ppid'] == 1 or row['ppid'] not in table)}
        for pid, row in stale.items():
            print(f'Cleaning orphaned project PICO sender PID {pid} on port {pico_port}.', flush=True)
            _signal(pid, row, signal.SIGTERM)
        _wait(stale, 5.)
    if restart:
        owned = dict(roots)
        owned.update(senders)
        # Capture descendants before asking the parent to shut down; this also
        # covers children left behind if a launcher cannot finish its cleanup.
        while True:
            children = {pid: row for pid, row in table.items()
                        if row['ppid'] in owned and row['uid'] == os.getuid()}
            if set(children) <= owned.keys():
                break
            owned.update(children)
        for pid, row in table.items():
            if row['uid'] != os.getuid() or (row['ppid'] != 1 and row['ppid'] in table):
                continue
            orphan_policy = project_policy(row, sonic_root)
            if orphan_policy or project_script(row, CHILDREN):
                owned[pid] = row
        for pid, row in roots.items():
            print(f'Stopping previous project simulation PID {pid} (SIGINT).', flush=True)
            _signal(pid, row, signal.SIGINT)
        _wait(roots, 30.)
        remaining = {pid: row for pid, row in owned.items() if _alive(pid, row)}
        for pid, row in remaining.items():
            print(f'Stopping remaining simulation process PID {pid} (SIGTERM).', flush=True)
            _signal(pid, row, signal.SIGTERM)
        _wait(remaining, 5.)
        still_alive = [pid for pid, row in owned.items() if _alive(pid, row)]
        if still_alive:
            raise RuntimeError(f'Previous simulation did not exit: PIDs {still_alive}; close it before restarting')
        table = process_table()
        occupied = conflicts(table)
    if occupied:
        pids = ', '.join(str(pid) for pid in occupied)
        hint = ('This process is outside the project restart scope; close its own launcher first.'
                if restart else 'Use --restart-existing to close this project\'s previous simulation first.')
        raise RuntimeError(f'Another SONIC/DDS simulation is running (PID {pids}). {hint}')
    if pico_port is not None:
        check_pico_port(pico_port)
        # XRoboToolkit's service replaces the previous SDK feedback subscriber
        # when a new client connects, even when their ZMQ ports are different.
        from g1_pico_sdk_clients import check_pico_sdk_clients
        check_pico_sdk_clients()
