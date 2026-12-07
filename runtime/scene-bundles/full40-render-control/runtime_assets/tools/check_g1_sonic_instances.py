"""Exercise restart with disposable Linux processes, without DDS or a headset."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

import g1_sonic_instances as instances


def wait_for(predicate):
    deadline = time.monotonic()+5
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError('Process fixture timed out')
        time.sleep(.02)


def expect_conflict(root, restart=False):
    try:
        instances.prepare_simulation(root, restart=restart)
    except RuntimeError as exc:
        assert 'Another SONIC/DDS simulation' in str(exc), str(exc)
    else:
        raise AssertionError('Expected a conflict')


def check_pico_recovery(project, root, processes, checks):
    sender_script = project/'g1_sonic_pico.py'
    ready = project/'sender_ready'
    sender_script.write_text('import pathlib,sys,time\npathlib.Path(sys.argv[1]).touch()\ntime.sleep(60)\n')
    for orphaned in (True, False):
        ready.unlink(missing_ok=True)
        sender = subprocess.Popen([sys.executable, str(sender_script), str(ready), '--port=15556'])
        processes.append(sender)
        wait_for(ready.exists)
        real_table = instances.process_table

        def table_with_parent():
            table = real_table()
            if orphaned and sender.pid in table:
                table[sender.pid]['ppid'] = 1
            return table

        def socket_owner(port):
            assert port == 15556
            busy = instances._start_time(sender.pid) is not None
            return busy, {sender.pid} if busy else set()

        with patch.object(instances, 'process_table', table_with_parent), \
             patch.object(instances, 'tcp_port_owners', socket_owner):
            if orphaned:
                instances.prepare_simulation(root, pico_port=15556)
                checks['default_cleans_orphaned_project_pico'] = True
            else:
                try:
                    instances.prepare_simulation(root, pico_port=15556)
                except RuntimeError as exc:
                    assert '15556' in str(exc) and str(sender.pid) in str(exc)
                else:
                    raise AssertionError('Expected occupied PICO port')
                assert sender.poll() is None
                checks['active_pico_preserved_without_restart'] = True
                instances.prepare_simulation(root, restart=True, pico_port=15556)
                checks['explicit_restart_cleans_active_project_pico'] = True
        sender.wait(timeout=2)
        assert sender.returncode == -signal.SIGTERM

    with patch.object(instances, 'tcp_port_owners', return_value=(True, {999999})), \
         patch.object(instances.os, 'kill') as kill:
        try:
            instances.prepare_simulation(root, restart=True, pico_port=15556)
        except RuntimeError as exc:
            assert '15556' in str(exc) and '999999' in str(exc)
        else:
            raise AssertionError('Expected unrelated port owner conflict')
        kill.assert_not_called()
    checks['unrelated_port_owner_preserved'] = True

    upstream = root/'gear_sonic/scripts/pico_manager_thread_server.py'
    upstream.parent.mkdir(parents=True)
    upstream.write_text('import time\ntime.sleep(60)\n')
    sender = subprocess.Popen([sys.executable, str(upstream.relative_to(root)), '--port', '15556'], cwd=root)
    processes.append(sender)
    wait_for(lambda: sender.pid in instances.pico_senders(instances.process_table(), root, 15556))
    assert sender.pid not in instances.pico_senders(instances.process_table(), root, 15555)
    with patch.object(instances, 'tcp_port_owners',
                      side_effect=lambda port: (instances._start_time(sender.pid) is not None, {sender.pid})):
        instances.prepare_simulation(root, restart=True, pico_port=15556)
    sender.wait(timeout=2)
    checks['configured_upstream_manager_and_port_recognized'] = True


def check_tcp_owners(project, checks):
    proc = project/'proc_fixture'
    (proc/'net').mkdir(parents=True)
    for name, address, inode in [('tcp', '00000000', '111'), ('tcp6', '0'*32, '222')]:
        lines = ['header']
        for state, number in [('0A', inode), ('06', '333'), ('01', '444')]:
            lines.append(f'0: {address}:{15556:04X} {address}:0000 {state} '
                         f'00000000:00000000 00:00000000 00000000 1000 0 {number}')
        (proc/'net'/name).write_text('\n'.join(lines))
    for pid, inode in [(101, '111'), (102, '222'), (103, '333')]:
        fd = proc/str(pid)/'fd'
        fd.mkdir(parents=True)
        (fd/'3').symlink_to(f'socket:[{inode}]')
    assert instances.tcp_port_owners(15556, proc) == (True, {101, 102})
    assert instances.tcp_port_owners(15557, proc) == (False, set())
    checks['ipv4_ipv6_listener_owner_mapping_ignores_time_wait'] = True


def check_cached_policy(project, root, checks):
    executable = project/'sonic_cpu_backend/build/fixture/g1_deploy_onnx_ref'
    executable.parent.mkdir(parents=True)
    metadata = executable.parent/'backend.json'
    row = {'argv': [str(executable), 'lo']}
    assert not instances.project_policy(row, root)
    metadata.write_text(json.dumps({'source_root': str(root)}))
    assert instances.project_policy(row, root)
    assert not instances.project_policy({'argv': [str(executable), 'eth0']}, root)
    metadata.write_text(json.dumps({'source_root': str(root/'other-install')}))
    assert not instances.project_policy(row, root)
    checks['cached_cpu_controller_requires_matching_install_and_loopback'] = True


def main():
    checks = {}
    processes = []
    with tempfile.TemporaryDirectory(prefix='g1-instance-check-') as directory:
        project = Path(directory)
        root = project/'sonic'
        policy = root/'gear_sonic_deploy/target/release/g1_deploy_onnx_ref'
        policy.parent.mkdir(parents=True)
        policy.write_text('fixture argv identity only; never executed')
        launcher = project/'g1_humanoidbench_teleop.py'
        marker = project/'closed'
        ready = project/'ready'
        launcher.write_text('''import pathlib, subprocess, sys, time
child = subprocess.Popen(['/bin/bash', '-c', 'exec -a "$1" /bin/sleep 60', 'fixture', sys.argv[1]])
pathlib.Path(sys.argv[2]).write_text(str(child.pid))
try:
    time.sleep(60)
except KeyboardInterrupt:
    pass
finally:
    child.terminate()
    child.wait()
    pathlib.Path(sys.argv[3]).write_text('cleaned')
''')
        try:
            with patch.object(instances, 'HERE', project):
                parent = subprocess.Popen([sys.executable, str(launcher), str(policy), str(ready), str(marker)],
                                          start_new_session=True)
                processes.append(parent)
                wait_for(ready.exists)
                child = int(ready.read_text())
                wait_for(lambda: child in instances.conflicts(instances.process_table()))
                expect_conflict(root)
                assert parent.poll() is None and not marker.exists()
                checks['default_preserves_existing_simulation'] = True
                instances.prepare_simulation(root, restart=True)
                parent.wait(timeout=2)
                assert marker.read_text() == 'cleaned'
                assert child not in instances.process_table()
                checks['restart_closes_parent_and_policy_gracefully'] = True

                # sleep's argv needs lo at index 1, without passing it to sleep.
                orphan = subprocess.Popen([sys.executable, '-c',
                    'import os,sys; os.execv("/bin/sleep", [sys.argv[1], "60"])', str(policy)])
                processes.append(orphan)
                wait_for(lambda: orphan.pid in instances.conflicts(instances.process_table()))
                real_table = instances.process_table

                def orphan_table():
                    table = real_table()
                    if orphan.pid in table:
                        table[orphan.pid]['ppid'] = 1
                        table[orphan.pid]['argv'][1] = 'lo'
                    return table

                with patch.object(instances, 'process_table', orphan_table):
                    instances.prepare_simulation(root, restart=True)
                orphan.wait(timeout=2)
                assert orphan.returncode == -signal.SIGTERM
                checks['owned_loopback_orphan_policy_stopped'] = True

                foreign = subprocess.Popen(['/bin/bash', '-c', 'exec -a /elsewhere/g1_deploy_onnx_ref /bin/sleep 60'])
                processes.append(foreign)
                wait_for(lambda: foreign.pid in instances.conflicts(instances.process_table()))
                expect_conflict(root, restart=True)
                assert foreign.poll() is None
                checks['unrelated_sonic_controller_preserved'] = True
                foreign.terminate()
                foreign.wait()

                with patch.object(instances, '_start_time', return_value='new'), \
                     patch.object(instances.os, 'kill') as kill:
                    instances._signal(123, {'start': 'old'}, signal.SIGTERM)
                    kill.assert_not_called()
                checks['reused_pid_not_signalled'] = True
                instances.prepare_simulation(root)
                checks['clean_start_allowed'] = True
                check_pico_recovery(project, root, processes, checks)
                check_tcp_owners(project, checks)
                check_cached_policy(project, root, checks)
        finally:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
                process.wait(timeout=3)
    print(json.dumps({'passed': True, 'checks': checks,
                      'actual_sonic_dds_pico_tested': False}, indent=2))


if __name__ == '__main__':
    main()
