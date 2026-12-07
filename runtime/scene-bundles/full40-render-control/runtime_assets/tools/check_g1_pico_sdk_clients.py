"""Check SDK client exclusion using procfs fixtures, without a headset/SDK."""
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import g1_pico_sdk_clients as clients
import g1_sonic_instances as instances


def socket_row(inode, *, family='tcp', local=42000, remote=60061, state='01'):
    address = '0100007F' if family == 'tcp' else '0'*31+'1'
    return (f'0: {address}:{local:04X} {address}:{remote:04X} {state} '
            f'00000000:00000000 00:00000000 00000000 {os.getuid()} 0 {inode}')


def process(proc, pid, inode, *, library=True, argv=None):
    entry = proc/str(pid)
    (entry/'fd').mkdir(parents=True)
    # The process-table parser reads fields 3, 4 and 22 of Linux /proc/PID/stat.
    fields = ['S', '1', *['0']*17, str(10000+pid)]
    (entry/'stat').write_text(f'{pid} (fixture process) '+ ' '.join(fields)+'\n')
    command = argv or ['/opt/apps/roboticsservice/SDKDemo/RobotUnityDemo/RobotLinuxDemo']
    (entry/'cmdline').write_bytes(b'\0'.join(os.fsencode(arg) for arg in command)+b'\0')
    (entry/'maps').write_text(
        '1000-2000 r-xp 00000000 08:01 1 /fixture/libPXREARobotSDK.so\n'
        '2000-3000 r--p 00001000 08:01 1 /fixture/libPXREARobotSDK.so (deleted)\n'
        if library else '1000-2000 r-xp 0 08:01 1 /fixture/other.so\n')
    if inode is not None:
        (entry/'fd'/'3').symlink_to(f'socket:[{inode}]')
    return entry


def expect_conflict(proc, expected):
    try:
        clients.check_pico_sdk_clients(proc)
    except RuntimeError as exc:
        message = str(exc)
        assert '只保留最后一个 SDK 客户端的反馈连接' in message
        assert '关闭 RobotLinuxDemo/Unity' in message and '重新启动遥操作' in message
        for pid in expected:
            assert f'PID {pid}（' in message, message
        return message
    raise AssertionError('Expected competing SDK clients to be rejected')


def main():
    checks = {}
    with tempfile.TemporaryDirectory(prefix='g1-pico-sdk-clients-') as directory:
        proc = Path(directory)/'proc'
        (proc/'net').mkdir(parents=True)
        ipv4 = [socket_row('111'), socket_row('333'),
                socket_row('444', local=60061, remote=42000),
                socket_row('555', state='0A'), socket_row('666', remote=15556),
                socket_row('777', state='06'), socket_row('888'),
                socket_row('999'), socket_row('1010'), socket_row('1111')]
        (proc/'net'/'tcp').write_text('header\n'+'\n'.join(ipv4)+'\nmalformed\n')
        (proc/'net'/'tcp6').write_text('header\n'+socket_row('222', family='tcp6')+'\n')
        process(proc, 101, '111')
        process(proc, 102, '222', argv=['/venv/bin/python', '-u', '/fixture/other_sdk.py'])
        process(proc, 103, '333', library=False)
        process(proc, 104, '444')  # Server side of an established connection.
        process(proc, 105, '555')  # LISTEN is not an initialized client.
        process(proc, 106, '666')  # Another service's port.
        process(proc, 107, '777')  # TIME_WAIT is not an active client.
        process(proc, 108, None)   # Import-only: mapped SDK, no service socket.
        process(proc, 109, '888')  # Another user's SDK.
        process(proc, 110, '999')  # Our own SDK (must be excluded).
        process(proc, 111, '1010') # Explicitly excluded caller-owned process.
        process(proc, 112, '1111') # Permission denial reading maps.

        table = instances.process_table(proc)
        table[109]['uid'] = os.getuid()+1
        read_text = Path.read_text

        def permission_denied(path, *args, **kwargs):
            if path == proc/'112'/'maps':
                raise PermissionError('fixture maps are unreadable')
            return read_text(path, *args, **kwargs)

        with patch.object(instances, 'process_table', return_value=table), \
             patch.object(clients.os, 'getpid', return_value=110), \
             patch.object(Path, 'read_text', permission_denied):
            found = clients.pico_sdk_clients(proc, exclude_pids=(111,))
            assert set(found) == {101, 102}, found
            assert found[101]['argv'][0].endswith('RobotLinuxDemo')
            assert found[101]['start'] == '10101'
            assert found[101]['sdk_libraries'] == ['/fixture/libPXREARobotSDK.so']
            assert found[102]['socket_inodes'] == ['222']
            checks['ipv4_and_ipv6_established_sdk_clients'] = True
            checks['non_sdk_server_listener_other_port_time_wait_and_import_only_skipped'] = True
            checks['other_uid_self_explicit_exclusion_and_unreadable_maps_skipped'] = True
            message = expect_conflict(proc, {101, 102, 111})
            assert 'RobotLinuxDemo' in message and 'python/other_sdk.py' in message
            checks['actionable_error_includes_pid_program_and_restart_instruction'] = True

        # A process or descriptor may disappear, or fd access may be denied.
        with patch.object(instances, 'process_table', return_value={101: table[101]}):
            real_iterdir = Path.iterdir

            def unreadable_fds(path):
                if path == proc/'101'/'fd':
                    raise PermissionError('fixture fds are unreadable')
                return real_iterdir(path)

            with patch.object(Path, 'iterdir', unreadable_fds):
                assert clients.pico_sdk_clients(proc) == {}
            with patch.object(clients.os, 'readlink', side_effect=FileNotFoundError):
                assert clients.pico_sdk_clients(proc) == {}
            checks['unreadable_fds_and_disappearing_descriptors_skipped'] = True

        with patch.object(instances, 'process_table', return_value={}), \
             patch.object(clients.os, 'kill') as kill:
            assert clients.check_pico_sdk_clients(proc) is None
            kill.assert_not_called()
            checks['clean_start_performs_no_signals'] = True
        with patch.object(Path, 'read_text', side_effect=PermissionError):
            assert clients.pico_sdk_clients(proc) == {}
            checks['unreadable_network_tables_skipped'] = True
        assert clients.pico_sdk_clients(Path(directory)/'missing') == {}
        checks['missing_procfs_skipped'] = True

    print(json.dumps({'passed': True, 'checks': checks,
                      'actual_sdk_initialized': False}, indent=2))


if __name__ == '__main__':
    main()
