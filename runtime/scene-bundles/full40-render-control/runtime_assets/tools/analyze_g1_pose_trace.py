"""Correlate optional SONIC timing JSONL files without loading robot models."""
import argparse
from bisect import bisect_left
from collections import Counter
import json
from pathlib import Path


def stats(values):
    values = sorted(v for v in values if isinstance(v, (float, int)))
    if not values:return None
    return dict(count=len(values), median_ms=round(values[len(values)//2], 3),
                p95_ms=round(values[min(len(values)-1, int(len(values)*.95))], 3),
                max_ms=round(values[-1], 3))


def summarize(records, same_host=False):
    records = sorted(records, key=lambda r:r['unix_s'])
    events = Counter(r['event'] for r in records)
    metrics = {}
    for event, fields in (
        ('pose_sent', ('sample_age_at_use_ms', 'body_compute_ms', 'hand_compute_ms',
                       'vr_compute_ms', 'send_ms', 'sdk_read_to_send_ms')),
        ('pose_iteration', ('duration_ms', 'iteration_gap_ms')),
        ('sdk_update_gap', ('gap_ms', 'poll_gap_ms')),
        ('pose_observed', ('gap_ms',)), ('collector_poll', ('gap_ms', 'duration_ms'))):
        for field in fields:
            value = stats(r.get(field) for r in records if r['event']==event)
            if value:metrics[event+'.'+field]=value
    for stage in sorted({r['stage'] for r in records if r['event']=='collector_stage'}):
        metrics['collector_stage.'+stage]=stats(r['duration_ms'] for r in records
            if r['event']=='collector_stage' and r['stage']==stage)
    # A timestamp plus the newest buffered frame identifies a packet across resets.
    def key(r):return (r.get('sdk_read_unix_s'), r.get('frame_last'))
    sent = {key(r):r for r in records if r['event']=='pose_sent' and key(r)[0]}
    observed = {key(r):r for r in records if r['event']=='pose_observed' and key(r)[0]}
    links = []
    for r in records:
        if r['event'] not in ('pose_observed', 'pose_received') or key(r) not in sent:continue
        s = sent[key(r)]
        item = dict(event=r['event'], unix_s=r['unix_s'], frame_last=r['frame_last'])
        if same_host:
            end = r.get('observed_mono_s', r.get('receive_mono_s', r['mono_s']))
            item['send_to_read_ms']=(end-s['send_mono_s'])*1000
            # These include subscriber scheduling; they are not pure wire latency.
            if r['event']=='pose_received' and key(r) in observed:
                item['observer_to_collector_ms']=(end-observed[key(r)]['observed_mono_s'])*1000
        links.append(item)
    if same_host:
        for event in ('pose_observed', 'pose_received'):
            metrics[event+'.send_to_read_ms']=stats(r.get('send_to_read_ms') for r in links if r['event']==event)
        metrics['observer_to_collector_ms']=stats(r.get('observer_to_collector_ms') for r in links)
    times = [r['unix_s'] for r in records]
    windows = []
    # Show evidence around each quality transition, not just whole-run averages.
    for r in records:
        if r['event']!='capture_quality' or 'pose' not in r.get('reason','').lower():continue
        nearby = records[bisect_left(times,r['unix_s']-.3):bisect_left(times,r['unix_s']+.1)]
        evidence=[]
        for n in nearby:
            e = n['event']
            slow = (e in ('sdk_update_gap','sdk_body_read_slow') or
                    (e=='pose_iteration' and ((n.get('duration_ms') or 0)>40 or (n.get('iteration_gap_ms') or 0)>40)) or
                    (e=='collector_poll' and (n.get('gap_ms') or 0)>40) or
                    (e=='collector_stage' and n['duration_ms']>40))
            if slow:evidence.append(n)
        windows.append(dict(unix_s=r['unix_s'], reason=r['reason'], evidence=evidence,
            packet_links=[n for n in links if r['unix_s']-.3<=n['unix_s']<=r['unix_s']+.1]))
    return dict(events=dict(events), metrics=metrics,
        trace_dropped_by_run={run:max(r.get('dropped',0) for r in records if r['run_id']==run)
                              for run in {r['run_id'] for r in records}},
        pose_timeout_windows=windows,
        notes=[
            'SDK gaps locate missing updates at the PC SDK; headset capture vs wireless transport needs headset-side logs.',
            'Small poll_gap with a large SDK update gap indicates the SDK timestamp did not advance while polled.',
            'Large poll_gap also permits reader scheduling or a blocking SDK call; it does not prove headset failure.',
            'Send-to-read includes transport, queues and subscriber scheduling, not pure network latency.',
            'GPU work can finish outside a timed CPU call; SDK-read-to-send is the broader sender duration.',
            'Loop duration includes native pacing sleeps. Pauses and mode switches can also create legitimate gaps.',
            'Correlations use monotonic clocks only with --same-host; both processes must run on the same host/boot.',
            'This is diagnostic evidence, not an automatic root-cause verdict.'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('paths',type=Path,nargs='+',help='JSONL files or directories recursively containing pose_timing.jsonl')
    p.add_argument('--same-host',action='store_true',help='Confirm both traces use the same host monotonic clock')
    p.add_argument('--output',type=Path,help='Write a JSON report (otherwise stdout)')
    args=p.parse_args()
    records=[]; skipped=0; files=set()
    for path in args.paths:
        if not path.exists():p.error(f'Not found: {path}')
        files.update(path.rglob('pose_timing.jsonl') if path.is_dir() else [path])
    for path in sorted(files):
        for line in path.read_text().splitlines():
            try:records.append(json.loads(line))
            except json.JSONDecodeError:skipped+=1  # A live writer may have a partial final line.
    if not records:p.error('No timing records found; enable --pose-trace on both launchers and reproduce')
    result=summarize(records,args.same_host)
    result.update(files=[str(p) for p in sorted(files)], incomplete_lines=skipped)
    output=json.dumps(result,indent=2,ensure_ascii=False)+'\n'
    if args.output:args.output.write_text(output)
    else:print(output,end='')


if __name__=='__main__':main()
