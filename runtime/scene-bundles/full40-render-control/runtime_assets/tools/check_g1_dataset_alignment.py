"""Audit saved video/state pairing without changing the source dataset."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def stats(values):
    a=np.asarray(values,float)
    return {name:float(np.percentile(a,q)) for name,q in [('min',0),('median',50),('p95',95),('p99',99),('max',100)]}


def runs(a):
    cuts=np.r_[0,np.flatnonzero(np.diff(a)!=0)+1,len(a)]
    return [(int(s),int(e)) for s,e in zip(cuts,cuts[1:])]


def main():
    import av
    import pyarrow.parquet as pq
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',type=Path);p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();root=args.dataset.resolve();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    info=json.loads((root/'meta/info.json').read_text());fps=float(info['fps'])
    episodes=[json.loads(s) for s in (root/'meta/episodes.jsonl').read_text().splitlines()]
    views=[key for key,spec in info['features'].items() if spec['dtype']=='video']
    reports=[]
    for ep in episodes:
        ei=ep['episode_index'];pqpath=root/info['data_path'].format(episode_chunk=ei//info['chunks_size'],episode_index=ei)
        d=pq.read_table(pqpath).to_pydict();n=len(d['timestamp'])
        scalar=lambda k:np.asarray(d[k],float).reshape(n,-1)[:,0]
        t=scalar('timestamp');idx=scalar('frame_index');state=scalar('observation.capture.state_receive_unix_s');cam=scalar('observation.capture.camera_capture_unix_s');wall=scalar('observation.capture.frame_unix_s');joints=np.asarray(d['observation.state'],float)
        signed=(state-cam)*1000
        nearest=np.searchsorted(state,cam);nearest=np.clip(nearest,0,n-1);prev=np.clip(nearest-1,0,n-1);nearest=np.where(abs(state[prev]-cam)<abs(state[nearest]-cam),prev,nearest)
        events=[]
        for start,end in runs(cam):
            if end-start<2:continue
            span=np.ptp(joints[start:end],axis=0)*180/np.pi;j=int(np.argmax(span))
            events.append(dict(start_frame=start,end_frame_exclusive=end,video_start_s=start/fps,video_end_s=end/fps,repeated_extra_frames=end-start-1,held_video_duration_s=(end-start)/fps,max_camera_age_ms=float(np.max((wall[start:end]-cam[start:end])*1000)),max_joint_span_deg=float(span[j]),max_joint_name=info['features']['observation.state']['names'][j],max_hand_joint_span_deg=float(np.max(span[np.r_[22:29,36:43]])),max_arm_joint_span_deg=float(np.max(span[np.r_[15:22,29:36]]))))
        view_delta=max(float(np.max(abs(scalar('observation.capture.'+key.rsplit('.',1)[-1]+'_capture_unix_s')-cam))) for key in views)
        rep=dict(episode_index=ei,frame_count=n,discarded=ei in info.get('discarded_episode_indices',[]),frame_index_contiguous=bool(np.array_equal(idx,np.arange(n))),timestamp_max_error_s=float(np.max(abs(t-np.arange(n)/fps))),state_minus_camera_receive_reference_ms=stats(signed),camera_age_at_row_ms=stats((wall-cam)*1000),state_age_at_row_ms=stats((wall-state)*1000),view_timestamp_max_difference_s=view_delta,unique_camera_samples=len(np.unique(cam)),repeated_extra_camera_rows=int(np.sum(np.diff(cam)==0)),camera_repeat_fraction=float(np.sum(np.diff(cam)==0)/n),camera_timestamp_backwards=int(np.sum(np.diff(cam)<0)),state_timestamp_backwards=int(np.sum(np.diff(state)<0)),state_timestamp_repeated=int(np.sum(np.diff(state)==0)),video_duration_s=n/fps,video_last_frame_s=(n-1)/fps,wall_span_s=float(wall[-1]-wall[0]),wall_minus_video_span_s=float(wall[-1]-wall[0]-(n-1)/fps),over100ms_rows=int(np.sum(signed>100)),over60ms_rows=int(np.sum(signed>60)),camera_holds=events,videos={})
        for key in views:
            path=root/info['video_path'].format(episode_chunk=ei//info['chunks_size'],episode_index=ei,video_key=key)
            pts=[]
            with av.open(str(path)) as container:
                stream=container.streams.video[0];rate=float(stream.average_rate);size=[stream.width,stream.height]
                for frame in container.decode(stream):pts.append(float(frame.pts*frame.time_base) if frame.pts is not None else float('nan'))
            arr=np.asarray(pts);valid=len(arr)==n and bool(np.isfinite(arr).all())
            rep['videos'][key]=dict(path=str(path),decoded_frames=len(pts),fps=rate,size=size,pts_monotonic=bool(np.all(np.diff(arr)>0)),max_pts_vs_row_error_s=float(np.max(abs(arr-t))) if valid else None,max_pts_vs_index_error_s=float(np.max(abs(arr-np.arange(n)/fps))) if valid else None)
        with (out/f'episode_{ei:06d}_frame_alignment.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['frame','video_s','camera_capture_unix_s','state_receive_unix_s','frame_write_unix_s','state_receive_minus_camera_ms','camera_age_ms','nearest_state_row_by_receive_time','state_row_shift_by_receive_time','repeat_camera'])
            for i in range(n):writer.writerow([i,i/fps,cam[i],state[i],wall[i],signed[i],(wall[i]-cam[i])*1000,int(nearest[i]),int(nearest[i])-i,int(i>0 and cam[i]==cam[i-1])])
        reports.append(rep);print(f'Episode {ei}: decoded all {len(views)} videos; {n} rows',flush=True)
    report=dict(dataset=str(root),fps=fps,method='Full video decode and saved capture/receive timestamp audit; receive time is not joint acquisition time.',source_dataset_modified=False,episodes=reports)
    (out/'alignment_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(out/'alignment_report.json')


if __name__=='__main__':main()
