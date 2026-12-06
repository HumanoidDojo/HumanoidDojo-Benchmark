"""Check fresh-session naming without touching any existing user dataset.

Use SONIC's data-collection Python with --native to exercise real LeRobot files.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from g1_sonic_data_exporter import ROOT, create_session_exporter


def naming_checks():
    def create(save_root, **kwargs):
        save_root.mkdir()
        (save_root/'sentinel').write_bytes(b'keep original')
        return SimpleNamespace(root=save_root)
    native=SimpleNamespace(Gr00tDataExporter=SimpleNamespace(create=create))
    with tempfile.TemporaryDirectory(prefix='g1-dataset-names-') as temp:
        requested=Path(temp)/'dex3_three_views_004'
        first=create_session_exporter(native,requested)
        # Include an occupied numbered path and a dangling symlink.
        requested.with_name(requested.name+'_001').mkdir()
        requested.with_name(requested.name+'_002').symlink_to(Path(temp)/'missing')
        with ThreadPoolExecutor(max_workers=4) as pool:
            sessions=list(pool.map(lambda _:create_session_exporter(native,requested),range(4)))
        names={s.root.name for s in sessions}
        assert names=={requested.name+f'_{i:03d}' for i in range(3,7)},names
        assert (first.root/'sentinel').read_bytes()==b'keep original'
        try:create_session_exporter(native,requested,existing='error')
        except FileExistsError:pass
        else:raise AssertionError('Strict mode reopened an existing dataset')
    return {'concurrent_names_unique':True,'existing_data_preserved':True,
            'occupied_and_symlink_names_skipped':True,'strict_mode_rejects':True}


def native_checks(output):
    sys.path.insert(0,str(ROOT))
    import gear_sonic.scripts.run_data_exporter as native
    import pyarrow.parquet as pq
    output.mkdir(parents=True,exist_ok=False)
    requested=output/'session'
    modality={'state':{'joint':{'start':0,'end':1,'original_key':'observation.state'}},
              'action':{},'video':{},'annotation':{}}
    features={'observation.state':{'dtype':'float64','shape':(1,),'names':None}}
    def fingerprints(directory):
        return {str(p.relative_to(directory)):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in directory.rglob('*') if p.is_file()}
    first=create_session_exporter(native,requested,fps=50,features=features,
                                  modality_config=modality,task='dataset naming regression')
    first.add_frame({'observation.state':np.array([.25])})
    first.save_episode();first.stop_video_writers()
    before=fingerprints(requested)
    changed={**features,'observation.extra':{'dtype':'float64','shape':(1,),'names':None}}
    second=create_session_exporter(native,requested,fps=50,features=changed,
                                   modality_config=modality,task='new schema in separate session')
    assert second.root==output/'session_001'
    assert second.meta.total_episodes==0
    second.add_frame({'observation.state':np.array([.5]),'observation.extra':np.array([1.])})
    second.save_episode();second.stop_video_writers()
    assert fingerprints(requested)==before
    for dataset in (first,second):
        table=pq.read_table(next(dataset.root.glob('data/**/*.parquet')))
        assert len(table)==1
        assert dataset.meta.total_episodes==1
    assert 'observation.extra' not in first.features and 'observation.extra' in second.features
    return {'real_lerobot_sessions':[str(first.root),str(second.root)],
            'old_files_byte_identical':True,'schemas_separate':True,'parquet_readback':True}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native',action='store_true')
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    if args.native and args.output_dir is None:parser.error('--native requires --output-dir')
    report=naming_checks()
    if args.native:report.update(native_checks(args.output_dir))
    report['status']='passed'
    if args.output_dir:(args.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
