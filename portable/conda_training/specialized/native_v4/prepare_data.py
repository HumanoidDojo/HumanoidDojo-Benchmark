"""Run the original suite converter on explicit official raw data, on CPU.

Original converter/common files remain byte-identical. Only BASE/SOURCE/JOB and
the explicitly recorded canonical metadata read path are rebound in memory.
No split, resampling, image conversion, weights or text embedding is introduced.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):digest.update(block)
    return digest.hexdigest()


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module)
    return module


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def canonical_path(job_key,base,raw):
    if job_key=='dex_job':return raw/'gripper/H05/30hz/meta/info.json'
    if job_key=='real_job':return base/'dataset_v4_clear/dex/gripper/H05/30hz/meta/info.json'
    return raw/'dex/gripper/30hz/meta/info.json'


def verify_reference(inputs,reference):
    mismatches=[name for name,value in inputs.items() if reference.get(name)!=value]
    if mismatches:
        raise ValueError('Raw inputs differ from the original pinned converter manifest: '+repr(mismatches[:10]))
    if not inputs:raise ValueError('Original converter did not record any raw inputs')
    return dict(checked_files=len(inputs),all_original_input_checksums_match=True)


def prepare(model,suite,variant,prefix,raw,canonical,output,compare=None):
    runner=load('native_converter_selection',HERE/'run.py')
    helper=load('native_converter_manifest',HERE/'materialize.py')
    helper.verified(HERE)
    job_key,group=runner.selection(model,suite,variant)
    prefix,python=runner.conda_python(prefix)
    raw=raw.resolve(strict=True);canonical=canonical.resolve(strict=True);output=output.resolve()
    if output.exists() or any(output.is_relative_to(p) or p.is_relative_to(output) for p in (HERE,raw)):
        raise ValueError('Use a new private output disjoint from raw data and recovered sources')
    if output.is_relative_to(canonical) or canonical.is_relative_to(output):raise ValueError('Output overlaps canonical metadata')
    info=json.loads(canonical.read_text())
    feature=info['features']['observation.state']
    if feature['shape']!=[46] or not isinstance(feature['names'],list) or len(feature['names'])!=46 or len(set(feature['names'][:43]))!=43:
        raise ValueError('Select the original gripper state46 canonical metadata, preserving its first43 joint names')
    canonical_job='real_groot_job' if job_key=='real_groot_job' else 'dex_job'
    canonical_key='dex/gripper/30hz/meta/info.json' if canonical_job=='real_groot_job' else 'gripper/H05/30hz/meta/info.json'
    canonical_reference=json.loads((HERE/'source'/canonical_job/'source/input_manifest.json').read_text())[canonical_key]
    if dict(bytes=canonical.stat().st_size,sha256=sha(canonical))!=canonical_reference:
        raise ValueError('Canonical joint-order metadata differs from the original version input manifest')
    output.mkdir(parents=True)
    source=output/'source';source.mkdir()
    original=HERE/'source'/job_key
    for name in ('common.py','prepare_data.py'):shutil.copyfile(original/name,source/name)
    common=load('common',source/'common.py')
    common.BASE=output/'project';common.JOB=output/'job'
    (common.JOB/'data').mkdir(parents=True)
    converter=load('original_native_suite_converter',source/'prepare_data.py')
    origins={name:str(sys.modules[name].__file__) for name in ('numpy','pyarrow')}
    if any(not Path(path).resolve().is_relative_to(prefix) for path in origins.values()):
        raise ValueError('Raw converter dependencies must come from the selected Conda prefix')
    converter.BASE=common.BASE;converter.JOB=common.JOB;converter.SOURCE=raw
    target=canonical_path(job_key,common.BASE,raw)
    native_read=converter.read
    def bound_read(path):
        return native_read(canonical if Path(path)==target else path)
    converter.read=bound_read
    specification=common.specification('BeijingXR1' if model=='XR1' else model,group)
    category=specification['category'];fps=specification['fps']
    write(output/'source-binding.json',dict(source_manifest_sha256=sha(HERE/'provenance.json'),
        original_files={name:sha(source/name) for name in ('common.py','prepare_data.py')},
        original_job=job_key,model=model,suite=suite,variant=variant,group=group,
        bindings=dict(BASE=str(common.BASE),JOB=str(common.JOB),SOURCE=str(raw)),
        canonical_read_binding=dict(original_path=str(target),bound_path=str(canonical),sha256=sha(canonical),
                                    original_version_manifest_matches=True,manifest_job=canonical_job,manifest_key=canonical_key),
        original_function_source_modified=False,numeric_processing_changed=False,converter='build(category,fps)',
        resampling=False,new_split=False,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        fastwam_text_cache_computed=False))
    result=converter.build(category,fps)
    view=common.JOB/'data'/(category+'_'+str(fps)+'hz')
    reference=json.loads((original/'source/input_manifest.json').read_text())
    checksum=verify_reference(converter.INPUTS,reference)
    for key,value in (('episodes',specification['episodes']),('state_dim',specification['state']),
                      ('action_dim',specification['action']),('fps',fps)):
        if result[key]!=value:raise ValueError('Original converted '+key+' contract differs')
    if not result['passed']:raise ValueError('Original converter did not pass')
    common.write(common.JOB/'source/input_manifest.json',converter.INPUTS)
    common.write(common.JOB/'validation/data_ready.json',dict(passed=True,source_root=str(raw),
        source_manifest_sha256=common.sha(common.JOB/'source/input_manifest.json'),input_files=len(converter.INPUTS),
        datasets=[result],checked_at=common.now(),selected_view_only=True))
    report=dict(passed=True,prepared_view=str(view),result=result,raw_checksum_verification=checksum,
        reference_manifest_sha256=sha(original/'source/input_manifest.json'),
        source_manifest_sha256=sha(HERE/'provenance.json'),source_binding_sha256=sha(output/'source-binding.json'),
        conda_prefix=str(prefix),python=str(python),gpu_used=False,training_started=False,
        module_origins=origins,
        resampling=False,new_split=False,fastwam_text_cache_computed=False,
        fastwam_text_cache_required_separately=model=='FastWAM')
    if compare:report['comparison']=compare_views(view,compare.resolve(strict=True))
    write(output/'prepared-receipt.json',report)
    print(json.dumps(dict(passed=True,prepared_view=str(view),episodes=result['episodes'],frames=result['frames'],
                          checked_raw_files=len(converter.INPUTS))),flush=True)
    return report


def compare_views(actual,reference):
    """Compare every prepared array and numeric/semantic metadata; paths differ."""
    import numpy as np
    import pyarrow.parquet as pq
    names=['meta/info.json','meta/stats.json','meta/modality.json','meta/tasks.jsonl',
           'meta/episodes.jsonl','meta/episodes_stats.jsonl']
    if (actual/'meta/tactile_contract.json').exists():names.append('meta/tactile_contract.json')
    metadata={name:(actual/name).read_bytes()==(reference/name).read_bytes() for name in names}
    files_a={p.relative_to(actual).as_posix():p for p in (actual/'arrays').rglob('*') if p.is_file()}
    files_b={p.relative_to(reference).as_posix():p for p in (reference/'arrays').rglob('*') if p.is_file()}
    if files_a.keys()!=files_b.keys():raise ValueError('Prepared array inventory differs')
    different=[]
    for name,path in files_a.items():
        if sha(path)!=sha(files_b[name]):different.append(name)
    episodes_a=json.loads((actual/'episodes.json').read_text());episodes_b=json.loads((reference/'episodes.json').read_text())
    keys=('episode_index','length','tasks','task_index','source_episode','start','end')
    semantics=[{k:r[k] for k in keys} for r in episodes_a]==[{k:r[k] for k in keys} for r in episodes_b]
    parquet=list((actual/'data').rglob('*.parquet'));parquet_different=[]
    for path in parquet:
        other=reference/path.relative_to(actual)
        if not pq.read_table(path).equals(pq.read_table(other),check_metadata=True):parquet_different.append(path.name)
    video_equal=all(Path(a['source_video']).resolve()==Path(b['source_video']).resolve() for a,b in zip(episodes_a,episodes_b)) and len(episodes_a)==len(episodes_b)
    passed=all(metadata.values()) and not different and semantics and not parquet_different and video_equal
    report=dict(passed=passed,reference=str(reference),metadata_byte_equal=metadata,
        array_files=len(files_a),different_array_files=different,episode_semantics_exact=semantics,
        parquet_files=len(parquet),different_parquet_files=parquet_different,
        source_videos_identical=video_equal,prepared_at_and_private_paths_excluded=True,
        model_constructed=False,neural_forward=False)
    if not passed:raise ValueError('Converted view differs from original: '+repr(report))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',choices=['GR00T','FastWAM','pi05','XiaomiXR1','XR1'])
    p.add_argument('--suite',type=str.lower,choices=['dex','tac','real'],required=True)
    p.add_argument('--variant',choices=['fivefinger','gripper'],default='fivefinger')
    for name in ('env-prefix','raw-data','canonical-info','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--compare-prepared',type=Path)
    p.add_argument('--in-conda',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if not a.in_conda:
        prefix=a.env_prefix.resolve(strict=True)
        if not (prefix/'conda-meta').is_dir():raise ValueError('Select a model-specific Conda prefix')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1')
        for key in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV'):env.pop(key,None)
        subprocess.run([str(prefix/'bin/python'),'-I','-B',str(Path(__file__).resolve()),*sys.argv[1:],'--in-conda'],env=env,check=True)
    else:
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('Raw conversion must run on CPU')
        prepare(a.model,a.suite,a.variant,a.env_prefix,a.raw_data,a.canonical_info,a.output,a.compare_prepared)


if __name__=='__main__':main()
