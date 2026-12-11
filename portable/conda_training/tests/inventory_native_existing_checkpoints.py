"""Read-only actual artifact/step/source/shape inventory; no ML imports or GPUs."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def small_json(path):return json.loads(path.read_text()) if path.is_file() else None


def describe(model,group,weight,pins):
    row=dict(model=model,group=group,weight=str(weight) if weight else None,
        weight_exists=bool(weight and weight.exists()),existing_checkpoint_not_fresh_training=True,
        neural_forward_validated_by_this_inventory=False,payload_sha256_recomputed=False)
    if not row['weight_exists']:
        row['status']='missing_actual_payload';return row
    root=weight
    for _ in range(6):
        if (root/'EXPORT_MANIFEST.json').is_file() or (root/'result.json').is_file():break
        root=root.parent
    manifest=small_json(root/'EXPORT_MANIFEST.json')
    if not manifest:
        row.update(status='payload_present_without_completion_receipt_requires_admission',source_family=None)
        result=small_json(root/'result.json');launch=small_json(root/'launch_config.json');copy=small_json(root/'fastwam_real_copy_receipt.json')
        if result:
            row.update(run=str(root),result_passed=result.get('passed'),result_step=result.get('step'),result_sha256=sha(root/'result.json'))
        if launch and 'specification' in launch:
            row['specification']={key:launch['specification'].get(key) for key in ('model','group','state','action','horizon','fps','shape','tactile','episodes','view','architecture')}
        if copy:
            row['copy_receipt']=dict(path=str(root/'fastwam_real_copy_receipt.json'),sha256=sha(root/'fastwam_real_copy_receipt.json'),
                optimizer_step=copy.get('optimizer_step'),state=copy.get('state'),bytes=copy.get('bytes'),sha256_equal=copy.get('sha256_equal'),destination_sha256=copy.get('destination_sha256'))
            row['status']='existing_result_and_independent_copy_receipt_not_yet_neural_verified'
        for name in ('completion_validation.json','run_status.json','launch_plan.json'):
            found=small_json(root/name)
            if found:row[name]=found
        return row
    result=small_json(root/'result.json');receipt=small_json(root/'EXPORT_COMPLETE.json');spec=manifest['specification']
    row.update(status='existing_export_not_yet_neural_verified',run=str(root),step=manifest['step'],
        result_passed=bool(result and result.get('passed')),result_step=result.get('step') if result else None,
        original_export_receipt_verified_sha256=bool(receipt and receipt.get('verified_sha256')),
        specification={key:spec.get(key) for key in ('model','group','state','action','horizon','fps','shape','tactile','episodes','view','architecture')},
        export_manifest_sha256=sha(root/'EXPORT_MANIFEST.json'),result_sha256=sha(root/'result.json') if result else None,
        file_count=len(manifest['files']),optimizer_state_exported=manifest.get('optimizer_state_exported'))
    missing=[];sizes=[];sources=[]
    job='real_job' if group=='real_robot' else 'dex_job'
    for name,expected in manifest['files'].items():
        path=root/name
        if not path.is_file():missing.append(name);continue
        if path.stat().st_size!=expected['bytes']:sizes.append(name)
        if name.startswith('runtime_contract/') and path.suffix=='.py':
            key='source/'+job+'/'+name.removeprefix('runtime_contract/')
            actual=sha(path)
            sources.append(dict(path=name,sha256=actual,export_manifest_identity_matches=actual==expected['sha256'],
                restored_pin_present=key in pins,restored_source_byte_exact=actual==pins.get(key)))
    row.update(missing_export_files=missing,wrong_size_export_files=sizes,runtime_sources=sources,
        source_exact_count=sum(item['restored_source_byte_exact'] for item in sources),source_checked_count=len(sources))
    # Safetensors metadata needs only a short header, never weight payloads.
    if model=='GR00T':
        index=small_json(weight/'model.safetensors.index.json');weight_map=index['weight_map'] if index else None;headers={}
        files=sorted(set(weight_map.values())) if weight_map else ['model.safetensors']
        for filename in files:
            path=weight/filename
            with path.open('rb') as stream:
                count=struct.unpack('<Q',stream.read(8))[0];values=json.loads(stream.read(count))
            values.pop('__metadata__',None);headers.update(values)
        row['tensor_headers']=dict(tensor_count=len(headers),dtype_counts=dict(Counter(x['dtype'] for x in headers.values())),
            encoder_keys=sum('tactile_encoder.' in key for key in headers),fusion_keys=sum('tactile_fusion.' in key for key in headers),
            complete_index_keys_match=set(headers)==set(weight_map) if weight_map else True)
    if model=='XiaomiXR1':
        for name in ('model_config.json','integrity.json'):
            content=small_json(weight.parent/name)
            if content:row[name]=content
    return row


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,required=True);p.add_argument('--native-provenance',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    pins={row['path']:row['sha256'] for row in json.loads(a.native_provenance.read_text())['files']}
    text=(a.project/'jobs/dex_bench2dex_v4_16runs_20261205/weight_exports_20261205/weights_20.md').read_text()
    models={'FastWAM':'FastWAM','小米 XR-1':'XiaomiXR1','pi0.5':'pi05','GR00T':'GR00T'}
    groups={'夹爪·有触觉':'gripper_tactile','五指·有触觉':'fivefinger_tactile','五指·无触觉':'fivefinger_no_tactile','真机·无触觉':'real_robot'}
    paths={}
    for line in text.splitlines():
        if not line.startswith('| ') or '`/' not in line:continue
        fields=[x.strip() for x in line.split('|')[1:-1]]
        if fields[0] in models and fields[1] in groups:paths[models[fields[0]],groups[fields[1]]]=Path(re.search(r'`([^`]+)`',line).group(1))
    cases=[]
    for model in models.values():
        for group in groups.values():cases.append(describe(model,group,paths.get((model,group)),pins))
    old=a.project/'alt/GR00T-N1.7-3B/realrobot_v3_20261202/real_robot/train40k_batch128_8gpu_q-4a8847a80aa64fc6-a1_di-20261104190854-nzbn5/final_model'
    if old.exists():
        row=next(row for row in cases if row['model']=='GR00T' and row['group']=='real_robot')
        row['older_source_candidate']=dict(path=str(old),exists=True,source_family='realrobot_v3_20261202',
            automatically_admitted_as_native_v4=False,completion_validation=small_json(old.parent/'completion_validation.json'))
    report=dict(schema='humanoiddojo-existing-native-sixteen-artifact-inventory-v1',cases=cases,
        actual_payloads_present=sum(row['weight_exists'] for row in cases),expected_cases=16,
        no_missing_payload_is_claimed_loaded=True,gpu_used=False,training_started=False,
        full_payload_checksums_recomputed=False,source_code_or_data_modified=False)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(report=str(a.output),present=report['actual_payloads_present'],cases=16)))
