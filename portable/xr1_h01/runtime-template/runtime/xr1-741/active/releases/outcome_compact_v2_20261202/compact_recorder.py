"""Record retained native states and executed controls, with shared scene files."""
from pathlib import Path
import os
from sampled_archive import SampledRecorder
from fullspeed import file_sha,write

BASE=Path('@WORKSPACE@/runtime/xr1-741/active')


class CompactRecorder(SampledRecorder):
    def __init__(self,env,path,**kwargs):
        super().__init__(env,path,**kwargs)
        model=self.path/'model.mjb';checksum=self.manifest['model_sha256']
        task=kwargs['identity']['task'];public=Path(kwargs['task_spec']['model'])
        if public.is_file() and file_sha(public)==checksum:
            shared=public.resolve()
        else:
            shared=BASE/'assets/replay_models'/(checksum+'.mjb');shared.parent.mkdir(parents=True,exist_ok=True)
            try:os.link(model,shared)
            except FileExistsError:
                if file_sha(shared)!=checksum:raise ValueError('Shared scene checksum collision')
            os.chmod(shared,0o444)
        temporary=model.with_name(model.name+'.shared-link')
        temporary.symlink_to(shared);temporary.replace(model)
        self.omitted_inference_records=0
        self.manifest.update(record_images='none',inference_records_retained=False,
            replay_requires_policy=False,model_reference=dict(task=task,sha256=checksum,path=str(shared),shared=True),
            storage_compaction=dict(policy_inputs_outputs_retained=False,duplicate_model_retained=False,
                                    physical_snapshot_bytes_modified=False,omitted_diagnostic_fields=[]),
            precision='all saved native bytes retained; 12 fps states plus anchors; full executed controls')
        write(self.path/'manifest.json',self.manifest)

    def inference(self,*args,**kwargs):
        self.omitted_inference_records+=1

    def close(self,**kwargs):
        self.manifest['omitted_inference_records']=self.omitted_inference_records
        super().close(**kwargs)
