"""Own XR1/Psi0 point66 checkpoints; explicitly added gripper support."""
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from trained_policy import module,sha,REPO
PACKAGE=REPO/'portable/conda_training/specialized/gripper_point'


def admit(checkpoint,model,step):
    helper=module('_own_point_native_admission',PACKAGE/'inference.py')
    checkpoint,profile,cfg,run,names=helper.admit(checkpoint)
    if profile['model']!=model or type(step) is not int or profile['actual_completed_updates']!=step:
        raise ValueError('Actual own point model/step differs')
    completed=json.loads((run/'checkpoint-manifest.json').read_text())
    if Path(completed['checkpoint']).resolve()!=checkpoint or completed['actual_completed_updates']!=step:
        raise ValueError('Successful completed point training checkpoint is required')
    launch=json.loads((run/'launch.json').read_text())
    prompts=json.loads((checkpoint/'training-prompts.json').read_text())['tasks']
    if set(prompts)!={'H05','I01','O03','R06'} or any(row['public_task']!=key for key,row in prompts.items()):
        raise ValueError('Four own saved point task bindings are required')
    paths=[checkpoint/'pretrained_model/model.safetensors'] if model=='XR1' else [checkpoint/'model.safetensors']
    paths+=[checkpoint/name for name in profile['inference_assets']]
    paths.append(checkpoint/'native-profile.json')
    files=[dict(path=str(path.relative_to(checkpoint)),bytes=path.stat().st_size,sha256=sha(path)) for path in paths]
    return dict(schema='humanoiddojo-own-point66-admission-v1',model=model,actual_training_step=step,
        checkpoint=str(checkpoint),training_run=str(run),resources=launch['resources'],state_names=names,
        task_bindings=prompts,files=files,helper_sha256=sha(PACKAGE/'inference.py'),
        added_support=True,original_complete_gripper_baseline=False,strict_model_reload_performed=False,gpu_used=False)


def validate_external(row,model,step):
    if (row.get('schema'),row.get('model'),row.get('actual_training_step'),row.get('helper_sha256'))!=('humanoiddojo-own-point66-admission-v1',model,step,sha(PACKAGE/'inference.py')):
        raise ValueError('Own point checkpoint receipt differs')
    if not row.get('files') or not row.get('task_bindings'):raise ValueError('Own point files and prompt metadata required')
    return row


class NativePolicy:
    def __init__(self,admission,task):
        self.helper=module('_own_point_native_loader',PACKAGE/'inference.py')
        self.policy=self.helper.load_native(admission['checkpoint'],admission['resources'])
        self.prompt=admission['task_bindings'][task]['prompt'];self.tactile=True
        self.torch=__import__('torch')
        converter=module('_own_point_physical_name_mapping',HERE/'gripper/policy_worker.py')
        self.indices=converter.state_indices(admission['state_names'][:43])
        self.metadata=dict(strict_reload=self.policy['receipt'],actual_training_step=admission['actual_training_step'],added_support=True,own_saved_prompt=self.prompt)

    def infer(self,rgb,state,tactile,*,presence=None,seed=None):
        return self.helper.predict_raw(self.policy,state=state[self.indices],rgb=rgb,tactile=tactile,presence=presence,prompt=self.prompt)
