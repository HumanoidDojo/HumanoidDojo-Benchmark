"""CPU boundary checks; numeric fixtures are never VLA acceptance evidence."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'runtime/suites/gripper'


class GripperSuiteTests(unittest.TestCase):
    def test_native_gr00t_saved_contract_keeps46_78_and66_tactile(self):
        import importlib.util
        definition=importlib.util.spec_from_file_location('_gripper_groot_contract_test',ROOT/'runtime/suites/dex_tac/native_groot.py')
        saved=importlib.util.module_from_spec(definition);definition.loader.exec_module(saved)
        states=dict(left_leg=(0,6),right_leg=(6,12),waist=(12,15),left_arm=(15,22),right_arm=(22,29),left_hand=(29,36),right_hand=(36,43),projected_gravity=(43,46))
        actions=dict(motion_token=(0,64),left_hand_joints=(64,71),right_hand_joints=(71,78))
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);spec=dict(model='GR00T',state=46,action=78,horizon=64,fps=50,category='gripper',tactile=True,shape=[2,1,3,11])
            modality={kind:{key:dict(start=a,end=b) for key,(a,b) in table.items()} for kind,table in [('state',states),('action',actions)]}
            mc=dict(state=dict(modality_keys=list(states),delta_indices=[0]),action=dict(modality_keys=list(actions),delta_indices=list(range(64)),action_configs=[dict(rep='ABSOLUTE',type='NON_EEF',format='DEFAULT')]*3),video=dict(modality_keys=['ego_view'],delta_indices=[0]))
            processor=dict(max_state_dim=132,max_action_dim=132,max_action_horizon=64,use_percentiles=True,modality_configs=dict(new_embodiment=mc))
            stats={kind:{key:dict(q01=[0.]*(b-a),q99=[1.]*(b-a)) for key,(a,b) in table.items()} for kind,table in [('state',states),('action',actions)]}
            for name,value in [('adapter_config.json',spec),('config.json',dict(action_horizon=64,max_state_dim=132,max_action_dim=132,num_inference_timesteps=4)),('processor_config.json',dict(processor_kwargs=processor)),('statistics.json',dict(new_embodiment=stats))]:(root/name).write_text(json.dumps(value))
            actual,receipt=saved.saved_contract(root,40000,'tac',modality,variant='gripper')
            self.assertEqual((actual['state'],actual['action'],actual['shape']),(46,78,[2,1,3,11]));self.assertEqual(receipt['flow_steps'],4)
            with self.assertRaises(ValueError):saved.saved_contract(root,40000,'dex',modality,variant='gripper')
            with self.assertRaises(ValueError):saved.saved_contract(root,40000,'tac',modality)
            modality['action']['right_hand_joints']['end']=104
            with self.assertRaisesRegex(ValueError,'slice'):saved.saved_contract(root,40000,'tac',modality,variant='gripper')
        definition=importlib.util.spec_from_file_location('_gripper_groot_admission_test',FOLDER/'native_gr00t.py')
        native=importlib.util.module_from_spec(definition);definition.loader.exec_module(native)
        empty=dict(schema='humanoiddojo-gr00t-exported-v4-gripper-admission-v1',profile='GR00T-exported-v4-gripper-tac',actual_training_step=40000,
            source_manifest_sha256=native.sha(native.PACKAGE/'provenance.json'),header_tensor_count=1049,
            ml_packages_imported=False,gpu_used=False,spec=spec,files=[],shards=[],source_files=[])
        with self.assertRaisesRegex(ValueError,'empty evidence'):native.validate_external_admission(empty,40000)
        tasks=json.loads((ROOT/'runtime/scene-bundles/full40-render-control/tasks.json').read_text())['tasks']
        prompts=[next(row['runtime_prompt'] for row in tasks if row['task_id']==key) for key in ('I01','H05','O03','R06')]
        self.assertEqual(native.check_prompts([prompts[1],prompts[0],prompts[2],prompts[3]]),dict(I01=1,H05=0,O03=2,R06=3))
        with self.assertRaisesRegex(ValueError,'four-task prompts'):native.check_prompts([prompts[0]]*4)

    def test_original_names_none_uses_only_the_pinned_metadata_binding(self):
        try:import numpy
        except ImportError:self.skipTest('numpy required')
        script='''import sys,json,tempfile
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from policy_worker import saved_state_names,state_indices
fixtures=Path(sys.argv[2])
with tempfile.TemporaryDirectory() as d:
 root=Path(d);meta=root/'model/input_meta';meta.mkdir(parents=True)
 (meta/'info.json').write_bytes((fixtures/'50hz-info.json').read_bytes());(meta/'modality.json').write_bytes((fixtures/'modality.json').read_bytes())
 assert json.loads((meta/'info.json').read_text())['features']['observation.state']['names'] is None
 names,receipt=saved_state_names('pi05-gripper-tac',root,50)
 assert state_indices(names[:43]).tolist()[29:36]==[32,33,34,35,29,30,31]
 assert receipt['action_name_metadata_not_reinterpreted'] is True
 original=(meta/'info.json').read_bytes();(meta/'info.json').write_bytes(original+b' ')
 try:saved_state_names('pi05-gripper-tac',root,50)
 except ValueError:pass
 else:raise AssertionError('unknown names=None metadata guessed from dimensions')
 explicit=json.loads(original);explicit['features']['observation.state']['names']=names[:-3]+['accel_x','accel_y','accel_z']
 (meta/'info.json').write_text(json.dumps(explicit))
 try:saved_state_names('pi05-gripper-tac',root,50)
 except ValueError as error:assert 'gravity_x/y/z' in str(error)
 else:raise AssertionError('unknown non-gravity channels passed the state46 contract')
print('pinned missing-names binding passed; unknown bytes rejected')
'''
        result=subprocess.check_output([sys.executable,'-I','-B','-c',script,str(FOLDER),str(ROOT/'tests/fixtures/gripper_input_info')],text=True)
        self.assertIn('unknown bytes rejected',result)

    def test_profile_timebase_and_actual40k_requirement(self):
        script='''import sys,json,tempfile
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from policy_worker import spec_for,validate_original_actual_step
rows=[spec_for(p,t) for p in ['pi05-gripper-fourtask-shim','FastWAM-gripper-fourtask-shim','XiaomiXR1-gripper-fourtask-shim'] for t in ['I01','H05','O03','R06']]
for p in ['pi05-gripper-fourtask-shim','FastWAM-gripper-fourtask-shim','XiaomiXR1-gripper-fourtask-shim']:
 try:spec_for(p,'R06',2)
 except ValueError:pass
 else:raise AssertionError('short checkpoint relabeled')
try:spec_for('XR1-wuji','R06')
except ValueError:pass
else:raise AssertionError('cross-hand fallback')
with tempfile.TemporaryDirectory() as d:
 root=Path(d);(root/'model/final_model').mkdir(parents=True)
 (root/'model/final_model/integrity.json').write_text('{"step":2}')
 (root/'model/result.json').write_text('{"step":2,"passed":true}')
 try:validate_original_actual_step(spec_for('XiaomiXR1-gripper-fourtask-shim','R06'),root)
 except ValueError:pass
 else:raise AssertionError('Xiaomi scheduler target mistaken for actual saved40000 step')
assert not any(n.split('.')[0] in ('torch','jax','transformers') for n in sys.modules)
print(json.dumps(rows))
'''
        rows=json.loads(subprocess.check_output([sys.executable,'-I','-B','-c',script,str(FOLDER)],text=True))
        self.assertEqual(len(rows),12)
        self.assertEqual([(row['horizon'],row['policy_hz']) for row in rows[::4]],[(16,50),(32,50),(30,30)])

    def test_explicit_complete_saved_hand_name_reordering(self):
        script='''import sys,json
sys.path.insert(0,sys.argv[1])
from policy_worker import state_indices
body=[s+'_'+p+'_joint' for s in ('left','right') for p in ('hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll')]
body+=['waist_yaw_joint','waist_roll_joint','waist_pitch_joint']
body += [s+'_'+p+'_joint' for s in ('left','right') for p in ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')]
names=body+[s+'_hand_'+p+'_joint' for s in ('left','right') for p in ('index_0','index_1','middle_0','middle_1','thumb_0','thumb_1','thumb_2')]
actual=state_indices(names).tolist()
assert actual==list(range(29))+[32,33,34,35,29,30,31,39,40,41,42,36,37,38,43,44,45]
names[-1]=names[-2]
try:state_indices(names)
except ValueError:pass
else:raise AssertionError('duplicate/missing hand channel')
print(json.dumps(actual))
'''
        try:import numpy
        except ImportError:self.skipTest('numpy required')
        values=json.loads(subprocess.check_output([sys.executable,'-I','-B','-c',script,str(FOLDER)],text=True))
        self.assertEqual(len(values),46)

    def test_empty_physical_archive_is_rejected(self):
        try:import mujoco
        except ImportError:self.skipTest('mujoco required')
        with tempfile.TemporaryDirectory(prefix='dojo-gripper-empty-') as directory:
            root=Path(directory);(root/'trajectory').mkdir()
            manifest=dict(binding_protocol='native-public-gripper-stage-v1',complete=True,case={},control_substeps=10,physics_timestep_s=.002,scored_physics_frames=0,physics_frames=0,integrated_physics_steps=0,preparation_physics_steps=0)
            path=root/'trajectory/manifest.json';path.write_text(json.dumps(manifest))
            (root/'rollout.json').write_text(json.dumps(dict(error=None,case={},trajectory_manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest())))
            (root/'plan.json').write_text('{}')
            result=subprocess.run([sys.executable,'-I','-B',str(FOLDER/'score_rollout.py'),'--archive',str(root),'--output',str(root/'score'),'--native-library',str(root/'missing.so')],capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('Missing or inconsistent physical step counts',result.stderr)


if __name__=='__main__':unittest.main()
