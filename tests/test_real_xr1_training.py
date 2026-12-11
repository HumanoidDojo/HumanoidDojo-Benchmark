"""Added Real XR1 state contract, native statistics and startup-only binding."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import ModuleType, SimpleNamespace
import unittest

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'portable/conda_training/specialized/real_xr1'


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def train(config):
    set_seed(42)
    optimizer=('adamw',config['learning_rate'])
    return optimizer


class AddedRealXR1Tests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('safetensors'),'Requires CPU torch and safetensors')
    def test_actual_weight_audit_rejects_modified_pretrained_values_and_random_extension(self):
        import torch
        from safetensors.torch import save_file
        verifier=load('added_real_xr1_actual_weight_audit',ROOT/'portable/conda_training/tests/verify_real_xr1_neural.py')
        model=torch.nn.Module();model.stage2_model=torch.nn.Module();model.stage2_model.state_proj=torch.nn.Linear(3,2,bias=False)
        value=torch.arange(4,dtype=torch.float32).reshape(2,2)
        with torch.no_grad():model.stage2_model.state_proj.weight.copy_(torch.cat([value,torch.zeros(2,1)],dim=1))
        original=SimpleNamespace(PROJECTIONS={'stage2_model.state_proj.weight'},weight_header=lambda path:{'stage2_model.state_proj.weight':{'shape':[2,2]}})
        with tempfile.TemporaryDirectory() as tmp:
            weights=Path(tmp);save_file({'stage2_model.state_proj.weight':value},weights/'model.safetensors')
            result=verifier.audit_loaded_weights(model,original,weights)
            self.assertTrue(result['all_loaded_regions_exact']);self.assertTrue(result['expanded'][0]['new_region_exact_zero'])
            with torch.no_grad():model.stage2_model.state_proj.weight[0,2]=0.01
            with self.assertRaisesRegex(ValueError,'not original zero expansion'):verifier.audit_loaded_weights(model,original,weights)
            with torch.no_grad():
                model.stage2_model.state_proj.weight[0,2]=0
                model.stage2_model.state_proj.weight[0,0]=0.1
            with self.assertRaisesRegex(ValueError,'original region differs'):verifier.audit_loaded_weights(model,original,weights)

    @unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('pyarrow'),'Requires CPU torch and pyarrow')
    def test_state_mapping_matches_original_real_packer_and_rejects_unknown_joint_order(self):
        import numpy as np
        data=load('added_real_xr1_reader_test',HERE/'h01_data.py')
        source=np.arange(46,dtype=np.float32)
        info={'features':{'observation.state':{'shape':[46],'names':list(data.INPUT_NAMES)}}}
        mapped=source[data.state_indices(info)]
        # Execute only the original pure array packing functions and constants.
        path=ROOT/'benchmark/sources/models/Psi0/scripts/data/raw_sonic_to_psi_lerobot.py'
        tree=ast.parse(path.read_text());names={'QPOS_SLICES','HAND_SLICES','SOURCE_TO_ACTUATED_HAND7'}
        body=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in ('take_slices','source_full_hand14','pack_psi_state')
            or isinstance(node,ast.Assign) and any(isinstance(target,ast.Name) and target.id in names for target in node.targets)]
        namespace={'np':np};exec(compile(ast.Module(body=body,type_ignores=[]),str(path),'exec'),namespace)
        collection=np.concatenate([source[:22],source[29:36],source[22:29],source[36:43]])
        np.testing.assert_array_equal(mapped,namespace['pack_psi_state'](collection))
        self.assertEqual(mapped.shape,(43,));self.assertFalse(np.isin([43,44,45],mapped).any())
        info['features']['observation.state']['names'][-1]='unknown_joint'
        with self.assertRaisesRegex(ValueError,'documented native state46'):data.state_indices(info)

    @unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('pyarrow'),'Requires CPU torch and pyarrow')
    def test_native_population_statistics_chunk_padding_and_full_action78_are_inherited(self):
        import numpy as np
        import pyarrow as pa
        import pyarrow.parquet as pq
        import torch
        data=load('added_real_xr1_reader_stats',HERE/'h01_data.py')
        before=hashlib.sha256((ROOT/'benchmark/sources/models/XR-1/h01_data.py').read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'meta').mkdir();(root/'data').mkdir();(root/'videos').mkdir()
            info=dict(fps=30,codebase_version='v2.1',total_episodes=50,total_frames=100,chunks_size=1000,
                data_path='data/{episode_index:06d}.parquet',video_path='videos/{episode_index:06d}.mp4',features={
                    'observation.state':dict(shape=[46],names=list(data.INPUT_NAMES)),
                    'action':dict(shape=[78]),'observation.images.ego_view':dict(dtype='video',shape=[480,640,3])})
            (root/'meta/info.json').write_text(json.dumps(info))
            (root/'meta/tasks.jsonl').write_text(json.dumps(dict(task_index=19,task='original task text'))+'\n')
            episodes=[];expected_state=[];expected_action=[]
            for ep in range(50):
                state=np.arange(92,dtype=np.float32).reshape(2,46)+ep
                action=np.arange(156,dtype=np.float32).reshape(2,78)+ep*3
                table=pa.table({'observation.state':pa.array(state.tolist(),type=pa.list_(pa.float32())),
                    'action':pa.array(action.tolist(),type=pa.list_(pa.float32())),
                    'frame_index':[0,1],'task_index':[19,19],'timestamp':pa.array([0,1/30],type=pa.float32())})
                pq.write_table(table,root/f'data/{ep:06d}.parquet');(root/f'videos/{ep:06d}.mp4').write_bytes(b'nonempty-not-decoded-in-this-test')
                episodes.append(dict(episode_index=ep,length=2));expected_state.append(state[:,data.state_indices(info)]);expected_action.append(action)
            (root/'meta/episodes.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in episodes))
            ds=data.H01Dataset(root,horizon=30)
            for key,values in (('state',expected_state),('action',expected_action)):
                original=torch.from_numpy(np.concatenate(values)).double()
                self.assertTrue(torch.equal(ds.stats[key]['mean'],original.mean(0).float()))
                self.assertTrue(torch.equal(ds.stats[key]['std'],original.std(0,correction=0).clamp_min(1e-6).float()))
            np.testing.assert_array_equal(ds.episodes[-1]['action'].numpy(),expected_action[-1])
            _,_,state,action,pad=ds.normalized_vectors(99)
            self.assertEqual(tuple(state.shape),(43,));self.assertEqual(tuple(action.shape),(30,78))
            self.assertFalse(pad[0]);self.assertTrue(pad[1:].all());self.assertTrue(torch.equal(action[0],action[-1]))
            self.assertEqual(ds.episodes[0]['tasks'],['original task text']*2)
            self.assertIs(data.H01Dataset.normalized_vectors,data.base.H01Dataset.normalized_vectors)
            self.assertIs(data.H01Dataset.__getitem__,data.base.H01Dataset.__getitem__)
        self.assertEqual(before,hashlib.sha256((ROOT/'benchmark/sources/models/XR-1/h01_data.py').read_bytes()).hexdigest())

    def test_new_recipe_changes_only_explicit_startup_seed_in_original_train_function(self):
        worker=load('added_real_xr1_worker_seed',HERE/'worker.py')
        module=ModuleType('fake_frozen_train');seen=[]
        module.train=train;module.__file__=__file__;module.set_seed=seen.append
        report=worker.seed_bound_train(module)
        self.assertEqual(module.train(dict(seed=292285,learning_rate=1e-4)),('adamw',1e-4))
        self.assertEqual(seen,[292285]);self.assertEqual(report['changes'],1)
        self.assertFalse(report['loss_optimizer_scheduler_checkpoint_bodies_changed'])

    def test_added_real_recipe_rejects_shortcuts_without_claiming_original_baseline(self):
        runner=load('added_real_xr1_run_test',HERE/'run.py')
        args=SimpleNamespace(model='XR1',suite='Real',steps=2,resume=None,task=None,config=None,tactile=None)
        with self.assertRaisesRegex(ValueError,'fresh40000'):runner.launch(args)


if __name__=='__main__':unittest.main()
