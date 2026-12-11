import ast
import importlib.util
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value

class CompleteEpisodeSmoke(unittest.TestCase):
    def test_selection_covers_four_tasks_and_retains_original_episode_order(self):
        helper=module('smoke_data_selection',ROOT/'portable/conda_training/smoke_data.py')
        episodes=[dict(episode_index=i,task_index=i//50,length=i+20)for i in range(200)]
        chosen=helper.select(episodes,10)
        self.assertEqual([r['episode_index']for r in chosen],[0,1,2,50,51,52,100,101,150,151])
        self.assertEqual(sum(r['length']for r in chosen),sum(episodes[i]['length']for i in [0,1,2,50,51,52,100,101,150,151]))
        for count in [0,201,True]:
            with self.assertRaises(ValueError):helper.select(episodes,count)

    def test_native_private_binding_only_changes_episode_metadata(self):
        helper=module('native_smoke_data_binding',ROOT/'portable/conda_training/specialized/native_v4/smoke_context.py')
        source=(ROOT/'portable/conda_training/specialized/native_v4/source/dex_job/common.py').read_text()
        result,receipt=helper.bind(source,10)
        original=ast.parse(source);derived=ast.parse(result)
        for node in ast.walk(derived):
            if isinstance(node,ast.Dict):
                for key,value in zip(node.keys,node.values):
                    if isinstance(key,ast.Constant)and key.value=='episodes'and isinstance(value,ast.Constant)and value.value==10:value.value=200
        self.assertEqual(ast.dump(original),ast.dump(derived))
        self.assertEqual(len(receipt['changes']),4)
        self.assertFalse(receipt['model_loss_optimizer_scheduler_or_sampler_changed'])
        self.assertEqual((ROOT/'portable/conda_training/specialized/native_v4/source/dex_job/common.py').read_text(),source)

    def test_private_postdit_count_bindings_leave_training_expressions_identical(self):
        helper=module('postdit_smoke_data_binding',ROOT/'portable/conda_training/specialized/postdit/smoke_context.py')
        selection=dict(episodes=10,frames=12345,tasks=[dict(episodes=n)for n in [3,3,2,2]])
        for model,slug in [('XR1','xr1'),('Psi0','psi')]:
            source=(ROOT/f'portable/conda_training/specialized/postdit/source/overlay/{slug}/dex_entry.py').read_text()
            for variant in ['fivefinger','gripper']:
                result,receipt=helper.bind(source,model,selection,variant)
                reverse={ast.dump(ast.parse(r['new'],mode='eval').body):r['old']for r in receipt['changes']}
                tree=ast.parse(result)
                for node in ast.walk(tree):
                    if isinstance(node,ast.Assert)and ast.dump(node.test)in reverse:
                        node.test=ast.parse(reverse[ast.dump(node.test)],mode='eval').body
                self.assertEqual(ast.dump(tree),ast.dump(ast.parse(source)))
                self.assertFalse(receipt['model_loss_optimizer_scheduler_sampler_or_rng_changed'])

if __name__=='__main__':unittest.main()
