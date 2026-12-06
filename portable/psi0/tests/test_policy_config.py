"""CPU checks using actual archived Psi0 config classes and the real H01 statistics."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
sys.path.insert(0, '/repo/portable/psi0')
from train_entry import install_archive_bindings
install_archive_bindings()
from policy import configuration, Policy
import numpy as np


def run():
    checks = []
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        shutil.copyfile('/config/parsed-config.json', root/'run_config.json')
        shutil.copyfile('/data/meta/stats_psi0.json', root/'stats_psi0.json')
        cfg = configuration(root, '/weights', '/clip')
        assert not cfg.data.transform.model.img_aug and not cfg.data.transform.model.view_aug
        assert cfg.data.transform.field.state_noise_std == 0
        assert cfg.model.pooled_cache_path is None
        checks.append('real_config_import_and_inference_augmentation_disabled')
        stats = json.loads((root/'stats_psi0.json').read_text())
        np.testing.assert_allclose(cfg.data.transform.field.action_min[:78], stats['action']['min'])
        np.testing.assert_allclose(cfg.data.transform.field.state_max[:43], stats['states']['max'])
        assert cfg.data.transform.field.state_max[43:] == [0, 0]
        assert cfg.data.transform.field.action_min[78:] == [0, 0]
        checks.append('normalization_rebound_to_all50_H01_statistics')
        policy = Policy.__new__(Policy)
        policy.contract = json.loads(Path('/repo/portable/psi0/contract.json').read_text())
        valid = dict(rgb=np.zeros((240, 320, 3), dtype=np.uint8),
                     joint_positions=dict.fromkeys(policy.contract['state_names'], 0.), instruction='Pick up the cardboard box from the table.')
        for label, patch in [('missing_joint_rejected', {'joint_positions': {}}),
                             ('nonfinite_joint_rejected', {'joint_positions': dict.fromkeys(policy.contract['state_names'], float('nan'))}),
                             ('invalid_rgb_rejected', {'rgb': np.zeros((240, 320, 3), dtype=np.float32)}),
                             ('empty_instruction_rejected', {'instruction': ''})]:
            try:
                policy.predict(**(valid | patch))
            except ValueError:
                checks.append(label)
            else:
                raise AssertionError(label)
        (root/'stats_psi0.json').unlink()
        try:
            configuration(root, '/weights', '/clip')
        except ValueError:
            checks.append('missing_statistics_rejected_without_fallback')
        else:
            raise AssertionError('Missing statistics accepted')
    os.environ.update(TRAIN_STEPS='50', BENCHMARK_ONLY='yes', DOJO_EXPORT_SMOKE='1')
    import joint_train
    import psi.trainers.trainer as trainer
    from smoke_export import install, save_checkpoint
    assert trainer.should_save_training_checkpoint(50, 50, 50) is False
    install()
    assert trainer.should_save_training_checkpoint(49, 50, 50) is False
    assert trainer.should_save_training_checkpoint(50, 50, 50) is True
    assert trainer.Trainer.save_checkpoint is save_checkpoint
    checks.append('smoke_hook_overrides_archived_no_save_policy_after_import')
    os.environ['TRAIN_STEPS'] = '40000'
    try:
        install()
    except RuntimeError:
        checks.append('smoke_hook_refuses_formal_training')
    else:
        raise AssertionError('Formal training hook accepted')
    return dict(status='passed', checks=checks, count=len(checks),
                scope='real Psi0 config and input guards on CPU; no full model load or GPU inference')


if __name__ == '__main__':
    report = run()
    Path('/output/policy-config-tests.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
