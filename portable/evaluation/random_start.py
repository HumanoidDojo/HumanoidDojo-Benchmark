"""Generate one new, validated spatial reset with the reference randomizer."""
import copy
from pathlib import Path

from core import read, write, sha

MODEL_FIELDS = ('body_pos', 'body_quat', 'geom_pos', 'geom_quat', 'geom_rgba',
                'geom_group', 'geom_contype', 'geom_conaffinity')
DATA_FIELDS = ('qpos', 'qvel', 'act', 'ctrl', 'qacc_warmstart', 'mocap_pos', 'mocap_quat', 'eq_active')


def generate(request, config):
    import numpy as np
    from native_worker import paths, load_environment
    from g1_humanoidbench_bridge import SonicAdapter
    from g1_spatial_randomization import SpatialRandomizer, CONFIG_PATH
    from humanoidbench.layout import snapshot_model

    paths(config)
    manifest_path = Path(request['assets_manifest'])
    assets = read(manifest_path)
    task_id = request['internal_task']
    task = assets['tasks'][task_id]
    folder = Path(request['run_dir'])/'initial-state'
    folder.mkdir()
    with load_environment(copy.deepcopy(task)) as env:
        # The compiled task model is the starting layout. Reset with the native
        # task reset + SONIC spawn, not a previously randomized state's qpos.
        env._layout_base = snapshot_model(env.model)
        adapter = SonicAdapter(env, Path(config['sonic_root']))
        spawn = env.task.get('robot_spawn')
        spawn = (*spawn['xy'], spawn['yaw']) if spawn else None
        randomizer = SpatialRandomizer(env, seed=request['random_seed'], enabled=True)
        try:
            receipt = randomizer.reset(adapter=adapter, spawn=spawn)
        except Exception:
            write(folder/'randomization.json', env.spatial_randomization)
            raise
        if receipt.get('status') != 'accepted' or not receipt.get('enabled'):
            raise ValueError('Fresh randomization was not accepted')
        values = {'model_'+name: getattr(env.model, name).copy() for name in MODEL_FIELDS}
        values.update({'data_'+name: getattr(env.data, name).copy() for name in DATA_FIELDS})
        values.update(ink_erased=env.whiteboard.erased.copy(),
                      magnet_previous=env.magnet.previous.copy(),
                      magnet_previous_drag=env.magnet.previous_drag.copy())
        if not all(np.isfinite(v).all() for v in values.values()):
            raise ValueError('Nonfinite fresh initial state')
        state_path = folder/'state.npz'
        np.savez_compressed(state_path, **values)
        receipt.update(selection='fresh_spatial_randomization',
                       randomizer_source_sha256=sha(Path(CONFIG_PATH).parent.parent/'g1_spatial_randomization.py'),
                       state_sha256=sha(state_path))
        write(folder/'randomization.json', receipt)
    task['initialization'] = 'Fresh native spatial randomization generated for this run'
    task['cases'] = [dict(path=str(state_path), manifest=str(folder/'randomization.json'),
                         sha256=sha(state_path))]
    write(manifest_path, assets)
    provenance = read(Path(request['run_dir'])/'provenance.json')
    provenance.update(initial_state_sha256=sha(state_path), spatial_episode_seed=receipt['episode_seed'],
                      spatial_config_sha256=receipt['config_sha256'],
                      randomizer_source_sha256=receipt['randomizer_source_sha256'])
    write(Path(request['run_dir'])/'provenance.json', provenance)
    return receipt
