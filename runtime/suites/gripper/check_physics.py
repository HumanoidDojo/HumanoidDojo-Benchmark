"""CPU real-state checks of the original gripper66 observer and 78-D SONIC.

This diagnostic never imports a VLA, starts a renderer, or reports task SR.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import platform
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runtime import REPO, PUBLIC, assemble_control, environment, load_control, read, sha, state46
from tactile import ContactDepth66, verified_reference


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sampled_frames(path, manifest, model, data, native):
    """Original GBPHYS2 decoder with native byte restoration, never mj_forward."""
    import numpy as np
    import zstandard
    from types import SimpleNamespace
    folder, _ = verified_reference()
    ns = dict(np=np, file_sha=sha, struct=struct)
    tree = ast.parse((folder/'trajectory_archive.py').read_text())
    selected = [n for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id=='FRAME' for t in n.targets)]
    tree = ast.parse((folder/'sampled_archive.py').read_text())
    selected += [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in (
        'overlap_xor','shuffle8','invert','read_frames') or isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id in ('MAGIC','MODES') for t in n.targets)]
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(folder/'sampled_archive.py'),'exec'),ns)
    if manifest['schema']!='guobench-replay-frame-physics-v2':
        raise ValueError('Select the original sampled gripper archive schema')
    fields=[];offset=0
    for row in manifest['state_schema']:
        end=offset+row['bytes']
        if row['name'].startswith('model.'):
            fields.append((getattr(model,row['name'][6:]),np.dtype(row['dtype']),row['shape'],offset,end))
        offset=end
    reader=SimpleNamespace(path=path,manifest=manifest,decompressor=zstandard.ZstdDecompressor())
    for row in ns['read_frames'](reader):
        if row['phase']!=manifest['phases']['scored']:
            continue
        raw=row.pop('state')
        for target,dtype,shape,a,b in fields:
            target[:]=np.frombuffer(raw[a:b],dtype=dtype).reshape(shape)
        native.restore(model,data,raw[offset:])
        yield row


def archive_check(args):
    import mujoco
    import numpy as np
    sys.path.insert(0, str(REPO / 'extensions/scoring/python'))
    from dense_reader import NativeSnapshot
    native = NativeSnapshot()
    folder, _ = verified_reference()
    # Direct original class, never its private-scene/reset constructor.
    tree = ast.parse((folder / 'frozen_scene.py').read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'FrozenScene')
    ns = {'np': np, 'mujoco': mujoco}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(folder / 'frozen_scene.py'), 'exec'), ns)
    args.output.mkdir(parents=True)
    checks = []
    for row in read(args.archives):
        path = Path(row['path']).resolve(strict=True)
        manifest = read(path / 'manifest.json')
        if sha(path / 'manifest.json') != row['manifest_sha256'] or sha(path / 'model.mjb') != manifest['model_sha256']:
            raise ValueError('Original archived model/manifest identity differs')
        if manifest['task_spec']['task']['id'] != row['task'] or row['task'] not in PUBLIC.values():
            raise ValueError('Expected the selected real gripper task archive')
        model = mujoco.MjModel.from_binary_path(str(path / 'model.mjb'))
        data = mujoco.MjData(model)
        if model.nu != 43:
            raise ValueError('Archive is not the real gripper43 motor model')
        sampler = ContactDepth66(model, data)
        direct = ns['FrozenScene'].__new__(ns['FrozenScene'])
        direct.model, direct.data = model, data
        direct.sensor, direct.isrobot = sampler.target.sensor, sampler.target.isrobot
        examined, found = 0, None
        for record in sampled_frames(path, manifest, model, data, native):
            before = native.pack(model, data)
            old_model = {name: getattr(model, name).tobytes() for name in (
                'body_pos', 'body_quat', 'geom_pos', 'geom_quat', 'geom_contype', 'geom_conaffinity', 'site_pos', 'site_quat')}
            direct.refresh_tactile()
            actual, presence = sampler.sample()
            if direct.tactile.dtype != actual.dtype or not np.array_equal(direct.tactile, actual):
                raise ValueError('Original direct contact-depth method and new path binding differ')
            if native.pack(model, data) != before or any(getattr(model, name).tobytes() != raw for name, raw in old_model.items()):
                raise ValueError('Read-only contact-depth sampling mutated physical state/model')
            examined += 1
            if np.any(actual > 0):
                found = dict(scored_step=int(record['scored_step']), global_step=int(record['global_step']),
                    sim_time=float(data.time), nonzero_values=int(np.count_nonzero(actual)),
                    nonzero_left=int(np.count_nonzero(actual[0])), nonzero_right=int(np.count_nonzero(actual[1])),
                    maximum=float(actual.max()), tactile_sha256=hashlib.sha256(actual.tobytes()).hexdigest(), presence=presence.tolist())
                np.savez_compressed(args.output / (row['task'] + '-real-contact66.npz'), tactile=actual,
                                    presence=presence, state_qpos=data.qpos, sim_time=data.time)
                break
        # A failed source rollout can legitimately contain no hand contact.
        # Preserve that fact instead of synthesizing a positive tactile sample.
        checks.append(dict(task=row['task'], archive_manifest_sha256=row['manifest_sha256'],
            archived_model_sha256=manifest['model_sha256'], restored_frames_examined=examined,
            original_method_vs_binding_exact=True, native_state_unchanged=True, model_fields_unchanged=True, contact=found))
    if len(checks) != 4 or {row['task'] for row in checks} != set(PUBLIC.values()):
        raise ValueError('All four distinct gripper tasks are required')
    nonzero_tasks=sum(row['contact'] is not None for row in checks)
    if nonzero_tasks == 0:
        raise ValueError('The selected real archives contain no positive tactile evidence')
    report = dict(status='passed', scope='Selected original physical states through first nonzero hand contact per task; not a full archive or model rollout acceptance.',
        python=platform.python_version(), mujoco=mujoco.__version__, numpy=np.__version__,
        observer_protocol='dex3_margin_aware_contact_depth_v1', tactile_shape=[2,1,3,11], tactile_values=66,
        normalization='Original contact margin-minus-distance / 0.015m, clipped[0,1]; no force conversion.',
        source_provenance_sha256=sha(folder / 'provenance.json'), checks=checks, actual_nonzero_contact_tasks=nonzero_tasks,
        gpu_used=False, new_physics_steps=0, model_inference_executed=False, closed_loop_accepted=False, formal_denominator=0)
    write(args.output / 'verification.json', report)
    print(json.dumps(dict(status='passed', real_archive_tasks=len(checks), actual_nonzero_contact_tasks=nonzero_tasks, gpu_used=False)), flush=True)


def control_worker(args):
    import mujoco
    import numpy as np
    import onnxruntime
    sys.path.insert(0, str(REPO / 'extensions/scoring/python'))
    from dense_reader import NativeSnapshot
    native = NativeSnapshot()
    bundle, source = assemble_control(args.output / 'control-source', args.sonic, args.reference_root)
    runtime = load_control(bundle)
    from sonic_policy_backend import SonicMotionEncoder, SonicPolicyBackend
    rows = []
    for task in PUBLIC:
        env, adapter, spec, case = environment(runtime, task, args.scenes, 0)
        model, data = env.model, env.data
        encoder = SonicMotionEncoder(sonic_root=args.sonic)
        controller = SonicPolicyBackend(model, data, adapter, sonic_root=args.sonic)
        sampler = ContactDepth66(model, data)
        initial = data.qpos[adapter.qa].copy(); root = slice(adapter.rootqa+3,adapter.rootqa+7)
        q = np.tile(initial[:29],(10,1)); dq = np.zeros_like(q)
        quat = np.tile(data.qpos[root],(10,1)); encoder.reset_heading(quat[0],quat[0])
        values = {key: [] for key in ('qpos','qvel','ctrl','qacc_warmstart','actuator_force','qfrc_constraint','cfrc_ext','state46','tactile66','command219','token64','decoder_observation994','decoder_raw_action29')}
        try:
            pre = native.pack(model,data)
            for invalid in (np.zeros(77),np.full(78,np.nan)):
                try: runtime.control_step(env,adapter,controller,invalid)
                except ValueError: pass
                else: raise ValueError('Invalid gripper action accepted')
            if pre != native.pack(model,data) or controller.policy_ticks != 0:
                raise ValueError('Rejected action mutated physics/controller state')
            for tick in range(150):
                token,_ = encoder.encode_g1(q,dq,quat,data.qpos[root],playing=False)
                offset = 0. if tick<100 else .04*np.sin(np.pi*(tick-100)/49)
                hands = initial[29:]+offset*np.r_[np.ones(7),-np.ones(7)]
                command,diagnostics = runtime.control_step(env,adapter,controller,np.r_[token,hands])
                before = native.pack(model,data); tactile,presence = sampler.sample()
                if before != native.pack(model,data) or not presence.all():
                    raise ValueError('Contact observer changed controlled state or lost a hand')
                state = state46(env,adapter)
                for key in ('qpos','qvel','ctrl','qacc_warmstart','actuator_force','qfrc_constraint','cfrc_ext'):
                    values[key].append(getattr(data,key).copy())
                for key,value in [('state46',state),('tactile66',tactile),('token64',token),('command219',command),
                    ('decoder_observation994',diagnostics['observation994']),('decoder_raw_action29',diagnostics['raw_action29'])]:
                    values[key].append(value)
            arrays = {key:np.asarray(value) for key,value in values.items()}
            if not all(np.isfinite(value).all() for value in arrays.values()):
                raise ValueError('Nonfinite original gripper control trace')
            response = np.max(np.abs(arrays['state46'][100:,29:43]-arrays['state46'][99,29:43]),axis=0)
            if min(response[:7].max(),response[7:].max())<1e-4 or abs(float(data.time)-3.)>1e-8:
                raise ValueError('Original cadence or measured hand response failed')
            np.savez_compressed(args.output/(task+'-trace.npz'),**arrays)
            rows.append(dict(public_task=task,runtime_task=PUBLIC[task],trial=0,model_sha256=spec['model_sha256'],
                initial_sha256=case['sha256'],physics_steps=1500,control_steps=150,seconds=float(data.time),
                observed_tactile66=True,tactile_nonmutation=True,presence_both_hands=True,
                responding_channels=int((response>1e-4).sum()),trace_sha256=sha(args.output/(task+'-trace.npz'))))
            print(task+' control passed',flush=True)
        finally:
            encoder.close();controller.close();env.close()
    write(args.output/'verification.json',dict(status='passed',python=platform.python_version(),numpy=np.__version__,
        mujoco=mujoco.__version__,onnxruntime=onnxruntime.__version__,source=source,checks=rows,
        state_dim=46,action_dim=78,tactile_values=66,physics_hz=500,control_hz=50,
        gpu_used=False,vla_executed=False,closed_loop_accepted=False,formal_denominator=0))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('archives','control-worker'),required=True)
    p.add_argument('--archives',type=Path)
    p.add_argument('--reference-root',type=Path,default=REPO)
    p.add_argument('--scenes',type=Path)
    p.add_argument('--sonic',type=Path)
    p.add_argument('--native-library',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists() or a.output.is_symlink(): p.error('Output must be a new private directory')
    if a.mode=='archives' and a.archives is None or a.mode=='control-worker' and (a.scenes is None or a.sonic is None):
        p.error('Select explicit archive manifest or original scene/SONIC resources')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    os.environ['HUMANOIDDOJO_SCORING_NATIVE']=str(a.native_library.resolve(strict=True))
    if a.mode=='archives': archive_check(a)
    else:
        a.output.mkdir(parents=True);control_worker(a)


if __name__=='__main__': main()
