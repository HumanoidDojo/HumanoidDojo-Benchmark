"""Report interpretable Main trajectory differences, without passing a tolerance.

Recorded native states are 50 Hz samples, not a full-rate 500 Hz trace.
An original/original control and original/new pair remain separate measurements.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def joint_groups(names):
    """Classify measured joints by names; model input orders can interleave hands."""
    clean = [name.removeprefix('g1_') for name in names]
    if len(clean) != 43 or len(set(clean)) != 43:
        raise ValueError('Physical report needs 43 unique named joints')
    hands = ('thumb_0', 'thumb_1', 'thumb_2', 'index_0', 'index_1', 'middle_0', 'middle_1')
    expected = {side:{side+'_hand_'+part+'_joint' for part in hands} for side in ('left','right')}
    result = {}
    for side in ('left','right'):
        indices = [i for i,name in enumerate(clean) if name.startswith(side+'_hand_')]
        if {clean[i] for i in indices} != expected[side]:
            raise ValueError('Physical report hand joints differ: '+side)
        result[side+'_hand7'] = indices
    hand_indices = set(result['left_hand7']+result['right_hand7'])
    result['body29'] = [i for i in range(43) if i not in hand_indices]
    if len(result['body29']) != 29:
        raise ValueError('Physical report body joint count differs')
    return {label:result[label] for label in ('body29','left_hand7','right_hand7')}


def statistics(a, b, units, names=None):
    if a.shape != b.shape:
        return dict(comparable=False, reason='different array shapes', reference_shape=list(a.shape), other_shape=list(b.shape))
    delta = np.asarray(a, dtype=np.float64)-np.asarray(b, dtype=np.float64)
    absolute = np.abs(delta)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return dict(comparable=False, reason='nonfinite recorded values', units=units)
    flat = delta.reshape(-1, delta.shape[-1]) if delta.ndim else delta.reshape(1,1)
    result = dict(comparable=True, units=units, shape=list(a.shape), bytes_equal=a.tobytes()==b.tobytes(),
        max_absolute_difference=float(absolute.max()), rms_difference=float(np.sqrt(np.mean(delta*delta))),
        mean_absolute_difference=float(absolute.mean()), absolute_difference_quantiles={
            str(q):float(np.quantile(absolute, q)) for q in (.5,.9,.95,.99,1.)},
        per_dimension_max_absolute_difference=np.abs(flat).max(axis=0).tolist(),
        per_dimension_rms_difference=np.sqrt(np.mean(flat*flat,axis=0)).tolist())
    if names is not None:
        result['dimension_names'] = names
    return result


def recorded(root):
    import mujoco
    root = Path(root)
    result = read(root/'result.json')
    if result['status'] != 'completed' or not result.get('local_workers_stopped'):
        raise ValueError('Physical comparison requires a completed, cleaned-up episode: '+str(root))
    model = mujoco.MjModel.from_binary_path(str(root/'simulation/trajectory/scene.mjb'))
    data = mujoco.MjData(model)
    spec = read(root/'model.json')
    names = [n if n.startswith('g1_') else 'g1_'+n for n in spec['state_joint_names']]
    if len(names) != 43:
        raise ValueError('This physical report supports the explicit Main 43-joint contract only')
    joint_ids = [model.joint(n).id for n in names]
    qa, va = model.jnt_qposadr[joint_ids], model.jnt_dofadr[joint_ids]
    acts = [model.actuator(n).id for n in names]
    base = model.joint('g1_floating_base_joint').id
    bqa, bva = model.jnt_qposadr[base], model.jnt_dofadr[base]
    expected_gear = np.zeros((43,6)); expected_gear[:,0] = 1
    direct_torque = bool(np.allclose(model.actuator_gear[acts], expected_gear) and
        np.allclose(model.actuator_gainprm[acts,0],1) and not model.actuator_biastype[acts].any())
    output = {name:[] for name in ['joint_position','joint_velocity','motor_control',
                                  'base_position','base_quaternion','base_linear_velocity','base_angular_velocity']}
    with np.load(root/'simulation/trajectory/states.npz',allow_pickle=False) as z:
        times = z['timestamps'].copy()
        # The original controller prepares for exactly 1000 * .002 seconds.
        selected = times >= 2.-1e-9
        state_spec = int(z['state_spec'])
        for state in z['states'][selected]:
            mujoco.mj_setState(model,data,state,state_spec)
            output['joint_position'].append(data.qpos[qa].copy())
            output['joint_velocity'].append(data.qvel[va].copy())
            output['motor_control'].append(data.ctrl[acts].copy())
            output['base_position'].append(data.qpos[bqa:bqa+3].copy())
            output['base_quaternion'].append(data.qpos[bqa+3:bqa+7].copy())
            output['base_linear_velocity'].append(data.qvel[bva:bva+3].copy())
            output['base_angular_velocity'].append(data.qvel[bva+3:bva+6].copy())
    output = {k:np.stack(v) for k,v in output.items()}
    output['timestamps'] = times[selected]
    with np.load(root/'simulation/trajectory/policy-requests.npz',allow_pickle=False) as z:
        requests = {k:z[k].copy() for k in z.files}
    return dict(physical=output, requests=requests, joint_names=names,
                direct_torque_motors=direct_torque, manifest=read(root/'simulation/episode_manifest.json'), result=result)


def compare(a, b):
    if a['joint_names'] != b['joint_names']:
        raise ValueError('Recorded joint orders differ; do not compare different physical channels')
    measured_groups = joint_groups(a['joint_names'])
    controls = {key:a['manifest'][key]==b['manifest'][key] for key in
                ['checkpoint_sha256','initial_sha256','model_sha256','seed','control_hz','physics_dt','max_control_steps']}
    controls['sample_timestamps_equal'] = np.array_equal(a['physical']['timestamps'],b['physical']['timestamps'])
    controls['all_policy_request_seeds_equal'] = np.array_equal(a['requests']['seed'],b['requests']['seed'])
    controls['all_policy_scored_steps_equal'] = np.array_equal(a['requests']['scored_step'],b['requests']['scored_step'])
    for key in ['source_config_sha256','renderer_worker_sha256','simulation_worker_sha256']:
        controls[key] = a['result'][key] == b['result'][key]
    for key in ['policy_environment','simulation_environment','isaac_environment']:
        controls[key+'_sha256'] = a['result'][key]['sha256'] == b['result'][key]['sha256']
    groups = {}
    for field,unit in [('joint_position','rad'),('joint_velocity','rad/s'),
                       ('motor_control','N*m' if a['direct_torque_motors'] and b['direct_torque_motors'] else 'native actuator-control units')]:
        for label,indices in measured_groups.items():
            names = [a['joint_names'][i] for i in indices]
            groups[field+'_'+label] = statistics(a['physical'][field][:,indices],b['physical'][field][:,indices],unit,names)
    for field,unit in [('base_position','m'),('base_linear_velocity','m/s'),('base_angular_velocity','rad/s')]:
        groups[field] = statistics(a['physical'][field],b['physical'][field],unit)
    qa,qb = a['physical']['base_quaternion'],b['physical']['base_quaternion']
    if qa.shape == qb.shape:
        qa = qa/np.linalg.norm(qa,axis=-1,keepdims=True);qb=qb/np.linalg.norm(qb,axis=-1,keepdims=True)
        # Relative quaternion with atan2 avoids the acos near-identity
        # roundoff that otherwise reports a nonzero angle for identical data.
        scalar = qa[:,0]*qb[:,0]+np.sum(qa[:,1:]*qb[:,1:],axis=-1)
        vector = qa[:,:1]*qb[:,1:]-qb[:,:1]*qa[:,1:]-np.cross(qa[:,1:],qb[:,1:])
        angles = 2*np.arctan2(np.linalg.norm(vector,axis=-1),np.abs(scalar))
        groups['base_orientation_geodesic'] = statistics(angles[:,None],np.zeros((len(angles),1)),'rad')
    for label,indices in measured_groups.items():
        names = [a['joint_names'][i] for i in indices]
        groups['policy_observed_'+label] = statistics(a['requests']['state'][:,indices],b['requests']['state'][:,indices],'rad',names)
    if a['requests']['state'].shape[-1] == b['requests']['state'].shape[-1] == 46:
        groups['policy_observed_gravity3'] = statistics(a['requests']['state'][:,43:],b['requests']['state'][:,43:],'dimensionless')
    for label,sl,unit in [('sonic64',slice(0,64),'dimensionless native SONIC latent'),
                         ('left_hand7',slice(64,71),'rad'),('right_hand7',slice(71,78),'rad')]:
        groups['predicted_action_'+label] = statistics(a['requests']['actions'][:,:,sl],b['requests']['actions'][:,:,sl],unit)
    return dict(controls_equal=controls, groups=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True,help='First original-policy-source episode')
    parser.add_argument('--repeat',type=Path,required=True,help='Independent original-policy-source repeat')
    parser.add_argument('--candidate',type=Path,required=True,help='Current-policy-source episode')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    baseline,repeat,candidate = [recorded(p) for p in [args.reference,args.repeat,args.candidate]]
    report=dict(schema='humanoiddojo-main-physical-unit-original-repeat-control-v1',
        scope='Recorded 50 Hz native MuJoCo integration samples and 5 Hz replanning packets; not full-rate physics or task-success proof',
        coordinate_and_prediction_notes=[
            'Base angular velocity is the original free-joint qvel rotational component, not a world-frame angular-velocity assertion.',
            'Predicted action statistics include every native prediction in each horizon block; they are not the executed-action stream.',
            'Native state columns mix units; this report separates joint, motor, base, latent and hand groups.',
            'Original-repeat differences can be physically large; no claim that every candidate metric is below the original-repeat metric.'],
        original_original=compare(baseline,repeat),original_current=compare(baseline,candidate),
        tolerance_applied=False, equivalence_pass_inferred=False,
        interpretation='Compare observed magnitudes only. A single original repeat does not prove a distribution or establish the cause of candidate differences.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:{name:{metric:row.get(metric) for metric in ['units','max_absolute_difference','rms_difference']} for name,row in report[key]['groups'].items()} for key in ['original_original','original_current']},indent=2))


if __name__=='__main__':
    main()
