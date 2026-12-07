"""Flexible downward grasp IK with actual mesh collision avoidance (CPU only)."""
import importlib.util
from pathlib import Path
import json
import math
import mujoco
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('reach', ROOT/'tools/validate_factory_deep_bin_reachability_20261121.py')
E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
M,D = E.M,E.D
RNG = np.random.default_rng(245712)
TARGETS = {'4':[.044,0,.074], '5':[0,0,.05], '6':[0,0,.12]}


def search(part, side, bx, pitch, seed):
    E.BASE_X=bx;E.WAIST_PITCH=pitch
    E.BASE_Y_OFFSET=.08 if part.split('_')[2]=='6' else .16
    bid=E.reset(part); pid=M.body(part).id
    local=np.array(TARGETS[part.split('_')[2]])
    target=D.xpos[pid]+D.xmat[pid].reshape(3,3)@local
    site=M.site('g1_'+side+'_grasp').id
    # The stock .15,0,0 marker lies at the index/middle side of the real
    # tripod pinch volume. Use a temporary reference midway to the thumb.
    pinch_offset=.055 if part.split('_')[2]=='6' else .04
    M.site_pos[site]=[.15,pinch_offset if side=='right' else -pinch_offset,0.]
    names=['g1_'+side+'_'+n+'_joint' for n in E.JOINTS]+['g1_waist_pitch_joint','g1_waist_yaw_joint','g1_waist_roll_joint']
    names += [f'g1_{side}_hand_{finger}_{k}_joint' for finger,ks in [('thumb',[0,1,2]),('index',[0,1]),('middle',[0,1])] for k in ks]
    ids=np.array([M.joint(n).id for n in names]);qa=M.jnt_qposadr[ids]
    lo,hi=M.jnt_range[ids].T.copy()
    lo[7:10]=[.12,-.4,-.18];hi[7:10]=[.5,.4,.18]
    # A partly closed hand shortens fingertip reach below the grasp center.
    for which in ['left','right']:
        sign=1 if which=='right' else -1
        for finger in ['index','middle']:
            for k,v in [(0,.65),(1,.9)]:D.qpos[M.jnt_qposadr[M.joint(f'g1_{which}_hand_{finger}_{k}_joint').id]]=sign*v
        for k,v in [(0,.2),(1,-.2),(2,-.55)]:
            j=M.joint(f'g1_{which}_hand_thumb_{k}_joint').id
            D.qpos[M.jnt_qposadr[j]]=np.clip(v if which=='right' else -v,*M.jnt_range[j])
    other='left' if side=='right' else 'right'
    for n,v in [('shoulder_pitch',.7),('shoulder_roll',.3 if other=='left' else -.3),('elbow',1.1)]:
        D.qpos[M.jnt_qposadr[M.joint(f'g1_{other}_{n}_joint').id]]=v
    mujoco.mj_forward(M,D)
    arm=E.collidable(E.children(M.body('g1_'+side+'_shoulder_pitch_link').id))
    hand=E.collidable(E.children(M.body('g1_'+side+'_wrist_roll_link').id))
    torso=E.collidable({M.body(n).id for n in ['g1_pelvis','g1_torso_link']})
    checked=arm+torso
    fixed=[g for g in range(M.ngeom) if M.body_weldid[M.geom_bodyid[g]]==0 and (M.geom_contype[g] or M.geom_conaffinity[g]) and np.linalg.norm(D.geom_xpos[g]-target)<1.3]
    stock=[]
    if part in E.PARTS[:3]:
        stock=[g for g in range(M.ngeom) if M.body(int(M.geom_bodyid[g])).name.startswith('F31_part_')
               and int(M.geom_bodyid[g])!=pid and (M.geom_contype[g] or M.geom_conaffinity[g])
               and np.linalg.norm(D.geom_xpos[g]-target)<.6]
        fixed += stock
    box=E.collidable({bid})
    active=[]
    sign=1 if side=='right' else -1
    q=np.r_[seed,pitch,0.,0., .0,-.4*sign,-.4*sign,.05*sign,.1*sign,.05*sign,.1*sign]
    target_geoms=E.collidable({pid})
    rounds=[]
    for outer in range(7):
        def residual(q):
            D.qpos[qa]=q;mujoco.mj_kinematics(M,D)
            position=D.site_xpos[site]-target
            direction=D.site_xmat[site].reshape(3,3)[:,0]
            # Allow palm roll freely and oblique fingers into the opening.
            tilt=max(0.,direction[2]+math.cos(math.radians(45)))
            collision=[max(0.,(.0002 if b in target_geoms else .004)-mujoco.mj_geomDistance(M,D,a,b,1.,None)) for a,b in active]
            return np.r_[position*2.,tilt*.15,np.array(collision)*4.,(q[7]-pitch)*.005]
        result=least_squares(residual,np.clip(q,lo+1e-5,hi-1e-5),bounds=(lo+1e-5,hi-1e-5),max_nfev=200,ftol=1e-8,xtol=1e-8,gtol=1e-8)
        q=result.x;residual(q);mujoco.mj_forward(M,D)
        static=E.distances(checked,fixed)
        bad=[(a,b) for dist,a,b in static if dist<.003]
        targetdist=E.distances(hand,target_geoms)
        bad += [(a,b) for dist,a,b in targetdist if dist<.0001]
        err=float(np.linalg.norm(D.site_xpos[site]-target))
        tilt=math.degrees(math.acos(np.clip(-D.site_xmat[site].reshape(3,3)[2,0],-1,1)))
        rounds.append({'iteration':outer,'position_error_m':err,'tilt_from_down_deg':tilt,'minimum_static_distance_m':static[0][0],'active_collision_pairs':len(active)})
        if err<.01 and tilt<48 and static[0][0]>=-.001 and targetdist[0][0]>=-.002:break
        for item in bad:
            if item not in active:active.append(item)
    boxdist=E.distances(hand,box);armdist=E.distances(arm,box)
    targetdist=E.distances(hand,E.collidable({pid}))
    valid=err<.01 and tilt<48 and static[0][0]>=-.001 and targetdist[0][0]>=-.002
    return {'part':part,'source_bin':M.body(bid).name,'side':side,'valid':valid,
            'target_local_m':local.tolist(),'target_world_m':target.tolist(),'solved_world_m':D.site_xpos[site].tolist(),
            'temporary_hand_pinch_reference_local_m':M.site_pos[site].tolist(),
            'position_error_m':err,'tilt_from_down_deg':tilt,'palm_roll':'free',
            'pelvis_xyz_m':D.qpos[E.BASE:E.BASE+3].tolist(),'base_yaw_rad':0.,
            'joint_positions_rad':dict(zip(names,q.tolist())),
            'minimum_hand_to_source_box':E.pair(boxdist[0]),'minimum_arm_to_source_box':E.pair(armdist[0]),
            'minimum_arm_and_torso_to_nearby_fixed_scene':E.pair(static[0]),
            'minimum_hand_to_target_part':E.pair(targetdist[0]),
            'neighboring_stock_included':bool(stock),
            'fixed_scene_penetrations':[E.pair(row) for row in static if row[0]<-.001],
            'iterations':rounds,'qpos':D.qpos.copy()}


def main():
    rows=[]
    # Only the requested default candidates are certification requirements.
    # The lower probes retain the already measured result, without more search.
    previous=json.loads((E.OUT/'deep_bin_grasp_reachability.json').read_text())
    for part in E.PARTS[:3]:
        attempts=[]
        for bx,pitch in [(8.20,.35),(8.24,.45),(8.16,.45),(8.20,.5)]:
            for side in ['right','left']:
                for seed in [np.array([-1.2,-.3 if side=='right' else .3,0.,1.3,0.,.3,0.]),RNG.uniform(-1.5,1.5,7)]:
                    a=search(part,side,bx,pitch,seed);attempts.append(a)
                    if a['valid']:break
                if attempts[-1]['valid']:break
            if attempts[-1]['valid']:break
        best=min(attempts,key=lambda r:(not r['valid'],len(r['fixed_scene_penetrations']),r['position_error_m']))
        np.savez_compressed(E.OUT/(part+'_ik_pose.npz'),qpos=best.pop('qpos'))
        for a in attempts:a.pop('qpos',None)
        best['attempts_count']=len(attempts)
        best['search_attempts']=[{k:a[k] for k in ['side','pelvis_xyz_m','position_error_m','tilt_from_down_deg','valid','minimum_arm_and_torso_to_nearby_fixed_scene']} for a in attempts]
        rows.append(best)
        complete=len(rows)==3
        report={'status':('passed' if all(r['valid'] for r in rows[:3]) else 'needs_review') if complete else 'running','stage':'default_candidates_with_neighbor_stock','checks_complete':complete,
                'source_sha256':E.META['source_sha256'],'scope':__doc__,
                'method':'Joint-limited actual G1 arm + three waist + seven finger joints IK. Hand local +X points within 48 degrees of downward; palm roll free. Temporary pinch reference at hand-local [.15,+/-.04,0] (SPOOL +/-.055) lies between index/middle and thumb (stock site [.15,0,0] is on finger side). Exact source-bin/nearby static collisions include arm plus torso; target-part penetration limited to 2 mm. No exports modified.',
                'default_candidates_required':E.PARTS[:3],'lower_layer_probes':E.PARTS[3:],
                'results':rows+([r for r in previous['results'] if r['part'] in E.PARTS[3:]] if complete else []),
                'collision_obstacle_coverage':['source bin floor/walls/ribs','neighboring source bins and static table/wall within 1.3 m','all nearby loose stock except selected target for three default candidates','selected arm plus torso against obstacles','all wrist/palm/finger colliders against selected target with 2 mm tolerance'],
                'limitations':['Static pose only; continuous collision-free approach/withdrawal, balance, force closure and dynamics are not validated.',
                               'Default three candidates include neighboring stock as collision obstacles. Lower probes may need upper stock removed first and omit other loose-part obstacles.',
                               'Target-part hand overlap is reported separately: intended grasp contact is not treated as bin-wall penetration.']}
        (E.OUT/'deep_bin_grasp_reachability.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        print(part,best['valid'],best['position_error_m'],best['minimum_arm_and_torso_to_nearby_fixed_scene'],flush=True)


if __name__=='__main__':main()
