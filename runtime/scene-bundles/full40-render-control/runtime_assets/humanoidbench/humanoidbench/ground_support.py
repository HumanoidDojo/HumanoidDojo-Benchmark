"""Initialize G1 sole clearance against the actual local floor surface."""
import numpy as np
import mujoco


def align_g1_to_floor(model, data, root_qpos, clearance=.003):
    soles = [g for g in range(model.ngeom)
             if (model.geom_contype[g] or model.geom_conaffinity[g])
             and model.body(int(model.geom_bodyid[g])).name.startswith('g1_')
             and 'ankle_roll' in model.body(int(model.geom_bodyid[g])).name]
    if not soles:
        raise ValueError('Missing G1 sole collision shapes')
    original = model.geom_group.copy()
    original_rgba = model.geom_rgba.copy()
    try:
        model.geom_group[:] = 5
        for g in range(model.ngeom):
            if not (model.geom_contype[g] or model.geom_conaffinity[g]):continue
            if model.body(int(model.geom_bodyid[g])).name.startswith('g1_'):continue
            rot = data.geom_xmat[g].reshape(3,3)
            center = data.geom_xpos[g]+rot@model.geom_aabb[g,:3]
            extent = np.abs(rot)@model.geom_aabb[g,3:]
            # Only low, broad supporting surfaces; never snap onto furniture.
            if -.05 <= center[2]+extent[2] <= .2 and min(extent[:2])>.1:
                model.geom_group[g] = 2
                model.geom_rgba[g,3] = 1.0
        mask = np.zeros(6,dtype=np.uint8);mask[2]=1
        adjustments=[]
        for g in soles:
            if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_SPHERE:
                raise ValueError('Expected official G1 spherical sole collisions')
            point=data.geom_xpos[g].copy();point[2]=.25
            hit=np.zeros(1,dtype=np.int32)
            distance=mujoco.mj_ray(model,data,point,np.array([0.,0.,-1.]),mask,1,-1,hit)
            if distance < 0:raise ValueError('G1 sole has no floor support at the authored spawn')
            floor=point[2]-distance
            bottom=data.geom_xpos[g,2]-model.geom_size[g,0]
            adjustments.append(floor+clearance-bottom)
        shift=max(adjustments)
        if abs(shift)>.3:raise ValueError(f'G1 initial floor correction is excessive: {shift}')
        data.qpos[root_qpos+2]+=shift
    finally:
        model.geom_group[:]=original
        model.geom_rgba[:]=original_rgba
    mujoco.mj_forward(model,data)
    return float(shift)
