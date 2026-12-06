"""Apply a recorded training-camera rig to the admitted ego camera."""
import numpy as np
import mujoco as mj

def apply_camera(env,camera):
    cam=env.camera_id
    body=mj.mj_id2name(env.model,mj.mjtObj.mjOBJ_BODY,int(env.model.cam_bodyid[cam]))
    if body!=camera['parent_body']:raise ValueError('Training camera parent differs')
    forward=np.array(camera['forward_in_parent'],dtype=np.float64)
    forward/=np.linalg.norm(forward)
    up=np.array(camera['up_in_parent'],dtype=np.float64)
    right=np.cross(forward,up);right/=np.linalg.norm(right)
    up=np.cross(right,forward)
    rotation=np.stack([right,up,-forward],axis=1)
    quat=np.empty(4);mj.mju_mat2Quat(quat,rotation.ravel())
    env.model.cam_pos[cam]=camera['position_in_parent_m']
    env.model.cam_quat[cam]=quat
    env.model.cam_fovy[cam]=camera['fovy_deg']
    mj.mj_camlight(env.model,env.data)
