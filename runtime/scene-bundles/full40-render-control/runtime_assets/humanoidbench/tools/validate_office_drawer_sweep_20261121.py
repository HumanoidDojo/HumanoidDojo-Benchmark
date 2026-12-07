"""Check physical OBBs independently of MuJoCo's parent/child contact filtering."""
from pathlib import Path
import json
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
meta = json.loads((ROOT / 'scenes/office/task40_authoring.json').read_text())
goal = meta['goals']['O11']['drawer_extract']
model = mujoco.MjModel.from_xml_path(str(ROOT / 'scenes/office/scene.xml'))
data = mujoco.MjData(model)
drawer = model.body(goal['drawer']).id
fixture = model.body(goal['fixture']).id
joint = model.joint(goal['drawer'] + '_joint').id
qadr = model.jnt_qposadr[joint]
moving = [g for g in range(model.ngeom) if model.geom_bodyid[g] == drawer and model.geom_contype[g]]
# Include the welded housing parent explicitly, plus every other static collision.
fixed = [g for g in range(model.ngeom) if model.body_weldid[model.geom_bodyid[g]] == 0 and model.geom_contype[g]]
assert len(moving) == 10, 'Original fascia, three separate handle members, tray floor/sides/back and both moving steel runners'
assert sum(model.geom_bodyid[g] == fixture for g in fixed) == 20, 'Fixed pieces, hollow shell, five liners, two fixed runners and three left-handle members replacing one original proxy'
assert all(model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX for g in moving + fixed)


def separation(a, b):
    """Positive means disjoint; negative is minimum translation overlap."""
    ra = data.geom_xmat[a].reshape(3, 3)
    rb = data.geom_xmat[b].reshape(3, 3)
    axes = [*ra.T, *rb.T, *(np.cross(x, y) for x in ra.T for y in rb.T)]
    diff = data.geom_xpos[b] - data.geom_xpos[a]
    gaps = []
    for axis in axes:
        norm = np.linalg.norm(axis)
        if norm < 1e-8:
            continue
        axis = axis / norm
        radius_a = np.abs(ra.T @ axis) @ model.geom_size[a]
        radius_b = np.abs(rb.T @ axis) @ model.geom_size[b]
        gaps.append(abs(diff @ axis) - radius_a - radius_b)
    return float(max(gaps))


rows = []
for q in np.linspace(*model.jnt_range[joint], 17):
    data.qpos[qadr] = q
    mujoco.mj_forward(model, data)
    overlaps = []
    nearest = None
    for a in moving:
        for b in fixed:
            gap = separation(a, b)
            pair = {'drawer_geom': model.geom(a).name, 'fixed_geom': model.geom(b).name,
                    'fixed_body': model.body(int(model.geom_bodyid[b])).name,
                    'separating_axis_gap_m': gap}
            if nearest is None or gap < nearest['separating_axis_gap_m']:
                nearest = pair
            if gap < -1e-6:
                overlaps.append(pair)
    rows.append({'q_m': float(q), 'overlap_with_fixed_scene': overlaps, 'nearest_pair': nearest})
assert not any(r['overlap_with_fixed_scene'] for r in rows), rows
# For an authored prismatic joint there is no rotation. Intersect the exact
# overlapping-q interval on every SAT axis, so a narrow obstacle cannot fall
# between the sampled poses. Include the welded housing parent here too.
data.qpos[qadr]=0.;mujoco.mj_forward(model,data)
slide_axis=data.xmat[drawer].reshape(3,3)@model.jnt_axis[joint]
continuous_overlaps=[]
for a in moving:
    for b in fixed:
        ra=data.geom_xmat[a].reshape(3,3);rb=data.geom_xmat[b].reshape(3,3)
        axes=[*ra.T,*rb.T,*(np.cross(x,y) for x in ra.T for y in rb.T)]
        diff=data.geom_xpos[b]-data.geom_xpos[a]
        lower,upper=map(float,model.jnt_range[joint])
        possible=True
        for axis in axes:
            norm=np.linalg.norm(axis)
            if norm<1e-8:continue
            axis=axis/norm
            radius=np.abs(ra.T@axis)@model.geom_size[a]+np.abs(rb.T@axis)@model.geom_size[b]-1e-6
            projection=float(diff@axis);speed=float(slide_axis@axis)
            if abs(speed)<1e-8:
                if abs(projection)>=radius:possible=False;break
            else:
                endpoints=sorted([(projection-radius)/speed,(projection+radius)/speed])
                lower=max(lower,endpoints[0]);upper=min(upper,endpoints[1])
                if lower>=upper:possible=False;break
        if possible:continuous_overlaps.append({'drawer_geom':model.geom(a).name,'fixed_geom':model.geom(b).name,'overlapping_q_interval_m':[lower,upper]})
assert not continuous_overlaps,continuous_overlaps
report = {'status': 'passed', 'source_sha256': meta['source_sha256'],
          'scope': 'Explicit OBB separating-axis test at 20 mm increments plus analytic continuous translation SAT over the complete authored slide range. Includes parent Printer_credenza shell; no contact masks, parent/child exclusions, or MuJoCo contact generation.',
          'drawer': goal['drawer'], 'fixture': goal['fixture'],
          'moving_collision_boxes': [model.geom(g).name for g in moving],
          'parent_collision_boxes': [model.geom(g).name for g in fixed if model.geom_bodyid[g] == fixture],
          'all_static_collision_boxes_count': len(fixed), 'sweep': rows,
          'continuous_translation_SAT':{'pair_count':len(moving)*len(fixed),'overlapping_q_intervals':continuous_overlaps,'penetration_tolerance_m':1e-6}}
out = ROOT / 'artifacts/task_expansion_20261121/office_drawer_sweep_geometry.json'
temp=out.with_suffix('.json.tmp');temp.write_text(json.dumps(report,indent=2));temp.replace(out)
print(json.dumps(report, indent=2))
