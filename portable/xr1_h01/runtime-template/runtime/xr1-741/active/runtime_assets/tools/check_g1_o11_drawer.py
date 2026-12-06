"""O08 physical scoring predicates, with solved MuJoCo fixture contacts.

This is a scoring test, not a humanoid control policy or robot task rollout.
Fixture poses are explicitly set; the observer remains completely unmodified.
"""
import copy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from check_g1_scoring_observer import toy, sample, set_free
from g1_scoring_observer import SceneScoringObserver

ROOT = Path('/home/wbc/projects/humanoidbench')
META = json.loads((ROOT/'scenes/office/task40_authoring.json').read_text())
GOAL = META['goals']['O08']
DRAWER, STAPLER = (GOAL['drawer_extract'][k] for k in ('drawer', 'object'))
CATALOG = json.loads((ROOT/'scenes/office/interaction_catalog.json').read_text())
OPENABLE = next(row for row in CATALOG['openable'] if row['id'] == DRAWER)


def asset_fixture():
    """Keep actual authored body frames/colliders; only the test palm is synthetic."""
    source = ET.parse(ROOT/'scenes/office/scene.xml').getroot()
    root = ET.fromstring('<mujoco><compiler autolimits="true"/><option timestep=".002"/><worldbody/></mujoco>')
    world = root.find('worldbody')
    for name in [GOAL['drawer_extract']['fixture'], STAPLER]:
        body = copy.deepcopy(source.find(f'.//body[@name="{name}"]'))
        for parent in body.iter():
            for geom in list(parent.findall('geom')):
                if geom.get('contype') == '0':
                    parent.remove(geom)
                else:
                    geom.attrib.pop('material', None)
        world.append(body)
    world.append(ET.fromstring('<body name="g1_pelvis" pos="2 2 .8"/>'))
    world.append(ET.fromstring('<body name="g1_left_hand_palm_link" pos="2 2 1"><geom name="palm_collision" type="box" size=".06 .018 .018"/></body>'))
    return ET.tostring(root, encoding='unicode')


XML = asset_fixture()


def setup():
    e = toy(XML, 'O08', [DRAWER, STAPLER], goals=GOAL, catalog=CATALOG)
    e.drawer = e.model.body(DRAWER).id
    e.rotation = e.data.xmat[e.drawer].reshape(3, 3).copy()
    e.initial_drawer = e.data.xpos[e.drawer].copy()
    e.initial_prop = e.data.xpos[e.model.body(STAPLER).id].copy()
    e.prop_quaternion = e.data.xquat[e.model.body(STAPLER).id].copy()
    e.prop_local = e.rotation.T @ (e.initial_prop-e.initial_drawer)
    # Align the synthetic palm with the actual drawer rather than world axes.
    e.model.body_quat[e.model.body('g1_left_hand_palm_link').id] = e.data.xquat[e.drawer]
    ob = SceneScoringObserver(e, dict(sample_hz=100., grasp_hold_s=.10)).start()
    result = sample(ob, 0.)
    assert not result['terminal']
    return e, ob


def hand(e, xyz):
    e.model.body_pos[e.model.body('g1_left_hand_palm_link').id] = xyz
    mujoco.mj_forward(e.model, e.data)


def handle_contact_position(e, handle):
    """Touch the real bar with 0.1 mm overlap, independent of handle thickness."""
    outward = e.rotation @ np.array([0., -1., 0.])
    colliders = [g for g in range(e.model.ngeom)
                 if e.model.geom_bodyid[g] == e.drawer and e.model.geom_contype[g]]
    bar = min(colliders, key=lambda g: np.linalg.norm(e.data.geom_xpos[g]-handle))
    palm = e.model.geom('palm_collision').id

    def extent(g):
        local_direction = e.data.geom_xmat[g].reshape(3, 3).T @ outward
        size = e.model.geom_size[g]
        kind = e.model.geom_type[g]
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            value = np.abs(local_direction) @ size
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            value = size[0]*np.linalg.norm(local_direction[:2])+size[1]*abs(local_direction[2])
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            value = size[0]+size[1]*abs(local_direction[2])
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            value = size[0]
        elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            value = np.linalg.norm(local_direction*size)
        else:
            raise AssertionError('Unsupported actual handle/palm collider type: '+str(kind))
        return float(value)

    bar_half, palm_half = extent(bar), extent(palm)
    target_overlap = .0001
    surface_offset = float((e.data.geom_xpos[bar]-handle) @ outward)+bar_half
    offset = surface_offset+palm_half-target_overlap
    e.handle_contact_geometry = dict(
        scope='Synthetic palm scoring fixture; not a Dex3 grasp-fit or robot rollout.',
        bar_geom=e.model.geom(bar).name,
        bar_geom_type=mujoco.mjtGeom(int(e.model.geom_type[bar])).name,
        handle_site_world_m=handle.tolist(),
        bar_half_extent_along_contact_normal_m=bar_half,
        palm_half_extent_along_contact_normal_m=palm_half,
        palm_center_offset_from_handle_site_m=offset,
        target_overlap_m=target_overlap,
    )
    return handle+outward*offset, bar, palm


def opened(e, ob, *, contact=True, distance=.26):
    joint = e.model.joint(OPENABLE['joint']).id
    e.data.qpos[e.model.jnt_qposadr[joint]] = distance
    axis = e.rotation @ e.model.jnt_axis[joint]
    set_free(e, STAPLER, e.initial_prop+distance*axis, e.prop_quaternion)
    handle = e.data.site_xpos[e.model.site(OPENABLE['handle_site']).id].copy()
    position, bar, palm = handle_contact_position(e, handle)
    hand(e, position if contact else (2, 2, 1))
    if contact:
        contacts=[]
        for index in range(e.data.ncon):
            c=e.data.contact[index]
            if {int(c.geom1), int(c.geom2)} == {bar, palm}:
                wrench=np.zeros(6)
                mujoco.mj_contactForce(e.model, e.data, index, wrench)
                contacts.append(dict(distance_m=float(c.dist),normal_force_n=float(wrench[0])))
        assert contacts and all(-.0002 < c['distance_m'] < 0 for c in contacts), contacts
        e.handle_contact_geometry['solved_contacts']=contacts
    for tick in range(1, 7):
        result = sample(ob, tick*.05)
    return result


def grasped(e, ob, *, inside=False, until=.55):
    local = e.prop_local.copy()
    local[2] = e.prop_local[2]+.055 if inside else GOAL['drawer_extract']['local_max'][2]+.05
    if not inside:
        # The inward reset is underneath the real cabinet top. Extract through
        # the front before lifting; a vertical-only pose would hit that top.
        local[1] = GOAL['drawer_extract']['local_min'][1]-.08
    xyz = e.data.xpos[e.drawer]+e.rotation@local
    set_free(e, STAPLER, xyz, e.prop_quaternion)
    hand(e, xyz+e.rotation@np.array([0, -.042, .040]))
    t=.35
    while t <= until+1e-9:
        result=sample(ob, t)
        t += .05
    return result


def checks():
    passed=[]
    e, ob=setup()
    result=opened(e, ob)
    assert result['phases']['O08-01']['complete'], result
    assert result['phases']['O08-01']['evidence']['handle_control_observed']
    assert result['phases']['O08-01']['evidence']['contact_sides']==['left']
    handle_contact_geometry=e.handle_contact_geometry
    initial_stapler_position=e.initial_prop.tolist()
    passed.append('hand_contact_and_240mm_open_distance_required')
    result=grasped(e, ob)
    assert result['phases']['O08-02']['complete'], result
    assert result['phases']['O08-02']['evidence']['fully_outside_drawer']
    assert not result['terminal'] and not result['phases']['O08-03']['complete'], result
    passed.append('short_extracted_hold_rejected')
    for tick in range(12, 34):
        result=sample(ob, tick*.05)
    assert result['terminal'] and all(p['complete'] for p in result['phases'].values()), result
    passed.append('correct_hand_open_full_extraction_and_one_second_hold')
    hand(e, (2,2,1))
    result=sample(ob, 1.70)
    assert not result['terminal'] and not result['phases']['O08-03']['complete'], result
    passed.append('lost_stapler_grip_clears_terminal')

    e, ob=setup()
    result=opened(e,ob,contact=False)
    assert not result['phases']['O08-01']['complete']
    result=grasped(e,ob,until=1.7)
    assert not result['terminal'] and not result['phases']['O08-01']['complete'],result
    passed.append('open_without_hand_control_rejected')

    e, ob=setup()
    result=opened(e,ob,distance=.23)
    assert not result['phases']['O08-01']['complete'],result
    passed.append('230mm_drawer_opening_rejected')

    e, ob=setup()
    opened(e,ob)
    result=grasped(e,ob,inside=True,until=1.7)
    evidence=result['phases']['O08-02']['evidence']
    assert evidence['lift_m']>.04 and evidence['no_environment_support']
    assert not evidence['fully_outside_drawer']
    assert not result['terminal'] and not result['phases']['O08-02']['complete'],result
    passed.append('lifted_but_still_inside_drawer_rejected')
    return dict(status='passed',scope=__doc__.strip(),
                asset_fixture='Actual exported left-wall cabinet/drawer/stapler collision shapes and frames; a synthetic palm is placed to generate solved contacts. No observer mocks.',
                source_sha256=META['source_sha256'],goals=GOAL,checks=passed,
                initial_stapler_world_position_m=initial_stapler_position,
                synthetic_handle_contact_geometry=handle_contact_geometry,
                positive_extraction_fixture=dict(
                    drawer_open_distance_m=.26,
                    object_drawer_local_y_m=GOAL['drawer_extract']['local_min'][1]-.08,
                    rationale='The inward-reset stapler remains under the real cabinet top at 260 mm opening. The positive fixture translates it through the drawer front before lifting; vertical-only extraction correctly contacts the cabinet. The inside negative retains its initial local X/Y.',
                    scope='Explicitly placed scoring fixture poses; no controller rollout or autonomous extraction claim.'))


if __name__=='__main__':
    print(json.dumps(checks(),ensure_ascii=False,indent=2))
