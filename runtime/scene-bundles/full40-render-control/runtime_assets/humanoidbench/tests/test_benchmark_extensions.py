"""Sensor/predicate regressions; synthetic poses are not robot execution evidence."""
import numpy as np
import mujoco
import pytest
from humanoidbench.benchmark_extensions import BarcodeRead, barcode_alignment, physical_ray

GOAL=dict(scanner='scanner',box='box',optical_origin=[0,0,0],optical_axis=[0,0,-1],
          barcode_center=[0,0,.131],barcode_normal=[0,0,1],barcode_u=[1,0,0],
          barcode_v=[0,1,0],barcode_size=[.20,.13],min_distance_m=.04,
          max_distance_m=.45,max_incidence_deg=45,dwell_s=.5,barcode_value='HB-R11-20261121')

def fixture(block=False):
    obstacle='<geom name="blocker" type="box" group="2" size=".05 .05 .02" pos="0 0 1.08"/>' if block else ''
    m=mujoco.MjModel.from_xml_string(f'<mujoco><worldbody>{obstacle}<body name="scanner" pos="0 0 1.2"><freejoint/><geom type="box" group="2" size=".02 .02 .02"/></body><body name="box" pos="0 0 .8"><geom group="2" type="box" size=".17 .14 .13"/></body></worldbody></mujoco>')
    d=mujoco.MjData(m);mujoco.mj_forward(m,d);return m,d

def test_scanner_ray_hits_the_actual_barcode_face():
    m,d=fixture();ok,ev=barcode_alignment(m,d,GOAL)
    assert ok and ev['first_hit_body']=='box' and .26<ev['distance_m']<.28

def test_scan_rejects_occlusion_backface_range_and_label_miss():
    m,d=fixture(True);assert not barcode_alignment(m,d,GOAL)[0]
    m,d=fixture()
    for position,quat in [([0,0,1.6],[1,0,0,0]),([.25,0,1.2],[1,0,0,0]),([0,0,1.2],[0,1,0,0])]:
        d.qpos[:3]=position;d.qpos[3:7]=quat;mujoco.mj_forward(m,d)
        assert not barcode_alignment(m,d,GOAL)[0]

def test_transparent_collision_proxies_can_be_scanned_without_changing_state():
    m,d=fixture()
    m.geom_rgba[:,3]=0
    rgba=m.geom_rgba.copy();contype=m.geom_contype.copy();conaffinity=m.geom_conaffinity.copy()
    state=np.empty(mujoco.mj_stateSize(m,mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(m,d,state,mujoco.mjtState.mjSTATE_INTEGRATION)
    ok,ev=barcode_alignment(m,d,GOAL)
    assert ok and ev['first_hit_body']=='box'
    after=np.empty_like(state);mujoco.mj_getState(m,d,after,mujoco.mjtState.mjSTATE_INTEGRATION)
    np.testing.assert_array_equal(state,after)
    np.testing.assert_array_equal(rgba,m.geom_rgba)
    np.testing.assert_array_equal(contype,m.geom_contype)
    np.testing.assert_array_equal(conaffinity,m.geom_conaffinity)

def test_transparent_collision_proxy_still_blocks_barcode():
    m,d=fixture(True);m.geom_rgba[:,3]=0
    ok,ev=barcode_alignment(m,d,GOAL)
    assert not ok and ev['first_hit_body']=='world' and ev['rejection']=='occluded_or_no_box'

@pytest.mark.parametrize('kind,size,expected',[
    ('sphere','.1',.9),('capsule','.1 .2',.7),('ellipsoid','.1 .2 .3',.7),
    ('cylinder','.1 .2',.8),('box','.1 .2 .3',.7),('plane','1 1 .1',1.),
])
def test_physical_ray_intersects_transparent_primitives(kind,size,expected):
    m=mujoco.MjModel.from_xml_string(f'<mujoco><worldbody><geom type="{kind}" size="{size}" group="2" rgba="1 1 1 0"/></worldbody></mujoco>')
    d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    distance,gid=physical_ray(m,d,[0,0,1],[0,0,-1])
    assert gid==0 and distance==pytest.approx(expected)

def test_physical_ray_intersects_transparent_mesh():
    vertices='-.1 -.1 -.1 .1 -.1 -.1 .1 .1 -.1 -.1 .1 -.1 -.1 -.1 .1 .1 -.1 .1 .1 .1 .1 -.1 .1 .1'
    m=mujoco.MjModel.from_xml_string(f'<mujoco><asset><mesh name="cube" vertex="{vertices}"/></asset><worldbody><geom type="mesh" mesh="cube" group="2" rgba="1 1 1 0"/></worldbody></mujoco>')
    d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    distance,gid=physical_ray(m,d,[0,0,1],[0,0,-1])
    assert gid==0 and distance==pytest.approx(.9)

def test_physical_ray_intersects_transparent_heightfield():
    m=mujoco.MjModel.from_xml_string('<mujoco><asset><hfield name="flat" nrow="2" ncol="2" size=".2 .2 .1 .1"/></asset><worldbody><geom type="hfield" hfield="flat" group="2" rgba="1 1 1 0"/></worldbody></mujoco>')
    d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    distance,gid=physical_ray(m,d,[0,0,1],[0,0,-1])
    assert gid==0 and distance==pytest.approx(1.)

def test_physical_ray_skips_visuals_layout_deletions_self_and_out_of_range():
    m,d=fixture(True)
    # A deleted layout body's proxies are moved to group 5. Its hidden shape
    # should not block the ray; regular appearance meshes are group 1.
    blocker=m.geom('blocker').id
    for group in [1,5]:
        m.geom_group[blocker]=group
        distance,gid=physical_ray(m,d,[0,0,1.2],[0,0,-1],bodyexclude=m.body('scanner').id)
        assert m.geom_bodyid[gid]==m.body('box').id and distance==pytest.approx(.27)
    assert physical_ray(m,d,[0,0,1.2],[0,0,-1],bodyexclude=m.body('scanner').id,max_distance=.2)==(-1.,-1)

def test_scan_requires_consecutive_time_and_latches_only_after_dwell():
    sensor=BarcodeRead()
    for t in np.arange(0,.5,.05):assert not sensor.update(float(t),True,{})[0]
    assert sensor.update(.5,True,{})[0]
    assert sensor.update(.6,False,{})[0]
    fresh=BarcodeRead()
    for t in [0,.1,.2]:assert not fresh.update(t,True,{})[0]
    assert not fresh.update(.25,False,{})[0]
    for t in [.3,.4,.5,.6,.7]:assert not fresh.update(t,True,{})[0]
    assert fresh.update(.8,True,{})[0]

def test_duplicate_samples_and_gaps_cannot_accumulate_scan_time():
    sensor=BarcodeRead()
    for t in [0,0,0,.1,.1,.1,.4,.5,.6]:assert not sensor.update(t,True,{})[0]
    assert sensor.duration<.3
