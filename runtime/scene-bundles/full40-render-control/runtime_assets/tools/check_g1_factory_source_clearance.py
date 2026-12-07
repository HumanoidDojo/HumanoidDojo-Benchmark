"""Factory acquisition must clear the actual source-box rim.

Uses solved MuJoCo hand/object contacts at controlled fixture poses. This checks
scoring semantics only and does not claim an autonomous robot transfer rollout.
"""
import json

import mujoco

from check_g1_scoring_observer import toy, sample, set_free
from g1_scoring_observer import SceneScoringObserver

XML = '''<mujoco><worldbody>
  <body name="source" pos="1 1 .3">
    <geom name="source_floor" type="box" pos="0 0 .006" size=".3 .175 .006"/>
    <geom name="source_left" type="box" pos="-.294 0 .036" size=".006 .175 .036"/>
    <geom name="source_right" type="box" pos=".294 0 .036" size=".006 .175 .036"/>
    <geom name="source_front" type="box" pos="0 -.169 .036" size=".288 .006 .036"/>
    <geom name="source_back" type="box" pos="0 .169 .036" size=".288 .006 .036"/>
  </body>
  <body name="destination" pos="2 1 .3">
    <geom name="dest_floor" type="box" pos="0 0 .006" size=".3 .175 .006"/>
    <geom name="dest_left" type="box" pos="-.294 0 .036" size=".006 .175 .036"/>
    <geom name="dest_right" type="box" pos=".294 0 .036" size=".006 .175 .036"/>
    <geom name="dest_front" type="box" pos="0 -.169 .036" size=".288 .006 .036"/>
    <geom name="dest_back" type="box" pos="0 .169 .036" size=".288 .006 .036"/>
  </body>
  <body name="part" pos="1 1 .327"><freejoint/>
    <geom name="part_collision" type="box" size=".04 .025 .015" mass=".2"/>
  </body>
  <body name="cart" pos="2 1 .15"><geom type="box" size=".4 .3 .01"/></body>
  <body name="g1_pelvis" pos="2 2 .8"/>
  <body name="g1_left_hand_palm_link" pos="2 2 1">
    <geom name="palm_collision" type="box" size=".04 .018 .012"/>
  </body>
</worldbody></mujoco>'''


def checks():
    passed=[]
    for tid in ('I11','I12','I13'):
        e=toy(XML,tid,['part','destination','source','cart'],goals={
            'placement':{'destination':{'local_min':[-.286,-.161,.012],
                                        'local_max':[.286,.161,.24]}}})
        ob=SceneScoringObserver(e,dict(sample_hz=100,grasp_hold_s=.10)).start()
        sample(ob,0.)
        hand=e.model.body('g1_left_hand_palm_link').id
        # 41 mm lift, no environment load, and real hand contact. The object's
        # bottom is still 19 mm below the actual 72 mm source-box rim.
        set_free(e,'part',(1,1,.368))
        e.model.body_pos[hand]=[1,.958,.368]
        mujoco.mj_forward(e.model,e.data)
        for tick in range(1,10):
            result=sample(ob,tick*.05)
        ev=result['phases'][tid+'-01']['evidence']
        assert ev['lift_m']>.04 and ev['no_environment_support'],ev
        assert ev['contact_sides']==['left'],ev
        assert not result['phases'][tid+'-01']['complete'],(tid,result)
        passed.append(tid+'_held_lift_inside_source_rim_rejected')
        # The entire collision envelope now clears the real rim by 18 mm.
        set_free(e,'part',(1,1,.405))
        e.model.body_pos[hand]=[1,.958,.405]
        mujoco.mj_forward(e.model,e.data)
        for tick in range(10,16):
            result=sample(ob,tick*.05)
        assert result['phases'][tid+'-01']['complete'],(tid,result)
        passed.append(tid+'_full_source_rim_clearance_accepted')
    return dict(status='passed',scope=__doc__.strip(),checks=passed)


if __name__=='__main__':
    print(json.dumps(checks(),ensure_ascii=False,indent=2))
