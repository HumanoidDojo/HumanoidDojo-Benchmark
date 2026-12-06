"""Bind R05 placement to the original shelf tier's usable supporting surface."""
import copy
import math
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


CONDITION_VERSION = 'r05-upright-full-empty-tier-20261116'


def _box(geom):
    """Return body-local bounds; reject tilted panels rather than guess a tier."""
    center = np.fromstring(geom.get('pos', '0 0 0'), sep=' ')
    half = np.fromstring(geom.get('size', ''), sep=' ')
    quat = np.fromstring(geom.get('quat', '1 0 0 0'), sep=' ')
    if center.shape != (3,) or half.shape != (3,) or quat.shape != (4,):
        raise ValueError('R05 shelf panel has invalid box geometry')
    rotation = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
    if not np.allclose(np.abs(rotation), np.eye(3), atol=1e-5):
        raise ValueError('R05 shelf panels changed orientation; review placement region')
    extent = np.abs(rotation) @ half
    return {'name': geom.get('name'), 'lo': center-extent,
            'hi': center+extent, 'half': half}


def _shelf_region(task):
    from humanoidbench.env import ROOT
    target = task['objects'][1]
    goal = task['goals']['placement'][target]
    body = ET.parse(ROOT/'scenes/retail/scene_g1.xml').find(
        f'.//body[@name="{target}"]')
    if body is None:
        raise ValueError('R05 destination shelf is absent from source scene')
    boxes = [_box(geom) for geom in body.findall('geom')
             if geom.get('type') == 'box'
             and (geom.get('contype', '1') != '0'
                  or geom.get('conaffinity', '1') != '0')]
    horizontal = [box for box in boxes
                  if box['half'][2] < .05 and min(box['half'][:2]) > .2]
    old_floor = float(goal['local_min'][2])
    panels = [box for box in horizontal if abs(box['hi'][2]-old_floor) < .01]
    if len(panels) != 1:
        raise ValueError('R05 original placement height does not identify one shelf tier')
    support = panels[0]
    lo, hi = support['lo'].copy(), support['hi'].copy()
    floor = float(support['hi'][2])
    above = [box for box in horizontal if box['lo'][2] > floor+.05]
    if not above:
        raise ValueError('R05 target tier has no upper shelf panel')
    hi[2] = min(box['lo'][2] for box in above)
    lo[2] = floor

    # Full usable tier on the authored approach side, excluding the back and
    # side panels. The source goal selects the side, not its old small box.
    side_panels = [box for box in boxes if box['half'][0] < .05
                   and box['half'][1] > .2 and box['half'][2] > .2
                   and box['lo'][2] < floor < box['hi'][2]]
    mid_x = (lo[0]+hi[0])/2
    left = [box for box in side_panels if box['hi'][0] < mid_x]
    right = [box for box in side_panels if box['lo'][0] > mid_x]
    if not left or not right:
        raise ValueError('R05 shelf side panels do not bound the target tier')
    lo[0] = max(lo[0], max(box['hi'][0] for box in left))
    hi[0] = min(hi[0], min(box['lo'][0] for box in right))
    back_panels = [box for box in boxes if box['half'][1] < .05
                   and box['half'][0] > .2 and box['half'][2] > .2
                   and box['lo'][2] < floor < box['hi'][2]]
    if len(back_panels) != 1:
        raise ValueError('R05 shelf requires one separating back panel')
    back = back_panels[0]
    old_y = (float(goal['local_min'][1])+float(goal['local_max'][1]))/2
    if old_y < back['lo'][1]:
        hi[1] = min(hi[1], back['lo'][1])
        approach_side = 'negative_local_y'
    elif old_y > back['hi'][1]:
        lo[1] = max(lo[1], back['hi'][1])
        approach_side = 'positive_local_y'
    else:
        raise ValueError('R05 original placement region overlaps the shelf back panel')
    if not np.all(lo < hi):
        raise ValueError('R05 shelf target has no usable volume')
    return target, lo.tolist(), hi.tolist(), {
        'support_geom': support['name'],
        'support_top_m': floor,
        'ceiling_bottom_m': float(hi[2]),
        'target_object': target,
        'coordinate_frame': 'target_body_local',
        'approach_side': approach_side,
        'upright_cos': math.cos(math.radians(15)),
        'upright_axis': 'positive_local_z_aligned_with_world_z',
        'coverage': 'base_center_on_actual_shelf',
    }


def configure_task(scene, task):
    if scene != 'retail' or task['id'] != 'R05':
        return
    target, lo, hi, profile = _shelf_region(task)
    task['goals'] = copy.deepcopy(task['goals'])
    task['goals']['placement'][target] = {'local_min': lo, 'local_max': hi}
    task['shelf_placement'] = profile
    task['scoring_condition_version'] = CONDITION_VERSION
    task['instruction'] = '把柜台饮料瓶竖直放在身后指定货架的目标空层，松手并保持稳定。'
    task['terminal_description'] = (
        '饮料瓶底部中心位于指定货架目标空层的可用板面内，由该层板实际承重；'
        '瓶口朝上，与竖直方向夹角不超过15度，瓶身不穿过上层板；'
        '双手松开后稳定保持1秒即可成功，不再要求放进原来的小预留框。')
    task['failure_description'] = (
        '掉落、放错货架或层板、未松手或未稳定直立均不算成功；'
        '机器人跌倒及违规碰撞等仍按通用失败规则判定。')
    task['stages'] = ['柜台抓瓶', '到达身后货架目标空层', '竖直放稳并松手']
    task['scoring_phase_descriptions'] = {
        'R05-01': {
            'name': '抓起柜台饮料瓶',
            'completion': '建立有效抓持并把饮料瓶从柜台支撑面抬起。',
            'failure': '没有抓住或未从柜台抬起。',
        },
        'R05-02': {
            'name': '到达货架目标空层',
            'completion': '将饮料瓶带到指定货架目标空层；已在该层竖直松手放稳也可证明到达。',
            'failure': '饮料瓶未到达指定货架目标空层。',
        },
        'R05-03': {
            'name': '对准目标空层',
            'completion': '将饮料瓶对准目标空层的可用板面；已在该层竖直松手放稳也可证明对齐。',
            'failure': '饮料瓶未对准指定货架目标空层。',
        },
        'R05-04': {
            'name': '竖直放稳并松手',
            'completion': '指定层板实际承重，瓶底中心在可用板面内，瓶口朝上且倾斜不超过15度，双手松开后稳定1秒。',
            'failure': '放错层、没有层板承重、未松手、侧躺或倒置，或未稳定1秒。',
        },
    }
