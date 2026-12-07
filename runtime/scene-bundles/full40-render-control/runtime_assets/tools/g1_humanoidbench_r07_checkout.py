"""Bind R07 to the authored checkout tabletop and observed freezer opening."""
import copy
import hashlib
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


CONDITION_VERSION = 'r07-r01-com-settle-door-clearance-20261119'
DESTINATION = 'R01'
DOOR_COLLISION_VERSION = 'r07-temperature-display-clearance-20261119'


def _reviewed_box(body, position, half_size, label):
    """Locate an unchanged physical panel independently of export numbering."""
    matches = []
    for geom in (() if body is None else body.findall('geom')):
        if (geom.get('type') != 'box' or geom.get('group') != '2'
                or not (int(geom.get('contype', '1')) or int(geom.get('conaffinity', '1')))):
            continue
        pos = np.fromstring(geom.get('pos', ''), sep=' ')
        half = np.fromstring(geom.get('size', ''), sep=' ')
        quat = np.fromstring(geom.get('quat', '1 0 0 0'), sep=' ')
        if (pos.shape == (3,) and half.shape == (3,) and quat.shape == (4,)
                and np.allclose(pos, position, rtol=0, atol=1e-7)
                and np.allclose(half, half_size, rtol=0, atol=1e-7)
                and np.allclose(np.abs(quat), [1, 0, 0, 0], rtol=0, atol=1e-7)):
            matches.append(geom)
    if len(matches) != 1:
        raise ValueError(f'R07 {label} requires exactly one reviewed collidable panel; found {len(matches)}')
    return matches[0]


def _door_collision_clearance(task):
    """Trim the display proxy's front face away from the closed door frame.

    The source display box overlaps the upper door crossbar and injects an
    opening impulse on the first physics step. Retain its rear face and all
    other dimensions; only the invisible proxy's frontmost 3 mm is inset.
    """
    from humanoidbench.env import ROOT

    path = ROOT/'scenes/retail/scene_g1.xml'
    root = ET.parse(path).getroot()
    expected = {
        'display': ([5.1222946e-7, -.38400006, 1.91],
                    [.060000006, .006000001, .022500001]),
        'door': ([.49000028, -6.0430153e-8, 1.88],
                 [.49000007, .022500003, .025]),
    }
    geom = _reviewed_box(root.find('.//body[@name="R06"]'), *expected['display'], 'display')
    door = _reviewed_box(root.find('.//body[@name="R06_hinge"]'), *expected['door'], 'door crossbar')
    parsed = {}
    for name, node in (('display', geom), ('door', door)):
        if (node is None or node.get('type') != 'box'
                or node.get('group') != '2'
                or not (int(node.get('contype', '1'))
                        or int(node.get('conaffinity', '1')))):
            raise ValueError('R07 door clearance requires the reviewed collidable display/frame boxes')
        pos = np.fromstring(node.get('pos', ''), sep=' ')
        half = np.fromstring(node.get('size', ''), sep=' ')
        if (pos.shape != (3,) or half.shape != (3,)
                or not np.allclose(pos, expected[name][0], rtol=0, atol=1e-7)
                or not np.allclose(half, expected[name][1], rtol=0, atol=1e-7)):
            raise ValueError('R07 display/frame geometry changed; review the door clearance correction')
        parsed[name] = pos, half
    pos, half = parsed['display']
    inset = .003
    pos[1] += inset/2
    half[1] -= inset/2
    task.setdefault('collision_geom_overrides', {})[geom.get('name')] = {
        'pos': pos.tolist(), 'size': half.tolist(),
    }
    task['door_collision_profile'] = {
        'version': DOOR_COLLISION_VERSION,
        'display_geom': geom.get('name'), 'door_frame_geom': door.get('name'),
        'display_front_face_inset_m': inset,
        'display_proxy_pos': pos.tolist(),
        'display_proxy_half_size': half.tolist(),
        'scope': 'R07 display collision proxy only; rear face, visual assets and door dynamics retained',
        'source_sha256': task['source_sha256'],
        'source_xml_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _checkout_region(task):
    """Read the explicit support panel, never the whole checkout/POS AABB.

    The panel identity is intentional. If a scene export replaces it, require
    review rather than silently treating a screen or peripheral as a table.
    Coordinates follow the current authored scene revision, like the other
    local task hooks; no reset poses or geometry edits are replayed.
    """
    from humanoidbench.env import ROOT

    path = ROOT/'scenes/retail/scene_g1.xml'
    body = ET.parse(path).find(f'.//body[@name="{DESTINATION}"]')
    geom = _reviewed_box(body, [0., 0., .89311111], [1.02, .41999996, .016888887], 'checkout tabletop')
    support_geom = geom.get('name')
    if (geom is None or geom.get('type') != 'box'
            or not (int(geom.get('contype', '1')) or int(geom.get('conaffinity', '1')))):
        raise ValueError('R07 checkout requires its explicit collidable tabletop panel')
    center = np.fromstring(geom.get('pos', '0 0 0'), sep=' ')
    half = np.fromstring(geom.get('size', ''), sep=' ')
    quat = np.fromstring(geom.get('quat', '1 0 0 0'), sep=' ')
    if (center.shape != (3,) or half.shape != (3,) or quat.shape != (4,)
            or not all(np.isfinite(a).all() for a in (center, half, quat))
            or not (half > 0).all() or np.linalg.norm(quat) <= 0):
        raise ValueError('R07 checkout tabletop has invalid box geometry')
    rotation = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
    if (not np.allclose(np.abs(rotation), np.eye(3), atol=1e-5)
            or min(half[:2]) <= .2 or half[2] >= .05):
        raise ValueError('R07 checkout support is no longer a horizontal tabletop')
    extent = np.abs(rotation) @ half
    lo, hi = center-extent, center+extent
    floor = float(hi[2])
    # Match the authored placement convention: a 2 cm inset from the panel
    # edges, with free space above it. This panel defines the region, while
    # support follows the ordinary destination-body contact/height predicates.
    lo[:2] += .02
    hi[:2] -= .02
    lo[2], hi[2] = floor, floor+.6
    profile = {
        'target_object': DESTINATION,
        'support_geom': support_geom,
        'support_top_m': floor,
        'coordinate_frame': 'target_body_local',
        'coverage': 'bottle_com_on_checkout_tabletop_region',
        'partial_overhang_allowed': True,
        'support_policy': 'destination_body_with_standard_placement_tolerances',
        'source_sha256': task['source_sha256'],
        'source_xml': 'scenes/retail/scene_g1.xml',
        'source_xml_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    # A separate source hash records the geometry used by this condition;
    # task['source_sha256'] remains the upstream authoring revision.
    return {'local_min': lo.tolist(), 'local_max': hi.tolist(),
            'support_geom': support_geom}, profile


def configure_task(scene, task):
    if scene != 'retail' or task['id'] != 'R07':
        return
    if task['objects'][:2] != ['R06_hinge', 'R12']:
        raise ValueError('R07 source door/bottle binding changed; review checkout condition')
    _door_collision_clearance(task)
    region, profile = _checkout_region(task)
    task['objects'] = ['R06_hinge', 'R12', DESTINATION]
    task['goals'] = copy.deepcopy(task.get('goals', {}))
    placement = task['goals'].setdefault('placement', {})
    placement.pop('R02', None)
    placement[DESTINATION] = region
    task['checkout_placement'] = profile
    task['scoring_condition_version'] = CONDITION_VERSION
    task['instruction'] = '抓把手打开冰柜门，取出指定饮料瓶，放到R01收银台上，松手并保持稳定。'
    task['terminal_description'] = (
        '实际观察到手与冰柜门把手接触，且门达到统一可取开度；'
        '不限制首次抓到把手时的门角度。取出同一个指定饮料瓶，'
        '瓶子质心位于R01收银台范围内，允许横放瓶身小幅伸出台边；'
        '由R01收银台承重并满足正常放置高度容差，'
        '双手松开后稳定保持1秒即可成功；不要求关门。')
    task['failure_description'] = (
        '没有观察到真实把手接触、门开度不足、取错瓶或没有有效取瓶均不算成功；'
        '放到旧R02柜台、瓶子质心超出R01收银台放置范围或超出正常高度容差、未由R01收银台承重、'
        '未松手或未稳定1秒均不算成功；机器人跌倒及违规碰撞仍按通用规则判定。')
    task['stages'] = ['抓把手打开冰柜门', '取出指定饮料瓶', '搬至R01收银台', 'R01收银台放稳并松手']
    task['scoring_phase_descriptions'] = {
        'R07-01': {
            'name': '抓把手打开冰柜门',
            'completion': '实际观察到手接触门把手，门达到统一可取开度；不限制首次把手接触时的角度。',
            'failure': '没有真实把手接触证据，或门未达到统一可取开度。',
        },
        'R07-02': {
            'name': '取出指定饮料瓶',
            'completion': '完成开门后有效抓持指定R12饮料瓶，并从原支撑位置取出。',
            'failure': '取错瓶、未形成有效抓持或没有取出指定R12饮料瓶。',
        },
        'R07-03': {
            'name': '搬至R01收银台',
            'completion': '将同一个R12饮料瓶搬到R01收银台上方，使瓶子质心对准可放置范围。',
            'failure': '未到达R01收银台放置范围，或搬运保持时间不足。',
        },
        'R07-04': {
            'name': 'R01收银台放稳并松手',
            'completion': 'R12饮料瓶质心在R01收银台放置范围内，允许瓶身小幅伸出台边；由R01收银台承重且高度合格，双手松开后稳定1秒；不要求关门。',
            'failure': '放错柜台、瓶子质心超出收银台放置范围或高度超限、没有R01收银台承重、未松手或未稳定1秒。',
        },
    }
