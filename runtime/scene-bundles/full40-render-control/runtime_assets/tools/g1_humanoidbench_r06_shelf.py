"""Bind R09 to the two center boxes between the lowest-shelf cola groups."""
from functools import lru_cache
import json

import mujoco
import numpy as np


CONDITION_VERSION = 'r09-two-center-lowest-shelf-boxes-20261119'
SOURCE_SHELF = 'R03'
BOTTOM_TOLERANCE_M = .02
# Left to right in the six-box group between the cola bottles. Only its
# center two are accepted; freeze identities before any live manipulation.
ACCEPTED_BOXES = ('SHOP_STOCK_008', 'R11')


@lru_cache(maxsize=4)
def _candidates(source_sha256, xml_mtime, catalog_mtime, reference, reset, layout):
    """Freeze membership from the authored/reset state, never live positions.

    The revision and mtimes invalidate cached geometry after scene exports.
    Reset/layout keys also account for local task pose preferences. The source
    SceneEnv uses humanoidbench.tasks directly, so loading it cannot recurse
    through the local task configuration hook.
    """
    from humanoidbench.env import SceneEnv
    from humanoidbench.execution.geometry import Geometry

    with SceneEnv('retail', task='R09') as env:
        env.task['reset'] = json.loads(reset)
        env.task['layout'] = json.loads(layout)
        env.reset()
        geometry = Geometry(env)
        shelf_lo, shelf_hi = geometry.bounds(SOURCE_SHELF)
        reference_lo, _ = geometry.bounds(reference)
        selected = []
        for row in env.catalog.get('movable', []):
            if row.get('asset') != 'product_box':
                continue
            name = row.get('body', row['id'])
            lo, hi = geometry.bounds(name)
            if abs(float(lo[2]-reference_lo[2])) > BOTTOM_TOLERANCE_M:
                continue
            # Require the whole box footprint on the original source shelf.
            # This excludes the other rack without hard-coding its position.
            if np.any(lo[:2] < shelf_lo[:2]-.005) or np.any(hi[:2] > shelf_hi[:2]+.005):
                continue
            body = env.model.body(name).id
            joint = int(env.model.body_jntadr[body])
            if joint < 0 or env.model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                raise ValueError(f'R09 bottom-shelf product box is not movable: {name}')
            selected.append(name)
        if reference not in selected:
            raise ValueError('R09 reference box is not on the original source shelf')
        missing = set(ACCEPTED_BOXES)-set(selected)
        if missing:
            raise ValueError(f'R09 designated middle boxes are not on the lowest source shelf: {sorted(missing)}')
        return ACCEPTED_BOXES


def configure_task(scene, task):
    if scene != 'retail' or task['id'] != 'R09':
        return
    from humanoidbench.env import ROOT

    folder = ROOT/'scenes/retail'
    # Preserve the original [source, destination] indices used by placement,
    # randomization and rendering. Scoring separately resolves one candidate.
    task['scoring_candidates'] = list(_candidates(
        task['source_sha256'], (folder/'scene.xml').stat().st_mtime_ns,
        (folder/'interaction_catalog.json').stat().st_mtime_ns,
        task['objects'][0],
        json.dumps(task.get('reset', {}), sort_keys=True),
        json.dumps(task.get('layout', {}), sort_keys=True)))
    task['scoring_condition_version'] = CONDITION_VERSION
    task['instruction'] = '从货架最下层两侧可乐区域之间正中间的2个盒装商品中任选一个，放到靠墙购物篮里。'
    task['terminal_description'] = (
        '只接受货架最下层两侧可乐区域之间那组盒装商品中正中间的2个，任选其中一个即可；'
        '抓取、搬运和入篮三个阶段必须使用同一个盒子。'
        '盒子位于靠墙购物篮范围内并由篮底实际承重，允许盒顶突出开放篮口；'
        '双手松开后稳定保持1秒即可成功。')
    task['failure_description'] = (
        '正中间指定2个之外的盒子、瓶子、其他层或另一货架的商品不属于本任务候选；'
        '抓取和入篮使用不同盒子、放错篮子、未由篮底承重、未松手或未稳定1秒均不算成功；'
        '机器人跌倒及违规碰撞等仍按通用失败规则判定。')
    task['stages'] = ['抓取底层正中间两盒之一', '将同一个盒子搬到靠墙购物篮', '入篮放稳并松手']
    task['scoring_phase_descriptions'] = {
        'R09-01': {
            'name': '抓取底层正中间两盒之一',
            'completion': '有效抓持并取出货架最下层两侧可乐区域之间正中间2个盒装商品中的任意一个，后续阶段继续使用同一个盒子。',
            'failure': '未抓起正中间指定2个盒装商品之一，或抓取保持时长不足。',
        },
        'R09-02': {
            'name': '将同一个盒子搬到购物篮',
            'completion': '把已抓取的同一个底层方盒搬到靠墙购物篮上方并对准篮内范围。',
            'failure': '同一个盒子未到达靠墙购物篮上方，或搬运保持时长不足。',
        },
        'R09-03': {
            'name': '同一个盒子入篮放稳并松手',
            'completion': '同一个盒子位于篮内范围、由篮底实际承重，允许突出开放篮口；双手松开后稳定1秒。',
            'failure': '使用不同盒子、放错篮子、未由篮底承重、未松手或未稳定1秒。',
        },
    }
