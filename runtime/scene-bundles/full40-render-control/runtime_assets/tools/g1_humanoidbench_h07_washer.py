"""Complete H07's fixed front panel around its existing round drum opening.

The source frame leaves a rectangular gap around a circular visual aperture.
Convex sectors fill only that gap, retaining the aperture, door and source looks.
"""
import math
import xml.etree.ElementTree as ET

import numpy as np

PROFILE = 'h07-washer-front-panel-collision-20261121'
FIELD = 'washer_front_collision_profile'
SECTORS = 48
OPENING_RADIUS = .206
CENTER_Z = .44
EXPECTED_PANELS = {
    'washer_front0.1': ([0., -.335, .1], [.322, .02, .075]),
    'washer_front0.79': ([0., -.335, .79], [.322, .02, .075]),
    'washer_frame-0.275': ([-.275, -.335, .44], [.048, .02, .265]),
    'washer_frame0.275': ([.275, -.335, .44], [.048, .02, .265]),
}


def configure_task(scene, task):
    if scene != 'reference_apartment' or task['id'] != 'H07':
        return
    if task.get('objects') != ['washer_door_0']:
        raise ValueError('H07 washer door binding changed; review front panel collision')
    task[FIELD] = dict(version=PROFILE, opening_radius_m=OPENING_RADIUS,
                       opening_center_z_m=CENTER_Z, convex_sectors=SECTORS,
                       scope='Fixed washer front panel collision only')


def _clip(points, normal, boundary):
    """Intersect a convex XZ polygon with dot(normal, p) >= boundary."""
    if not points:
        return []
    result = []
    previous = np.asarray(points[-1])
    a = float(previous @ normal-boundary)
    for point in points:
        point = np.asarray(point)
        b = float(point @ normal-boundary)
        if (a >= 0.) != (b >= 0.):
            result.append(previous+(point-previous)*(a/(a-b)))
        if b >= 0.:
            result.append(point)
        previous, a = point, b
    return result


def sector_polygons():
    # Existing side/top/bottom proxies bound this missing rectangular area.
    rectangle = [(-.227, .175-CENTER_Z), (.227, .175-CENTER_Z),
                 (.227, .715-CENTER_Z), (-.227, .715-CENTER_Z)]
    result = []
    half = math.pi/SECTORS
    for index in range(SECTORS):
        angle = 2*math.pi*index/SECTORS
        low, high = angle-half, angle+half
        points = _clip(rectangle, np.array([-math.sin(low), math.cos(low)]), 0.)
        points = _clip(points, np.array([math.sin(high), -math.cos(high)]), 0.)
        # The tangent plane keeps every added vertex outside the true opening.
        points = _clip(points, np.array([math.cos(angle), math.sin(angle)]), OPENING_RADIUS)
        if len(points) < 3:
            continue
        points = np.asarray(points)
        area = .5*abs(float(points[:, 0] @ np.roll(points[:, 1], -1)
                              - points[:, 1] @ np.roll(points[:, 0], -1)))
        if area > 1e-10:
            result.append((index, points))
    return result


def apply_mujoco(root, task):
    profile = (task or {}).get(FIELD)
    if profile is None:
        return
    if task.get('id') != 'H07' or profile.get('version') != PROFILE:
        raise ValueError('Unsupported H07 washer collision profile')
    body = root.find('.//body[@name="washer"]')
    if body is None:
        raise ValueError('Missing H07 fixed washer body')
    for name, (position, size) in EXPECTED_PANELS.items():
        geom = body.find(f'geom[@name="{name}"]')
        if (geom is None or geom.get('type') != 'box' or geom.get('group') != '2'
                or not int(geom.get('contype', '1'))
                or not int(geom.get('conaffinity', '1'))
                or not np.allclose(np.fromstring(geom.get('pos', ''), sep=' '), position, atol=1e-7, rtol=0)
                or not np.allclose(np.fromstring(geom.get('size', ''), sep=' '), size, atol=1e-7, rtol=0)):
            raise ValueError(f'H07 source front panel changed: {name}')
    asset = root.find('asset')
    if asset is None:
        raise ValueError('H07 source has no mesh asset section')
    for index, points in sector_polygons():
        name = f'hb_h07_washer_front_{index:02d}'
        if root.find(f'.//geom[@name="{name}"]') is not None:
            raise ValueError('H07 front panel collision applied twice')
        n = len(points)
        vertices = [[float(x), y, float(z+CENTER_Z)]
                    for y in (-.355, -.315) for x, z in points]
        faces = []
        for j in range(1, n-1):
            faces.extend([[0, j, j+1], [n, n+j+1, n+j]])
        for j in range(n):
            k = (j+1) % n
            faces.extend([[j, j+n, k+n], [j, k+n, k]])
        ET.SubElement(asset, 'mesh', name=name+'_mesh',
                      vertex=' '.join(format(v, '.17g') for row in vertices for v in row),
                      face=' '.join(str(v) for row in faces for v in row))
        ET.SubElement(body, 'geom', name=name, type='mesh', mesh=name+'_mesh',
                      mass='0', contype='1', conaffinity='1', group='2', rgba='0 0 0 0',
                      friction='1.1 .01 .0005')
