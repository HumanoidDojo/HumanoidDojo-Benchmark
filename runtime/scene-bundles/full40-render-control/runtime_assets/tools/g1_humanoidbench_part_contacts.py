"""I11 contact budget: detailed robot grasp, simple environment support.

Original mass/inertia and visual meshes are retained. Two cylinders approximate
the sprocket's disc and hub against scenery (including a filled central bore).
Four small pads on either end provide stable multi-point planar support.
Robot contacts retain all 80 authored convex pieces, including the bore/teeth.
"""
import xml.etree.ElementTree as ET

ROBOT = 1 << 20
DETAIL = 1 << 21
ENVIRONMENT = 1 << 22
BITS = ROBOT | DETAIL | ENVIRONMENT
SOURCE_SHA256 = 'ef33fe4596360e53631a4c9cd533615c3c77d458dc8dfe6b4f800869fb21042f'


def configure(scene, row):
    if scene != 'factory' or row['id'] not in ('I01', 'I02', 'I03'):
        return
    retained = row['source_inventory']['retained']
    row['part_friction_profile'] = dict(
        version='bins-4-5-6-friction-v2',
        bodies=[name for tray in (4, 5, 6) for name in retained[f'F31_bin_{tray}']],
        sliding_friction=2.0, priority=3,
        body_sliding_friction={name: 3.0 for name in retained['F31_bin_5']})
    if row['id'] not in ('I01', 'I11'):
        return
    # These dimensions belong to the current IPD sprocket export. A new asset
    # revision must use its original collision shapes until revalidated.
    if row.get('source_sha256') != SOURCE_SHA256:
        row['part_contact_profile_status'] = 'skipped_source_changed'
        return
    row['part_contact_profile'] = dict(
        version='i11-padded-cylinder-support-v4',
        source_sha256=SOURCE_SHA256,
        detailed_robot_bodies=list(row['scoring_candidates']),
        environment_proxy='disc and hub cylinders; bore filled for scenery contacts only',
        environment_condim=3,
        gear_sliding_friction=row['part_friction_profile']['sliding_friction'],
        gear_priority=row['part_friction_profile']['priority'],
        cylinders=[dict(radius=.04075, z_min=.0015, z_max=.024),
                   dict(radius=.02880, z_min=.024, z_max=.0404)],
        pads=[dict(radius=.002, position=[x,y,z])
              for radius,z in ((.026,.00163),(.020,.04027))
              for x,y in ((radius,0.),(-radius,0.),(0.,radius),(0.,-radius))])


def record_profile(row):
    if row.get('part_contact_profile'):
        row['physics_profile']['part_contacts'] = row['part_contact_profile']
    if row.get('part_friction_profile'):
        row['physics_profile']['part_friction'] = row['part_friction_profile']


def apply_friction(root, task):
    profile = (task or {}).get('part_friction_profile')
    if not profile:
        return
    targets = set(profile['bodies'])
    default_geom = root.find('default/geom')
    default_friction = (default_geom.get('friction', '1 .005 .0001')
                        if default_geom is not None else '1 .005 .0001')
    found = set()
    for body in root.findall('.//body'):
        if body.get('name') not in targets:
            continue
        for geom in body.findall('geom'):
            if not (int(geom.get('contype', '1')) or int(geom.get('conaffinity', '1'))):
                continue
            friction = geom.get('friction', default_friction).split()
            friction[0] = str(profile.get('body_sliding_friction', {}).get(
                body.get('name'), profile['sliding_friction']))
            geom.set('friction', ' '.join(friction))
            geom.set('priority', str(profile['priority']))
            found.add(body.get('name'))
    if found != targets:
        raise ValueError(f'Missing bin part collision bodies: {targets-found}')


def apply(root, task):
    apply_friction(root, task)
    profile = (task or {}).get('part_contact_profile')
    if not profile:
        return
    targets = set(profile['detailed_robot_bodies'])
    default_geom = root.find('default/geom')
    default_friction = (default_geom.get('friction', '1 .005 .0001')
                        if default_geom is not None else '1 .005 .0001')
    found = set()
    # Explicit pairs bypass bitmasks; fail rather than double-count a target.
    target_geoms = {g.get('name') for b in root.findall('.//body')
                    if b.get('name') in targets for g in b.findall('geom')}
    for pair in root.findall('contact/pair'):
        if pair.get('geom1') in target_geoms or pair.get('geom2') in target_geoms:
            raise ValueError('I11 contact profile requires implicit target collisions')
    for body in root.findall('.//body'):
        name = body.get('name', '')
        for geom in body.findall('geom'):
            kind, affinity = int(geom.get('contype', '1')), int(geom.get('conaffinity', '1'))
            if not (kind or affinity):
                continue
            if (kind | affinity) & BITS:
                raise ValueError('Reserved I11 collision mask bits already used')
            if name in targets:
                geom.set('contype', str(DETAIL))
                geom.set('conaffinity', str(ROBOT))
                if 'gear_sliding_friction' in profile:
                    friction = geom.get('friction', default_friction).split()
                    friction[0] = str(profile['gear_sliding_friction'])
                    geom.set('friction', ' '.join(friction))
                    geom.set('priority', str(profile['gear_priority']))
            elif name.startswith('g1_'):
                geom.set('contype', str(kind | ROBOT))
                geom.set('conaffinity', str(affinity | DETAIL))
            else:
                geom.set('contype', str(kind | ENVIRONMENT))
        if name in targets:
            found.add(name)
            proxy_friction = f"{profile.get('gear_sliding_friction', 1.05)} .01 .0005"
            proxy_priority = str(profile.get('gear_priority', 1))
            for i, cylinder in enumerate(profile['cylinders']):
                low, high = cylinder['z_min'], cylinder['z_max']
                ET.SubElement(body, 'geom', name=f'{name}_environment_support_{i}',
                    type='cylinder', pos=f'0 0 {(low+high)/2}',
                    size=f"{cylinder['radius']} {(high-low)/2}", mass='0', group='2',
                    rgba='0 0 0 0', contype=str(ENVIRONMENT), conaffinity=str(ENVIRONMENT),
                    condim=str(profile['environment_condim']), priority=proxy_priority, friction=proxy_friction)
            for i, pad in enumerate(profile['pads']):
                ET.SubElement(body, 'geom', name=f'{name}_environment_pad_{i}',
                    type='sphere', pos=' '.join(map(str,pad['position'])),
                    size=str(pad['radius']), mass='0', group='2', rgba='0 0 0 0',
                    contype=str(ENVIRONMENT), conaffinity=str(ENVIRONMENT),
                    condim=str(profile['environment_condim']), priority=proxy_priority, friction=proxy_friction)
    # Worldbody geoms (e.g. the floor) are not covered by the body traversal.
    for geom in root.findall('worldbody/geom'):
        kind, affinity = int(geom.get('contype', '1')), int(geom.get('conaffinity', '1'))
        if kind or affinity:
            if (kind | affinity) & BITS:
                raise ValueError('Reserved I11 world collision mask bits already used')
            geom.set('contype', str(kind | ENVIRONMENT))
    if found != targets:
        raise ValueError(f'Missing I11 contact target bodies: {targets-found}')
