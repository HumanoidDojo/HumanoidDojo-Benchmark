"""I10-only carton/arm friction; retain the original contact solver dynamics.

Explicit pairs avoid changing PALLET_upper_S21_1_15's support friction or any robot geom's
friction/priority. Solver mixing follows the installed MuJoCo 3.3 engine,
including its maximum (not summed) geom margin and gap.
"""
import copy
import xml.etree.ElementTree as ET

import numpy as np


PROFILE = 'i10-bimanual-box-friction-v1-20261125'
TASK_FIELD = 'i10_box_contact'
PAIR_PREFIX = 'I10_PALLET_upper_S21_1_15_arm_contact_'
GEOM_PREFIX = 'I10_contact_'
BODY = 'PALLET_upper_S21_1_15'
FRICTION = (3., .015, .002)
CONDIM = 6
ARM_PARTS = ('shoulder_', 'elbow_', 'wrist_', 'hand_')
_SOLIMP_DEFAULT = np.array([.9, .95, .001, .5, 2.])


def configure_task(scene, task):
    if scene == 'factory' and task.get('id') == 'I10':
        if BODY not in task.get('objects', []):
            raise ValueError('I10 carton contact profile requires PALLET_upper_S21_1_15')
        task[TASK_FIELD] = {
            'profile': PROFILE,
            'carton_body': BODY,
            'friction': list(FRICTION),
            'condim': CONDIM,
            'scope': 'PALLET_upper_S21_1_15 against existing bilateral G1 shoulder/elbow/wrist/hand collision geoms',
            'solver_parameters': 'preserve original geom priority/solmix mixing after SONIC setup',
        }


def _profile(task):
    profile = (task or {}).get(TASK_FIELD)
    if profile is None:
        return None
    if (task.get('id') != 'I10' or profile.get('profile') != PROFILE
            or profile.get('carton_body') != BODY
            or profile.get('friction') != list(FRICTION)
            or profile.get('condim') != CONDIM):
        raise ValueError('Invalid I10-only carton contact profile')
    return profile


def _arm_body(name):
    return any(name.startswith(f'g1_{side}_{part}')
               for side in ('left', 'right') for part in ARM_PARTS)


def _mix_parameters(first, second, minimum=1e-15):
    """Mirror mj_contactParam in MuJoCo 3.3.1, apart from friction/condim."""
    p1, p2 = first['priority'], second['priority']
    if p1 != p2:
        chosen = first if p1 > p2 else second
        solref, solimp = chosen['solref'].copy(), chosen['solimp'].copy()
    else:
        w1, w2 = first['solmix'], second['solmix']
        if w1 >= minimum and w2 >= minimum:
            mix = w1 / (w1 + w2)
        elif w1 < minimum and w2 < minimum:
            mix = .5
        else:
            mix = 0. if w1 < minimum else 1.
        r1, r2 = first['solref'], second['solref']
        solref = (mix*r1 + (1-mix)*r2 if r1[0] > 0 and r2[0] > 0
                  else np.minimum(r1, r2))
        solimp = mix*first['solimp'] + (1-mix)*second['solimp']
    return {
        'solref': solref,
        'solimp': solimp,
        'margin': max(first['margin'], second['margin']),
        'gap': max(first['gap'], second['gap']),
    }


def effective_pair_parameters(model, geom1, geom2):
    """Effective original dynamic-pair solver parameters, after adapter edits."""
    import mujoco
    rows = []
    for geom in (geom1, geom2):
        rows.append({
            'priority': int(model.geom_priority[geom]),
            'solmix': float(model.geom_solmix[geom]),
            'solref': model.geom_solref[geom].copy(),
            'solimp': model.geom_solimp[geom].copy(),
            'margin': float(model.geom_margin[geom]),
            'gap': float(model.geom_gap[geom]),
        })
    return _mix_parameters(*rows, minimum=mujoco.mjMINVAL)


def _xml_geoms(root):
    """Resolve geom defaults so the initial compiled pairs also match baseline."""
    classes = {'main': {}}

    def defaults(node, inherited):
        fields = dict(inherited)
        geom = node.find('geom')
        if geom is not None:
            fields.update(geom.attrib)
        name = node.get('class', 'main')
        classes[name] = fields
        for child in node.findall('default'):
            defaults(child, fields)

    for node in root.findall('default'):
        defaults(node, {})
    result = []

    def bodies(node, childclass='main'):
        childclass = node.get('childclass', childclass)
        for index, geom in enumerate(node.findall('geom')):
            geomclass = geom.get('class', childclass)
            if geomclass not in classes:
                raise ValueError(f'Unknown I10 contact geom default class: {geomclass}')
            fields = dict(classes[geomclass], **geom.attrib)
            result.append((node.get('name', ''), index, geom, fields))
        for body in node.findall('body'):
            bodies(body, childclass)

    bodies(root.find('worldbody'))
    return result


def _xml_parameters(fields):
    solimp = _SOLIMP_DEFAULT.copy()
    values = np.fromstring(fields.get('solimp', ''), sep=' ')
    solimp[:len(values)] = values
    return {
        'priority': int(fields.get('priority', '0')),
        'solmix': float(fields.get('solmix', '1')),
        'solref': np.fromstring(fields.get('solref', '.02 1'), sep=' '),
        'solimp': solimp,
        'margin': float(fields.get('margin', '0')),
        'gap': float(fields.get('gap', '0')),
    }


def apply_mujoco(root, task):
    """Add only reviewed explicit pairs, after every other task XML override."""
    if _profile(task) is None:
        return
    # Layout/region probes also apply task overrides to scene.xml (no robot).
    if not any(body.get('name', '').startswith('g1_') for body in root.findall('.//body')):
        return
    rows = _xml_geoms(root)
    active = lambda fields: int(fields.get('contype', '1')) or int(fields.get('conaffinity', '1'))
    boxes = [row for row in rows if row[0] == BODY and active(row[3])]
    arms = [row for row in rows if _arm_body(row[0]) and active(row[3])]
    if len(boxes) != 1 or not arms or not all(any(
            row[0].startswith(f'g1_{side}_') for row in arms) for side in ('left', 'right')):
        raise ValueError('I10 requires one PALLET_upper_S21_1_15 collision geom and bilateral existing arm collisions')
    contact = root.find('contact')
    if contact is None:
        contact = ET.SubElement(root, 'contact')
    for pair in list(contact.findall('pair')):
        if pair.get('name', '').startswith(PAIR_PREFIX):
            contact.remove(pair)
    existing = {frozenset((p.get('geom1'), p.get('geom2'))) for p in contact.findall('pair')}
    excluded = {frozenset((p.get('body1'), p.get('body2'))) for p in contact.findall('exclude')}
    box = boxes[0]
    friction = (FRICTION[0], FRICTION[0], FRICTION[1], FRICTION[2], FRICTION[2])
    for number, arm in enumerate(arms):
        # Explicit pairs bypass masks: retain the original mask permission.
        if frozenset((box[0], arm[0])) in excluded:
            continue
        if not ((int(box[3].get('contype', '1')) & int(arm[3].get('conaffinity', '1')))
                or (int(arm[3].get('contype', '1')) & int(box[3].get('conaffinity', '1')))):
            continue
        names = []
        for body, index, geom, fields in (box, arm):
            if not geom.get('name'):
                geom.set('name', f'{GEOM_PREFIX}{body}_{index}')
            names.append(geom.get('name'))
        if frozenset(names) in existing:
            raise ValueError(f'Unreviewed existing I10 carton/arm pair: {names}')
        params = _mix_parameters(_xml_parameters(box[3]), _xml_parameters(arm[3]))
        ET.SubElement(contact, 'pair', {
            'name': f'{PAIR_PREFIX}{number:02d}', 'geom1': names[0], 'geom2': names[1],
            'condim': str(CONDIM), 'friction': ' '.join(map(str, friction)),
            'solref': ' '.join(map(str, params['solref'])),
            'solreffriction': '0 0', 'solimp': ' '.join(map(str, params['solimp'])),
            'margin': str(params['margin']), 'gap': str(params['gap']),
        })


def sync_solver_parameters(model, task):
    """Reapply actual baseline solver mixing after SONIC's hand setup.

    The only changed contact coefficients are friction. No geom array or
    other pair is modified, including PALLET_upper_S21_1_15's pallet/cart/conveyor contacts.
    """
    if _profile(task) is None:
        return None
    if not any((model.body(body).name or '').startswith('g1_') for body in range(model.nbody)):
        return None
    pairs = []
    for pair in range(model.npair):
        if not (model.pair(pair).name or '').startswith(PAIR_PREFIX):
            continue
        g1, g2 = int(model.pair_geom1[pair]), int(model.pair_geom2[pair])
        b1, b2 = (model.body(int(model.geom_bodyid[g])).name for g in (g1, g2))
        if not ((b1 == BODY and _arm_body(b2)) or (b2 == BODY and _arm_body(b1))):
            raise ValueError('I10 explicit contact pair escaped its carton/arm scope')
        params = effective_pair_parameters(model, g1, g2)
        model.pair_solref[pair] = params['solref']
        model.pair_solimp[pair] = params['solimp']
        model.pair_margin[pair] = params['margin']
        model.pair_gap[pair] = params['gap']
        model.pair_solreffriction[pair] = 0
        pairs.append(model.pair(pair).name)
    if not pairs:
        raise ValueError('I10 carton friction profile is configured but explicit pairs are absent')
    return {**copy.deepcopy(task[TASK_FIELD]), 'pair_count': len(pairs),
            'pair_names': pairs, 'solver_sync': 'original dynamic geom mixing after SONIC hand priority'}
