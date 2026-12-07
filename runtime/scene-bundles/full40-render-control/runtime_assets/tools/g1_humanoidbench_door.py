"""I06 fixed lever, in the F07 hinge body frame (metres)."""
from pathlib import Path
import xml.etree.ElementTree as ET

KICKPLATE = Path(__file__).resolve().parent / 'assets/factory/I06_kickplate.obj'
DOOR_BODY = 'F07_hinge'
ADDED_LEAF_MASS_KG = 20.0
HANDLE_HEIGHT_M = .99968
BAR_CENTER = (.803, -.1275, HANDLE_HEIGHT_M)
BAR_HALF_SIZE = (.075, .015, .020)
BASE_CENTER = (.878, -.090, HANDLE_HEIGHT_M)
BASE_RADIUS = .025
BASE_LENGTH = .125
GRASP = (.753, BAR_CENTER[1], BAR_CENTER[2])


def _vector(values):
    return ' '.join(map(str, values))


def _kickplate_usd(stage, path):
    """Retain the source kickplate when replacing the combined pull mesh."""
    from pxr import Sdf, UsdGeom
    vertices, texture_coordinates, faces = [], [], []
    for line in KICKPLATE.read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == 'v':
            vertices.append(tuple(map(float, fields[1:4])))
        elif fields[0] == 'vt':
            texture_coordinates.append(tuple(map(float, fields[1:3])))
        elif fields[0] == 'f':
            faces.append([tuple(map(int, token.split('/'))) for token in fields[1:]])
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(vertices)
    mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
    mesh.CreateFaceVertexIndicesAttr([token[0]-1 for face in faces for token in face])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    if texture_coordinates:
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            'st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        st.Set([texture_coordinates[token[1]-1] for face in faces for token in face])
    return mesh


def apply_mujoco(root, task):
    if not (task or {}).get('horizontal_door_handle'):
        return
    body = root.find(f'.//body[@name="{DOOR_BODY}"]')
    contact = body.find('geom[@name="factory_c269"]')
    if body.find('geom[@name="I06_handle_base_contact"]') is not None:
        return
    # Distribute the added mass over the existing leaf, about its original COM.
    inertial = body.find('inertial')
    original_mass = float(inertial.get('mass'))
    mass = original_mass + ADDED_LEAF_MASS_KG
    inertial.set('mass', str(mass))
    inertia = [float(v) * (mass / original_mass) for v in inertial.get('diaginertia').split()]
    inertial.set('diaginertia', _vector(inertia))
    # The source steel mesh combines the pull and kickplate in one geom.
    root.find('asset/mesh[@name="factory_mesh_42"]').set('file', str(KICKPLATE))
    body.find('site[@name="F07_hinge_grasp"]').set('pos', _vector(GRASP))
    contact.attrib.update(pos=_vector(BAR_CENTER), size=_vector(BAR_HALF_SIZE), quat='1 0 0 0')
    base = dict(type='cylinder', pos=_vector(BASE_CENTER),
                size=_vector((BASE_RADIUS, BASE_LENGTH/2)), quat='.7071067811865476 .7071067811865476 0 0')
    ET.SubElement(body, 'geom', {**contact.attrib, **base, 'name': 'I06_handle_base_contact'})
    steel = dict(material='factory_steel', group='1', mass='0', contype='0', conaffinity='0')
    ET.SubElement(body, 'geom', name='I06_handle_bar', type='box',
                  pos=_vector(BAR_CENTER), size=_vector(BAR_HALF_SIZE), **steel)
    ET.SubElement(body, 'geom', name='I06_handle_base', **base, **steel)


def apply_usd(engine):
    from pxr import Gf, Usd, UsdGeom, UsdShade
    enabled = bool((engine.env.task or {}).get('horizontal_door_handle'))
    if enabled == getattr(engine, 'horizontal_door_handle', False):
        return
    stage = engine.stage
    parent = '/World/Bodies/F07_hinge'
    assembly_path = parent + '/I06HorizontalHandle'
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        old = UsdGeom.Imageable(stage.GetPrimAtPath(parent + '/Door_pull'))
        if enabled:
            old.MakeInvisible()
            assembly = UsdGeom.Xform.Define(stage, assembly_path)
            bid = engine.env.model.body('F07_hinge').id
            offset = next(offset for body, _, offset in engine.entries if body == bid)
            assembly.MakeMatrixXform().Set(offset.GetInverse())
            bar = UsdGeom.Cube.Define(stage, assembly_path + '/Bar')
            bar.CreateSizeAttr(2.)
            bar.MakeMatrixXform().Set(Gf.Matrix4d().SetScale(Gf.Vec3d(*BAR_HALF_SIZE))
                                     .SetTranslateOnly(Gf.Vec3d(*BAR_CENTER)))
            base = UsdGeom.Cylinder.Define(stage, assembly_path + '/Base')
            base.CreateRadiusAttr(BASE_RADIUS)
            base.CreateHeightAttr(BASE_LENGTH)
            base.CreateAxisAttr(UsdGeom.Tokens.y)
            base.AddTranslateOp().Set(Gf.Vec3d(*BASE_CENTER))
            kickplate = _kickplate_usd(stage, assembly_path + '/Kickplate')
            steel = UsdShade.Material.Get(stage, '/World/_materials/steel')
            for shape in (bar, base, kickplate):
                UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(steel)
        else:
            stage.RemovePrim(assembly_path)
            old.GetVisibilityAttr().Clear()
    engine.horizontal_door_handle = enabled
