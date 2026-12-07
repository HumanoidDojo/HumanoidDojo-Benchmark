"""Prove receiver seating from actual visual mesh faces in both engines.

measure_native(stage, body_poses=None) is also called by the independent native
PhysX smoke test. With body_poses it uses measured PhysX rigid-body transforms
without mutating the stage. The fixed cart/bin connection suppresses internal
collision contacts; geometric surface support is therefore checked explicitly.
"""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/receiver_support_drawer_gap_20261121/factory'
CURRENT = ROOT/'artifacts/task_expansion_20261121/factory'


def quaternion_matrix(value):
    w, x, y, z = np.array(value, dtype=float)/np.linalg.norm(value)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def surface_measure(cart_vertices, cart_faces, bin_vertices, bin_faces):
    """Input points are in the actual cart frame; use real rendered triangles."""
    deck_triangles = cart_vertices[cart_faces]
    bin_triangles = bin_vertices[bin_faces]

    def horizontal(triangles, minimum_area):
        cross = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
        area = np.linalg.norm(cross, axis=1)/2
        aligned = np.abs(cross[:, 2])/np.maximum(2*area, 1e-12)
        return triangles[(area > minimum_area) & (aligned > .98)]

    deck_horizontal = horizontal(deck_triangles, .05)
    bottom_horizontal = horizontal(bin_triangles, .02)
    assert len(deck_horizontal) and len(bottom_horizontal), 'Missing actual platform/floor visual faces'
    deck_z = float(np.max(deck_horizontal.mean(axis=1)[:, 2]))
    bottom_z = float(np.min(bottom_horizontal.mean(axis=1)[:, 2]))
    deck = deck_horizontal[np.abs(deck_horizontal.mean(axis=1)[:, 2]-deck_z) < .0001]
    bottom = bottom_horizontal[np.abs(bottom_horizontal.mean(axis=1)[:, 2]-bottom_z) < .0001]
    floor_vertices = bottom.reshape(-1, 3)
    projected = []
    for point in floor_vertices:
        contained = False
        for tri in deck:
            matrix = np.column_stack((tri[1, :2]-tri[0, :2], tri[2, :2]-tri[0, :2]))
            if abs(np.linalg.det(matrix)) < 1e-12:
                continue
            u, v = np.linalg.solve(matrix, point[:2]-tri[0, :2])
            if u >= -1e-6 and v >= -1e-6 and u+v <= 1+1e-6:
                contained = True
                break
        projected.append(contained)
    gaps = floor_vertices[:, 2]-deck_z
    deck_lo, deck_hi = deck.reshape(-1, 3).min(0), deck.reshape(-1, 3).max(0)
    floor_lo, floor_hi = floor_vertices.min(0), floor_vertices.max(0)
    margin = float(np.min(np.r_[floor_lo[:2]-deck_lo[:2], deck_hi[:2]-floor_hi[:2]]))
    maximum_gap = float(np.max(np.abs(gaps)))
    height = float(np.ptp(bin_vertices[:, 2]))
    passed = bool(maximum_gap <= .001 and all(projected) and margin >= 0 and .070 < height < .072)
    return {'all_passed': passed, 'visual_bottom_to_deck_gap_m': float(np.mean(gaps)),
            'maximum_absolute_visual_gap_m': maximum_gap,
            'receiver_outer_height_m': height,
            'all_floor_vertices_project_to_real_deck_triangles': bool(all(projected)),
            'minimum_floor_edge_margin_m': margin,
            'cart_frame_deck_visual_top_z_m': deck_z,
            'cart_frame_receiver_visual_bottom_z_m': bottom_z,
            'receiver_floor_surface_triangles': len(bottom),
            'cart_deck_top_surface_triangles': len(deck),
            'measured_floor_surface_vertices': len(floor_vertices),
            'contact_measurement': 'Actual visual floor-face vertices projected onto actual visual cart-deck triangles; fixed-assembly internal contacts are disabled'}


def measure_mujoco(model, data):
    import mujoco
    cart, receiver = model.body('F32_cart').id, model.body('F32_bin').id
    rotation, position = data.xmat[cart].reshape(3, 3), data.xpos[cart]
    arrays = []
    for body in [cart, receiver]:
        vertices, faces = [], []
        for g in range(model.ngeom):
            if model.geom_bodyid[g] != body or model.geom_group[g] != 1:
                continue
            assert model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
            mid = model.geom_dataid[g]
            v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid]+model.mesh_vertnum[mid]]
            points = v@data.geom_xmat[g].reshape(3, 3).T+data.geom_xpos[g]
            local = (points-position)@rotation
            f = model.mesh_face[model.mesh_faceadr[mid]:model.mesh_faceadr[mid]+model.mesh_facenum[mid]]
            faces.extend((f+len(vertices)).tolist())
            vertices.extend(local.tolist())
        arrays.extend([np.array(vertices), np.array(faces)])
    return surface_measure(*arrays)


def measure_native(stage, body_poses=None):
    from pxr import Usd, UsdGeom
    cache = UsdGeom.XformCache()
    transforms = {}
    for name in ['F32_cart', 'F32_bin']:
        prim = stage.GetPrimAtPath('/World/Bodies/'+name)
        assert prim.IsValid(), name
        transforms[name] = np.array(cache.GetLocalToWorldTransform(prim)).T
    if body_poses:
        assert all(name in body_poses for name in transforms), 'Both real PhysX poses are required'
        cart_r = quaternion_matrix(body_poses['F32_cart']['quaternion_wxyz'])
        cart_t = np.array(body_poses['F32_cart']['position'])
    else:
        cart_r, cart_t = transforms['F32_cart'][:3, :3], transforms['F32_cart'][:3, 3]
    arrays = []
    for name in ['F32_cart', 'F32_bin']:
        vertices, faces = [], []
        prim = stage.GetPrimAtPath('/World/Bodies/'+name)
        for child in Usd.PrimRange(prim):
            if not child.IsA(UsdGeom.Mesh) or '/PhysicsColliders/' in str(child.GetPath()):
                continue
            mesh = UsdGeom.Mesh(child)
            points = np.array(mesh.GetPointsAttr().Get(), dtype=float)
            if not len(points):
                continue
            world = np.column_stack([points, np.ones(len(points))])@np.array(cache.GetLocalToWorldTransform(child))
            world = world[:, :3]
            if body_poses:
                original = transforms[name]
                body_local = (world-original[:3, 3])@original[:3, :3]
                world = body_local@quaternion_matrix(body_poses[name]['quaternion_wxyz']).T+body_poses[name]['position']
            local = (world-cart_t)@cart_r
            counts = mesh.GetFaceVertexCountsAttr().Get()
            indices = mesh.GetFaceVertexIndicesAttr().Get()
            offset = 0
            for count in counts:
                polygon = indices[offset:offset+count]
                for i in range(1, count-1):
                    faces.append([len(vertices)+polygon[0], len(vertices)+polygon[i], len(vertices)+polygon[i+1]])
                offset += count
            vertices.extend(local.tolist())
        arrays.extend([np.array(vertices), np.array(faces)])
    result = surface_measure(*arrays)
    result['pose_source'] = 'Measured PhysX RigidPrim world poses' if body_poses else 'Saved native USD visual transforms'
    return result


def main():
    import mujoco
    from pxr import Usd
    model = mujoco.MjModel.from_xml_path(str(ROOT/'scenes/factory/scene.xml'))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    initial = measure_mujoco(model, data)
    for _ in range(2500):
        mujoco.mj_step(model, data)
    settled = measure_mujoco(model, data)
    native = measure_native(Usd.Stage.Open(str(ROOT/'isaac_assets/factory/native.usdc')))
    assert initial['all_passed'] and settled['all_passed'] and native['all_passed'], (initial, settled, native)
    report = {'source_sha256': hashlib.sha256((ROOT/'source/blender_master/factory.blend').read_bytes()).hexdigest(),
              'native_sha256': hashlib.sha256((ROOT/'isaac_assets/factory/native.usdc').read_bytes()).hexdigest(),
              'mujoco_initial': initial, 'mujoco_after5s': settled,
              'native_initial': native, 'native_after5s': None,
              'cpu_checks_passed': True, 'all_passed': False,
              'pending': 'Independent native PhysX initial/5s visual-surface measurement'}
    existing_path = CURRENT/'receiver_seating_validation.json'
    if existing_path.exists():
        existing = json.loads(existing_path.read_text())
        if (existing.get('source_sha256') == report['source_sha256']
                and existing.get('native_sha256') == report['native_sha256']
                and (existing.get('native_after5s') or {}).get('all_passed')):
            report['native_initial'] = existing['native_initial']
            report['native_after5s'] = existing['native_after5s']
            report['all_passed'] = all(report[k]['all_passed'] for k in
                                       ['mujoco_initial', 'mujoco_after5s', 'native_initial', 'native_after5s'])
            report.pop('pending', None)
    for folder in [OUT, CURRENT]:
        folder.mkdir(parents=True, exist_ok=True)
        (folder/'receiver_seating_validation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
