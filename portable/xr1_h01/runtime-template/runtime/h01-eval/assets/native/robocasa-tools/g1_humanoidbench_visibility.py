"""Hide the retail slab's duplicate visual surface, preserving all physics."""
import mujoco


def hidden_floor_visual_ids(model, scene):
    if scene != 'retail':
        return frozenset()
    slab = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'retail_visual_0')
    tile = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'retail_visual_1')
    if slab < 0 or tile < 0:
        return frozenset()
    # Confirm the named source objects before suppressing a visual. Never
    # hide the Architecture parent or any collision floor geometry.
    for gid, material in ((slab, 'retail_concrete'), (tile, 'retail_tile')):
        if (model.body(int(model.geom_bodyid[gid])).name != 'Architecture'
                or model.geom_contype[gid] or model.geom_conaffinity[gid]
                or model.geom_matid[gid] < 0
                or model.mat(int(model.geom_matid[gid])).name != material):
            raise ValueError('Retail floor visuals changed; verify slab/tile visibility mapping')
    return frozenset((slab,))


def hide_mujoco_visuals(scene, hidden_ids):
    """Change only generated draw records, never MjModel or collision arrays."""
    for geom in scene.geoms[:scene.ngeom]:
        if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid in hidden_ids:
            geom.rgba[3] = 0.


def hide_usd_floor_slab(stage, scene):
    """Hide just the slab's Xform in a transient USD session-layer override."""
    if scene != 'retail':
        return []
    from pxr import Usd, UsdGeom, UsdShade
    path = '/World/Bodies/Architecture/Floor_slab'
    slab = stage.GetPrimAtPath(path)
    if not slab:
        return []
    mesh = stage.GetPrimAtPath(path+'/Floor_slab_mesh')
    architecture = stage.GetPrimAtPath('/World/Bodies/Architecture')
    tiles = [prim for prim in architecture.GetChildren()
             if prim.GetName().startswith('Porcelain_floor_tile')]
    material = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0] if mesh else None
    if (slab.GetAttribute('userProperties:blender:object_name').Get() != 'Floor slab'
            or not mesh or not mesh.IsA(UsdGeom.Mesh) or not tiles
            or not material or material.GetPrim().GetName() != 'concrete'):
        raise ValueError('Retail USD floor visuals changed; verify slab/tile visibility mapping')
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        UsdGeom.Imageable(slab).MakeInvisible()
    return [path]
