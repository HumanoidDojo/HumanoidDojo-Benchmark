"""Isaac-aligned replay visibility, keyed by INTERNAL task ID.

Only the MjvScene display list is changed. MjModel, MjData, collisions,
recorded states and success rules are never modified.
"""
BOOK_GEOMS = ('reference_apartment_visual_175', 'reference_apartment_visual_176', 'reference_apartment_visual_177')

def hidden_geom_ids(model, mj, native_task):
    # Match 741 native renderer: hide D405 housings, optics, mounts and clamps.
    camera_ids = frozenset(i for i in range(model.ngeom)
                           if model.geom(i).name.startswith("hb_d405_"))
    return camera_ids | _task_hidden_geom_ids(model, mj, native_task)

def _task_hidden_geom_ids(model, mj, native_task):
    if native_task == 'H05':  # Public H06: teddy on bed -> adjacent table.
        ids = []
        for name in BOOK_GEOMS:
            gid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, name)
            if gid < 0 or model.body(int(model.geom_bodyid[gid])).name != 'right_desk':
                raise ValueError('Book visibility mapping does not match this model: '+name)
            ids.append(gid)
        return frozenset(ids)
    if native_task == 'H09':  # Public H10: teddy -> box, then lift box.
        root = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, 'left_nightstand_a_lamp')
        if root < 0:
            raise ValueError('Lamp visibility mapping does not match this model')
        bodies = {root}
        for bid in range(root + 1, model.nbody):
            if int(model.body_parentid[bid]) in bodies:
                bodies.add(bid)
        return frozenset(gid for gid in range(model.ngeom) if int(model.geom_bodyid[gid]) in bodies)
    return frozenset()

# All public fields of MuJoCo 3.3.1 MjvGeom, copied when compacting the
# display list. Removing geoms also prevents their shadows/reflections.
_GEOM_FIELDS = ('camdist', 'category', 'dataid', 'emission', 'label', 'mat',
                'matid', 'modelrbound', 'objid', 'objtype', 'pos', 'reflectance',
                'rgba', 'segid', 'shininess', 'size', 'specular', 'texcoord',
                'transparent', 'type')

def apply_visibility(scene, mj, geom_ids):
    """Call after EVERY update_scene; edits affect this rendered scene only."""
    removed = []
    for index in range(scene.ngeom - 1, -1, -1):
        geom = scene.geoms[index]
        if geom.objtype != mj.mjtObj.mjOBJ_GEOM or geom.objid not in geom_ids:
            continue
        removed.append(int(geom.objid))
        last = scene.ngeom - 1
        if index != last:
            source = scene.geoms[last]
            for field in _GEOM_FIELDS:
                value = getattr(source, field)
                if hasattr(value, 'shape'):
                    getattr(geom, field)[:] = value
                else:
                    setattr(geom, field, value)
        scene.ngeom -= 1
    return removed


def apply_live_visibility(model, mj, native_task):
    """Hide display geometry in the live model without changing collision or dynamics."""
    import hashlib
    import numpy as np
    def physical_hash():
        h=hashlib.sha256()
        for name in ('geom_contype','geom_conaffinity','geom_condim','geom_friction',
                     'geom_solref','geom_solimp','geom_size','geom_pos','geom_quat',
                     'body_mass','body_inertia','body_pos','body_quat','dof_damping',
                     'jnt_range','cam_pos','cam_quat','cam_fovy'):
            h.update(name.encode());h.update(getattr(model,name).tobytes())
        return h.hexdigest()
    before=physical_hash();rgba=model.geom_rgba.copy()
    ids=sorted(hidden_geom_ids(model,mj,native_task))
    model.geom_rgba[ids,3]=0
    assert physical_hash()==before
    keep=np.ones(model.ngeom,dtype=bool);keep[ids]=False
    assert np.array_equal(model.geom_rgba[keep],rgba[keep])
    return {'native_task':native_task,'hidden_geometry':[model.geom(i).name for i in ids],
            'scope':'live visual alpha only; task-specific books/lamp, global hb_d405_',
            'physical_parameters_sha256':before,'physics_unchanged':True,'other_geometry_unchanged':True}
