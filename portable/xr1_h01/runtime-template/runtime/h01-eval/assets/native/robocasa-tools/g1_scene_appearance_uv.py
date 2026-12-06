"""UV-only projections shared by OBJ and USD. Never modify mesh geometry."""
import numpy as np


def face_uvs(points, faces, mode, *, bottle_combined=False):
    points = np.asarray(points, dtype=float)
    low, high = points.min(axis=0), points.max(axis=0)
    extent = np.maximum(high-low, 1e-8)
    result = []
    for face in faces:
        v = points[np.asarray(face)]
        if mode == 'bottle_label':
            # MJ combines the printed cylinder and screw cap in one mesh.
            if bottle_combined and v[:, 2].mean() > .19:
                uv = np.tile([.5, .03125], (len(face), 1))
            else:
                u = np.arctan2(v[:, 1], v[:, 0])/(2*np.pi)+.5
                if np.ptp(u) > .5:
                    u[u < .5] += 1
                z0, z1 = (.089, .153) if bottle_combined else (low[2], high[2])
                # Bottom 32 px of the 512 px atlas is the cap's solid swatch.
                y = .0625 + .9375*np.clip((v[:, 2]-z0)/(z1-z0), 0, 1)
                uv = np.column_stack([u, y])
        else:
            normal = np.cross(v[1]-v[0], v[2]-v[0])
            axis = int(np.argmax(np.abs(normal)))
            axes = (1, 2) if axis == 0 else (0, 2) if axis == 1 else (0, 1)
            uv = (v[:, axes]-low[list(axes)])/extent[list(axes)]
            if normal[axis] < 0:
                uv[:, 0] = 1-uv[:, 0]
        result.append(uv)
    return result
