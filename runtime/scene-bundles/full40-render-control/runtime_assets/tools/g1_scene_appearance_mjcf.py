"""Compile-time texture substitution and UV-only OBJ copies for MuJoCo."""
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

from g1_scene_appearance_uv import face_uvs

CACHE = Path(__file__).parent/'assets/scene_appearances/uv_cache'
UV_VERSION = 'face-projection-v1'


def remap_obj(path, mode):
    source = Path(path).read_bytes()
    key = hashlib.sha256(source+mode.encode()+UV_VERSION.encode()).hexdigest()
    destination = CACHE/(key+'.obj')
    if destination.exists():
        return destination
    lines = source.decode().splitlines()
    vertices, faces, face_tokens = [], [], []
    for line in lines:
        parts = line.split()
        if parts and parts[0] == 'v':
            vertices.append([float(x) for x in parts[1:4]])
        elif parts and parts[0] == 'f':
            tokens = [x.split('/') for x in parts[1:]]
            face_tokens.append(tokens)
            faces.append([int(t[0])-1 if int(t[0])>0 else len(vertices)+int(t[0]) for t in tokens])
    coords = face_uvs(vertices, faces, mode, bottle_combined=mode=='bottle_label')
    # Retain vertex coordinates, normal values, face winding and vertex indices.
    output = [line for line in lines if not line.startswith(('vt ', 'f '))]
    for uv in coords:
        output.extend(f'vt {u:.9g} {v:.9g}' for u,v in uv)
    index = 1
    for tokens in face_tokens:
        elements=[]
        for token in tokens:
            elements.append(f'{token[0]}/{index}'+(f'/{token[2]}' if len(token)>2 and token[2] else ''))
            index+=1
        output.append('f '+' '.join(elements))
    CACHE.mkdir(parents=True,exist_ok=True)
    temporary = destination.with_suffix('.tmp')
    # Concurrent camera processes can generate the same deterministic cache.
    import os
    temporary = destination.with_suffix(f'.{os.getpid()}.tmp')
    temporary.write_text('\n'.join(output)+'\n')
    temporary.replace(destination)
    return destination


def prepare_mujoco_xml(root, config):
    if config['profile']=='original':
        return
    scene=config['scene']
    assets=root.find('asset')
    meshes={x.get('name'):x for x in assets.findall('mesh')}
    for name,correction in config['materials'].items():
        full_name=scene+'_'+name.replace(' ','_')
        material=assets.find(f"material[@name='{full_name}']")
        if material is None:
            raise ValueError(f'Missing scene material: {full_name}')
        if 'texture_file' in correction:
            texture_name='appearance_'+full_name
            file=correction.get('label_texture_file',correction['texture_file'])
            ET.SubElement(assets,'texture',name=texture_name,type='2d',file=file)
            material.set('texture',texture_name)
            material.set('rgba','1 1 1 '+material.get('rgba','1 1 1 1').split()[-1])
            material.set('texuniform','false')
        mode=correction.get('uv_mode')
        if mode:
            selected={geom.get('mesh') for geom in root.iter('geom') if geom.get('material')==full_name and geom.get('mesh')}
            # Keep all shared source meshes untouched by giving selected geoms a UV-only copy.
            for mesh_name in selected:
                mesh=meshes[mesh_name]
                if not mesh.get('file','').endswith('.obj'):
                    raise ValueError(f'Expected OBJ for UV override: {mesh_name}')
                uses=[g for g in root.iter('geom') if g.get('mesh')==mesh_name]
                if all(g.get('material')==full_name and g.get('contype')=='0' and g.get('conaffinity')=='0' for g in uses):
                    mesh.set('file',str(remap_obj(mesh.get('file'),mode)))
                    continue
                import copy
                duplicate=copy.deepcopy(mesh)
                duplicate.set('name','appearance_'+mesh_name)
                duplicate.set('file',str(remap_obj(mesh.get('file'),mode)))
                assets.append(duplicate)
                for geom in root.iter('geom'):
                    if geom.get('material')==full_name and geom.get('mesh')==mesh_name:
                        geom.set('mesh',duplicate.get('name'))
