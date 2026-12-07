"""USD material/UV opinions for authored surface variants, in caller's layer."""
import numpy as np
import hashlib
from pathlib import Path


def replace_color(stage, material, shader, file):
    from pxr import Sdf, UsdShade, Gf
    path=str(material.GetPath())
    reader=UsdShade.Shader.Define(stage,path+'/AppearanceUV')
    reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('appearance_st')
    reader.CreateOutput('result',Sdf.ValueTypeNames.Float2)
    # Distinct shader paths also invalidate RTX's shader/texture cache when a
    # review tool opens multiple appearances in the same Kit process.
    texture_key=hashlib.sha256(Path(file).read_bytes()).hexdigest()[:12]
    texture=UsdShade.Shader.Define(stage,path+'/AppearanceAlbedo_'+texture_key)
    texture.CreateIdAttr('UsdUVTexture')
    texture.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(file))
    texture.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB')
    texture.CreateInput('wrapS',Sdf.ValueTypeNames.Token).Set('repeat')
    texture.CreateInput('wrapT',Sdf.ValueTypeNames.Token).Set('repeat')
    texture.CreateInput('fallback',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(1,1,1,1))
    texture.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(),'result')
    texture.CreateOutput('rgb',Sdf.ValueTypeNames.Float3)
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(),'rgb')
    return texture


def set_uv(mesh, mode):
    from pxr import UsdGeom, Sdf, Vt
    from g1_scene_appearance_uv import face_uvs
    points=np.asarray(mesh.GetPointsAttr().Get())
    indices=np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    offsets=np.r_[0,np.cumsum(counts)]
    faces=[indices[a:b] for a,b in zip(offsets[:-1],offsets[1:])]
    uv=np.concatenate(face_uvs(points,faces,mode)).astype(np.float32)
    primvar=UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('appearance_st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.faceVarying)
    primvar.Set(Vt.Vec2fArray.FromNumpy(uv))


def apply_surface_overrides(stage, materials):
    from pxr import UsdGeom, UsdShade, Sdf
    targets={}
    rows=[]
    for name,correction in materials.items():
        name=name.replace(' ','_')
        material=UsdShade.Material.Get(stage,'/World/_materials/'+name)
        if not material:
            raise ValueError(f'Missing USD material: {name}')
        shader=next(UsdShade.Shader(p) for p in material.GetPrim().GetChildren()
                    if p.IsA(UsdShade.Shader) and UsdShade.Shader(p).GetIdAttr().Get()=='UsdPreviewSurface')
        if 'texture_file' in correction:
            replace_color(stage,material,shader,correction['texture_file'])
        if 'roughness' in correction:
            roughness=shader.CreateInput('roughness',Sdf.ValueTypeNames.Float)
            roughness.DisconnectSource()
            roughness.Set(float(correction['roughness']))
        label_material=None
        if correction.get('uv_mode')=='bottle_label':
            label_key=correction['label_texture_file_sha256'][:12]
            label_material=UsdShade.Material.Define(stage,'/World/_materials/AppearanceBottleLabel_'+label_key)
            label_shader=UsdShade.Shader.Define(stage,str(label_material.GetPath())+'/Surface')
            label_shader.CreateIdAttr('UsdPreviewSurface')
            label_shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(float(correction['roughness']))
            label_shader.CreateOutput('surface',Sdf.ValueTypeNames.Token)
            label_material.CreateSurfaceOutput().ConnectToSource(label_shader.ConnectableAPI(),'surface')
            replace_color(stage,label_material,label_shader,correction['label_texture_file'])
        targets[str(material.GetPath())]=(correction,label_material)
        rows.append({'material':name,'texture_file':correction.get('texture_file'),
                     'label_texture_file':correction.get('label_texture_file'),'uv_meshes':0})
    row_by_path={str('/World/_materials/'+r['material']):r for r in rows}
    # Snapshot the list before making material bindings; geometry remains identical.
    for prim in list(stage.Traverse()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        binding=UsdShade.MaterialBindingAPI(prim)
        material,_=binding.ComputeBoundMaterial()
        if not material or str(material.GetPath()) not in targets:
            continue
        path=str(material.GetPath())
        correction,label_material=targets[path]
        mode=correction.get('uv_mode')
        if mode=='bottle_label':
            # Caps/knurls keep their plain cap material; only the cylinder is wrapped.
            if 'Printed_beverage_label' not in str(prim.GetPath()):
                continue
            binding=UsdShade.MaterialBindingAPI.Apply(prim)
            binding.Bind(label_material)
        if mode:
            set_uv(UsdGeom.Mesh(prim),mode)
            row_by_path[path]['uv_meshes']+=1
    return rows
