"""Bake Blender's AgX display transform to avoid Isaac 5.1 OCIO gamma shader bug."""
from pathlib import Path
import PyOpenColorIO as ocio,numpy as np,json
R=Path(__file__).resolve().parents[2];p=R/'source/blender_master/color_management';cfg=ocio.Config.CreateFromFile(str(p/'config.ocio'))
meta=json.loads((R/'isaac_assets/source_looks.json').read_text());profile=meta['reference_apartment']['view']
exposure=2**profile['exposure']
look=ocio.LookTransform(src='Linear Rec.709',dst='Linear Rec.709',looks=profile['look'])
display=ocio.DisplayViewTransform(src='Linear Rec.709',display='sRGB',view=profile['transform'])
group=ocio.GroupTransform([look,display]);cpu=cfg.getProcessor(group).getDefaultCPUProcessor()
n=65;x=np.exp2(np.linspace(-12,12,n));b,g,r=np.meshgrid(x,x,x,indexing='ij');values=np.stack([r,g,b],axis=-1).reshape(-1,3).astype(np.float32);values*=exposure;cpu.applyRGB(values)
with (p/'agx_display.cube').open('w') as f:
 f.write('TITLE "Blender AgX Medium High Contrast exposure +0.15"\nLUT_3D_SIZE 65\n');np.savetxt(f,values,fmt='%.8f')
out=ocio.Config();out.setMajorVersion(2);out.setMinorVersion(0)
lin=ocio.ColorSpace(name='Linear Rec.709');out.addColorSpace(lin);out.setRole(ocio.ROLE_SCENE_LINEAR,lin.getName());out.setRole(ocio.ROLE_DEFAULT,lin.getName())
view=ocio.ColorSpace(name='AgX Display');view.setTransform(ocio.GroupTransform([ocio.AllocationTransform(allocation=ocio.ALLOCATION_LG2,vars=[-12,12]),ocio.FileTransform(src='agx_display.cube',interpolation=ocio.INTERP_TETRAHEDRAL)]),ocio.COLORSPACE_DIR_FROM_REFERENCE);out.addColorSpace(view);out.addDisplayView('sRGB','AgX',view.getName(),'');out.setSearchPath('.');out.validate();(p/'isaac_agx.ocio').write_text(out.serialize())
# Compare interpolation against the source transform on random HDR colors.
rng=np.random.default_rng(7);samples=np.exp2(rng.uniform(-10,8,(2000,3))).astype(np.float32);a=samples.copy()*exposure;cpu.applyRGB(a);c=ocio.Config.CreateFromFile(str(p/'isaac_agx.ocio'));q=c.getProcessor('Linear Rec.709','AgX Display').getDefaultCPUProcessor();bb=samples.copy();q.applyRGB(bb);print('AgX LUT mean/max display error',float(np.abs(a-bb).mean()),float(np.abs(a-bb).max()))
