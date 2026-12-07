"""Blender 导入Office.usdc后在脚本编辑器运行，补译已写在标准USD中的两项光线可见性。"""
import bpy
def apply():
    scene=bpy.context.scene
    lights=[o for o in scene.objects if o.type=='LIGHT' and o.data.type=='AREA' and o.data.energy>0 and o.data.specular_factor==0.]
    for lamp in lights:lamp.visible_glossy=False
    if not lights or scene.world is None or scene.world.node_tree is None:return len(lights)
    tree=scene.world.node_tree
    back=next((n for n in tree.nodes if n.type=='BACKGROUND' and n.inputs['Color'].is_linked),None)
    if back and not back.inputs['Strength'].is_linked:
        # 标准USD dome 的 diffuse=0、specular=1。保留导入HDR亮度与朝向，室内漫反射来自九盏正式面光。
        rays=tree.nodes.new('ShaderNodeLightPath');mask=tree.nodes.new('ShaderNodeMath');mask.operation='MAXIMUM'
        links=tree.links;links.new(rays.outputs['Is Camera Ray'],mask.inputs[0]);links.new(rays.outputs['Is Glossy Ray'],mask.inputs[1])
        mult=tree.nodes.new('ShaderNodeMath');mult.operation='MULTIPLY';mult.inputs[1].default_value=back.inputs['Strength'].default_value
        links.new(mask.outputs[0],mult.inputs[0]);links.new(mult.outputs[0],back.inputs['Strength'])
    return len(lights)
if __name__=='__main__':apply()

