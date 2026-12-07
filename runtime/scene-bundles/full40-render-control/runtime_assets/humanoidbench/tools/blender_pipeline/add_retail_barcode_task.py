"""Author the large handheld scanner and real Code 128 target for task R11.

Run with .blender-venv/bin/python.  The saved master is the shared authority for
MuJoCo and native PhysX; this script does not patch either exported engine.
"""
from pathlib import Path
import json
import math
import bpy

ROOT = Path(__file__).resolve().parents[2]
MASTER = ROOT / "source/blender_master/retail.blend"
bpy.ops.wm.open_mainfile(filepath=str(MASTER), load_ui=False, use_scripts=False)
scene = bpy.context.scene

# Idempotent regeneration affects only the new assets and the old scanner prop.
for name in ("R_scanner", "R_barcode_box"):
    old = bpy.data.objects.get(name)
    if old:
        for child in list(old.children_recursive):
            bpy.data.objects.remove(child, do_unlink=True)
        bpy.data.objects.remove(old, do_unlink=True)
old = bpy.data.objects.get("Scanner")
if old and old.parent and old.parent.name == "R01__checkout":
    bpy.data.objects.remove(old, do_unlink=True)


def material(name, color, roughness=.55, metallic=0):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    return mat


materials = {
    "housing": material("R11_scanner_charcoal", (.018, .026, .036), .38),
    "grip": material("R11_scanner_grip", (.075, .085, .092), .82),
    "orange": material("R11_scanner_orange", (.95, .21, .025), .45),
    "lens": material("R11_scanner_red_lens", (.48, .008, .012), .19),
    "carton": material("R11_carton_kraft", (.54, .32, .13), .86),
    "tape": material("R11_carton_tape", (.69, .49, .25), .56),
    "white": material("R11_barcode_white", (.94, .94, .91), .72),
    "black": material("R11_barcode_black", (.002, .002, .002), .73),
}


def body(name, position, mass, asset, grasp):
    ob = bpy.data.objects.new(name, None)
    scene.collection.objects.link(ob)
    ob.location = position
    ob["sim_body"] = True
    ob["sim_joint"] = "free"
    ob["task_instance"] = name
    ob["hb_body_id"] = name
    ob["asset_id"] = asset
    ob["mass"] = mass
    ob["grasp"] = grasp
    ob["hb_friction"] = [.85, .015, .002]
    return ob


def cube(parent, name, size, center, mat, bevel=.003, collision=True):
    x, y, z = (value / 2 for value in size)
    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata([(-x,-y,-z), (x,-y,-z), (x,y,-z), (-x,y,-z),
                     (-x,-y,z), (x,-y,z), (x,y,z), (-x,y,z)], [],
                    [(0,3,2,1), (4,5,6,7), (0,1,5,4), (1,2,6,5),
                     (2,3,7,6), (3,0,4,7)])
    mesh.update()
    uv = mesh.uv_layers.new()
    for polygon in mesh.polygons:
        for index, loop in enumerate(polygon.loop_indices):
            uv.data[loop].uv = [(0,0), (1,0), (1,1), (0,1)][index]
    ob = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(ob)
    ob.parent = parent
    ob.location = center
    ob.data.materials.append(materials[mat])
    if bevel:
        mod = ob.modifiers.new("Moulded edge radius", "BEVEL")
        mod.width = min(bevel, min(size) * .22)
        mod.segments = 3
        ob.modifiers.new("Weighted corner normals", "WEIGHTED_NORMAL")
    if not collision:
        ob["hb_no_collision"] = True
    return ob


scanner = body("R_scanner", [1.77, 1.22, .912], .38,
               "large_handheld_barcode_scanner", [-.025, 0, .115])
# A 48 x 44 mm, 140 mm long handle leaves room for the robot fingers on both
# sides.  The wide foot lets the scanner rest upright without constraining it.
cube(scanner, "R11 scanner resting foot", [.080, .080, .025], [-.025, 0, .0125], "housing", .006)
cube(scanner, "R11 scanner handle foot neck", [.048, .044, .022], [-.025, 0, .029], "housing", .003)
cube(scanner, "R11 scanner graspable handle", [.048, .044, .140], [-.025, 0, .105], "grip", .007)
cube(scanner, "R11 scanner rear orange spine", [.009, .046, .110], [-.053, 0, .112], "orange", .002)
cube(scanner, "R11 scanner head", [.180, .094, .074], [.020, 0, .195], "housing", .012)
cube(scanner, "R11 scanner head orange rim", [.009, .096, .076], [.107, 0, .195], "orange", .002)
cube(scanner, "R11 scanner optical red lens", [.006, .072, .048], [.113, 0, .195], "lens", .001, False)
cube(scanner, "R11 scanner trigger", [.018, .034, .033], [.009, 0, .152], "orange", .004)
scanner["hb_sensor_type"] = "barcode_reader"
scanner["hb_optical_origin"] = [.115, 0, .195]
scanner["hb_optical_axis"] = [1, 0, 0]
scanner["hb_handle_size_m"] = [.048, .044, .140]
scanner["hb_center_of_mass"] = [-.020, 0, .105]
scanner["hb_diagonal_inertia"] = [.0020, .0027, .0014]
scanner["hb_grasp_clearance_note"] = "Unobstructed 48 x 44 mm upright handle; lift before aiming at top label"

carton = body("R_barcode_box", [2.37, 1.64, .912], .65,
              "barcode_checkout_carton", [0, 0, .15])
cube(carton, "R11 barcode carton", [.34, .28, .26], [0, 0, .13], "carton", .004)
cube(carton, "R11 carton tape seam", [.032, .28, .0006], [0, 0, .2603], "tape", .0001, False)
cube(carton, "R11 barcode white label", [.20, .13, .001], [0, 0, .2607], "white", .0001, False)

# Code 128 encodes HB-R11-20261121, including the start, Code C switch,
# checksum and stop.  Bit pattern generated with python-barcode 0.16.1,
# Code128('HB-R11-20261121').build()[0]; no runtime package dependency.
BARCODE_VALUE = "HB-R11-20261121"
BITS = "11010010000110001010001000101100010011011100110001011101001110011010011100110100110111001011101111011001001110111001001101100010010011011100100100001001101100011101011"
module = .18 / (len(BITS) + 20)  # ten-module quiet zones on both ends
left = -.09 + 10 * module
i = 0
bar_count = 0
while i < len(BITS):
    if BITS[i] == "0":
        i += 1
        continue
    end = i + 1
    while end < len(BITS) and BITS[end] == "1":
        end += 1
    cube(carton, f"R11 barcode bar {bar_count:02d}",
         [(end-i)*module, .084, .00035],
         [left+(i+end)*module/2, .010, .261375], "black", 0, False)
    bar_count += 1
    i = end

font = bpy.data.curves.new("R11 barcode human-readable text", "FONT")
font.body = BARCODE_VALUE
font.align_x = "CENTER"
font.align_y = "CENTER"
font.size = .010
font.extrude = 0
text = bpy.data.objects.new("R11 barcode human-readable label", font)
scene.collection.objects.link(text)
text.parent = carton
text.location = [0, -.047, .2616]
text.data.materials.append(materials["black"])
text["hb_no_collision"] = True
carton["hb_barcode_format"] = "CODE_128"
carton["hb_barcode_value"] = BARCODE_VALUE
carton["hb_barcode_bits"] = BITS
carton["hb_barcode_center"] = [0, 0, .2612]
carton["hb_barcode_normal"] = [0, 0, 1]
carton["hb_barcode_size"] = [.20, .13]
carton["package_dimensions_m"] = [.34, .28, .26]

resets = json.loads(scene.get("hb_task40_resets", "{}"))
resets["R11"] = {
    "R_scanner": {"position": [1.77, 1.22, .912], "quaternion": [1, 0, 0, 0]},
    "R_barcode_box": {"position": [2.37, 1.64, .912], "quaternion": [1, 0, 0, 0]},
}
scene["hb_task40_resets"] = json.dumps(resets)
spawns = json.loads(scene.get("hb_task40_robot_spawns", "{}"))
spawns["R11"] = {"xy": [1.85, .63], "yaw": math.pi / 2,
                  "operation_side": "customer side of checkout; clear handle and top barcode access"}
scene["hb_task40_robot_spawns"] = json.dumps(spawns)
goals = json.loads(scene.get("hb_task40_goals", "{}"))
goals["R11"] = {"barcode_scan": {
    "scanner": "R_scanner", "box": "R_barcode_box",
    "optical_origin": [.115, 0, .195], "optical_axis": [1, 0, 0],
    "barcode_center": [0, 0, .2612], "barcode_normal": [0, 0, 1],
    "barcode_u": [1, 0, 0], "barcode_v": [0, 1, 0],
    "barcode_size": [.20, .13], "min_distance_m": .04,
    "max_distance_m": .45, "max_incidence_deg": 45,
    "dwell_s": .5, "barcode_value": BARCODE_VALUE,
}}
scene["hb_task40_goals"] = json.dumps(goals)
changes = json.loads(scene.get("hb_changes", "[]"))
entry = "20261121: R11 graspable scanner and Code 128 carton on checkout; optical ray/dwell task metadata"
if entry not in changes:
    changes.append(entry)
scene["hb_changes"] = json.dumps(changes)
scene["hb_retail_barcode_task_revision"] = "20261121"
bpy.context.view_layer.update()
bpy.ops.wm.save_as_mainfile(filepath=str(MASTER))
print("AUTHORED_R11", bar_count, "Code 128 bars", flush=True)
