"""Update a named free object's mass and scale its inertia proportionally. Creates a new XML."""
from pathlib import Path
import argparse,xml.etree.ElementTree as E
p=argparse.ArgumentParser();p.add_argument("scene");p.add_argument("body");p.add_argument("mass_kg",type=float);a=p.parse_args()
if a.mass_kg<=0:raise ValueError("mass must be positive")
src=Path(__file__).resolve().parent/"scenes"/a.scene/"scene.xml";r=E.parse(src).getroot();b=r.find('.//body[@name="'+a.body+'"]')
if b is None:raise ValueError("unknown body")
i=b.find("inertial")
if i is None:raise ValueError("this object uses geom masses; edit the geom masses explicitly")
ratio=a.mass_kg/float(i.get("mass"));i.set("mass",str(a.mass_kg))
for field in ["diaginertia","fullinertia"]:
 if i.get(field):i.set(field," ".join(str(float(x)*ratio) for x in i.get(field).split()))
out=src.with_name("scene_custom_mass.xml");E.indent(r);E.ElementTree(r).write(out,encoding="utf-8",xml_declaration=True);print(out)
