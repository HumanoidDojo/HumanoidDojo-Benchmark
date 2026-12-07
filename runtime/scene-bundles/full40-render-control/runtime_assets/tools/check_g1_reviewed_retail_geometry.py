"""Reviewed retail mechanisms survive generated mesh/collider renumbering."""
import copy
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as E

sys.path.insert(0,'/home/wbc/projects/humanoidbench')
from humanoidbench.env import ROOT
import g1_humanoidbench_r07_checkout as checkout
import g1_humanoidbench_r08_handle as handle


class ReviewedRetailGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source=E.parse(ROOT/'scenes/retail/scene_g1.xml').getroot()

    def test_checkout_panel_and_door_independent_of_generated_numbers(self):
        root=copy.deepcopy(self.source)
        for i,g in enumerate(root.findall('.//geom')):g.set('name','renumbered_'+str(i))
        for body,pos,half in [('R06',[5.1222946e-7,-.38400006,1.91],[.060000006,.006000001,.022500001]),
                             ('R06_hinge',[.49000028,-6.0430153e-8,1.88],[.49000007,.022500003,.025]),
                             ('R01',[0,0,.89311111],[1.02,.41999996,.016888887])]:
            g=checkout._reviewed_box(root.find(f'.//body[@name="{body}"]'),pos,half,'fixture')
            self.assertTrue(g.get('name').startswith('renumbered_'))

    def test_reviewed_panel_must_be_unique_and_unchanged(self):
        body=E.Element('body')
        g=E.SubElement(body,'geom',type='box',group='2',pos='0 0 1',size='1 .4 .02')
        self.assertIs(checkout._reviewed_box(body,[0,0,1],[1,.4,.02],'fixture'),g)
        body.append(copy.deepcopy(g))
        with self.assertRaises(ValueError):checkout._reviewed_box(body,[0,0,1],[1,.4,.02],'fixture')
        body.remove(body[-1]);g.set('size','1 .4 .03')
        with self.assertRaises(ValueError):checkout._reviewed_box(body,[0,0,1],[1,.4,.02],'fixture')

    def test_folding_handle_visual_and_collisions_independent_of_numbers(self):
        root=copy.deepcopy(self.source)
        for i,g in enumerate(root.findall('.//geom')):g.set('name','new_geom_'+str(i))
        for i,mesh in enumerate(root.findall('asset/mesh')):
            old,new=mesh.get('name'),'new_mesh_'+str(i)
            mesh.set('name',new)
            for geom in root.findall(f'.//geom[@mesh="{old}"]'):geom.set('mesh',new)
        names=handle.source_geometry(root)
        self.assertEqual(len(names['arms']),2)
        self.assertTrue(names['visual'].startswith('new_geom_'))
        task=dict(id='R08',objects=['R07'])
        handle.configure_task('retail',task)
        handle.apply_mujoco(root,task)
        visual=root.find(f'.//geom[@name="{names["visual"]}"]')
        self.assertEqual(visual.get('mesh'),handle.INLINE_MESH)
        once=E.tostring(root);handle.apply_mujoco(root,task)
        self.assertEqual(E.tostring(root),once)

    def test_changed_handle_shape_requires_review(self):
        root=copy.deepcopy(self.source)
        names=handle.source_geometry(root)
        root.find(f'.//geom[@name="{names["arms"][0]}"]').set('size','.009 .08')
        with self.assertRaises(ValueError):handle.source_geometry(root)


if __name__=='__main__':unittest.main(verbosity=2)
