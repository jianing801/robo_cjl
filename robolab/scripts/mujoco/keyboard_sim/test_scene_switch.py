import unittest
from pathlib import Path
import importlib.util
import os
from keyboard_sim import selection_after, load_scene_model
from sim_paths import resolve_bundle

class TestTaskSceneSwitch(unittest.TestCase):
    def test_modes_and_scenes_independent(self):
        a=('stairs','flat',0.); self.assertEqual(selection_after(a,'F2'),('backpack','flat',10.)); self.assertEqual(selection_after(('backpack','flat',10.),'F7'),('backpack','stairs',10.));self.assertEqual(selection_after(('backpack','stairs',10.),'F3'),('run','stairs',0.));self.assertEqual(selection_after(('run','stairs',0.),'F5'),('run','flat',0.));self.assertEqual(selection_after(('stairs','terrain',0.),'B'),('stairs','terrain',10.));self.assertEqual(selection_after(('backpack','flat',10.),'B'),('backpack','flat',0.))
    def test_payload_gears(self):
        a=('backpack','flat',0.)
        for kg in (2.5,5.,7.5,10.,12.5,15.,15.):
            a=selection_after(a,'X');self.assertEqual(a,('backpack','flat',kg))
        for kg in (12.5,10.,7.5,5.,2.5,0.,0.):
            a=selection_after(a,'Z');self.assertEqual(a,('backpack','flat',kg))
        self.assertEqual(selection_after(('stairs','stairs',9.),'X'),('stairs','stairs',10.))
        self.assertEqual(selection_after(('stairs','stairs',9.),'Z'),('stairs','stairs',7.5))
    @unittest.skipUnless(importlib.util.find_spec("mujoco") and (os.environ.get("RPO_OFFICIAL_ROOT") or (Path(__file__).resolve().parents[4]/"sim.local.json").is_file()), "Local official MuJoCo assets not configured")
    def test_box_load_adds_exact_mass_and_same_dof(self):
        import mujoco
        modules=resolve_bundle(require_models=False)[0]
        unloaded=load_scene_model(modules,'flat',0.);loaded=load_scene_model(modules,'flat',10.)
        self.assertEqual((loaded.nq,loaded.nv,loaded.nu),(30,29,23));self.assertAlmostEqual(sum(loaded.body_mass)-sum(unloaded.body_mass),10.,places=6)
        bid=mujoco.mj_name2id(loaded,mujoco.mjtObj.mjOBJ_BODY,'keyboard_backpack_payload');self.assertGreater(bid,0);self.assertAlmostEqual(loaded.body_mass[bid],10.);self.assertEqual(tuple(loaded.body_pos[bid]),(-.17,0.,.11))
    @unittest.skipUnless(importlib.util.find_spec("mujoco") and (os.environ.get("RPO_OFFICIAL_ROOT") or (Path(__file__).resolve().parents[4]/"sim.local.json").is_file()), "Local official MuJoCo assets not configured")
    def test_all_scenes_load(self):
        for scene in ('flat','terrain','stairs'):
            m=load_scene_model(resolve_bundle(require_models=False)[0],scene,0);self.assertEqual(m.nu,23)
if __name__=='__main__':unittest.main()
