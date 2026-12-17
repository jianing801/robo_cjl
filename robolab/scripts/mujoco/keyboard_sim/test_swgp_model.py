"""原机 MuJoCo 回归测试。只在能找到本地官方资产时编译场景。"""
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sim_paths import REPO, SETTINGS, resolve_bundle

HAS_LOCAL = (SETTINGS.exists() or os.environ.get('RPO_OFFICIAL_ROOT')) and importlib.util.find_spec('mujoco')


class OriginalBody(unittest.TestCase):
    def test_leg_properties_match_frozen_report(self):
        import swgp_model as sw
        urdf = sw.source_robot()
        report = json.loads((REPO/'docs/reference/rpo_original_configuration/sw_gp_report.json').read_bytes())
        for name, ref in report['links'].items():
            link = urdf.find(f'link[@name="{name}"]')
            inertial = link.find('inertial')
            self.assertAlmostEqual(float(inertial.find('mass').get('value')),ref['mass_kg'],places=12)
            np.testing.assert_allclose(sw.xyz(inertial.find('origin').get('xyz')), ref['com_m'], atol=1e-12)
            for i, a in enumerate('xyz'):
                for j, b in enumerate('xyz'):
                    if i <= j:
                        self.assertAlmostEqual(float(inertial.find('inertia').get('i'+a+b)),
                                               ref['inertia_kg_m2'][i][j], places=12)
            box = link.find('collision/geometry/box')
            np.testing.assert_allclose(sw.xyz(box.get('size')),ref['collision_boxes'][0]['size_m'])

    def test_motors_match_training(self):
        import swgp_model as sw
        for motor, inertia, peak, rpm in [(sw.BIG,.05556,120,200),(sw.SMALL,.032,27,100)]:
            spec, speed, tau = sw.motors()[motor]
            self.assertEqual(spec.armature_kgm2,inertia)
            self.assertAlmostEqual(tau[0],peak)
            self.assertAlmostEqual(tau[-1],0)
            self.assertAlmostEqual(speed[-1],rpm*np.pi/30,places=4)


@unittest.skipUnless(HAS_LOCAL,'需要官方模型目录与 MuJoCo')
class CompiledOriginal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import swgp_model as sw
        cls.modules,cls.models=resolve_bundle(mirror_200=True,require_models=False)
        cls.flat=sw.compile_scene(cls.modules,'flat')

    def test_compiled_inertias_and_geometry(self):
        import swgp_model as sw
        from scipy.spatial.transform import Rotation
        m=self.flat
        urdf=sw.source_robot()
        for link in urdf.findall('link'):
            b=m.body(link.get('name'))
            inertial=link.find('inertial')
            self.assertAlmostEqual(b.mass[0],float(inertial.find('mass').get('value')),places=10)
            np.testing.assert_allclose(b.ipos,sw.xyz(inertial.find('origin').get('xyz')),atol=1e-11)
            a=inertial.find('inertia')
            expected=np.array([[float(a.get('i'+''.join(sorted((x,y))))) for y in 'xyz'] for x in 'xyz'])
            rot=Rotation.from_quat(b.iquat[[1,2,3,0]]).as_matrix()
            np.testing.assert_allclose(rot@np.diag(b.inertia)@rot.T,expected,atol=2e-9,rtol=0)
            shapes=(m.geom_bodyid==b.id)&(m.geom_contype!=0)
            self.assertEqual(int(shapes.sum()),len(link.findall('collision')))
        for k in urdf.findall('joint'):
            j=m.joint(k.get('name'))
            axis=sw.xyz(k.find('axis').get('xyz'))
            # MuJoCo 编译时将 URDF 中截断小数的旋转轴单位化，核对方向即可。
            np.testing.assert_allclose(j.axis,axis/np.linalg.norm(axis),atol=1e-12,rtol=0)
            np.testing.assert_allclose(j.range,[float(k.find('limit').get(z)) for z in ('lower','upper')])
            b=m.body(k.find('child').get('link'))
            np.testing.assert_allclose(b.pos,sw.xyz(k.find('origin').get('xyz')),atol=1e-12)
        self.assertEqual(m.nu,23)

    def test_envelope(self):
        import swgp_model as sw
        big=np.array([True]*4+[False]*2+[True]*4+[False]*2+[True]+[False]*10)
        m=self.flat
        ctrl=sw.Envelope(m)
        np.testing.assert_array_equal(m.dof_armature[6:],np.where(big,.05556,.032))
        np.testing.assert_array_equal(ctrl.limit(np.zeros(23)),np.where(big,120,27))
        np.testing.assert_array_equal(ctrl.limit(np.full(23,30.)),0.)
        mid=ctrl.limit(np.full(23,15.))
        self.assertTrue(np.all((mid[big]>0)&(mid[big]<120)))
        self.assertTrue(np.all(mid[~big]==0))
        np.testing.assert_array_equal(mid,ctrl.limit(np.full(23,-15.)))

    def test_payload_replaces_placeholder(self):
        import swgp_model as sw
        m=sw.compile_scene(self.modules,'stairs',10.)
        self.assertEqual(m.body('backpack_link').mass[0],10.)
        self.assertAlmostEqual(m.body_subtreemass[m.body('base_link').id],43.48428234395573)
        np.testing.assert_array_equal(m.body('backpack_link').pos,[-.17,0.,.11])
        self.assertEqual((m.nq,m.nv,m.nu),(30,29,23))

    def test_mirror_profile_refuses_wrong_weights(self):
        import swgp_model as sw
        with tempfile.TemporaryDirectory() as folder:
            wrong=Path(folder)/'shared_ppo200_mirror_stairs.pt'
            wrong.write_bytes(b'invalid')
            with self.assertRaisesRegex(ValueError,'200'):
                sw.check_policy('stairs',wrong,None,None,None,mirror_200=True)

    def test_nominal_policy_step_and_reset(self):
        from keyboard_sim import Simulation
        from sim_paths import model_path
        if not model_path(self.models,'stairs',mirror_200=True).is_file():
            self.skipTest('本机未安装镜像 200 代模型')
        sim=Simulation('stairs','flat',self.modules,self.models,mirror_200=True)
        self.assertTrue(sim.sw_gp)
        self.assertIn('PPO 200',sim.variant)
        self.assertEqual(sim.pd_substeps,5)
        initial=sim.data.time
        sim.step([.25,0,0])
        self.assertAlmostEqual(sim.data.time-initial,.020)
        first=sim.data.qpos.copy()
        sim.reset()
        sim.step([.25,0,0])
        np.testing.assert_allclose(first,sim.data.qpos,atol=1e-10)
        self.assertTrue(np.all(np.isfinite(first)))
