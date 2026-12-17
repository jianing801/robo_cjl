import json
import tempfile
import unittest
from pathlib import Path
from sim_paths import resolve_bundle, save_settings, TASKS

class TestPortableSimPaths(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name); self.config=self.root/'sim.local.json'
        self.modules=self.root/'official'/'modules'
        scene=self.modules/'roboparty_train/robolab/data/robots/roboparty/rpo/mjcf'; scene.mkdir(parents=True)
        for name in ('rpo.xml','rpo_terrain.xml','rpo_stairs.xml'):
            (scene/name).write_text('<mujoco/>')
        robot=self.modules/'roboparty_deploy/src/inference/robots/rpo/robot.yaml'; robot.parent.mkdir(parents=True); robot.write_text('robot: {}')
        self.models=self.root/'models'; self.models.mkdir()
        for task in TASKS: (self.models/f'shared_ppo1000_{task}.pt').write_bytes(b'model')
    def test_accept_official_root_and_save(self):
        pair=resolve_bundle(self.modules.parent,self.models,settings_path=self.config,environ={})
        self.assertEqual(pair,(self.modules,self.models))
        save_settings(self.config,*pair)
        self.assertEqual(resolve_bundle(settings_path=self.config,environ={}),pair)
    def test_environment_and_cli_override(self):
        save_settings(self.config,self.modules,self.models)
        env={'RPO_OFFICIAL_ROOT':str(self.root/'missing'),'RPO_SIM_MODELS':str(self.root/'missing')}
        self.assertEqual(resolve_bundle(self.modules,self.models,settings_path=self.config,environ=env),(self.modules,self.models))
        with self.assertRaises(FileNotFoundError): resolve_bundle(settings_path=self.config,environ=env)
    def test_incomplete_model_set_fails_before_gui(self):
        (self.models/'shared_ppo1000_run.pt').unlink()
        with self.assertRaisesRegex(FileNotFoundError,'shared_ppo1000_run.pt'):
            resolve_bundle(self.modules,self.models,settings_path=self.config,environ={})
    def test_mirror_requires_its_own_three_models(self):
        with self.assertRaisesRegex(FileNotFoundError,'shared_ppo200_mirror_stairs.pt'):
            resolve_bundle(self.modules,self.models,mirror_200=True)
        for task in TASKS:
            (self.models/f'shared_ppo200_mirror_{task}.pt').write_bytes(b'mirror')
        self.assertEqual(resolve_bundle(self.modules,self.models,mirror_200=True),(self.modules,self.models))
    def test_model_settings_remain_separate(self):
        mirror=self.root/'mirror'
        mirror.mkdir()
        for task in TASKS:
            (mirror/f'shared_ppo200_mirror_{task}.pt').write_bytes(b'mirror')
        save_settings(self.config,self.modules,self.models)
        save_settings(self.config,self.modules,mirror,mirror_200=True)
        self.assertEqual(resolve_bundle(settings_path=self.config,environ={})[1],self.models)
        self.assertEqual(resolve_bundle(settings_path=self.config,environ={'RPO_SIM_MODELS':'unused'},mirror_200=True)[1],mirror)
        save_settings(self.config,self.modules,self.models)
        self.assertEqual(resolve_bundle(settings_path=self.config,environ={},mirror_200=True)[1],mirror)

    def test_scene_export_needs_no_models(self):
        self.assertEqual(resolve_bundle(self.modules,self.root/'empty',require_models=False)[0],self.modules)
    def test_missing_config_explains_setup(self):
        with self.assertRaisesRegex(FileNotFoundError,'--configure'):
            resolve_bundle(settings_path=self.config,environ={})
    def test_invalid_config_does_not_silently_fallback(self):
        self.config.write_text('{}')
        with self.assertRaises(ValueError): resolve_bundle(settings_path=self.config,environ={})
    def test_explicit_paths_repair_invalid_config(self):
        self.config.write_text('{}')
        pair=resolve_bundle(self.modules,self.models,settings_path=self.config,environ={})
        save_settings(self.config,*pair)
        self.assertEqual(resolve_bundle(settings_path=self.config,environ={}),pair)
