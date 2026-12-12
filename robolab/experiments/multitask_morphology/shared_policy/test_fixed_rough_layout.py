"""Exercise the shared PPO-only terrain wrapper without loading Isaac Sim."""
from collections import Counter
import json
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from native_training_conditions import ROUGH_LEVEL_PERCENT, _fixed_rough_layout, fixed_rough_recipe
from training_reward import rough_terrain_snapshot


COUNTS = [103, 103, 103, 266, 389, 471, 307, 102, 102, 102]


def _columns():
    return torch.floor(torch.arange(2048) / (2048 / 20)).long()


def test_fixed_counts_are_balanced_within_every_native_column():
    assert ROUGH_LEVEL_PERCENT == (5, 5, 5, 13, 19, 23, 15, 5, 5, 5)
    columns = _columns().tolist()
    levels, counts = _fixed_rough_layout(columns, ROUGH_LEVEL_PERCENT)
    assert counts == COUNTS
    assert [levels.count(i) for i in range(10)] == COUNTS
    for col in range(20):
        histogram = Counter(level for level, c in zip(levels, columns) if c == col)
        for level, percentage in enumerate(ROUGH_LEVEL_PERCENT):
            assert abs(histogram[level] - columns.count(col) * percentage / 100) < 1


class NativeEnv:
    def __init__(self):
        self.num_envs = 2048
        self.resets = 0
        self.scene = NS(terrain=NS(
            terrain_types=_columns(), terrain_levels=torch.zeros(2048, dtype=torch.long),
            terrain_origins=torch.arange(600.).reshape(10, 20, 3), env_origins=torch.zeros(2048, 3)),
            env_origins=torch.zeros(2048, 3))

    def _initialize_task(self):
        self.reset(torch.arange(self.num_envs))
        self.start = self.scene.env_origins.clone()

    def reset(self, ids):
        self.resets += 1
        self.update_terrain_levels(ids)

    def update_terrain_levels(self, ids):
        raise AssertionError('The native promotion/demotion rule must not run')


class NativeTerrain:
    def __init__(self, cfg, device):
        self.mesh = (np.random.default_rng(cfg.seed).random(), np.random.random(),
                     torch.rand(1, device=device).item())


def _make_env(out, worker_seed):
    generator = NS(curriculum=True, num_rows=10, num_cols=20, seed=None, class_type=NativeTerrain)
    cfg = NS(seed=worker_seed, scene=NS(terrain=NS(terrain_generator=generator)))
    cls, live_cfg = fixed_rough_recipe((NativeEnv, cfg), list(ROUGH_LEVEL_PERCENT), out, seed=20261107)
    assert live_cfg.seed == worker_seed and generator.seed == 20261107 and generator.curriculum
    raw = cls()
    raw.mesh = generator.class_type(generator, 'cpu').mesh
    raw._initialize_task()
    return raw


def test_fixed_levels_before_first_reset_and_on_worker_restart(tmp_path):
    rng = torch.get_rng_state()
    np_before = np.random.get_state()
    env = _make_env(tmp_path, 20261107)
    terrain = env.scene.terrain
    assert torch.equal(terrain.terrain_types, _columns())
    actual = terrain.terrain_origins[terrain.terrain_levels, _columns()]
    assert torch.equal(env.start, actual)
    env.reset(torch.tensor([0, 10, 567, 2047]))
    assert env.resets == 2
    assert torch.equal(terrain.env_origins, actual)
    assert torch.equal(env.scene.env_origins, actual)
    assert rough_terrain_snapshot(env)['level_counts'] == {str(i): n for i, n in enumerate(COUNTS)}
    audit = json.loads((tmp_path / 'rough_level_layout.json').read_text())
    assert audit['level_counts'] == COUNTS and not audit['promote_or_demote_on_reset']
    restart = tmp_path / 'new_attempt'
    restart.mkdir()
    resumed = _make_env(restart, 20261107 + 1009 * 10)
    assert torch.equal(resumed.start, env.start)
    assert torch.equal(rng, torch.get_rng_state())
    np.testing.assert_equal(np_before, np.random.get_state())
    expected = (np.random.default_rng(20261107).random(), np.random.RandomState(20261107).random(),
                torch.rand(1, generator=torch.Generator().manual_seed(20261107)).item())
    assert resumed.mesh == env.mesh == expected


def test_fixed_levels_reject_mismatched_columns_and_percentages():
    with pytest.raises(ValueError, match='percentages'):
        _fixed_rough_layout(_columns().tolist(), [10] * 10)
    with pytest.raises(ValueError, match='2048'):
        _fixed_rough_layout(_columns().tolist()[:1366], ROUGH_LEVEL_PERCENT)
    with pytest.raises(ValueError, match='balanced'):
        _fixed_rough_layout([0] * 2048, ROUGH_LEVEL_PERCENT)


@pytest.mark.parametrize('changed', ['types', 'levels', 'terrain_origin', 'scene_origin'])
def test_live_snapshot_fails_on_reassignment(tmp_path, changed):
    raw = _make_env(tmp_path, 20261107)
    terrain = raw.scene.terrain
    tensor = dict(types=terrain.terrain_types, levels=terrain.terrain_levels,
                  terrain_origin=terrain.env_origins, scene_origin=raw.scene.env_origins)[changed]
    tensor[0] += 1
    with pytest.raises(ValueError, match='drifted'):
        rough_terrain_snapshot(raw)


@pytest.mark.parametrize('fixed', [True, False])
def test_mixed_preparation_routes_only_new_rough(monkeypatch, tmp_path, fixed):
    import mixed_finetune as worker
    from finetune_settings import CURRENT_PPO_SETTINGS

    def prepare(args, *, mixed_count, training_conditions):
        assert mixed_count == 2048 and training_conditions == 'native_expert'
        assert args[args.index('--seed') + 1] == '20271197'
        mesh = NS(curriculum=True, num_rows=10, num_cols=20, seed=None, class_type=NativeTerrain)
        return (yield NativeEnv, NS(scene=NS(terrain=NS(terrain_generator=mesh))))

    def create(recipes, tasks):
        for name, (env, cfg) in zip(tasks, recipes, strict=True):
            mesh = cfg.scene.terrain.terrain_generator
            if name == 'stairs' and fixed:
                assert env is not NativeEnv and mesh.seed == 20261107
            else:
                assert env is NativeEnv and mesh.class_type is NativeTerrain and mesh.seed is None
        return None, tasks

    app = NS(__file__=worker.HERE.parents[2] / 'robolab/__init__.py', tasks=NS())
    monkeypatch.setitem(sys.modules, 'robolab', app)
    monkeypatch.setitem(sys.modules, 'robolab.tasks', app.tasks)
    monkeypatch.setitem(sys.modules, 'mixed_scene', NS(create_subscenes=create))
    for module in ('rollout', 'rollout_amp'):
        monkeypatch.setitem(sys.modules, module, NS(prepare_rollout=prepare))
    monkeypatch.setattr(worker, 'NativeTask', lambda name, raw, protocol: raw)
    args = NS(seed=20261107, profile='robust', randomization_strength=1., device='cuda:0',
              training_conditions='native_expert')
    plan = {'teachers': {name: {'design_ids': ['tr_test']} for name in worker.TASKS}}
    _, backends = worker.prepare_tasks(args, plan, tmp_path, tmp_path, {}, (2048,) * 3, 20271197,
        rough_level_percent=CURRENT_PPO_SETTINGS['rough_level_percent'] if fixed else None)
    assert tuple(backends) == worker.TASKS
