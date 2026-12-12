"""PPO-only operating conditions inherited from frozen native task recipes.

Demonstration/DAgger collection and fixed-condition measurement retain their
existing profiles. Native observation corruption is replaced by the existing
shared fresh-frame sensor noise, never applied twice.
"""
from copy import deepcopy
from randomization import configure_profile

NATIVE_EXPERT_CONDITIONS = 'native_expert'
LEGACY_CONDITIONS = 'continuous_locomotion'
TRAINING_CONDITIONS = (NATIVE_EXPERT_CONDITIONS, LEGACY_CONDITIONS)
MATURE_PAYLOAD_UPDATE = 12000
ROUGH_LEVEL_PERCENT = (5, 5, 5, 13, 19, 23, 15, 5, 5, 5)


def validate_training_conditions(mode, profile, strength):
    if mode not in TRAINING_CONDITIONS:
        raise ValueError('Unknown PPO operating-condition protocol')
    if mode == NATIVE_EXPERT_CONDITIONS and (profile != 'robust' or strength != 1.):
        raise ValueError('Native expert PPO conditions require full native randomization')
    return mode


def configure_native_training(cfg, task, *, seed, profile='robust', strength=1.):
    validate_training_conditions(NATIVE_EXPERT_CONDITIONS, profile, strength)
    # Reuse the shared observation adapter and audit, restoring the source's
    # exact command, events, reset distribution and actuator-delay configuration.
    result, audit = configure_profile(cfg, task, profile=profile, strength=strength, seed=seed)
    result.commands = deepcopy(cfg.commands)
    result.events = deepcopy(cfg.events)
    for name, motor in result.scene.robot.actuators.items():
        source = cfg.scene.robot.actuators[name]
        if hasattr(source, 'min_delay'):
            motor.min_delay, motor.max_delay = source.min_delay, source.max_delay
    command = result.commands.base_velocity if task == 'run' else result.commands
    audit['commands'] = dict(ranges={key: tuple(getattr(command.ranges, key)) for key in
        ('lin_vel_x', 'lin_vel_y', 'ang_vel_z', 'heading')},
        resampling_time_range=tuple(command.resampling_time_range),
        rel_standing_envs=command.rel_standing_envs, rel_heading_envs=command.rel_heading_envs,
        heading_command=command.heading_command,
        standing_commands=command.rel_standing_envs > 0., source=NATIVE_EXPERT_CONDITIONS)
    if hasattr(command, 'heading_control_stiffness'):
        audit['commands']['heading_control_stiffness'] = command.heading_control_stiffness
    audit['reset'] = dict(base=deepcopy(result.events.reset_base.params),
        joint_position=tuple(result.events.reset_robot_joints.params['position_range']),
        joint_velocity=tuple(result.events.reset_robot_joints.params['velocity_range']))
    audit['ppo_operating_conditions'] = dict(kind=NATIVE_EXPERT_CONDITIONS,
        native_terrain=True, native_reset_events=True, full_native_randomization=True,
        payload_phase_update=MATURE_PAYLOAD_UPDATE if task == 'backpack' else None,
        observation_noise='shared_fresh_frame_only')
    return result, audit


def native_payload_properties(module, num_envs, *, seed, payload_range):
    bounds = tuple(payload_range(MATURE_PAYLOAD_UPDATE))
    rows = module.sample_backpack_properties(num_envs, seed=seed, mass_range_kg=bounds)
    for i, row in enumerate(rows):
        row['env_id'] = i
        row['sampling_mass_range_kg'] = bounds
    return rows


def native_terrain_scenarios(num_envs, design_ids, terrain_columns, terrain_levels):
    if not design_ids or len(terrain_columns) != num_envs or len(terrain_levels) != num_envs:
        raise ValueError('Native terrain layout does not cover the live environments')
    return [dict(environment_id=i, design_id=design_ids[i % len(design_ids)], task='stairs',
        terrain_column=int(terrain_columns[i]), terrain_level=int(terrain_levels[i])) for i in range(num_envs)]


def _fixed_rough_layout(columns, percent):
    """Apportion 2048 slots globally, then spread each level over native terrain columns."""
    if tuple(percent) != ROUGH_LEVEL_PERCENT or any(type(p) is not int for p in percent):
        raise ValueError('Unexpected fixed Rough level percentages')
    if len(columns) != 2048:
        raise ValueError('Fixed Rough layout requires 2048 environments')
    by_column = [[] for _ in range(20)]
    for env_id, col in enumerate(columns):
        if type(col) is not int or not 0 <= col < len(by_column):
            raise ValueError('Invalid Rough terrain column')
        by_column[col].append(env_id)
    if any(len(ids) not in (102, 103) for ids in by_column):
        raise ValueError('Expected balanced native Rough terrain columns')

    # 最大余数法，余数相同按小等级优先。每列先排满 100 个基础名额，
    # 再把剩余 2～3 个名额给当前缺口最大的不同等级，避免某列集中在某一级。
    levels = range(len(percent))
    target = [len(columns) * p // 100 for p in percent]
    order = sorted(levels, key=lambda i: len(columns) * percent[i] % 100, reverse=True)
    for i in order[:len(columns) - sum(target)]:
        target[i] += 1
    remaining = [total - len(by_column) * p for total, p in zip(target, percent)]
    layout = [None] * len(columns)
    for ids in sorted(by_column, key=len, reverse=True):
        counts = list(percent)
        for i in sorted(levels, key=remaining.__getitem__, reverse=True)[:len(ids) - 100]:
            counts[i] += 1
            remaining[i] -= 1
        slots = (level for level, n in enumerate(counts) for _ in range(n))
        for env_id, level in zip(ids, slots, strict=True):
            layout[env_id] = level
    if any(remaining):
        raise ValueError('Fixed Rough allocation did not meet the requested level counts')
    return layout, target


def fixed_rough_recipe(recipe, percent, output, *, seed):
    """Keep row-based mesh generation but never move a robot to another row on reset."""
    import numpy as np
    import torch
    from persistence import write_json_new

    native_env, cfg = recipe
    generator = cfg.scene.terrain.terrain_generator
    if not generator.curriculum or (generator.num_rows, generator.num_cols) != (10, 20):
        raise ValueError('Fixed Rough training requires the native 10-by-20 curriculum mesh')
    # 续训会更换采样进程的随机种子，地形沿用本轮微调最初的训练种子。
    generator.seed = seed

    class SeededTerrain(generator.class_type):
        def __init__(self, cfg, device):
            # Isaac Lab 的随机高度场还会使用全局 NumPy，随机方格使用 Torch。
            # 只隔离生成网格时的随机数，保留后续复位事件自己的随机状态。
            numpy_state = np.random.get_state()
            devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
            try:
                with torch.random.fork_rng(devices=devices):
                    np.random.seed(seed % 2**32)
                    torch.default_generator.manual_seed(seed)
                    if devices:
                        torch.cuda.manual_seed(seed)
                    super().__init__(cfg=cfg, device=device)
            finally:
                np.random.set_state(numpy_state)

    generator.class_type = SeededTerrain

    class FixedRough(native_env):
        def _initialize_task(self):
            # BaseEnv._initialize_task 内部会首次复位，必须先设置物理原点。
            terrain = self.scene.terrain
            if tuple(terrain.terrain_origins.shape) != (10, 20, 3):
                raise ValueError('Live Rough terrain grid differs from its declared shape')
            self._rough_columns = terrain.terrain_types.clone()
            layout, target = _fixed_rough_layout(self._rough_columns.tolist(), percent)
            self._rough_levels = terrain.terrain_levels.new_tensor(layout)
            terrain.terrain_levels.copy_(self._rough_levels)
            origins = terrain.terrain_origins[self._rough_levels, self._rough_columns]
            terrain.env_origins.copy_(origins)
            self.scene.env_origins.copy_(origins)
            super()._initialize_task()
            self.verify_fixed_rough_layout()
            write_json_new(output / 'rough_level_layout.json', dict(
                terrain_seed=seed, level_percent=list(percent), level_counts=target,
                native_mesh_curriculum=True, promote_or_demote_on_reset=False))

        def update_terrain_levels(self, env_ids):
            # 仅关闭升降级。由原生 _reset_idx 继续随机化姿态、关节状态、指令等。
            return {}

        def verify_fixed_rough_layout(self):
            terrain = self.scene.terrain
            origins = terrain.terrain_origins[self._rough_levels, self._rough_columns]
            if not (torch.equal(terrain.terrain_types, self._rough_columns)
                    and torch.equal(terrain.terrain_levels, self._rough_levels)
                    and torch.equal(terrain.env_origins, origins)
                    and torch.equal(self.scene.env_origins, origins)):
                raise ValueError('Fixed Rough level, column or reset origin drifted during training')

    return FixedRough, cfg
