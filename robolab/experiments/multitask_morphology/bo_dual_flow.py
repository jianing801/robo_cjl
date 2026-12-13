"""双卡实验分阶段入口。各阶段可重复进入，实际进度由原始检查点和验收记录决定。"""
import argparse
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import bo
from round5_reference_input import verified_round5_files

PRIMARY = 20261104
REPEATS = (20261109, 20261110, 20261111)
SHARDS = {'first': (1, 30), 'last': (31, 50)}
ENTRY = Path(__file__).resolve().parent


def initial_commands(root, shared, gpu, stage, reference_python):
    baseline = root/f'original_{PRIMARY}/eval_200'
    panel = root/'panel'
    scoring = root/'scoring'
    common = ['--root', shared, '--round5-reference', baseline, '--updates', 200, '--gpu', gpu]
    init = [ENTRY/'bo_joint.py', 'initialize', *common, '--output', panel, '--measure-only']
    if stage in SHARDS:
        lo, hi = SHARDS[stage]
        return [[*init, '--first-index', lo, '--last-index', hi]]
    if stage != 'search':
        raise ValueError('Unknown panel stage')
    return [
        [*init, '--finalize-only'],
        [ENTRY/'bo.py', 'freeze-scoring', '--measurements-root', panel,
         '--original-rpo-reference', baseline, '--metric-profile', 'four',
         '--metric-weights', bo.FORMAL_FOUR_METRIC_WEIGHTS_PATH, '--output', scoring],
        [ENTRY/'bo_joint.py', 'search', *common, '--output', root/'search',
         '--surrogate', 'physical-matern', '--seed', 42, '--trials', 100,
         '--no-critic-warmup-from', 51, '--no-ankle-quota',
         '--scoring', scoring/'scoring.json', '--reference-python', reference_python,
         '--warp-cache', root/'warp_cache'],
        [ENTRY/'bo_dual_report.py', '--root', root, '--mode', 'search'],
    ]


def original_commands(root, actor, gpu, seed, design):
    if seed not in (PRIMARY, *REPEATS):
        raise ValueError('Unexpected training seed')
    folder = root/f'original_{seed}'
    tuning = folder/'tuning'
    train = [bo.SHARED/'mixed_finetune.py', '--plan', folder/'plan.json', '--student', actor,
             '--output', tuning, '--design-id', design, '--updates', 1000,
             '--num-envs', bo.MIXED_BO_ENVS, '--device', f'cuda:{gpu}', '--headless',
             '--training-conditions', 'native_expert', '--experimental-profile', bo.CURRENT_PPO_PROFILE,
             '--skip-critic-warmup', '--seed', seed, '--compact-training-artifacts']
    if (tuning/'manifest.json').exists():
        train.append('--resume')
    commands = [train]
    for step in (200, 1000):
        command = [ENTRY/'bo_original_checkpoint.py', '--training-root', tuning, '--student', actor,
                   '--seed', seed, '--update', step, '--output', folder/f'eval_{step}', '--gpu', gpu]
        if (seed, step) != (PRIMARY, 200):
            command.extend(['--reference', root/f'original_{PRIMARY}/eval_200'])
        commands.append(command)
    return commands


def run(root, command):
    if (root/'USER_PAUSED').exists():
        raise KeyboardInterrupt('USER_PAUSED')
    print('DUAL_STAGE_COMMAND', *command, flush=True)
    subprocess.run([sys.executable, '-B', '-u', *map(str, command)], check=True)


def original_assets(root, donor_path, donor, gpu, reference_python):
    """Generate the GP-predicted singleton from the same frozen donor as BO."""
    from bo_continuous_assets import prepare_candidate
    folder = root/'original_assets'
    src = folder/'plan.json'
    if not src.exists():
        if (root/'USER_PAUSED').exists():
            raise KeyboardInterrupt('USER_PAUSED')
        args = SimpleNamespace(gpu=gpu, reference_python=reference_python,
                               search_root=root, warp_cache=root/'warp_cache')
        generated, frozen, _ = prepare_candidate(
            bo, args, folder, donor_path, donor, list(bo.RPO_REFERENCE_KEY))
        if bo.load_plan(generated) != frozen or frozen['reference_structure_key'] != list(bo.RPO_REFERENCE_KEY):
            raise ValueError('Generated original morphology differs from the requested RPO')
        bo.freeze(src, frozen)
        if bo.sha(src) != bo.sha(generated):
            raise ValueError('Generated plan differs from the published original assets')
    return src


def original(root, shared, gpu, seed, reference_python=None):
    from finetune_state import select_candidate
    donor_path, donor, actor = verified_round5_files(bo, shared, shared/'shared_policy_round5')
    src = root/'original_assets/plan.json'
    if seed == PRIMARY:
        src = original_assets(root, donor_path, donor, gpu, reference_python)
    elif not src.is_file():
        raise FileNotFoundError('Copy the verified original assets from the primary run before repeating')
    original_plan = bo.load_plan(src)
    _, candidate = select_candidate(original_plan, design_key=bo.RPO_REFERENCE_KEY)
    if (original_plan['selected_structure_keys'] != [list(bo.RPO_REFERENCE_KEY)]
            or original_plan['schema'] != donor['schema']
            or any(original_plan['teachers'][t]['checkpoint_sha256'] != donor['teachers'][t]['checkpoint_sha256']
                   for t in bo.TASKS)):
        raise ValueError('Original reference is not the required singleton with identical expert priors')
    folder = root/f'original_{seed}'
    folder.mkdir(exist_ok=True)
    plan = folder/'plan.json'
    bo.freeze(plan, original_plan)
    if bo.sha(plan) != bo.sha(src):
        raise ValueError('Original plan changed')
    commands = original_commands(root, actor, gpu, seed, candidate['design_ids']['stairs'])
    tuning = folder/'tuning'
    receipt = tuning/'training_completed.json'
    if not receipt.exists():
        run(root, commands[0])
    record = bo.read(receipt)
    manifest = bo.read(tuning/'manifest.json')
    if (manifest['ppo_algorithm'] != bo.CURRENT_PPO_ALGORITHM
            or manifest['native_ppo_settings'] != bo.CURRENT_PPO_SETTINGS
            or record['result'] != 'CANDIDATE_FINETUNED' or record['ppo_updates'] != 1000
            or record['manifest_sha256'] != bo.sha(tuning/'manifest.json')
            or record['checkpoint_sha256'] != bo.sha(tuning/'checkpoints/update_001000.json')
            or record['student_sha256'] != bo.sha(tuning/'shared_actor_finetuned.pt')
            or manifest['seed'] != seed or manifest['initial_actor_sha256'] != bo.sha(actor)):
        raise ValueError('Incorrect original training completion record')
    for command in commands[1:]:
        run(root, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--shared-root', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--reference-python', type=Path)
    parser.add_argument('stage', choices=('reference', 'first', 'last', 'repeat', 'search'))
    a = parser.parse_args()
    root, shared = a.root.resolve(), a.shared_root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    if a.stage == 'search' and not (a.reference_python and a.reference_python.is_file()):
        parser.error('Search requires the HHTools interpreter')
    if a.stage in ('reference','repeat'):
        if a.stage == 'repeat' and not (root/'panel/shard_31_50_completed.json').is_file():
            parser.error('Finish the second fixed panel shard first')
        for seed in ((PRIMARY,) if a.stage == 'reference' else REPEATS):
            original(root, shared, a.gpu, seed, a.reference_python)
        if a.stage == 'repeat':
            run(root, [ENTRY/'bo_dual_report.py', '--root', root, '--mode', 'original'])
    else:
        for command in initial_commands(root, shared, a.gpu, a.stage, a.reference_python):
            run(root, command)
    print('DUAL_STAGE_VERIFIED', a.stage, flush=True)


if __name__ == '__main__':
    main()
