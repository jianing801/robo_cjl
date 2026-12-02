"""Joint deterministic evaluation of three native task scenes in one Kit process."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import time
import traceback
import types

HERE = Path(__file__).resolve().parent
TASKS = ('stairs', 'backpack', 'run')


def deferred_rollout(task, preferred_cache):
    path = HERE / ('rollout_amp.py' if task == 'run' else 'rollout.py')
    source = path.read_text(encoding='utf-8')
    # Keep the frozen rollout source, capture hooks and report writing intact.
    # Only suspend the generator at the call which normally advances its world.
    old = 'env.step(action)'
    new = '(yield (action, env, raw))'
    if source.count(old) != 1:
        raise ValueError('Unexpected native rollout control-step implementation')
    import rollout
    original_reuse = rollout.reuse_assets

    def reuse(cfg, roots, out, name, designs):
        # The unchanged native converter-hash check decides whether the precise
        # training USD can actually be reused. Fall back to the original roots.
        roots = list(roots)
        direct = preferred_cache.get(name)
        ordered = [direct] if direct else []
        for root in roots:
            for design in designs:
                directory = Path(root) / design['id']
                if (directory / '.asset_hash').is_file():
                    ordered.append(str(directory))
        selected = original_reuse(cfg, ordered, out, name, designs)
        if all(row['reused'] for row in selected):
            return selected
        return original_reuse(cfg, ordered+roots, out, name, designs)

    module = types.ModuleType('joint_bo_rollout_'+task)
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(source.replace(old, new), str(path), 'exec'), module.__dict__)
    if task == 'run':
        # AMP imports reuse_assets from the standard rollout module locally.
        rollout.reuse_assets = reuse
    else:
        module.reuse_assets = reuse
    return module.prepare_rollout


def run(args):
    import torch
    import robolab.tasks
    from contract import load_plan
    from mixed_scene import create_subscenes
    plan = load_plan(args.plan)
    config = json.loads(args.request.read_text(encoding='utf-8'))
    generators, recipes = [], []
    with ExitStack() as stack, torch.inference_mode():
        for task in TASKS:
            spec = plan['teachers'][task]
            argv = ['--plan', str(args.plan), '--student', str(args.student), '--design-ids', spec['design_ids'][0],
                    '--output', config['outputs'][task], '--bo-conditions', str(args.conditions), '--mode', 'evaluate',
                    '--profile', 'nominal', '--randomization-strength', '0', '--steps', str(config['steps']),
                    '--seed', str(config['seed']), '--reset-yaw-range', '0', '--headless', '--device', args.device]
            if task != 'run':
                argv += ['--task', task]
            g = deferred_rollout(task, config['training_cache'])(argv, mixed_count=config['copies'])
            generators.append(g)
            stack.callback(g.close)
            recipes.append(next(g))
        sim, raws = create_subscenes(recipes, TASKS)
        requests = {i:g.send(raw) for i,(g,raw) in enumerate(zip(generators,raws,strict=True))}
        print('BO_JOINT_EVALUATION_READY', TASKS, flush=True)
        while requests:
            for i,(action,env,raw) in requests.items():
                if env.clip_actions is not None:
                    action = action.clamp(-env.clip_actions, env.clip_actions)
                if TASKS[i] == 'run':
                    raw.action_manager.process_action(action)
                    raw.recorder_manager.record_pre_step()
                else:
                    raw._pre_physics_step(action)
            for _ in range(raws[0].cfg.decimation):
                for i,(_,_,raw) in requests.items():
                    raw._sim_step_counter += 1
                    if TASKS[i] == 'run':
                        raw.action_manager.apply_action()
                    else:
                        raw._apply_action()
                    raw.scene.write_data_to_sim()
                sim.step(render=False)
                for i,(_,_,raw) in requests.items():
                    if TASKS[i] == 'run':
                        raw.recorder_manager.record_post_physics_decimation_step()
                    raw.scene.update(dt=raw.physics_dt)
            outcomes = {}
            for i,(_,env,raw) in requests.items():
                obs,reward,terminated,truncated,extra = raw._finish_control_step()
                if not raw.cfg.is_finite_horizon:
                    extra['time_outs'] = truncated
                outcomes[i] = (env._extend(obs), reward, terminated|truncated, extra)
            for i,outcome in outcomes.items():
                try:
                    requests[i] = generators[i].send(outcome)
                except StopIteration as result:
                    if result.value != 0:
                        raise RuntimeError(f'Native task {TASKS[i]} failed: {result.value}')
                    del requests[i]
        print('BO_JOINT_EVALUATION_COMPLETE', flush=True)


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('plan', 'student', 'conditions', 'request'):
        p.add_argument('--'+name, type=Path, required=True)
    AppLauncher.add_app_launcher_args(p)
    a = p.parse_args()
    a.kit_args = (a.kit_args or '') + f' --/renderer/multiGpu/enabled=false --portable-root {a.request.parent/"portable"} --portable'
    start = time.monotonic()
    app = AppLauncher(a).app
    try:
        run(a)
        print('BO_JOINT_SECONDS', time.monotonic()-start, flush=True)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
    # The established mixed PPO worker uses this same exit strategy for shared scenes.
    sys.stdout.flush(); sys.stderr.flush(); os._exit(0)


if __name__ == '__main__':
    main()
