"""Evaluate frozen native experts in three separate task scenes on one physics clock."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import threading
import traceback
import types

HERE=Path(__file__).resolve().parent
SHARED=HERE/'shared_policy'
sys.path[:0]=[str(HERE),str(SHARED),str(HERE.parents[1]),str(HERE.parents[2]/'rsl_rl')]
from expert_method_comparison import TASKS, read, sha, SEED


def native_module(task,*,joint):
    path=SHARED/('rollout_amp.py' if task=='run' else 'rollout.py')
    source=path.read_text(encoding='utf8')
    if joint:
        old='obs,reward,done,extra=env.step(action)' if task=='run' else 'obs,rewards,dones,extras=env.step(action)'
        new=old.replace('env.step(action)','yield (action,env,raw)')
        if source.count(old)!=1:raise ValueError('Unexpected native control-step implementation')
        source=source.replace(old,new)
    module=types.ModuleType('comparison_rollout_'+task);module.__file__=str(path);sys.modules[module.__name__]=module
    exec(compile(source,str(path),'exec'),module.__dict__)
    if task=='run':
        configure=module.configure_profile
        def fixed_profile(cfg,task,**kwargs):
            import torch
            from reference_router import ReferenceRouter
            def first_motion(router,env_ids):
                offsets=torch.as_tensor(router.offsets[:-1],device=router.device,dtype=torch.long)
                return offsets[router.env_library[env_ids]]
            ReferenceRouter.sample_motions_for_envs=first_motion
            cfg,audit=configure(cfg,task,**kwargs)
            cfg.animation.animation.random_initialize=False
            cfg.events.base_external_force_torque=None
            audit['fixed_reference']=dict(clip_index_per_structure=0,start_seconds=0.)
            return cfg,audit
        module.configure_profile=fixed_profile
    return module


def arguments(args,request,task,plan):
    spec=plan['teachers'][task]
    argv=['--plan',str(args.plan),'--design-ids',','.join(spec['design_ids']),
          '--output',request['outputs'][task],'--bo-conditions',str(args.conditions),'--expert-comparison',
          '--mode','evaluate','--profile','nominal','--randomization-strength','0',
          '--reset-yaw-range','0','--seed',str(SEED),'--steps','1000','--headless','--device',args.device]
    if task!='run':argv+=['--task',task]
    return argv


def joint_run(args,request,plan):
    from isaaclab.app import AppLauncher
    app=AppLauncher(args).app
    status=1
    try:
        import torch
        import robolab.tasks
        from mixed_scene import create_subscenes
        tasks=tuple(request['tasks']);generators=[];recipes=[]
        with ExitStack() as stack, torch.inference_mode():
            for task in tasks:
                module=native_module(task,joint=True)
                generator=module.prepare_rollout(arguments(args,request,task,plan),mixed_count=len(plan['teachers'][task]['design_ids']))
                stack.callback(generator.close);generators.append(generator);recipes.append(next(generator))
            sim,raws=create_subscenes(recipes,tasks)
            live={i:g.send(raw) for i,(g,raw) in enumerate(zip(generators,raws,strict=True))}
            print('EXPERT_COMPARISON_JOINT_READY',tasks,[r.num_envs for r in raws],flush=True)
            while live:
                for i,(action,env,raw) in live.items():
                    if env.clip_actions is not None:action=action.clamp(-env.clip_actions,env.clip_actions)
                    if tasks[i]=='run':
                        raw.action_manager.process_action(action);raw.recorder_manager.record_pre_step()
                    else:raw._pre_physics_step(action)
                for _ in range(raws[0].cfg.decimation):
                    for i,(_,_,raw) in live.items():
                        raw._sim_step_counter+=1
                        if tasks[i]=='run':raw.action_manager.apply_action()
                        else:raw._apply_action()
                        raw.scene.write_data_to_sim()
                    sim.step(render=False)
                    for i,(_,_,raw) in live.items():
                        if tasks[i]=='run':raw.recorder_manager.record_post_physics_decimation_step()
                        raw.scene.update(dt=raw.physics_dt)
                outcomes={}
                for i,(_,env,raw) in live.items():
                    obs,reward,terminated,truncated,extra=raw._finish_control_step()
                    if not raw.cfg.is_finite_horizon:extra['time_outs']=truncated
                    outcomes[i]=(env._extend(obs),reward,terminated|truncated,extra)
                for i,outcome in outcomes.items():
                    try:live[i]=generators[i].send(outcome)
                    except StopIteration as result:
                        if result.value!=0:raise RuntimeError(f'Native {tasks[i]} evaluation failed')
                        del live[i]
        print('EXPERT_COMPARISON_JOINT_COMPLETE',flush=True);status=0
    except BaseException:traceback.print_exc()
    finally:
        sys.stdout.flush();sys.stderr.flush()
        # Complete report files are the commit boundary; never rely on Kit shutdown status alone.
        timer=threading.Timer(90,lambda:os._exit(status));timer.daemon=True;timer.start()
        if status:os._exit(status)
        try:app.close()
        finally:timer.cancel()
    return status


def run_independent(module,argv):
    # Isaac Lab's AppLauncher.add_app_launcher_args inspects sys.argv before
    # the native parser consumes explicit argv. Expose the native CLI only.
    previous=sys.argv
    sys.argv=[str(module.__file__),*argv]
    try:
        try:next(module.prepare_rollout())
        except StopIteration as result:return result.value
        raise RuntimeError('Unexpected standalone rollout')
    finally:sys.argv=previous


def main():
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('request','plan','conditions'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--independent',choices=TASKS)
    AppLauncher.add_app_launcher_args(p);args=p.parse_args()
    request=read(args.request);plan=read(args.plan)
    if request['plan_sha256']!=sha(args.plan) or request['conditions_sha256']!=sha(args.conditions):raise ValueError('Request identity changed')
    if args.independent:
        task=args.independent
        module=native_module(task,joint=False);argv=arguments(args,request,task,plan)
        kit=args.kit_args or ''
        if kit:argv += [f'--kit_args={kit}']
        return run_independent(module,argv)
    return joint_run(args,request,plan)

if __name__=='__main__':os._exit(main())
