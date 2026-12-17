"""Keyboard-controlled RPO MuJoCo Sim2Sim (local simulation ONLY).

Default: SW-GP RPO with the 200-update all-task mirror actor and 10 kg backpack.
Use --sw-gp-1000 or --official-1000 to compare the older 1000-update actor.
All modes use 1 ms integration, 50 Hz inference and no hardware connection.
"""
from __future__ import annotations
import argparse, time, json
from pathlib import Path
import numpy as np
import yaml

HERE=Path(__file__).resolve().parent
from sim_paths import TASKS, SETTINGS, resolve_bundle, save_settings, model_path
PHYSICS_DT=.001
DECIMATION=20
TAU_LIMIT=200.
SCENES=('flat','terrain','stairs')
# Training fixture dimensions and torso-relative center; fixed rigid ideal box.
PAYLOAD_SIZE=np.array([.12,.15,.20]);PAYLOAD_CENTER=(-.17,0.,.11)
PAYLOAD_GEARS=(0.,2.5,5.,7.5,10.,12.5,15.)


def selection_after(selection,key):
    task,scene,payload=selection
    if key in ('F1','F2','F3'):
        new_task=TASKS[int(key[1])-1]
        return new_task,scene,10. if new_task=='backpack' else 0.
    if key in ('F5','F6','F7'):
        return task,SCENES[int(key[1])-5],payload
    if key=='B':return task,scene,0. if payload>0 else 10.
    if key=='X':return task,scene,next((v for v in PAYLOAD_GEARS if v>payload+1e-8),PAYLOAD_GEARS[-1])
    if key=='Z':return task,scene,next((v for v in reversed(PAYLOAD_GEARS) if v<payload-1e-8),PAYLOAD_GEARS[0])
    return selection


def load_scene_model(modules,scene,payload_kg):
    import mujoco,xml.etree.ElementTree as ET
    if scene not in SCENES:raise ValueError(scene)
    xml=Path(modules)/'roboparty_train/robolab/data/robots/roboparty/rpo/mjcf'/dict(zip(SCENES,('rpo.xml','rpo_terrain.xml','rpo_stairs.xml')))[scene]
    if not xml.is_file():raise FileNotFoundError(xml)
    if not 0<=payload_kg<=15:raise ValueError('Simulation payload must be 0–15 kg')
    if payload_kg==0:return mujoco.MjModel.from_xml_path(str(xml))
    root=ET.parse(xml).getroot();compiler=root.find('compiler')
    compiler.set('meshdir',(xml.parent/compiler.get('meshdir','')).resolve().as_posix())
    torso=root.find(".//body[@name='torso_link']")
    if torso is None:raise ValueError('Official torso_link not found')
    # Include the mass and inertia at the exact rigid training mount. The visible box
    # is non-colliding, so the test does not introduce undocumented strap/contact physics.
    fmt=lambda arr:' '.join(f'{float(x):.10g}' for x in arr)
    box=ET.SubElement(torso,'body',{'name':'keyboard_backpack_payload','pos':fmt(PAYLOAD_CENTER)})
    x,y,z=PAYLOAD_SIZE
    inertia=payload_kg/12.*np.array([y*y+z*z,x*x+z*z,x*x+y*y])
    ET.SubElement(box,'inertial',{'pos':'0 0 0','mass':str(payload_kg),'diaginertia':fmt(inertia)})
    ET.SubElement(box,'geom',{'name':'keyboard_backpack_visual','type':'box','size':fmt(PAYLOAD_SIZE/2),'rgba':'0.18 0.38 0.72 1','contype':'0','conaffinity':'0','mass':'0','group':'1'})
    return mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))


def load_config(task):
    if task not in TASKS:raise ValueError(task)
    p=HERE/'configs'/f'shared_ppo1000_{task}.yaml'
    c=yaml.safe_load(p.read_text(encoding='utf8'))['inference_node']['ros__parameters']
    assert c['joint_num']==23 and c['frame_stacks']==[10] and c['obs_stack_orders']==['frame_major']
    assert c['action_scale']==[.25] and c['dt']*c['decimation']==PHYSICS_DT*DECIMATION
    return c


def command_from_keys(keys,limits,scale,focused=True):
    """Hold direction keys; releasing them (or losing focus) means zero command."""
    keys=set(keys);b=np.asarray(limits,dtype=float).reshape(3,2)
    if not focused or 'SPACE' in keys:return np.zeros(3,dtype=float)
    signs=np.array([int('W' in keys)-int('S' in keys),int('A' in keys)-int('D' in keys),int('Q' in keys)-int('E' in keys)])
    level=float(np.clip(scale,0,1))
    result=np.where(signs>0,b[:,1],np.where(signs<0,b[:,0],0.))*level
    return np.clip(result,b[:,0],b[:,1])


class History:
    def __init__(self):self.reset()
    def reset(self):self.buffer=None
    def push(self,obs):
        obs=np.asarray(obs,dtype=np.float32);assert obs.shape==(78,)
        self.buffer=np.tile(obs,(10,1)) if self.buffer is None else np.concatenate((self.buffer[1:],obs[None]),axis=0)
        return self.buffer.reshape(1,780)


def make_observation(omega,gravity,cmd,q,qd,q0,last,mapping):
    return np.concatenate((omega,gravity,cmd,(q-q0)[mapping],qd[mapping],last)).astype(np.float32)


def target_from_action(action,q0,mapping,scale):
    result=q0.copy();result[mapping]+=np.asarray(action)*scale
    return result


class Simulation:
    def __init__(self,task,scene,modules,models,payload_kg=0.,sw_gp=False,*,mirror_200=False):
        import mujoco, torch
        from scipy.spatial.transform import Rotation
        self.mj=mujoco;self.torch=torch;self.Rotation=Rotation;torch.set_num_threads(1)
        self.task=task;self.scene=scene;self.payload_kg=float(payload_kg);self.cfg=load_config(task)
        self.mirror_200=mirror_200
        self.sw_gp=sw_gp or mirror_200
        body='SW-GP' if self.sw_gp else 'Official'
        self.variant=body+(' | PPO 200 | Mirror x3' if mirror_200 else ' | PPO 1000')
        self.envelope=None
        self.pd_substeps=1
        if self.sw_gp:
            import swgp_model
            self.model=swgp_model.compile_scene(modules,scene,self.payload_kg)
            self.envelope=swgp_model.Envelope(self.model)
            self.pd_substeps=swgp_model.PD_SUBSTEPS
        else:
            self.model=load_scene_model(modules,scene,self.payload_kg)
        self.model.opt.timestep=PHYSICS_DT
        self.data=mujoco.MjData(self.model);assert (self.model.nq,self.model.nv,self.model.nu)==(30,29,23)
        hw=modules/'roboparty_deploy/src/inference/robots/rpo/robot.yaml'
        robot=yaml.safe_load(hw.read_text(encoding='utf8'))['robot']
        self.kp=np.asarray(robot['kp'],float);self.kd=np.asarray(robot['kd'],float)
        self.q0=np.asarray(self.cfg['joint_default_angle'],float);self.mapping=np.asarray(self.cfg['usd2urdf'],int)
        assert self.kp.shape==self.kd.shape==self.q0.shape==(23,) and sorted(self.mapping.tolist())==list(range(23))
        policy_path=model_path(models,task,mirror_200=mirror_200)
        if self.sw_gp:
            swgp_model.check_policy(task,policy_path,self.kp,self.kd,self.q0,mirror_200=mirror_200)
        self.policy=torch.jit.load(str(policy_path),map_location='cpu').eval()
        self.limits=self.cfg['clip_cmd'];self.history=History();self.reset()

    def reset(self):
        self.mj.mj_resetData(self.model,self.data)
        self.data.qpos[-23:]=self.q0
        # Official sim2sim initializes the posture and advances one physics step.
        self.mj.mj_step(self.model,self.data)
        self.history.reset();self.last=np.zeros(23,dtype=np.float32);self.target=self.q0.copy();self.command=np.zeros(3)
        self.steps=0

    def state(self):
        q=self.data.qpos[-23:].copy();qd=self.data.qvel[-23:].copy()
        quat=self.data.sensor('orientation').data[[1,2,3,0]].copy();r=self.Rotation.from_quat(quat)
        v=r.apply(self.data.qvel[:3],inverse=True);omega=self.data.sensor('angular-velocity').data.copy();g=r.apply([0.,0.,-1.],inverse=True)
        return q,qd,v,omega,g

    def step(self,cmd):
        bounds=np.asarray(self.limits).reshape(3,2);self.command=np.clip(np.asarray(cmd,float),bounds[:,0],bounds[:,1]);q,qd,_,omega,g=self.state()
        obs=make_observation(omega,g,self.command,q,qd,self.q0,self.last,self.mapping);obs=np.clip(obs,-self.cfg['clip_observations'],self.cfg['clip_observations'])
        with self.torch.inference_mode():a=self.policy(self.torch.from_numpy(self.history.push(obs))).numpy()
        if a.shape!=(1,23) or not np.isfinite(a).all():raise RuntimeError('Invalid policy output')
        self.last=np.clip(a[0],-self.cfg['clip_actions'],self.cfg['clip_actions']).astype(np.float32)
        self.target=target_from_action(self.last,self.q0,self.mapping,self.cfg['action_scale'][0])
        # 每个控制周期更新一次 PD 和限矩，保持力矩直至下一周期。
        for _ in range(DECIMATION//self.pd_substeps):
            vel=self.data.qvel[-23:]
            tau=self.kp*(self.target-self.data.qpos[-23:])-self.kd*vel
            limit=self.envelope.limit(vel) if self.envelope is not None else TAU_LIMIT
            self.data.ctrl[:]=np.clip(tau,-limit,limit)
            self.mj.mj_step(self.model,self.data,nstep=self.pd_substeps)
            self.steps+=self.pd_substeps
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():raise RuntimeError('Nonfinite simulation state; press R to reset')


def smoke(sim):
    rows=[]
    for name,keys,scale,seconds in [('stand',set(),.5,1),('forward',{'W'},.5,2),('combined',{'W','Q'},.5,2),('release',set(),.5,1)]:
        cmd=command_from_keys(keys,sim.limits,scale);values=[]
        for _ in range(int(seconds/.02)):
            sim.step(cmd);_,_,v,w,g=sim.state();values.append([*v[:2],w[2],sim.data.qpos[2]])
        row={'phase':name,'command':cmd.tolist(),'mean_vx_vy_wz_height':np.asarray(values).mean(0).tolist(),'finite':True};rows.append(row);print(name,row,flush=True)
    return rows


def make_viewer(sim,scale=.5):
    import glfw,mujoco,mujoco_viewer
    class Viewer(mujoco_viewer.MujocoViewer):
        def __init__(self):
            self.sim=sim;self.level=scale;self.reset_requested=False;self.pause_requested=False;self.paused_sim=False
            self.switch_requested=None;self.loading_text='';self.last_error=''
            self.follow=True;self.camera_preset=0;self._last_root=sim.data.qpos[:3].copy()
            super().__init__(sim.model,sim.data,title=self.title(),width=1440,height=900)
            self.reset_camera()
        def title(self):
            s=self.sim;return f'RPO Shared PPO | {s.variant} | {s.task} | {s.scene} | {s.payload_kg:g} kg | LOCAL SIMULATION'
        def reset_camera(self):
            self.cam.type=mujoco.mjtCamera.mjCAMERA_FREE
            root=self.sim.data.qpos[:3];self.cam.lookat[:]=[root[0],root[1],root[2]-.10]
            self.cam.distance=2.8;self.cam.azimuth=90.;self.cam.elevation=-10.
            self.camera_preset=0;self._last_root=root.copy()
        def follow_update(self):
            root=self.sim.data.qpos[:3].copy()
            if self.follow:self.cam.lookat[:]+=root-self._last_root
            self._last_root=root
        def replace_sim(self,new_sim):
            # Keep the exact same native GLFW window, event callbacks and GL context.
            # Rebuild only model-dependent MuJoCo render resources on the main thread.
            glfw.make_context_current(self.window)
            new_scene=mujoco.MjvScene(new_sim.model,maxgeom=10000)
            new_ctx=mujoco.MjrContext(new_sim.model,mujoco.mjtFontScale.mjFONTSCALE_150.value)
            self.ctx.free()
            self.model=new_sim.model;self.data=new_sim.data;self.sim=new_sim;self.scn=new_scene;self.ctx=new_ctx
            self.pert=mujoco.MjvPerturb();self._markers[:]=[];self._overlay.clear()
            self._button_left_pressed=False;self._button_right_pressed=False
            self._last_root=new_sim.data.qpos[:3].copy();self.cam.lookat[:]=self._last_root;self.cam.lookat[2]-=.1
            self.switch_requested=None;self.loading_text='';self.last_error='';self.paused_sim=False
            self.reset_requested=False;self.pause_requested=False
            glfw.set_window_title(self.window,self.title())
            print('SWITCH_READY_SAME_WINDOW',new_sim.task,new_sim.scene,'payload',new_sim.payload_kg,'focused',bool(glfw.get_window_attrib(self.window,glfw.FOCUSED)),flush=True)
        def _key_callback(self,window,key,scancode,action,mods):
            if action!=glfw.PRESS:return
            if key==glfw.KEY_ESCAPE:glfw.set_window_should_close(window,True);return
            if key==glfw.KEY_C:self.follow=not self.follow;self._last_root=self.sim.data.qpos[:3].copy();return
            if key==glfw.KEY_H:self.reset_camera();return
            if key==glfw.KEY_V:
                self.camera_preset=(self.camera_preset+1)%4;self.cam.azimuth=(90.,45.,0.,180.)[self.camera_preset];self.cam.elevation=-10.;return
            if self.loading_text:return
            if key==glfw.KEY_R:self.reset_requested=True
            elif key==glfw.KEY_P:self.pause_requested=True
            elif key in (glfw.KEY_1,glfw.KEY_2,glfw.KEY_3,glfw.KEY_4):self.level=(key-glfw.KEY_1+1)/4.
            else:
                k={glfw.KEY_F1:'F1',glfw.KEY_F2:'F2',glfw.KEY_F3:'F3',glfw.KEY_F5:'F5',glfw.KEY_F6:'F6',glfw.KEY_F7:'F7',glfw.KEY_B:'B',glfw.KEY_Z:'Z',glfw.KEY_X:'X'}.get(key)
                if k:
                    s=self.sim;current=(s.task,s.scene,s.payload_kg);new=selection_after(current,k)
                    if new!=current:self.switch_requested=new
        def _create_overlay(self):
            sim=self.sim;_,_,v,omega,g=sim.state();c=sim.command
            left='RPO Shared PPO | '+sim.task+' / '+sim.scene+'\nW/S (Up/Down)\nA/D (Left/Right)\nQ/E\n1 / 2 / 3 / 4\nSPACE | R | P | ESC\nF1 / F2 / F3\nF5 / F6 / F7\nZ / X / B\nMouse L / R / wheel\nC / V / H\nSpeed / payload\nCamera\nSimulation time\nCommand vx / vy / wz\nActual vx / vy / wz\nBase height\n'
            right='Official MuJoCo | NO HARDWARE\nForward / backward\nStrafe left / right\nTurn left / right\n25 / 50 / 75 / 100%\nZero / reset / pause / close\nStairs / backpack / AMP\nFlat / rough / stairs\n-2.5 / +2.5 / 0-10 kg\nOrbit / pan / zoom\nFollow / preset / home\n'+f'{self.level*100:.0f}% / {sim.payload_kg:g} kg'+f'\n{"Follow" if self.follow else "Free"}'+f'\n{sim.data.time:.1f} s'+f'\n{c[0]:+.2f} / {c[1]:+.2f} / {c[2]:+.2f}'+f'\n{v[0]:+.2f} / {v[1]:+.2f} / {omega[2]:+.2f}'+f'\n{sim.data.qpos[2]:.3f} m'
            right=right.replace('Official MuJoCo',sim.variant+' MuJoCo')
            if self.loading_text:left+='\nStatus';right+='\n'+self.loading_text
            elif self.paused_sim:left+='\nStatus';right+='\nPAUSED'
            if self.last_error:left+='\nError';right+='\n'+self.last_error[:65]
            self._overlay[mujoco.mjtGridPos.mjGRID_TOPLEFT]=[left,right]
        def apply_perturbations(self):self.data.xfrc_applied[:]=0
        def close(self):
            if not self.is_alive:return
            # Free GPU resources before destroying the native GL window.
            self.is_alive=False;glfw.make_context_current(self.window);self.ctx.free();glfw.destroy_window(self.window);glfw.terminate()
    return Viewer()


def gui_smoke(modules,models,sw_gp=False,*,mirror_200=False):
    import glfw,concurrent.futures
    viewer=make_viewer(Simulation('stairs','flat',modules,models,sw_gp=sw_gp,mirror_200=mirror_200),.5)
    handle=glfw.get_win32_window(viewer.window) if hasattr(glfw,'get_win32_window') else viewer.window
    same=True;advanced=True;done=0
    try:
        for key in (glfw.KEY_F2,glfw.KEY_F6,glfw.KEY_Z):
            viewer._key_callback(viewer.window,key,0,glfw.PRESS,0)
            assert viewer.switch_requested is not None
            task,scene,payload=viewer.switch_requested
            viewer.loading_text=f'Loading {task}/{scene}/{payload:g}kg...'
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as worker:
                future=worker.submit(Simulation,task,scene,modules,models,payload,sw_gp,mirror_200=mirror_200)
                while not future.done():
                    viewer.render();glfw.poll_events();time.sleep(.01)
                viewer.replace_sim(future.result())
            if viewer.sim.mirror_200 != mirror_200 or viewer.sim.task != task:
                raise RuntimeError('Policy changed unexpectedly during scene switch')
            same=bool(same and handle==(glfw.get_win32_window(viewer.window) if hasattr(glfw,'get_win32_window') else viewer.window))
            before=viewer.sim.data.time
            for _ in range(10):viewer.sim.step([0.,0.,0.]);viewer.follow_update();viewer.render();glfw.poll_events()
            advanced=bool(advanced and viewer.sim.data.time>before+.19)
            done+=1
        return {'same_window':same,'switches':done,'advanced_every_switch':advanced,'last_task':viewer.sim.task,'last_scene':viewer.sim.scene,'last_payload':viewer.sim.payload_kg}
    finally:viewer.close()


def interactive(sim,modules,models,scale=.5):
    import glfw,concurrent.futures
    viewer=make_viewer(sim,scale);print('KEYBOARD_SIM_WINDOW_OPEN',sim.task,sim.scene,'payload',sim.payload_kg,flush=True)
    aliases={'W':(glfw.KEY_W,glfw.KEY_UP),'S':(glfw.KEY_S,glfw.KEY_DOWN),'A':(glfw.KEY_A,glfw.KEY_LEFT),'D':(glfw.KEY_D,glfw.KEY_RIGHT),'Q':(glfw.KEY_Q,),'E':(glfw.KEY_E,),'SPACE':(glfw.KEY_SPACE,)}
    worker=concurrent.futures.ThreadPoolExecutor(max_workers=1);future=None
    try:
        while viewer.is_alive and not glfw.window_should_close(viewer.window):
            start=time.monotonic();glfw.poll_events()
            if future is None and viewer.switch_requested is not None:
                task,scene,payload=viewer.switch_requested;viewer.switch_requested=None;viewer.loading_text=f'Loading {task}/{scene}/{payload:g}kg...';viewer.sim.command=np.zeros(3)
                print('SWITCH_LOADING',task,scene,payload,flush=True)
                future=worker.submit(Simulation,task,scene,modules,models,payload,sim.sw_gp,mirror_200=sim.mirror_200)
            if future is not None and future.done():
                try:viewer.replace_sim(future.result())
                except Exception as e:viewer.loading_text='';viewer.last_error=str(e);print('SWITCH_ERROR',repr(e),flush=True)
                future=None
            sim=viewer.sim
            if future is None:
                if viewer.reset_requested:sim.reset();viewer.reset_requested=False;viewer.paused_sim=False;viewer.reset_camera()
                if viewer.pause_requested:viewer.paused_sim=not viewer.paused_sim;viewer.pause_requested=False
                focused=bool(glfw.get_window_attrib(viewer.window,glfw.FOCUSED));keys={name for name,buttons in aliases.items() if any(glfw.get_key(viewer.window,k)==glfw.PRESS for k in buttons)}
                command=command_from_keys(keys,sim.limits,viewer.level,focused=focused)
                if viewer.paused_sim:sim.command=np.zeros(3)
                else:
                    try:sim.step(command)
                    except RuntimeError as e:print(e,flush=True);viewer.paused_sim=True;sim.command=np.zeros(3)
            viewer.follow_update();viewer.render();remain=.02-(time.monotonic()-start)
            if remain>0:time.sleep(remain)
    finally:
        worker.shutdown(wait=True,cancel_futures=True)
        if viewer.is_alive:viewer.close()

def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=TASKS)
    profiles=p.add_mutually_exclusive_group()
    profiles.add_argument('--mirror-200',dest='profile',action='store_const',const='mirror200',
                          help='SW-GP with the 200-update all-task mirror policy (default)')
    profiles.add_argument('--sw-gp-1000','--sw-gp',dest='profile',action='store_const',const='swgp1000',
                          help='SW-GP with the previous 1000-update policy')
    profiles.add_argument('--official-1000',dest='profile',action='store_const',const='official1000',
                          help='Official body with the previous 1000-update policy')
    p.set_defaults(profile='mirror200')
    p.add_argument('--scene',choices=SCENES,default='flat')
    p.add_argument('--modules',type=Path,help='Official RPO repo root or modules directory')
    p.add_argument('--models',type=Path,help='Directory containing the 3 exported task JIT models')
    p.add_argument('--speed-scale',type=float,default=.5)
    p.add_argument('--payload-kg',type=float,default=None)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--export-sw-gp',type=Path,metavar='DIRECTORY',help='Export four portable predicted MJCF scenes')
    modes.add_argument('--configure',action='store_true',help='Save validated paths for subsequent launches')
    modes.add_argument('--check',action='store_true',help='Load all three task models and advance one control step without a window')
    modes.add_argument('--smoke',action='store_true',help='Headless control-sequence smoke test')
    modes.add_argument('--gui-smoke',action='store_true',help='Test same-window task, terrain and payload switching')
    a=p.parse_args(argv)
    a.mirror_200=a.profile=='mirror200'
    a.sw_gp=a.profile!='official1000'
    if a.task is None:
        a.task='backpack' if a.mirror_200 else 'stairs'
    if a.payload_kg is None:
        a.payload_kg=10. if a.task=='backpack' else 0.
    if a.export_sw_gp and not a.sw_gp:
        p.error('--export-sw-gp needs a SW-GP profile')
    if not 0<=a.speed_scale<=1:p.error('--speed-scale must be between 0 and 1')
    if not 0<=a.payload_kg<=15:p.error('--payload-kg must be between 0 and 15')
    return a


def main():
    a=parse_args()
    try:
        modules,models=resolve_bundle(a.modules,a.models,mirror_200=a.mirror_200,require_models=not a.export_sw_gp)
    except (ValueError,FileNotFoundError) as e:
        raise SystemExit(str(e)) from e
    print('SIMULATION_PATHS',modules,models,'profile=',a.profile,flush=True)
    if a.export_sw_gp:
        from swgp_model import export_models
        for name, record in export_models(modules,a.export_sw_gp,mirror_200=a.mirror_200).items():
            print('SW_GP_EXPORTED',name,record['robot_mass_kg'],'kg')
        return
    if a.configure:
        save_settings(SETTINGS,modules,models,mirror_200=a.mirror_200)
        print('SIMULATION_CONFIGURED',SETTINGS,flush=True)
        return
    if a.check:
        for task in TASKS:
            sim=Simulation(task,'flat',modules,models,10. if task=='backpack' else 0.,a.sw_gp,mirror_200=a.mirror_200)
            sim.step([0.,0.,0.]); print('SIMULATION_MODEL_OK',task,flush=True)
        return
    if a.gui_smoke:
        report=gui_smoke(modules,models,a.sw_gp,mirror_200=a.mirror_200)
        if not (report['same_window'] and report['switches']==3 and report['advanced_every_switch']):
            raise RuntimeError(f'GUI switching failed: {report}')
        print('PERSISTENT_GUI_TEST_PASSED',report,flush=True)
        return
    payload=a.payload_kg
    sim=Simulation(a.task,a.scene,modules,models,payload,a.sw_gp,mirror_200=a.mirror_200)
    print('RPO_SHARED',a.task,a.scene,'payload_kg=',payload,'clip_cmd=',sim.limits,
          'PHYSICS=1000Hz POLICY=50Hz',sim.variant,'PD_Hz=',1000//sim.pd_substeps,flush=True)
    if a.smoke:
        result=smoke(sim);print('SMOKE_COMPLETE',json.dumps(result),flush=True)
    else:interactive(sim,modules,models,a.speed_scale)
if __name__=='__main__':main()
