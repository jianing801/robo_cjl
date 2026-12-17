"""原机 tr_792ca9f47877 的 MuJoCo 适配。仅在离线仿真中使用。"""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from sim_paths import HERE, REPO, SCENE_DIR

URDF = HERE / 'configs/rpo_swgp.urdf'
# 与训练 URDF 的唯一区别是把租卡上的 STL 绝对路径改成 ../meshes/。
PORTABLE_SHA = 'a8ab7e8dc38de97f31cf521666487ee4723a7240c8cf3257653b9176746cc957'
SCENES = {'flat': 'rpo.xml', 'terrain': 'rpo_terrain.xml', 'stairs': 'rpo_stairs.xml'}
BIG, SMALL = 'DM-J10010L-2EC', 'DM-J4340P-2EC'
POLICY_SHA = {
    'stairs': 'd2fdaea6cd798e74a1cc1ab04cad108b52f48f3f4fe31977f954b8ec7eb24cee',
    'backpack': '2b0cca53aa60747fb8946828699342a9c020097bbd5263dfd0e4027e41ce4289',
    'run': '9c60fee187e25ba4a7428a4bb5f637dc15fc4778ebf65c8aaae33c8182be835b',
}
# 第 200 代原机权重与三份推理文件的对应关系由导出对照记录固定。
MIRROR_200 = json.loads((HERE/'configs/mirror_200.json').read_bytes())
MIRROR_200_SHA = {name: row['jit_sha256'] for name, row in MIRROR_200['tasks'].items()}
PD_SUBSTEPS = 5  # MuJoCo 1 ms 积分，按训练周期每 5 ms 重新计算 PD 和速度限矩。
SIDE = ('thigh_yaw', 'thigh_roll', 'thigh_pitch', 'knee', 'ankle_pitch', 'ankle_roll')
ARM = ('arm_pitch', 'arm_roll', 'arm_yaw', 'elbow_pitch', 'elbow_yaw')


def paired(names):
    return tuple(f'{side}_{name}_joint' for side in ('left', 'right') for name in names)


JOINTS = paired(SIDE) + ('torso_joint',) + paired(ARM)
BIG_JOINTS = set(paired(SIDE[:4])) | {'torso_joint'}


def fmt(values):
    return ' '.join(format(float(v), '.17g') for v in values)


def xyz(s):
    return np.fromstring(s, sep=' ')


def quat(rotation):
    return fmt(rotation.as_quat()[[3, 0, 1, 2]])


@lru_cache(maxsize=1)
def motors():
    # 直接读取训练库校验过的物理快照，不导入 Isaac Lab 或创建仿真上下文。
    if str(REPO / 'robolab') not in sys.path:
        sys.path.insert(0, str(REPO / 'robolab'))
    from robolab.physical_snapshot import catalog
    db = catalog()
    result = {}
    for name in (BIG, SMALL):
        spec = db.get_motor_spec(name)
        curve = np.array(db.load_torque_speed_envelope(spec), dtype=float)
        result[name] = (spec, curve[:, 0].copy(), curve[:, 1].copy())
    return result


def check_policy(task, path, kp, kd, q0, *, mirror_200=False):
    expected = MIRROR_200_SHA if mirror_200 else POLICY_SHA
    if sha256(path.read_bytes()).hexdigest() != expected[task]:
        version = '三任务镜像 200' if mirror_200 else '1000'
        raise ValueError(f'{task} 模型与原机 {version} 代策略不匹配，已停止加载。')
    expected_kp = [100,100,100,150,40,40]*2 + [150] + [40,40,40,30,20]*2
    expected_kd = [3.3,3.3,3.3,5,2,2]*2 + [5] + [2,2,2,1.5,1]*2
    expected_q0 = [0,0,-.1,.3,-.2,0]*2 + [0,.18,.06,0,.78,0,.18,-.06,0,.78,0]
    for name, actual, expected in [('kp',kp,expected_kp), ('kd',kd,expected_kd), ('q0',q0,expected_q0)]:
        if not np.allclose(actual, expected, atol=1e-8, rtol=0):
            raise ValueError(f'{name} 与原机训练标称值不符，请检查本地配置。')


class Envelope:
    """两类执行器在关节侧使用各自的速度–扭矩包络，保持原生四象限对称裁剪。"""
    def __init__(self, model):
        names = tuple(model.joint(int(i)).name for i in model.actuator_trnid[:, 0])
        if names != JOINTS or tuple(model.joint(i+1).name for i in range(23)) != JOINTS:
            raise ValueError('MJCF 关节、执行器顺序与策略不匹配')
        self.groups = []
        for name, (_, x, y) in motors().items():
            indices = np.array([i for i, j in enumerate(names) if motor_id(j) == name])
            self.groups.append((indices, x, y))

    def limit(self, velocity):
        speed = np.abs(velocity)
        result = np.empty(23)
        for idx, x, y in self.groups:
            result[idx] = np.interp(speed[idx], x, y)
        return result


def motor_id(joint):
    return BIG if joint in BIG_JOINTS else SMALL


def source_robot():
    data = URDF.read_bytes().replace(b'\r\n', b'\n')
    if sha256(data).hexdigest() != PORTABLE_SHA:
        raise ValueError('SW-GP 原机物理文件已变化，不能与固化形态的策略混用。')
    return ET.fromstring(data)


def _collision(body, collision, index):
    origin = collision.find('origin')
    shape = collision.find('geometry')[0]
    attrs = dict(name=f"collision_{body.get('name')}_{index}", pos=origin.get('xyz'),
                 quat=quat(Rotation.from_euler('xyz', xyz(origin.get('rpy')))),
                 rgba='0 0 0 0', group='3', contype='1', conaffinity='1')
    if shape.tag == 'box':
        attrs.update(type='box', size=fmt(xyz(shape.get('size'))/2))
    elif shape.tag == 'cylinder':
        # 训练时启用了 replace_cylinders_with_capsules。
        attrs.update(type='capsule', size=fmt([shape.get('radius'), float(shape.get('length'))/2]))
    elif shape.tag == 'mesh':
        attrs.update(type='mesh', mesh=Path(shape.get('filename')).stem)
    else:
        raise ValueError(f'不支持的碰撞体 {shape.tag}')
    ET.SubElement(body, 'geom', attrs)


def _apply_urdf(root):
    robot = source_robot()
    base = root.find('.//body[@name="base_link"]')
    bodies = {b.get('name'): b for b in base.iter('body')}
    if set(bodies) != {link.get('name') for link in robot.findall('link')}:
        raise ValueError('场景与原机 URDF 刚体集合不匹配')
    for link in robot.findall('link'):
        body = bodies[link.get('name')]
        inertial = link.find('inertial')
        tensor = inertial.find('inertia')
        if np.any(xyz(inertial.find('origin').get('rpy'))):
            raise ValueError('需要 link 坐标系下的惯性张量')
        dst = body.find('inertial')
        dst.attrib.clear()
        dst.attrib.update(pos=inertial.find('origin').get('xyz'),
                          mass=inertial.find('mass').get('value'),
                          fullinertia=' '.join(tensor.get(k) for k in ('ixx','iyy','izz','ixy','ixz','iyz')))
        # 仅保留官方外观。碰撞严格使用 URDF 标出的形状，避免外观网格重复接触。
        for geom in body.findall('geom'):
            geom.attrib.update(contype='0', conaffinity='0')
        for i, collision in enumerate(link.findall('collision')):
            _collision(body, collision, i)
    for joint in robot.findall('joint'):
        name = joint.get('name')
        body = bodies[joint.find('child').get('link')]
        parent = bodies[joint.find('parent').get('link')]
        dst = body.find('joint')
        if name not in JOINTS or dst.get('name') != name or body not in parent:
            raise ValueError(f'原机运动链不匹配 {name}')
        origin = joint.find('origin')
        body.set('pos', origin.get('xyz'))
        if np.any(xyz(origin.get('rpy'))):
            raise ValueError(f'意外关节旋转 {name}')
        lim = joint.find('limit')
        spec = motors()[motor_id(name)][0]
        dst.attrib.update(axis=joint.find('axis').get('xyz'), range=lim.get('lower')+' '+lim.get('upper'),
                          armature=str(spec.armature_kgm2), damping='0', frictionloss='0')
        motor = root.find(f'./actuator/motor[@joint="{name}"]')
        motor.set('ctrlrange', fmt([-spec.peak_torque_nm, spec.peak_torque_nm]))


def scene_xml(modules, scene, payload_kg=0.):
    if scene not in SCENES or not 0 <= payload_kg <= 15:
        raise ValueError('非法场景或载荷')
    xml = Path(modules)/SCENE_DIR/SCENES[scene]
    root = ET.parse(xml).getroot()
    root.set('model', 'rpo_swgp_'+scene)
    compiler = root.find('compiler')
    compiler.set('meshdir', (xml.parent/compiler.get('meshdir')).resolve().as_posix())
    for hf in root.findall('./asset/hfield[@file]'):
        hf.set('file', (xml.parent/hf.get('file')).resolve().as_posix())
    _apply_urdf(root)
    if payload_kg:
        # 训练 URDF 的 0.3 kg 仅为占位质量，运行时替换，绝不叠加。
        torso = root.find('.//body[@name="torso_link"]')
        pack = ET.SubElement(torso, 'body', name='backpack_link', pos='-0.17 0 0.11')
        size = np.array([.12, .15, .20])
        inertia = payload_kg/12*(np.sum(size**2)-size**2)
        ET.SubElement(pack, 'inertial', pos='0 0 0', mass=str(payload_kg), diaginertia=fmt(inertia))
        ET.SubElement(pack, 'geom', name='backpack_load', type='box', size=fmt(size/2),
                      contype='1', conaffinity='1', rgba='0.12 0.30 0.80 1')
    ET.indent(root)
    return ET.tostring(root, encoding='unicode')


def compile_scene(modules, scene, payload_kg=0.):
    import mujoco
    model = mujoco.MjModel.from_xml_string(scene_xml(modules, scene, payload_kg))
    # 楼梯场景还包含有质量的固定地形，只统计机器人子树。
    mass = model.body_subtreemass[model.body('base_link').id]
    if (model.nq,model.nv,model.nu) != (30,29,23) or abs(mass-33.48428234395573-payload_kg)>1e-8:
        raise ValueError('编译后质量或自由度不符合原机模型')
    return model


def export_models(modules, target, *, mirror_200=False):
    """导出可独立编译的场景、相对路径网格和静态参数。速度限矩由仿真控制回路执行。"""
    import mujoco
    target = Path(target).resolve()
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f'请选择新的或空的导出目录 {target}')
    mjdir = target/'mjcf'
    meshdir = target/'meshes'
    mjdir.mkdir(parents=True, exist_ok=True)
    meshdir.mkdir(exist_ok=True)
    (target/'urdf').mkdir(exist_ok=True)
    shutil.copyfile(URDF, target/'urdf'/URDF.name)
    records = {}
    for scene, load in [('flat', 0), ('terrain', 0), ('stairs', 0), ('flat', 10)]:
        root = ET.fromstring(scene_xml(modules, scene, load))
        compiler = root.find('compiler')
        source = Path(compiler.get('meshdir'))
        for mesh in root.findall('./asset/mesh'):
            name = mesh.get('file')
            if name != Path(name).name:
                raise ValueError('网格应为当前目录内文件')
            if not (meshdir/name).is_file():
                shutil.copyfile(source/name, meshdir/name)
        compiler.set('meshdir','../meshes')
        for hf in root.findall('./asset/hfield[@file]'):
            path = Path(hf.get('file'))
            (target/'terrain_assets').mkdir(exist_ok=True)
            shutil.copyfile(path, target/'terrain_assets'/path.name)
            hf.set('file','../terrain_assets/'+path.name)
        name = 'rpo_swgp_' + (scene if not load else 'backpack_10kg') + '.xml'
        xml = mjdir/name
        ET.ElementTree(root).write(xml, encoding='utf-8', xml_declaration=True)
        model = mujoco.MjModel.from_xml_path(str(xml))
        Envelope(model)
        mass = float(model.body_subtreemass[model.body('base_link').id])
        if abs(mass-33.48428234395573-load)>1e-8:
            raise ValueError('导出模型的机体质量不符')
        records[name] = dict(robot_mass_kg=mass, payload_kg=load,
                             armature_kg_m2=model.dof_armature[6:].tolist())
    for name, (_, x, y) in motors().items():
        np.savetxt(target/(name+'.csv'), np.column_stack((x,y)), delimiter=',',
                   header='output_speed_rad_s,peak_envelope_nm', comments='')
    info = dict(design_id='tr_792ca9f47877', models=records, joints=JOINTS,
                motor_ids=[motor_id(j) for j in JOINTS], ppo_updates=200 if mirror_200 else 1000,
                expected_jit_sha256=MIRROR_200_SHA if mirror_200 else POLICY_SHA,
                sha256={p.relative_to(target).as_posix(): sha256(p.read_bytes()).hexdigest()
                        for p in sorted(target.rglob('*')) if p.is_file()})
    if mirror_200:
        info['actor_sha256']=MIRROR_200['actor_sha256']
    (target/'manifest.json').write_text(json.dumps(info, indent=2), encoding='utf8')
    return records
