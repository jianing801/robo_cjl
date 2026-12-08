"""Verified local paths for the simulation-only launcher. No machine-specific paths in Git."""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
SETTINGS = REPO / 'sim.local.json'
TASKS = ('stairs', 'backpack', 'run')
DEFAULT_MODELS = REPO / 'robolab/logs/keyboard_sim/models'
SCENE_DIR = Path('roboparty_train/robolab/data/robots/roboparty/rpo/mjcf')
ROBOT_CONFIG = Path('roboparty_deploy/src/inference/robots/rpo/robot.yaml')


def model_path(models, task):
    if task not in TASKS:
        raise ValueError(f'Unknown task {task}')
    return Path(models) / f'shared_ppo1000_{task}.pt'


def _read_settings(path):
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(value, dict) or set(value) != {'modules', 'models'} or not all(isinstance(v, str) and v for v in value.values()):
        raise ValueError(f'Invalid local simulator configuration: {path}. Use --configure --modules ... --models ...')
    return value


def _path(value):
    return Path(value).expanduser().resolve()


def resolve_bundle(modules=None, models=None, *, settings_path=SETTINGS, environ=None):
    """CLI > environment > local config > default. Fail before creating a window."""
    env = os.environ if environ is None else environ
    settings = {} if modules is not None and models is not None else _read_settings(Path(settings_path))
    official = modules or env.get('RPO_OFFICIAL_ROOT') or settings.get('modules')
    if official is None:
        raise FileNotFoundError('Official RPO assets not configured. Run python sim.py --configure --modules <RPO official root or modules> --models <three JIT models directory>')
    modules = _path(official)
    if not (modules / SCENE_DIR).is_dir() and (modules / 'modules' / SCENE_DIR).is_dir():
        modules = modules / 'modules'
    missing = [modules / SCENE_DIR / p for p in ('rpo.xml', 'rpo_terrain.xml', 'rpo_stairs.xml') if not (modules / SCENE_DIR / p).is_file()]
    if not (modules / ROBOT_CONFIG).is_file():
        missing.append(modules / ROBOT_CONFIG)
    models = _path(models or env.get('RPO_SIM_MODELS') or settings.get('models') or DEFAULT_MODELS)
    missing.extend(path for t in TASKS if not (path := model_path(models, t)).is_file())
    if missing:
        raise FileNotFoundError('Missing simulator files:\n' + '\n'.join(str(p) for p in missing) + '\nUse python sim.py --configure --modules ... --models ...')
    return modules, models


def save_settings(path, modules, models):
    """Save just the resolved paths, local to this checkout."""
    path = Path(path)
    value = dict(modules=str(_path(modules)), models=str(_path(models)))
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    tmp.replace(path)
