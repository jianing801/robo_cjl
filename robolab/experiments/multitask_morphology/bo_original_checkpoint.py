"""从原机 1000 代训练的已提交检查点提取策略，并按 BO 正式工况评估。

每个训练种子和代数使用独立的输出目录。只有训练种子 20261104 的
第 200 代允许生成正式分母。其他里程碑可以用 --reference 对照该基准。
"""
import argparse
from pathlib import Path

import bo
from bo_joint import evaluate_native
from prefix_reference import (KIND, CONTROL_KIND, MILESTONES, actor_metadata, check_actor,
                              check_measurements, checked_training, official_milestone,
                              price_normalization, price_scoring)


def _publish(path, value, verify_only):
    if verify_only:
        if bo.read(path) != value:
            raise ValueError(f'Original checkpoint evidence differs: {path}')
    else:
        bo.freeze(path, value)


def _export(a, conditions, formal):
    """只读源训练目录。禁止把最终策略重命名为第 200 代策略。"""
    from student import load_student, save_student

    t = a.training_root
    manifest = bo.read(t/'manifest.json')
    receipt = t/'checkpoints'/f'update_{a.update:06d}.json'
    identity = dict(
        kind=KIND if formal else CONTROL_KIND, training_seed=a.seed, updates=a.update,
        source_training_root=str(t), source_manifest_sha256=bo.sha(t/'manifest.json'),
        source_plan_sha256=bo.sha(t.parent/'plan.json'), evaluation_plan_sha256=bo.sha(t/'plan.json'),
        initial_actor_sha256=bo.sha(a.student), source_checkpoint_sha256=bo.read(receipt).get('sha256'),
        source_checkpoint_receipt_sha256=bo.sha(receipt), candidate=manifest['candidate'],
        source_run_budget=1000, source_checkpoint_interval=manifest['native_ppo_settings'].get('checkpoint_interval'),
        ppo_algorithm=bo.CURRENT_PPO_ALGORITHM, native_ppo_settings=bo.CURRENT_PPO_SETTINGS,
        conditions_sha256=bo.digest(conditions))
    plan, state, manifest = checked_training(bo, identity)
    initial, metadata = load_student(a.student, 'cpu')
    if (metadata['ppo_updates'] != 0 or initial.schema != state['schema']
            or initial.architecture != state['architecture']):
        raise ValueError('Expected the original unmodified distilled student')
    actor = a.output/f'shared_actor_update{a.update}.pt'
    identity_path = a.output/('reference_identity.json' if formal else 'control_identity.json')
    if not a.verify_only and not actor.exists():
        if identity_path.exists():
            raise ValueError('Already published milestone is missing its Actor')
        initial.load_state_dict(state['actor'], strict=True)
        save_student(actor, initial, **actor_metadata(identity, manifest))
    identity['actor_sha256'] = bo.sha(actor)
    check_actor(bo, actor, identity, state, manifest)
    _publish(identity_path, identity, a.verify_only)
    return actor, plan, identity


def _measure(a, conditions, actor, plan, identity):
    report_path = a.output/'bo_evaluation.json'
    if a.verify_only or report_path.exists():
        report = bo.read(report_path)
    else:
        reports = evaluate_native(a.output/'evaluation', a.training_root/'plan.json', plan, actor,
                                  bo.PHYSICS_CONDITIONS, conditions, a.gpu, a.timeout, pause_root=a.output)
        report = dict(kind=bo.REPORT_VERSION, domain='simulation', candidate=identity['candidate'],
                      conditions=conditions, conditions_sha256=identity['conditions_sha256'],
                      training_seed=a.seed, ppo_updates=a.update, ppo_algorithm=identity['ppo_algorithm'],
                      student=str(actor), student_sha256=identity['actor_sha256'],
                      pairs=bo.paired_trials(reports, conditions), measurements=[r['evidence'] for r in reports])
    check_measurements(bo, a.output, identity, plan, report, conditions)
    _publish(report_path, report, a.verify_only)
    return report


def _process(a):
    formal = official_milestone(a.seed, a.update)
    if (a.output/'heading_reference.json').exists() or (
            a.output/('control_identity.json' if formal else 'reference_identity.json')).exists():
        raise ValueError('Use a separate output for every milestone and training seed')
    conditions = bo.read_conditions(bo.PHYSICS_CONDITIONS)
    if (conditions['seeds'] != [20261118] or conditions.get('reset_mode') != 'fixed'
            or conditions['copies'] != 1 or conditions.get('heading_control')
            or conditions['duration_s'] != 20 or conditions.get('measurement_dt_s') != .005):
        raise ValueError('Expected the single-seed, 20 s, 200 Hz BO evaluation protocol')
    actor, plan, identity = _export(a, conditions, formal)
    report = _measure(a, conditions, actor, plan, identity)
    benchmark = dict(updates=bo.DEFAULT_BO_UPDATES, initial_actor_sha256=identity['initial_actor_sha256'],
                     ppo_algorithm=bo.CURRENT_PPO_ALGORITHM, native_ppo_settings=bo.CURRENT_PPO_SETTINGS)
    if formal:
        if not report['pairs'][0]['feasible']:
            raise ValueError('Original RPO failed a task. Measurements retained, no normalization published')
        data = price_normalization(bo, a.output, report, conditions, benchmark)
        _publish(a.output/'normalization.json', data, a.verify_only)
        bo.checked_original_rpo_reference(a.output, benchmark, conditions)
        print('REFERENCE_200_NORMALIZATION_READY', a.output/'normalization.json', flush=True)
    else:
        comparison = a.output/'comparison.json'
        if a.reference is not None:
            baseline, source = bo.checked_original_rpo_reference(a.reference, benchmark, conditions)
            if source.get('source_type') != 'round5_update200_prefix':
                raise ValueError('Control requires the measured 200-update prefix reference')
            reference_training = Path(bo.read(a.reference/'reference_identity.json')['source_training_root'])
            teacher_hashes = bo.read(reference_training/'manifest.json')['teacher_checkpoint_sha256']
            if {task: spec['checkpoint_sha256'] for task, spec in plan['teachers'].items()} != teacher_hashes:
                raise ValueError('Control and baseline used different expert priors')
            scoring = price_scoring(bo, baseline, conditions, source, benchmark)
            data = dict(reference=source, training_seed=a.seed, updates=a.update,
                        report_sha256=bo.sha(a.output/'bo_evaluation.json'),
                        performance=bo.objective(report, scoring))
            _publish(comparison, data, a.verify_only)
        elif a.verify_only and comparison.exists():
            raise ValueError('Pass --reference to verify the published comparison')
        print('ORIGINAL_CONTROL_EVALUATED', a.seed, a.update, a.output/'bo_evaluation.json', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-root', required=True, type=Path, help='包含 manifest.json 和 checkpoints/ 的 tuning 目录')
    parser.add_argument('--student', required=True, type=Path, help='第五轮蒸馏初始策略')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--update', required=True, type=int, choices=MILESTONES)
    parser.add_argument('--seed', required=True, type=int, help='微调种子，正式评估种子由工况文件指定')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--timeout', type=int, default=1800)
    parser.add_argument('--reference', type=Path, help='对照实验采用的正式原机基准目录')
    parser.add_argument('--verify-only', action='store_true', help='仅复核已有报告，不启动仿真或写文件')
    a = parser.parse_args(argv)
    a.output, a.training_root, a.student = (p.resolve() for p in (a.output, a.training_root, a.student))
    if a.output.is_relative_to(a.training_root) or a.training_root.is_relative_to(a.output):
        parser.error('Keep the output separate from the source training directory')
    if a.reference is not None:
        a.reference = a.reference.resolve()
        if (official_milestone(a.seed, a.update) or a.output.is_relative_to(a.reference)
                or a.reference.is_relative_to(a.output)):
            parser.error('--reference is only for a separate control comparison')
    if a.verify_only:
        return _process(a)
    with bo.run_lock(a.output):
        if any((p/'USER_PAUSED').exists() for p in (a.training_root.parent, a.training_root, a.output)):
            raise KeyboardInterrupt('USER_PAUSED')
        a.output.mkdir(parents=True, exist_ok=True)
        _process(a)


if __name__ == '__main__':
    main()
