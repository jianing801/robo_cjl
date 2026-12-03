"""Re-measure the verified original update-200 actor with heading control."""
import argparse
from pathlib import Path


def validate_heading_measurement(bo, root, report, original, identity, conditions):
    if (report['candidate'] != original['candidate']
            or report['conditions'] != conditions
            or report['conditions_sha256'] != bo.digest(conditions)
            or report['student'] != original['student']
            or report['student_sha256'] != original['student_sha256']
            or report['ppo_updates'] != bo.DEFAULT_BO_UPDATES
            or report['ppo_algorithm'] != bo.CURRENT_PPO_ALGORITHM):
        raise ValueError('Heading baseline changed the original robot or update-200 Actor')
    source_training = Path(identity['source_training_root'])
    plan_path = source_training/'plan.json'
    plan = bo.load_plan(plan_path)
    stage = root/'evaluation'
    joint = bo.read(stage/'joint_measurements/accepted.json')
    expected = {(seed,task) for seed in conditions['seeds'] for task in bo.TASKS}
    measured = {}
    for entry in report['measurements']:
        path = Path(entry['report'])
        native = bo.read(path)
        key = native['seed'], native['task']
        task = key[1]
        spec = plan['teachers'][task]
        accept = stage/'measurements'/f'{key[0]}_{task}'
        if (key not in expected or key in measured or path.resolve()!=path
                or path.parents[2]!=accept or path.name!='bo_trials.json'
                or bo.sha(path)!=entry['sha256'] or bo.read(accept/'accepted.json')!=entry
                or Path(native['trace'])!=path.with_name('bo_samples.npz')
                or joint['attempt']!=path.parents[1].name or joint['measurements'][task]!=entry):
            raise ValueError('Heading reference measurement identity differs')
        design = report['candidate']['design_ids'][task]
        if spec['design_ids']!=[design]:
            raise ValueError('Heading reference native design differs')
        bo.check_native_measurement(native,path,conditions,task=task,seed=key[0],design_id=design,
            actor_sha=report['student_sha256'],bank_sha=spec['bank_sha256'],plan_sha=bo.sha(plan_path))
        measured[key]=native
    if set(measured)!=expected or bo.paired_trials(measured.values(),conditions)!=report['pairs']:
        raise ValueError('Heading reference measurements incomplete or changed')
    bo.check_panel_pairs(report['pairs'],bo.required_panel_pairs(conditions))
    if len(report['pairs'])!=1 or report['pairs'][0]['feasible'] is not True:
        raise ValueError('Original RPO failed a heading-controlled task; normalization unavailable')


def checked_heading_reference(bo, root, benchmark, conditions):
    root = Path(root).resolve()
    receipt_path = root/'heading_reference.json'
    receipt = bo.read(receipt_path)
    if conditions != bo.read_conditions(bo.HEADING_PHYSICS_CONDITIONS):
        raise ValueError('Heading reference requires the official heading conditions')
    source = Path(receipt['source_reference']).resolve()
    if source == root or (source/'heading_reference.json').exists():
        raise ValueError('Invalid original reference link')
    original, provenance = bo.checked_original_rpo_reference(source,benchmark,bo.read_conditions(bo.PHYSICS_CONDITIONS))
    identity = bo.read(source/'reference_identity.json')
    report_path = root/'bo_evaluation.json'
    report = bo.read(report_path)
    if receipt != dict(kind='heading_controlled_original_ppo200',source_reference=str(source),
                       source_provenance=provenance,actor_sha256=original['student_sha256'],
                       conditions_sha256=bo.digest(conditions),report_sha256=bo.sha(report_path)):
        raise ValueError('Heading reference receipt differs')
    validate_heading_measurement(bo,root,report,original,identity,conditions)
    return report,dict(root=str(root),source_type='round5_update200_heading_reference',
        report_sha256=bo.sha(report_path),identity_sha256=bo.sha(receipt_path),
        source_checkpoint_sha256=identity['source_checkpoint_sha256'])


def main(argv=None):
    import bo
    from bo_joint import evaluate_native
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-reference',type=Path,required=True)
    p.add_argument('--source-scoring',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--timeout',type=int,default=1800)
    a=p.parse_args(argv)
    source=a.source_reference.resolve()
    root=a.output.resolve()
    if root.is_relative_to(source) or source.is_relative_to(root):
        p.error('Heading reference requires an independent directory')
    scoring=bo.read(a.source_scoring)
    benchmark=scoring['benchmark']
    old_conditions=bo.read_conditions(bo.PHYSICS_CONDITIONS)
    if scoring['conditions_sha256']!=bo.digest(old_conditions):
        raise ValueError('Expected the prior no-heading scoring')
    original,provenance=bo.checked_original_rpo_reference(source,benchmark,old_conditions)
    identity=bo.read(source/'reference_identity.json')
    conditions=bo.read_conditions(bo.HEADING_PHYSICS_CONDITIONS)
    with bo.run_lock(root):
        root.mkdir(parents=True,exist_ok=True)
        bo.resume_pause(root,False)
        if (root/'heading_reference.json').exists():
            checked_heading_reference(bo,root,benchmark,conditions)
            return
        plan_path=Path(identity['source_training_root'])/'plan.json'
        plan=bo.load_plan(plan_path)
        actor=Path(original['student'])
        reports=evaluate_native(root/'evaluation',plan_path,plan,actor,bo.HEADING_PHYSICS_CONDITIONS,
                                conditions,a.gpu,a.timeout,pause_root=root)
        report=dict(original,conditions=conditions,conditions_sha256=bo.digest(conditions),
            pairs=bo.paired_trials(reports,conditions),measurements=[r['evidence'] for r in reports])
        validate_heading_measurement(bo,root,report,original,identity,conditions)
        bo.freeze(root/'bo_evaluation.json',report)
        bo.freeze(root/'heading_reference.json',dict(kind='heading_controlled_original_ppo200',
            source_reference=str(source),source_provenance=provenance,actor_sha256=original['student_sha256'],
            conditions_sha256=bo.digest(conditions),report_sha256=bo.sha(root/'bo_evaluation.json')))
        checked_heading_reference(bo,root,benchmark,conditions)
        print('BO_HEADING_REFERENCE_READY',root,flush=True)

if __name__=='__main__':
    main()
