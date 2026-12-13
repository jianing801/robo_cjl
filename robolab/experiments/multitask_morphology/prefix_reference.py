"""Validate an actual 200-update prefix of a longer, identically configured run.

Do not rewrite the source manifest's budget or the checkpoint's identity. The
normalization uses the measured Actor at update 200, not the final Actor.
"""
from pathlib import Path


KIND = 'original_rpo_round5_update200_prefix_reference'
CONTROL_KIND = 'original_rpo_round5_checkpoint_comparison'
BASELINE_SEED = 20261104
MILESTONES = (200, 1000)
NORMALIZATION_KIND = 'rpo_original_round5_ppo200_price_four_normalization'


def official_milestone(seed, update):
    return seed == BASELINE_SEED and update == 200


def price_scoring(bo, report, conditions, source, benchmark):
    """Use exactly the equal-task, price 0.05 defaults of freeze-scoring."""
    return bo.original_rpo_scoring(
        report, source, benchmark, None, conditions, metric_profile='four',
        metric_weights=bo.read(bo.FORMAL_FOUR_METRIC_WEIGHTS_PATH),
        task_weights=bo.read(bo.FORMAL_TASK_WEIGHT_PROFILES)['equal'])


def price_normalization(bo, root, report, conditions, benchmark):
    """Recompute the frozen denominator record directly from accepted trials."""
    scoring = price_scoring(bo, report, conditions, dict(root=str(root)), benchmark)
    metrics = {}
    for task, items in scoring['metrics'].items():
        metrics[task] = {}
        for name, row in items.items():
            baseline, weight = row['baseline'], row['weight']
            metrics[task][name] = dict(baseline=baseline, inverse=1.0/baseline,
                                       metric_weight=weight, weighted_inverse=weight/baseline)
    return dict(kind=NORMALIZATION_KIND, training_seed=BASELINE_SEED,
                identity_sha256=bo.sha(root/'reference_identity.json'),
                report_sha256=bo.sha(root/'bo_evaluation.json'),
                conditions_sha256=bo.digest(conditions), cot_basis=bo.ABSOLUTE_COT_BASIS,
                motor_prices_cny=scoring['motor_prices_cny'], task_weights=scoring['task_weights'],
                metrics=metrics, baseline_score=bo.objective(report, scoring))


def check_archived_normalizer_metrics(bo, normalizer, pair):
    """Validate the immutable measured-torque normalizer, not a new BO profile.

    The original price is recovered separately from the frozen motor catalog.
    The old torque denominator remains proof of the original measurement.
    """
    metrics = normalizer['metrics']
    if set(metrics) != set(bo.LEGACY_FOUR_METRICS):
        raise ValueError('Prefix reference normalization task identity differs')
    for task, names in bo.LEGACY_FOUR_METRICS.items():
        if set(metrics[task]) != set(names):
            raise ValueError('Prefix reference normalization metric identity differs')
        for name in names:
            raw = bo.trial_metric(pair['tasks'][task], name, bo.ABSOLUTE_COT_BASIS,
                                  metric_profile='four')
            row = metrics[task][name]
            if raw <= 0 or row['baseline'] != raw or row['inverse'] != 1.0/raw:
                raise ValueError('Prefix reference normalization disagrees with measured data')


def checked_prefix_reference(bo, root, benchmark, conditions):
    root = Path(root).resolve()
    identity_path = root/'reference_identity.json'
    identity = bo.read(identity_path)
    report_path = root/'bo_evaluation.json'
    norm_path = root/'normalization.json'
    normalizer = bo.read(norm_path)
    report = bo.read(report_path)
    actor = root/'shared_actor_update200.pt'
    algorithm = benchmark.get('ppo_algorithm')
    if algorithm not in (bo.ALL_FIXED_STD_ALGORITHM, *bo.FIXED_TERRAIN_ALGORITHMS):
        raise ValueError('Prefix reference PPO or evidence protocol differs')
    settings = bo.candidate_settings(algorithm)
    expected = dict(kind=KIND, updates=bo.DEFAULT_BO_UPDATES,
                    initial_actor_sha256=benchmark['initial_actor_sha256'],
                    ppo_algorithm=algorithm,
                    native_ppo_settings=settings,
                    conditions_sha256=bo.digest(conditions))
    current = algorithm in bo.FIXED_TERRAIN_ALGORITHMS
    norm_kind = NORMALIZATION_KIND if current else 'rpo_original_round5_ppo200_four_metrics_normalization'
    if (benchmark.get('updates') != expected['updates']
            or benchmark.get('ppo_algorithm') != expected['ppo_algorithm']
            or benchmark.get('native_ppo_settings') != expected['native_ppo_settings']
            or any(identity.get(k) != v for k,v in expected.items())
            or normalizer.get('kind') != norm_kind
            or normalizer.get('identity_sha256') != bo.sha(identity_path)
            or normalizer.get('report_sha256') != bo.sha(report_path)
            or normalizer.get('conditions_sha256') != expected['conditions_sha256']):
        raise ValueError('Prefix reference PPO or evidence protocol differs')
    if current and identity.get('training_seed') != BASELINE_SEED:
        raise ValueError('The original BO baseline requires the formal training seed')
    plan, state, manifest = checked_training(bo, identity)
    check_actor(bo, actor, identity, state, manifest)
    check_measurements(bo, root, identity, plan, report, conditions)
    if len(report['pairs']) != 1 or report['pairs'][0]['feasible'] is not True:
        raise ValueError('Prefix reference has failed tasks')
    if current:
        if normalizer != price_normalization(bo, root, report, conditions, benchmark):
            raise ValueError('Prefix price normalization disagrees with measured data')
    else:
        check_archived_normalizer_metrics(bo, normalizer, report['pairs'][0])
    return report, dict(root=str(root), source_type='round5_update200_prefix',
                        report_sha256=bo.sha(report_path), identity_sha256=bo.sha(identity_path),
                        normalization_sha256=bo.sha(norm_path), source_checkpoint_sha256=identity['source_checkpoint_sha256'])


def checked_training(bo, identity):
    """Read the committed state without changing the 1000-update training identity."""
    algorithm = identity['ppo_algorithm']
    settings = bo.candidate_settings(algorithm)
    current = algorithm in bo.FIXED_TERRAIN_ALGORITHMS
    t = Path(identity['source_training_root'])
    manifest_path = t/'manifest.json'
    manifest = bo.read(manifest_path)
    receipt_path = t/'checkpoints'/f"update_{identity['updates']:06d}.json"
    receipt = bo.read(receipt_path)
    if not receipt.get('path') or not receipt.get('sha256'):
        raise ValueError('A full native checkpoint is required, not a metrics-only receipt')
    source_settings = dict(manifest['native_ppo_settings'])
    checkpoint_interval = source_settings.pop('checkpoint_interval', None)
    candidate = identity['candidate']
    source_plan = t.parent/'plan.json'
    evaluation_plan = t/'plan.json'
    if current and (identity['updates'] not in MILESTONES or manifest['updates'] != 1000
            or manifest.get('kind') != 'shared_candidate_finetuning_mixed'
            or manifest.get('seed') != identity.get('training_seed')
            or manifest.get('steps_per_task') != settings['steps_per_env']
            or manifest.get('experimental_profile', bo.CURRENT_PPO_PROFILE) != bo.CURRENT_PPO_PROFILE
            or manifest['collection_protocol'].get('profile') != 'robust'
            or manifest['collection_protocol'].get('strength') != 1.
            or identity.get('conditions_sha256') != bo.digest(bo.read_conditions(bo.PHYSICS_CONDITIONS))
            or receipt.get('state_kind') != bo.NATIVE_PPO_STATE_KIND):
        raise ValueError('Original training seed, budget, conditions or PPO protocol differs')
    if (t.resolve() != t or bo.sha(manifest_path) != identity['source_manifest_sha256']
            or bo.sha(receipt_path) != identity['source_checkpoint_receipt_sha256']
            or receipt['sha256'] != identity['source_checkpoint_sha256']
            or receipt['completed_updates'] != identity['updates']
            or receipt['warmup_completed'] != settings['critic_warmup_updates']
            or receipt['teacher_checkpoint_sha256'] != manifest['teacher_checkpoint_sha256']
            or receipt['ppo_algorithm'] != algorithm
            or manifest['ppo_algorithm'] != algorithm
            or manifest['initial_actor_sha256'] != identity['initial_actor_sha256']
            or manifest['updates'] != identity['source_run_budget'] or manifest['updates'] < identity['updates']
            or source_settings != settings or identity['native_ppo_settings'] != settings
            or checkpoint_interval != identity['source_checkpoint_interval']
            or manifest['envs_per_task'] != bo.expected_bo_layout(algorithm)
            or manifest['ppo_schedule'] != bo.PPO_SCHEDULE
            or manifest['training_conditions'] != 'native_expert'
            or manifest['init_at_random_ep_len'] is not True
            or manifest['candidate'] != candidate
            or candidate['structure_key'] != list(bo.RPO_REFERENCE_KEY)
            or bo.sha(source_plan) != manifest['plan_sha256']
            or manifest['plan_sha256'] != identity['source_plan_sha256']
            or bo.sha(evaluation_plan) != identity['evaluation_plan_sha256']):
        raise ValueError('Prefix reference source checkpoint or training plan changed')
    plan = bo.load_plan(evaluation_plan)
    if (plan['selected_structure_keys'] != [list(bo.RPO_REFERENCE_KEY)]
            or tuple(plan['schema']['tasks']) != bo.TASKS
            or any(spec['design_ids'] != [candidate['design_ids'][task]] for task, spec in plan['teachers'].items())
            or {task: spec['checkpoint_sha256'] for task,spec in plan['teachers'].items()}
               != manifest['teacher_checkpoint_sha256']):
        raise ValueError('Prefix reference physical singleton or expert priors differ')
    if current:
        from finetune_state import select_candidate
        source = bo.load_plan(source_plan)
        if (source['selected_structure_keys'] != [list(bo.RPO_REFERENCE_KEY)]
                or select_candidate(source, design_key=bo.RPO_REFERENCE_KEY) != (plan, candidate)
                or not all(spec.get('full_body_torque') for spec in plan['teachers'].values())):
            raise ValueError('Original-RPO source and evaluation plans do not describe the same singleton')
    # Reject incompatible metadata before loading Torch or model weights.
    from native_ppo_convergence import verify_blob
    state = verify_blob(bo, t, receipt, identity['source_manifest_sha256'])
    if (state['ppo_algorithm'] != algorithm or state['warmup_completed'] != receipt['warmup_completed']
            or state['teacher_checkpoint_sha256'] != manifest['teacher_checkpoint_sha256']
            or state['schema'] != plan['schema']
            or (current and state['counts'] != [bo.MIXED_BO_LAYOUT[t] for t in bo.TASKS])):
        raise ValueError('Original checkpoint PPO, expert identities, schema or task layout differs')
    return plan, state, manifest


def actor_metadata(identity, manifest):
    return dict(ppo_updates=identity['updates'], initial_actor_sha256=identity['initial_actor_sha256'],
                manifest_sha256=identity['source_manifest_sha256'],
                source_checkpoint_sha256=identity['source_checkpoint_sha256'],
                source_checkpoint_receipt_sha256=identity['source_checkpoint_receipt_sha256'],
                collection_protocol=manifest['collection_protocol'])


def check_actor(bo, actor, identity, state, manifest):
    from student import load_student
    import torch
    model, metadata = load_student(actor, 'cpu')
    if (actor.resolve() != actor or bo.sha(actor) != identity['actor_sha256']
            or state['schema'] != model.schema or state['architecture'] != model.architecture
            or any(metadata.get(k) != v for k, v in actor_metadata(identity, manifest).items())
            or set(state['actor']) != set(model.state_dict())
            or any(not torch.equal(v, model.state_dict()[k]) for k,v in state['actor'].items())):
        raise ValueError('Exported Actor differs from the committed milestone')


def check_measurements(bo, root, identity, plan, report, conditions):
    candidate = identity['candidate']
    actor = root/f"shared_actor_update{identity['updates']}.pt"
    if (report['candidate'] != candidate or report['conditions'] != conditions
            or report['conditions_sha256'] != identity['conditions_sha256']
            or report['ppo_updates'] != identity['updates'] or report['ppo_algorithm'] != identity['ppo_algorithm']
            or (identity['ppo_algorithm'] in bo.FIXED_TERRAIN_ALGORITHMS and (
                report.get('kind') != bo.REPORT_VERSION or report.get('domain') != 'simulation'
                or report.get('training_seed') != identity['training_seed']))
            or Path(report['student']) != actor or report['student_sha256'] != identity['actor_sha256']):
        raise ValueError('Prefix reference report identity differs')
    measured = {}
    expected_trials = {(seed, task) for seed in conditions['seeds'] for task in bo.TASKS}
    for entry in report['measurements']:
        p = Path(entry['report'])
        native = bo.read(p)
        key = (native['seed'], native['task'])
        stage = root/'evaluation'/'measurements'/f'{key[0]}_{key[1]}'
        if (key not in expected_trials or key in measured or p.resolve() != p
                or p.name != 'bo_trials.json' or p.parents[2] != stage
                or bo.sha(p) != entry['sha256'] or bo.read(stage/'accepted.json') != entry
                or Path(native['trace']) != p.with_name('bo_samples.npz')):
            raise ValueError('Prefix reference accepted trial identity differs')
        spec = plan['teachers'][key[1]]
        design_id = candidate['design_ids'][key[1]]
        if spec['design_ids'] != [design_id]:
            raise ValueError('Prefix reference native design differs')
        bo.check_native_measurement(native, p, conditions, task=key[1], seed=key[0], design_id=design_id,
            actor_sha=identity['actor_sha256'], bank_sha=spec['bank_sha256'], plan_sha=identity['evaluation_plan_sha256'])
        if identity['ppo_algorithm'] in bo.FIXED_TERRAIN_ALGORITHMS and native['trials'][0]['status'] == 'success':
            # A matching file digest alone cannot prove the published metrics came from the trace.
            from original_reference import _recompute_trial
            _recompute_trial(p.with_name('bo_samples.npz'), native, key[1], conditions,
                             joint_names=plan['schema']['semantic_contract']['joint_names'])
        measured[key] = native
    if set(measured) != expected_trials or bo.paired_trials(measured.values(), conditions) != report['pairs']:
        raise ValueError('Prefix reference measurements incomplete or changed')
    bo.check_panel_pairs(report['pairs'], bo.required_panel_pairs(conditions))
