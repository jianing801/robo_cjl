"""CPU integration tests. Replay archived trace fixtures, never start Isaac Sim."""
import json
from pathlib import Path
import shutil
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bo
import bo_original_checkpoint as cli
from finetune_state import select_candidate
from prefix_reference import BASELINE_SEED, price_scoring
from student import SharedMLPActor, load_student, save_student


def make_run(directory, seed, *, cadence=100):
    """An actual Torch Actor and distinct committed update-200/1000 weights."""
    t = directory/'tuning'
    checkpoints = t/'checkpoints'
    checkpoints.mkdir(parents=True)
    plan = bo.read(bo.ORIGINAL_RPO_ARCHIVE/'source_candidate_plan.json')
    # Keep the original task schema and joint order, use local test banks.
    plan['schema']['shared_structure_keys'] = plan['schema']['shared_structure_keys'][:1]
    for task, spec in plan['teachers'].items():
        key = plan['reference_structure_key']
        design = dict(id=spec['design_ids'][0], thigh_m=key[0], calf_m=key[1], knee_motor=key[2], ankle_motor=key[3])
        bank = directory/f'{task}.json'
        bo.freeze(bank, dict(designs=[design], schema_version=3, context_schema=plan['schema']['context_schema']))
        teacher = directory/f'{task}.pt'
        teacher.write_bytes(task.encode())
        spec.update(bank=str(bank), bank_sha256=bo.sha(bank), checkpoint=str(teacher),
                    checkpoint_sha256=bo.sha(teacher))
    plan.update(shared_bank=str(bank), shared_bank_sha256=bo.sha(bank))
    bo.freeze(directory/'plan.json', plan)
    frozen, candidate = select_candidate(plan, design_key=bo.RPO_REFERENCE_KEY)
    bo.freeze(t/'plan.json', frozen)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        actor = SharedMLPActor(plan['schema'], dict(hidden_dims=[4]))
    student = directory/'student_epoch_0009.pt'
    save_student(student, actor)
    teachers = {task: spec['checkpoint_sha256'] for task, spec in plan['teachers'].items()}
    settings = dict(bo.CURRENT_PPO_SETTINGS)
    if cadence is not None:
        settings['checkpoint_interval'] = cadence
    manifest = dict(kind='shared_candidate_finetuning_mixed', plan_sha256=bo.sha(directory/'plan.json'),
                    initial_actor_sha256=bo.sha(student), candidate=candidate, updates=1000,
                    seed=seed, collection_protocol=dict(profile='robust', strength=1.),
                    training_conditions='native_expert', init_at_random_ep_len=True, steps_per_task=24,
                    ppo_schedule=bo.PPO_SCHEDULE, ppo_algorithm=bo.CURRENT_PPO_ALGORITHM,
                    native_ppo_settings=settings, teacher_checkpoint_sha256=teachers, envs_per_task=bo.MIXED_BO_LAYOUT)
    bo.freeze(t/'manifest.json', manifest)
    for update in (200, 1000):
        blob = checkpoints/f'update_{update:06d}_test.pt'
        actor.observation_mean.fill_(update)
        common = dict(ppo_algorithm=bo.CURRENT_PPO_ALGORITHM, manifest_sha256=bo.sha(t/'manifest.json'),
                      completed_updates=update, teacher_checkpoint_sha256=teachers, warmup_completed=0)
        torch.save(dict(**common, kind=bo.NATIVE_PPO_STATE_KIND, actor=actor.state_dict(),
                        schema=actor.schema, architecture=actor.architecture, counts=[2048]*3), blob)
        bo.freeze(checkpoints/f'update_{update:06d}.json', dict(**common, path=blob.name,
                  sha256=bo.sha(blob), state_kind=bo.NATIVE_PPO_STATE_KIND))
    return ['--training-root', str(t), '--student', str(student), '--seed', str(seed)]


def replay_traces(root, plan_path, plan, actor, conditions_path, conditions, *args, **kwargs):
    assert conditions_path == bo.PHYSICS_CONDITIONS and conditions['seeds'] == [20261118]
    reports = []
    for task in bo.TASKS:
        archive = bo.ORIGINAL_RPO_ARCHIVE/task
        row = bo.read(archive/'bo_trials.json')
        stage = root/'measurements'/f'20261118_{task}'
        native = stage/'joint_test'/'native'
        native.mkdir(parents=True)
        trace = native/'bo_samples.npz'
        shutil.copyfile(archive/trace.name, trace)
        row.update(trace=str(trace), actor_sha256=bo.sha(actor), plan_sha256=bo.sha(plan_path),
                   bank_sha256=plan['teachers'][task]['bank_sha256'])
        report = native/'bo_trials.json'
        bo.freeze(report, row)
        evidence = dict(report=str(report), sha256=bo.sha(report))
        bo.freeze(stage/'accepted.json', evidence)
        reports.append(dict(row, evidence=evidence))
    return reports


@pytest.fixture
def base(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, 'evaluate_native', replay_traces)
    return make_run(tmp_path/'origin', BASELINE_SEED)


def args(run, output, update=200):
    return [*run, '--output', str(output), '--update', str(update)]


def test_formal_prefix_is_recomputed_from_200_and_read_only_on_verify(base, tmp_path, monkeypatch):
    reference = tmp_path/'reference'
    cli.main(args(base, reference))
    model, metadata = load_student(reference/'shared_actor_update200.pt')
    assert torch.all(model.observation_mean == 200) and metadata['ppo_updates'] == 200
    benchmark = dict(initial_actor_sha256=bo.sha(base[3]), updates=200,
                     ppo_algorithm=bo.CURRENT_PPO_ALGORITHM, native_ppo_settings=bo.CURRENT_PPO_SETTINGS)
    conditions = bo.read_conditions(bo.PHYSICS_CONDITIONS)
    report, source = bo.checked_original_rpo_reference(reference, benchmark, conditions)
    scoring = price_scoring(bo, report, conditions, source, benchmark)
    assert bo.objective(report, scoring)['mean_objective'] == pytest.approx(1.)
    assert scoring['task_weights'] == dict.fromkeys(bo.TASKS, 1/3)
    for task, rows in scoring['metrics'].items():
        assert rows[bo.PRICE_METRIC] == dict(baseline=5900, weight=.05)
        assert rows['cot']['baseline'] == report['pairs'][0]['tasks'][task]['observed']['absolute_mechanical_cot']
    monkeypatch.setattr(cli, 'evaluate_native', lambda *a, **k: pytest.fail('Unexpected evaluation'))
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob('*')}
    cli.main([*args(base, reference), '--verify-only'])
    assert {p: p.stat().st_mtime_ns for p in tmp_path.rglob('*')} == before
    cli.main(args(base, reference))  # idempotent publication
    norm = reference/'normalization.json'
    data = bo.read(norm)
    data['metrics']['stairs'][bo.PRICE_METRIC]['baseline'] = 5000
    norm.write_text(json.dumps(data), encoding='utf8')
    with pytest.raises(ValueError, match='normalization'):
        bo.checked_original_rpo_reference(reference, benchmark, conditions)


@pytest.mark.parametrize('seed,update', [(BASELINE_SEED, 1000), (20261108, 200), (20261108, 1000)])
def test_controls_never_publish_denominators(base, tmp_path, seed, update):
    reference, control = tmp_path/'reference', tmp_path/'control'
    cli.main(args(base, reference))
    run = base if seed == BASELINE_SEED else make_run(tmp_path/'repeat', seed, cadence=None)
    if run is not base:
        # Independent runs must start with identical model bytes.
        # The fixture uses the same Torch RNG seed in both calls.
        assert bo.sha(run[3]) == bo.sha(base[3])
    flags = [*args(run, control, update), '--reference', str(reference)]
    cli.main(flags)
    cli.main([*flags, '--verify-only'])
    assert not (control/'normalization.json').exists()
    assert not (control/'reference_identity.json').exists()
    assert bo.read(control/'comparison.json')['performance']['mean_objective'] == pytest.approx(1.)
    model, _ = load_student(control/f'shared_actor_update{update}.pt')
    assert torch.all(model.observation_mean == update)


def test_wrong_seed_pause_marker_and_missing_200_prevent_eval(base, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, 'evaluate_native', lambda *a, **k: pytest.fail('Unexpected evaluation'))
    output = tmp_path/'reference'
    with pytest.raises(ValueError, match='training seed'):
        cli.main(args([*base[:-1], '20261108'], output))
    paused = Path(base[1])/'USER_PAUSED'
    paused.touch()
    with pytest.raises(KeyboardInterrupt, match='USER_PAUSED'):
        cli.main(args(base, output))
    paused.unlink()
    receipt = Path(base[1])/'checkpoints/update_000200.json'
    record = bo.read(receipt)
    del record['path']
    receipt.write_text(json.dumps(record), encoding='utf8')
    with pytest.raises(ValueError, match='full native checkpoint'):
        cli.main(args(base, output))
    assert not (output/'normalization.json').exists()


def edit_first_trial(reports, change):
    first = reports[0]
    change(first['trials'][0])
    evidence = first.pop('evidence')
    path = Path(evidence['report'])
    path.write_text(json.dumps(first), encoding='utf8')
    evidence['sha256'] = bo.sha(path)
    (path.parents[2]/'accepted.json').write_text(json.dumps(evidence), encoding='utf8')
    first['evidence'] = evidence
    return reports


def test_raw_trace_disagreement_blocks_normalization(base, tmp_path, monkeypatch):
    def inconsistent(*args, **kwargs):
        def alter(trial):
            trial['observed']['forward_rmse_mps'] *= 2.
        return edit_first_trial(replay_traces(*args, **kwargs), alter)
    monkeypatch.setattr(cli, 'evaluate_native', inconsistent)
    with pytest.raises(ValueError, match='raw trace'):
        cli.main(args(base, tmp_path/'reference'))
    assert not (tmp_path/'reference/normalization.json').exists()


def test_failed_original_is_preserved_but_not_a_denominator(base, tmp_path, monkeypatch):
    def failure(*args, **kwargs):
        return edit_first_trial(replay_traces(*args, **kwargs), lambda row: row.update(status='failure'))
    reference = tmp_path/'reference'
    cli.main(args(base, reference))
    monkeypatch.setattr(cli, 'evaluate_native', failure)
    failed = tmp_path/'failed'
    with pytest.raises(ValueError, match='failed a task'):
        cli.main(args(base, failed))
    assert not bo.read(failed/'bo_evaluation.json')['pairs'][0]['feasible']
    assert not (failed/'normalization.json').exists()
    control = tmp_path/'control'
    cli.main([*args(base, control, 1000), '--reference', str(reference)])
    assert bo.read(control/'comparison.json')['performance']['mean_objective'] is None


def test_modified_actor_rejected_even_if_published_hash_was_changed(base, tmp_path):
    reference = tmp_path/'reference'
    cli.main(args(base, reference))
    path = reference/'shared_actor_update200.pt'
    weights = torch.load(path, map_location='cpu', weights_only=True)
    weights['state_dict']['observation_mean'].add_(1.)
    torch.save(weights, path)
    identity = reference/'reference_identity.json'
    identity.write_text(json.dumps(dict(bo.read(identity), actor_sha256=bo.sha(path))), encoding='utf8')
    with pytest.raises(ValueError, match='Actor differs'):
        cli.main([*args(base, reference), '--verify-only'])
