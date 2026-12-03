"""Candidate-level tests for parallel native BO evaluation without an Isaac GPU."""
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import bo
import bo_joint as joint


@pytest.mark.parametrize("subcommand", ["search", "initialize", "reference"])
def test_entry_selects_joint_search_and_restores_native_callable(monkeypatch, subcommand):
    regular = bo.evaluate_native

    def cli(argv):
        assert argv == [subcommand]
        expected = joint.evaluate_native if subcommand in ("search", "initialize") else regular
        assert bo.evaluate_native is expected
        raise KeyboardInterrupt

    monkeypatch.setattr(bo, "main", cli)
    with pytest.raises(KeyboardInterrupt):
        joint.main([subcommand])
    assert bo.evaluate_native is regular


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    from robolab import rough_gpu
    conditions = bo.read_conditions(bo.PHYSICS_CONDITIONS)
    assert conditions["measurement_dt_s"] == 0.005
    spec = {"design_ids": ["robot"], "bank_sha256": "7" * 64}
    plan = {"teachers": {task: dict(spec) for task in bo.TASKS}}
    plan_path = tmp_path / "plan.json"
    bo.write_new(plan_path, plan)
    actor = tmp_path / "student.pt"
    actor.write_bytes(b"fixed candidate actor")
    monkeypatch.setattr(rough_gpu, "query_gpus", lambda: [])
    monkeypatch.setattr(rough_gpu, "candidates", lambda *args, **kwargs: [{"index": 0}])
    monkeypatch.setattr(rough_gpu, "gpu_lease", lambda devices, folder: nullcontext(devices[0]))
    monkeypatch.setattr(rough_gpu, "child_environment", lambda *args: {})
    return (tmp_path, plan_path, plan, actor, bo.PHYSICS_CONDITIONS, conditions, 0, 15)


def publish_native_output(folder, task, candidate, *, steps=4000):
    _, plan_path, plan, actor, _, conditions, _, _ = candidate
    folder.mkdir(parents=True, exist_ok=True)
    trace = folder / "bo_samples.npz"
    trace.write_bytes(task.encode())
    report = dict(kind=bo.TRIAL_VERSION, design_id="robot", task=task, seed=conditions["seeds"][0],
                  conditions_sha256=bo.digest(conditions), actor_sha256=bo.sha(actor),
                  bank_sha256=plan["teachers"][task]["bank_sha256"], plan_sha256=bo.sha(plan_path),
                  trace=str(trace), trace_sha256=bo.sha(trace),
                  trials=[dict(replica=0, status="success", dt_s=0.005, steps=steps,
                               observed={"absolute_mechanical_cot": 0.7})])
    bo.write_new(folder / "summary.json", {})
    bo.write_new(folder / "bo_trials.json", report)
    return folder / "bo_trials.json"


def test_all_three_tasks_use_one_process_and_accepted_evidence_is_reused(candidate, monkeypatch):
    launches = []

    def worker(cmd, *args):
        argv = list(map(str, cmd))
        assert Path(argv[2]).name == "joint_evaluation.py"
        request = bo.read(argv[argv.index("--request") + 1])
        assert set(request["outputs"]) == set(bo.TASKS)
        assert request["steps"] == 1000 and request["copies"] == 1
        assert request["seed"] == candidate[5]["seeds"][0]
        launches.append(request)
        for task, output in request["outputs"].items():
            publish_native_output(Path(output), task, candidate)

    monkeypatch.setattr(bo, "run_worker", worker)
    reports = joint.evaluate_native(*candidate)
    assert [r["task"] for r in reports] == list(bo.TASKS)
    assert all(bo.sha(r["evidence"]["report"]) == r["evidence"]["sha256"] for r in reports)
    assert joint.evaluate_native(*candidate) == reports
    assert len(launches) == 1


def test_incomplete_200hz_task_rejects_whole_joint_attempt(candidate, monkeypatch):
    def worker(cmd, *args):
        argv = list(map(str, cmd))
        outputs = bo.read(argv[argv.index("--request") + 1])["outputs"]
        for task, output in outputs.items():
            publish_native_output(Path(output), task, candidate, steps=3999 if task == "run" else 4000)

    monkeypatch.setattr(bo, "run_worker", worker)
    with pytest.raises(ValueError, match="telemetry"):
        joint.evaluate_native(*candidate)
    assert not list(candidate[0].glob("measurements/*/accepted.json"))


def test_operator_pause_prevents_any_measurement(candidate, monkeypatch):
    pause = candidate[0] / "search"
    pause.mkdir()
    (pause / "USER_PAUSED").touch()
    monkeypatch.setattr(bo, "run_worker", lambda *args: pytest.fail("paused run launched"))
    with pytest.raises(KeyboardInterrupt):
        joint.evaluate_native(*candidate, pause_root=pause)


def test_worker_error_keeps_attempt_unaccepted(candidate, monkeypatch):
    launches = []

    def worker(cmd, *args):
        launches.append(Path(cmd[2]).name)
        raise RuntimeError("interrupted process")

    monkeypatch.setattr(bo, "run_worker", worker)
    with pytest.raises(RuntimeError, match="interrupted process"):
        joint.evaluate_native(*candidate)
    assert launches == ["joint_evaluation.py"]
    assert not list(candidate[0].glob("measurements/*/accepted.json"))


def test_resume_after_joint_receipt_restores_missing_task_refs(candidate, monkeypatch):
    def worker(cmd, *args):
        argv = list(map(str, cmd))
        outputs = bo.read(argv[argv.index("--request") + 1])["outputs"]
        for task, output in outputs.items():
            publish_native_output(Path(output), task, candidate)

    monkeypatch.setattr(bo, "run_worker", worker)
    reports = joint.evaluate_native(*candidate)
    root, conditions = candidate[0], candidate[5]
    assert (root / "joint_measurements/accepted.json").is_file()
    ref = root / "measurements" / f"{conditions['seeds'][0]}_backpack" / "accepted.json"
    ref.unlink()  # interrupted publication, after the durable three-task receipt
    monkeypatch.setattr(bo, "run_worker", lambda *args: pytest.fail("duplicate measurement"))
    assert joint.evaluate_native(*candidate) == reports
    assert bo.read(ref) == reports[1]["evidence"]
    Path(reports[0]["trace"]).write_bytes(b"changed trace")
    with pytest.raises(ValueError):
        joint.evaluate_native(*candidate)


def test_resume_partially_measured_serial_candidate_runs_only_missing_tasks(candidate, monkeypatch):
    root, conditions = candidate[0], candidate[5]
    seed = conditions["seeds"][0]
    work = root / "measurements" / f"{seed}_stairs"
    report = publish_native_output(work / "run_old" / "native", "stairs", candidate)
    bo.write_new(work / "accepted.json", dict(report=str(report), sha256=bo.sha(report)))
    calls = []

    def worker(cmd, *args):
        argv = list(map(str, cmd))
        task = argv[argv.index("--task") + 1] if "--task" in argv else "run"
        calls.append(task)
        publish_native_output(Path(argv[argv.index("--output") + 1]), task, candidate)

    monkeypatch.setattr(bo, "run_worker", worker)
    reports = joint.evaluate_native(*candidate)
    assert calls == ["backpack", "run"]
    assert reports[0]["evidence"]["report"] == str(report)


def test_one_shared_physics_clock_and_one_observation_per_task_and_substep(candidate, monkeypatch):
    import contract
    import joint_evaluation

    root, _, plan, actor, conditions_path, _, _, _ = candidate
    monkeypatch.setattr(contract, "load_plan", lambda path: plan)
    monkeypatch.setitem(sys.modules, "robolab.tasks", SimpleNamespace())
    request = root / "request.json"
    bo.write_new(request, dict(outputs={task: str(root / task) for task in bo.TASKS},
                               seed=20261118, copies=1, steps=2, training_cache={}))
    clock = []
    samples = {task: [] for task in bo.TASKS}
    commands = {}

    def fake_scene(task):
        raw = Mock()
        raw.cfg.decimation = 4
        raw.cfg.is_finite_horizon = False
        raw.physics_dt = 0.005
        raw._sim_step_counter = 0
        raw.scene.update.side_effect = lambda dt: samples[task].append((len(clock), dt))
        raw._finish_control_step.side_effect = lambda: (None, 0, False, False, {})
        return raw

    sim = SimpleNamespace(step=lambda render: clock.append(render))
    scenes = [fake_scene(task) for task in bo.TASKS]
    monkeypatch.setitem(sys.modules, "mixed_scene",
                        SimpleNamespace(create_subscenes=lambda recipes, tasks: (sim, scenes)))

    def stub_rollout(task, cache):
        def prepare(argv, *, mixed_count):
            commands[task] = argv
            raw = yield task
            env = SimpleNamespace(clip_actions=None, _extend=lambda obs: obs)
            for _ in range(1 if task == "stairs" else 2):
                yield None, env, raw
            return 0
        return prepare

    monkeypatch.setattr(joint_evaluation, "deferred_rollout", stub_rollout)
    joint_evaluation.run(SimpleNamespace(request=request, plan=candidate[1], student=actor,
                                         conditions=conditions_path, device="cuda:0"))
    assert len(clock) == 8
    for task, samples_for_task in samples.items():
        expected = 4 if task == "stairs" else 8
        assert samples_for_task == [(step, 0.005) for step in range(1, expected + 1)]
        argv = commands[task]
        for flag, value in (("--mode", "evaluate"), ("--profile", "nominal"),
                            ("--bo-conditions", str(conditions_path)), ("--student", str(actor)),
                            ("--seed", "20261118"), ("--randomization-strength", "0")):
            assert argv[argv.index(flag) + 1] == value

def test_calibration_joint_duration_counted_once(tmp_path):
    candidate=tmp_path/'design_01'
    joint=candidate/'joint_measurements/joint_trial'
    (joint/'logs').mkdir(parents=True)
    bo.write_new(joint/'logs/exit.json',{'returncode':0,'seconds':3.5})
    entries={}
    for task in bo.TASKS:
        path=candidate/f'measurements/20261118_{task}/joint_trial/native/bo_trials.json'
        path.parent.mkdir(parents=True)
        bo.write_new(path,{})
        entries[task]={'report':str(path),'sha256':bo.sha(path)}
    bo.write_new(joint.parent/'accepted.json',{'attempt':'joint_trial','measurements':entries})
    assert bo.calibration_evaluation_timing(tmp_path,list(entries.values()))=={
        'accepted_measurements':3,'evaluation_seconds':3.5}
