"""Run continuous BO with one native simulator for all three task measurements."""
import os
from pathlib import Path
import sys
from uuid import uuid4

import bo
from bo_continuous import native_usd_evidence


serial_evaluate_native = bo.evaluate_native


def evaluate_native(root, plan_path, plan, actor, conditions_path, conditions, gpu, timeout, *, pause_root=None):
    root = Path(root).resolve()
    pause_root = Path(pause_root or root)
    if (pause_root / 'USER_PAUSED').exists():
        raise KeyboardInterrupt('USER_PAUSED')

    joint = root / 'joint_measurements'
    receipt = joint / 'accepted.json'
    standard = (len(conditions['seeds']) == 1 and conditions['copies'] == 1
                and conditions.get('measurement_dt_s') == bo.PHYSICS_DT
                and conditions.get('reset_mode') == 'fixed')
    seed = conditions['seeds'][0]
    dirs = {task: root / 'measurements' / f'{seed}_{task}' for task in bo.TASKS}
    previous_serial = not receipt.exists() and any((d / 'accepted.json').exists() for d in dirs.values())
    if not standard or previous_serial:
        print('BO_SERIAL_MEASUREMENT_RESUME' if previous_serial else 'BO_SERIAL_NONSTANDARD_PROTOCOL',
              root, flush=True)
        return serial_evaluate_native(root, plan_path, plan, actor, conditions_path, conditions,
                                      gpu, timeout, pause_root=pause_root)

    ids = {task: plan['teachers'][task]['design_ids'][0] for task in bo.TASKS}
    actor_hash, plan_hash = bo.sha(actor), bo.sha(plan_path)
    if receipt.exists():
        saved = bo.read(receipt)
        attempt_id = saved['attempt']
    else:
        saved = None
        attempt_id = 'joint_' + uuid4().hex
    if not isinstance(attempt_id, str) or not attempt_id.startswith('joint_') or Path(attempt_id).name != attempt_id:
        raise ValueError(f'Invalid joint attempt ID in {receipt}')
    attempt = joint / attempt_id
    outputs = {task: directory / attempt_id / 'native' for task, directory in dirs.items()}
    worker = bo.SHARED / 'joint_evaluation.py'
    if saved is None:
        attempt.mkdir(parents=True)
        cache = {}
        # A fresh or archived candidate can legitimately lack this optional cache.
        if (root / 'tuning' / 'checkpoints' / f'update_{bo.DEFAULT_BO_UPDATES:06d}.json').is_file():
            proof = native_usd_evidence(bo, root, bo.DEFAULT_BO_UPDATES, ids)
            cache = {task: str(Path(row['usd']).parent) for task, row in proof['tasks'].items()}
        request = attempt / 'request.json'
        bo.write_new(request, dict(outputs={task: str(path) for task, path in outputs.items()},
                                   seed=seed, copies=conditions['copies'], steps=round(conditions['duration_s'] / bo.DT),
                                   training_cache=cache, worker_sha256=bo.sha(worker),
                                   coordinator_sha256=bo.sha(Path(__file__)), plan_sha256=plan_hash,
                                   actor_sha256=actor_hash, conditions_sha256=bo.digest(conditions)))
        command = [sys.executable, '-u', worker, '--plan', plan_path, '--student', actor,
                   '--conditions', conditions_path, '--request', request, '--headless', '--device', 'cuda:0']
        from robolab.rough_gpu import candidates, child_environment, gpu_lease, query_gpus
        devices = candidates(query_gpus(), os.environ, min_free_mib=4*1024,
                             max_utilization=100, requested=f'cuda:{gpu}')
        print('BO_JOINT_MEASURING', ids, attempt, flush=True)
        with gpu_lease(devices, bo.REPO / 'robolab/logs/rpo_rough_multimorph/gpu_locks') as device:
            command.append(f"--kit_args=--/renderer/activeGpu={device['index']} --/physics/cudaDevice=0")
            bo.run_worker(command, attempt / 'logs', child_environment(device, os.environ), timeout * 3, pause_root)

    evidence = {}
    reports = []
    for task, output in outputs.items():
        if not (output / 'summary.json').is_file() or (output / 'failure.json').exists():
            raise ValueError(f'Incomplete joint native measurement: {output}')
        path = output / 'bo_trials.json'
        report = bo.read(path)
        bo.check_native_measurement(report, path, conditions, task=task, seed=seed, design_id=ids[task],
                                    actor_sha=actor_hash, bank_sha=plan['teachers'][task]['bank_sha256'],
                                    plan_sha=plan_hash)
        evidence[task] = dict(report=str(path), sha256=bo.sha(path))
        reports.append(dict(report, evidence=evidence[task]))
    # Commit one receipt for the whole batch first. A resumed publisher can finish
    # the ordinary per-task references even after an interruption between writes.
    bo.freeze(receipt, dict(attempt=attempt_id, request_sha256=bo.sha(attempt / 'request.json'),
                            measurements=evidence))
    for task, directory in dirs.items():
        bo.freeze(directory / 'accepted.json', evidence[task])
    print('BO_JOINT_ACCEPTED', root, flush=True)
    return reports


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in ('search', 'initialize'):
        return bo.main(argv)
    try:
        bo.evaluate_native = evaluate_native
        return bo.main(argv)
    finally:
        bo.evaluate_native = serial_evaluate_native


if __name__ == '__main__':
    main()
