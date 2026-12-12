"""Read existing formal BO measurements in acquisition order, without starting workers."""
import argparse
import hashlib
import json
import math
import tarfile
from pathlib import Path

import bo
from bo_continuous import INITIAL_PANEL_SIZE, checked_key, motor_caps_gate, score_report

PANEL = INITIAL_PANEL_SIZE


def checked_cost(row):
    cost = row['mean_objective']
    success = row['joint_successes']
    if (row['valid_pairs'] != 1 or success not in (0, 1) or row['complete_objectives'] != success
            or (success == 0 and cost is not None)
            or (success == 1 and (type(cost) not in (int, float) or not math.isfinite(cost)))):
        raise ValueError('Inconsistent single-seed feasibility or objective')
    return cost


def curve(initial, new):
    best = best_trial = None
    failed = 0
    points = []
    for number, row in enumerate([*initial, *new], 1):
        cost = checked_cost(row)
        if cost is not None and (best is None or cost < best):
            best, best_trial = cost, number
        if number > PANEL and cost is None:
            failed += 1
        if number >= PANEL:
            points.append(dict(new_trials=number-PANEL, trial=number, design_id=row['design_id'],
                               structure_key=row['structure_key'], cost=cost, best_cost=best,
                               best_trial=best_trial, failed_new_trials=failed))
    return points


def check_prefix(initial, reports, history, scoring_hash):
    records = history['records']
    if history['scoring_sha256'] != scoring_hash or not len(initial) == len(reports) == len(records) == PANEL:
        raise ValueError('Search and frozen initial 50 do not share a scoring and panel identity')
    for row, ref, rec in zip(initial, reports, records, strict=True):
        if (row['design_id'] != rec['design_id'] or row['structure_key'] != rec['structure_key']
                or row['report'] != ref['report'] or ref['sha256'] != rec['report_sha256']):
            raise ValueError('Initial panel order, design identity or report hash differs')


def read_scoring(path):
    scoring = bo.read(path)
    score_hash = bo.sha(path)
    initial_path = path.with_name('initial_observations.json')
    receipt = bo.read(path.with_name('completed.json'))
    panel = bo.read(initial_path)
    if (scoring['method'] != bo.ORIGINAL_RPO_FOUR_METRIC_METHOD or scoring['benchmark']['updates'] != 200
            or receipt['initial_observations_sha256'] != bo.sha(initial_path)
            or receipt['scoring_sha256'] != score_hash or panel['scoring_sha256'] != score_hash):
        raise ValueError('Expected a frozen four-metric PPO200 scoring directory')
    bo.validate_scoring(scoring, dict(domain='simulation', conditions_sha256=scoring['conditions_sha256']))
    return scoring, score_hash, panel['candidates']


def read_live_trial(trial, number, scoring, warmup, seen, schema):
    proposal = bo.read(trial/'proposal.json')
    obs = bo.read(trial/'observation.json')
    key = checked_key(proposal['structure_key'], schema, seen)
    if (proposal['trial_number'] != number or proposal['kind'] != 'continuous_bo_proposal_v1'
            or any(obs.get(k) != v for k, v in proposal.items())):
        raise ValueError(f'Trial {number} differs from its frozen proposal')
    folder = trial/'candidate'
    manifest = bo.read(folder/'manifest.json')
    path = folder/'bo_evaluation.json'
    benchmark = dict(scoring['benchmark'], source_plan_sha256=manifest['source_plan_sha256'],
                     critic_warmup_updates=warmup)
    report = bo.initial_report(path, dict(sha256=bo.sha(path)), benchmark)
    if (tuple(report['candidate']['structure_key']) != key or report['candidate']['design_ids']['stairs'] != obs['design_id']
            or report['ppo_updates'] != 200 or report['conditions_sha256'] != scoring['conditions_sha256']):
        raise ValueError(f'Trial {number} evaluation has a different design or protocol')
    measured = score_report(bo, report, scoring, report['conditions'])
    if any(obs[k] != v for k, v in measured.items()):
        raise ValueError(f'Trial {number} committed score differs from measurement')
    return obs


def checked_budget(budget, rows):
    fields = ('design_id', 'structure_key', 'mean_objective', 'joint_successes', 'complete_objectives', 'valid_pairs')
    if budget['trials'] != len(rows) or len(budget['candidates']) != len(rows):
        raise ValueError('Completed budget and observations have different lengths')
    for row, frozen in zip(rows, budget['candidates'], strict=True):
        if any(frozen[k] != row[k] for k in fields):
            raise ValueError('Budget order or committed scores changed')


def archive_metadata(root):
    """Use the verified small index and budget; the checkpoint gzip packages stay unopened."""
    verified = bo.read(root/'ARCHIVE_VERIFIED.json')
    if bo.sha(root/'archive_index.json') != verified['index_sha256']:
        raise ValueError('Archive index hash differs from its verification receipt')
    index = bo.read(root/'archive_index.json')
    prefix = 'metadata/main/search/'
    names = {'manifest.json', 'verified_history_0050.json', 'critic_warmup_transition.json',
             'motor_pool_amendment.json', 'ankle_quota_amendment.json', f"budget_{verified['count']:04d}.json"}
    integrity = bo.read(root/'integrity/metadata.json')['source']['entries']
    wanted = {prefix+name for name in names if prefix+name in integrity}
    data, hashes = {}, {}
    with tarfile.open(root/'metadata.tar.gz', 'r|gz') as tar:
        for member in tar:
            if member.name not in wanted:
                continue
            if not member.isfile():
                raise ValueError('Archive metadata must be a regular file')
            body = tar.extractfile(member).read()
            digest = hashlib.sha256(body).hexdigest()
            if digest != integrity[member.name]['sha256']:
                raise ValueError('Archived search metadata hash differs')
            name = member.name[len(prefix):]
            data[name], hashes[name] = json.loads(body), digest
            wanted.remove(member.name)
            if not wanted:
                break
    if wanted or index['scoring_sha256'] != verified['scoring_sha256']:
        raise ValueError('Incomplete or inconsistent verified BO archive')
    budget_name = f"budget_{verified['count']:04d}.json"
    if hashes[budget_name] != verified['budget_sha256']:
        raise ValueError('Archived budget hash differs from verification receipt')
    budget = data[budget_name]
    if len(index['structures']) != budget['trials']:
        raise ValueError('Archived index and budget sizes differ')
    for i, (item, row) in enumerate(zip(index['structures'], budget['candidates'], strict=True), 1):
        if (item['number'] != i or item['structure_key'] != row['structure_key'] or item['design_id'] != row['design_id']
                or item['success'] != bool(row['joint_successes'])
                or (item['cost'] is None) != (checked_cost(row) is None)
                or (item['cost'] is not None and not math.isclose(item['cost'], row['mean_objective'], rel_tol=0, abs_tol=1e-10))):
            raise ValueError(f'Archive index and completed trial {i} differ')
    return data, hashes, budget


def check_motor_caps(schema, caps, rows):
    if caps is None:
        return None
    counts = {axis: dict.fromkeys(caps[axis], 0) for axis in ('knees', 'ankles')}
    narrowed = []
    for number, row in enumerate(rows, PANEL + 1):
        gate = motor_caps_gate(caps, schema['knees'], schema['ankles'], counts)
        if any(gate['eligible_' + axis] != schema[axis] for axis in counts):
            narrowed.append(number)
        for axis, motor in zip(('knees', 'ankles'), row['structure_key'][2:], strict=True):
            if motor not in gate['eligible_' + axis]:
                raise ValueError(f'Trial {number} violates the frozen {axis} cap')
            if motor in counts[axis]:
                counts[axis][motor] += 1
    return dict(capped_motor_counts=counts, completed_trials_with_restricted_pool=narrowed)


def protocol_differences(baseline, improved):
    return {k: dict(baseline=baseline[k], improved=improved[k]) for k in baseline if baseline[k] != improved[k]}


def warmup_difference(baseline, improved, last_trial):
    """Inclusive proposal numbers whose actual warmup rule differs, within both budgets."""
    old_zero = baseline['critic_zero_from'] or (last_trial + 1)
    new_zero = improved['critic_zero_from'] or (last_trial + 1)
    first, last = max(PANEL + 1, min(old_zero, new_zero)), min(last_trial, max(old_zero, new_zero) - 1)
    if first > last:
        return None
    return dict(first_trial=first, last_trial=last,
                baseline_updates=0 if first >= old_zero else 10, improved_updates=0 if first >= new_zero else 10)


def read_run(root, scoring, score_hash, initial):
    archived = (root/'ARCHIVE_VERIFIED.json').is_file()
    if archived:
        metadata, hashes, budget = archive_metadata(root)
    else:
        files = ('manifest.json', 'verified_history_0050.json', 'critic_warmup_transition.json',
                 'motor_pool_amendment.json', 'ankle_quota_amendment.json')
        metadata = {f: bo.read(root/f) for f in files if (root/f).is_file()}
        hashes = {f: bo.sha(root/f) for f in metadata}
        budget = None
    manifest = metadata['manifest.json']
    protocol = manifest['original_protocol']
    history = metadata['verified_history_0050.json']
    if (manifest['kind'] != 'rpo_shared_continuous_bo_search_v2' or manifest['historical_trials'] != PANEL
            or manifest['history_sha256'] != hashes['verified_history_0050.json']
            or protocol['scoring_sha256'] != score_hash or protocol['conditions_sha256'] != scoring['conditions_sha256']
            or any(protocol[k] != scoring['benchmark'][k] for k in
                   ('updates', 'source_plan_sha256', 'initial_actor_sha256', 'ppo_algorithm'))):
        raise ValueError('Search identity does not match the frozen initial 50, score, actor or PPO protocol')
    check_prefix(initial, scoring['benchmark']['reports'], history, score_hash)
    total = manifest['total_trials']
    schema = manifest['search_schema']
    panel_warmup = (bo.candidate_settings(protocol.get('ppo_algorithm')) or {}).get('critic_warmup_updates', 10)
    first_zero = manifest.get('first_zero_warmup_trial')
    transition = metadata.get('critic_warmup_transition.json')
    if transition:
        first = transition['first_zero_warmup_trial']
        if (first_zero not in (None, first) or type(first) is not int or not PANEL < first <= total
                or transition['manifest_sha256'] != hashes['manifest.json']
                or transition['previous_warmup'] != panel_warmup or transition['new_warmup'] != 0
                or [p['trial'] for p in transition['prefix']] != list(range(PANEL+1, first))):
            raise ValueError('Critic warmup transition is inconsistent with the search')
        first_zero = first
    seen = {tuple(row['structure_key']) for row in initial}
    ids = {row['design_id'] for row in initial}
    if len(seen) != PANEL or len(ids) != PANEL:
        raise ValueError('Duplicate initial designs')
    rows = []
    if archived:
        if total != budget['trials']:
            raise ValueError('Archived budget differs from manifest')
        for row in budget['candidates'][PANEL:]:
            seen.add(checked_key(row['structure_key'], schema, seen))
            rows.append(row)
    else:
        if transition:
            for p in transition['prefix']:
                if bo.sha(root/f"trial_{p['trial']-1:04d}"/'observation.json') != p['observation_sha256']:
                    raise ValueError('Frozen pre-transition observation changed')
        committed = sorted(int(p.parent.name.removeprefix('trial_')) + 1 for p in root.glob('trial_*/observation.json'))
        if committed != list(range(PANEL+1, PANEL+len(committed)+1)) or PANEL+len(committed) > total:
            raise ValueError('Gap or excess in committed search trials')
        for number in committed:
            row = read_live_trial(root/f'trial_{number-1:04d}', number, scoring,
                                  0 if first_zero is not None and number >= first_zero else panel_warmup, seen, schema)
            rows.append(row)
            seen.add(tuple(row['structure_key']))
        budget_file = root/f'budget_{total:04d}.json'
        if budget_file.is_file():
            budget = bo.read(budget_file)
    if len({r['design_id'] for r in [*initial, *rows]}) != PANEL+len(rows):
        raise ValueError('Duplicate design IDs in BO history')
    if budget is not None:
        if budget['trials'] != total:
            raise ValueError('Incomplete final budget')
        checked_budget(budget, [*initial, *rows])
    surrogate = manifest.get('search_surrogate', {})
    settings = dict(total_budget=total, search_schema=schema, seed=protocol['seed'], ppo_updates=protocol['updates'],
                    ppo_algorithm=protocol['ppo_algorithm'], initial_actor_sha256=protocol['initial_actor_sha256'],
                    source_plan_sha256=protocol['source_plan_sha256'], conditions_sha256=protocol['conditions_sha256'],
                    acquisition=manifest.get('acquisition'), coordinator_sha256=manifest.get('coordinator_sha256'),
                    entry_sha256=protocol.get('coordinator_sha256'), asset_builder_sha256=manifest.get('asset_builder_sha256'),
                    constrained_gp_sha256=protocol.get('surrogate_sha256'),
                    exact_price_implementation_sha256=surrogate.get('implementation_sha256'),
                    exact_price_descriptor_sha256=bo.digest(surrogate['descriptor']) if 'descriptor' in surrogate else None,
                    ankle_quota_disabled=manifest.get('ankle_quota_disabled', False),
                    critic_zero_from=first_zero, allowed_knees=manifest.get('allowed_knees', schema['knees']),
                    allowed_ankles=manifest['allowed_ankles'], motor_caps=manifest.get('motor_caps'),
                    ankle_quota=manifest.get('ankle_quota'))
    for name in ('ankle_quota_amendment', 'motor_pool_amendment'):
        amended = metadata.get(name+'.json')
        if amended and amended['manifest_sha256'] != hashes['manifest.json']:
            raise ValueError(f'Unbound {name}')
        settings[name] = ({k: v for k, v in amended.items() if k in
                         ('effective_after_proposals', 'allowed_ankles', 'allowed_knees',
                          'original_policy', 'updated_policy')} if amended else None)
    points = curve(initial, rows)
    return dict(directory=str(root), source='verified_archive' if archived else 'search_directory',
                surrogate=surrogate.get('method', 'legacy'),
                completed_new=len(rows), failed_new=points[-1]['failed_new_trials'], complete=budget is not None,
                protocol=settings, motor_cap_outcome=check_motor_caps(schema, settings['motor_caps'], rows),
                curve=points)


def compare_searches(baseline, improved, scoring_path):
    scoring, sha, initial = read_scoring(scoring_path)
    old = read_run(baseline, scoring, sha, initial)
    if old['surrogate'] not in ('legacy', 'categorical-price'):
        raise ValueError('Supply a legacy or categorical-price search as --baseline')
    result = dict(scoring_sha256=sha, initial_count=PANEL, baseline=old)
    if improved is not None:
        new = read_run(improved, scoring, sha, initial)
        if new['surrogate'] != 'physical-matern':
            raise ValueError('Supply a physical-matern search as --improved')
        n = min(old['completed_new'], new['completed_new'])
        budget = min(old['protocol']['total_budget'], new['protocol']['total_budget'])
        result['warmup_difference_planned'] = warmup_difference(old['protocol'], new['protocol'], budget)
        result['warmup_difference_at_common_budget'] = warmup_difference(old['protocol'], new['protocol'], PANEL+n)
        differences = protocol_differences(old['protocol'], new['protocol'])
        comparison = ('exact_price_kernel_comparison' if old['surrogate'] == 'categorical-price'
                      else 'historical_legacy_comparison')
        result.update(improved=new, comparison_type=comparison, matched_protocol=not differences,
                      protocol_differences=differences,
                      common_completed_new=n, common_budget_best_cost=dict(
                          baseline=old['curve'][n]['best_cost'], improved=new['curve'][n]['best_cost']))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True, help='Categorical-price or historical legacy search')
    parser.add_argument('--improved', type=Path)
    parser.add_argument('--scoring', type=Path, required=True, help='Frozen four-metric scoring.json alongside initial_observations.json and completed.json')
    parser.add_argument('--output', type=Path, help='New JSON file; defaults to stdout')
    args = parser.parse_args()
    result = json.dumps(compare_searches(args.baseline, args.improved, args.scoring),
                        ensure_ascii=False, allow_nan=False, indent=2)
    if args.output:
        with args.output.open('x', encoding='utf8') as stream:
            stream.write(result+'\n')
    else:
        print(result)


if __name__ == '__main__':
    main()
