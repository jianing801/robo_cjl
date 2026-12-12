"""Continuous three-task BO from the frozen 50-design calibration or completed history."""
import re
from copy import copy, deepcopy
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
INITIAL_PANEL_SIZE = 50
# Only the measured 2026-12-05 six sensitivity groups may grow from 60 to 70.
SENSITIVITY_EXTENSION_GROUPS = ('stairs_priority', 'backpack_priority', 'run_priority',
                                'stairs_backpack', 'stairs_run', 'backpack_run')
SENSITIVITY_EXTENSION_ENTRY_SHA256 = 'd0c05bfa505a3a0385159dcc7ca8468f43b8d095063a78d54274399b706ce162'
SENSITIVITY_EXTENSION_COORDINATOR_SHA256 = 'e17384baf598cadfff8916c1e47ff32cd94c149051697db296bb689135efe2e3'
SENSITIVITY_EXTENSION_RECEIPT = 'budget_extension_0060_to_0070.json'
# Coordinator/entrypoint byte hashes of the release before the opt-in physical model (LF/CRLF).
PRE_PHYSICAL_SOURCES = {
    'a30ca50b09a741f0e8a66f66872fabdadfb4c508c4dbb12af8483eb886499f30':
        '20bcaa4c174016ec3502325cb74e1a154c807730e1703555692a758b967a8851',
    '16cae4fcb10c79cabe268038bab2e77f6461fd069d5a27fbdc1b4844ee9f3f94':
        '29e7356c4941f472b609a761f2d2f5ff7a5e8f924d346d94ecad7f3fa7c8036a',
}
# Exact LF and CRLF coordinator identities from pre-quota main b694a15.
PRE_QUOTA_COORDINATOR_SHA256 = {
    '7753035c3154838158f70c8ac45bd66a1ce7e1edc5807af879b4d6f5bafeff27',
    '53ffe6fa8c65f150bf2a7f39c10a7b1824914706d60146320a94f89450e422be',
}
# Exact previous coordinators with the 20-candidate cap (four and five metrics).
PRE_CAP15_COORDINATOR_SHA256 = {
    'de66e3923d68be72ba2c02932914e4c142a47ed9f0d581aeadb69125d4236e16',
    'fb2d8f8c3f957cd412615258d4978d5cc06ba804e57fb4c2deb2c68cccaaba12',
    '5e13449e66ed627d343189edb1cc33f0a47882aea91b3a512dfbdd2cd2a5fd41',
    '58c5044c035690e68f671837eb3293df65c5b8252838aff004241397c90fd4ed',
}
FIELDS = ('thigh_m', 'calf_m', 'knee_motor', 'ankle_motor')
SUMMARY_KEYS = ('design_id', 'structure_key', 'evaluation', 'valid_pairs',
                'joint_successes', 'complete_objectives', 'mean_objective')


def key(params, schema):
    """Canonical physical identity, using the native shared-bank precision."""
    lengths = [float(params[f]) for f in FIELDS[:2]]
    for segment, value in zip(('thigh', 'calf'), lengths, strict=True):
        lower, upper = schema['ranges_m'][segment]
        if not math.isfinite(value) or not lower <= value <= upper:
            raise ValueError(f'{segment} outside continuous search bounds')
    knee, ankle = params['knee_motor'], params['ankle_motor']
    if knee not in schema['knees'] or ankle not in schema['ankles']:
        raise ValueError('Unknown BO motor choice')
    result = (round(lengths[0], 10), round(lengths[1], 10), knee, ankle)
    for segment, value in zip(('thigh', 'calf'), result[:2], strict=True):
        lo, hi = schema['ranges_m'][segment]
        if not lo <= value <= hi:
            raise ValueError('Canonical length outside bounds')
    return result


def parameters(k):
    return dict(zip(FIELDS, k, strict=True))


def checked_key(value, schema, seen):
    canonical = key(parameters(value), schema)
    if tuple(value) != canonical:
        raise ValueError('Saved proposal is not at the canonical 10-decimal precision')
    if canonical in seen:
        raise ValueError('Continuous BO structure already evaluated')
    return canonical


def allowed_choices(schema, allowed_ankles=None):
    """Default to the full trained pool; restrictions apply only to new proposals."""
    if (len(schema['knees']) != 5 or len(set(schema['knees'])) != 5
            or len(schema['ankles']) != 5 or len(set(schema['ankles'])) != 5):
        raise ValueError('Expected the original five knee and ankle motor choices')
    requested = schema['ankles'] if allowed_ankles is None or allowed_ankles == ['all'] else allowed_ankles
    if (not requested or len(set(requested)) != len(requested)
            or not set(requested) <= set(schema['ankles'])):
        raise ValueError('Allowed ankle motor IDs must be a nonempty, unique subset of the original pool')
    return [motor for motor in schema['ankles'] if motor in requested]


def allowed_knee_choices(schema, requested=None):
    requested = schema['knees'] if requested is None or requested == ['all'] else requested
    if not requested or len(set(requested)) != len(requested) or not set(requested) <= set(schema['knees']):
        raise ValueError('Allowed knee motor IDs must be a nonempty, unique subset of the original pool')
    return [motor for motor in schema['knees'] if motor in requested]


# Exact coordinator before the motor-pool amendment (LF and CRLF).
PRE_POOL_EXPANSION_SHA256 = {
    'b39de235141c2cd73687a993343e721dd7e1d7b0a5e9d41581384471360fe224',
    '39485fea639e04b5861e35e213b33587897e53e64fe43742af0a3e533ccc3073',
}


def motor_pool_amendment(bo, work, manifest, schema, *, create=False):
    """Freeze the existing proposal prefix and expand only future acquisitions."""
    path = work/'motor_pool_amendment.json'
    if not create and not path.is_file():
        return None
    if manifest.get('ankle_quota') is not None:
        raise ValueError('Motor pool amendment is only supported for an uncapped extension')
    start, total = manifest['historical_trials'], manifest['total_trials']
    def evidence(n):
        if type(n) is not int or not 0 <= n <= total-start:
            raise ValueError('Invalid motor pool amendment prefix length')
        hashes = []
        for i in range(start,start+n):
            request = work/f'trial_{i:04d}'/'proposal.json'
            if not request.is_file():
                raise ValueError('Motor pool amendment prefix is incomplete')
            hashes.append(bo.sha(request))
        return dict(kind='expand_motor_pool_v1', manifest_sha256=bo.sha(work/'manifest.json'),
                    effective_after_proposals=n, prefix_proposal_sha256=hashes,
                    allowed_ankles=allowed_choices(schema), allowed_knees=allowed_knee_choices(schema))
    if path.is_file():
        saved = bo.read(path)
        if saved != evidence(saved.get('effective_after_proposals')):
            raise ValueError('Frozen motor pool amendment differs')
        return saved
    present = [(work/f'trial_{i:04d}'/'proposal.json').is_file() for i in range(start,total)]
    n = sum(present)
    if present != [True]*n+[False]*(total-start-n):
        raise ValueError('Motor pool amendment has a gap in its proposal prefix')
    amended = evidence(n)
    bo.freeze(path, amended)
    return amended


def motor_caps_policy(schema, knee_specs, ankle_specs, start, total):
    """Explicit maximum counts, with no minimum or coverage phase."""
    def parse(specs, choices):
        caps = {}
        for spec in specs or []:
            motor, sep, limit = spec.rpartition('=')
            if not sep or motor not in choices or motor in caps or not limit.isdecimal():
                raise ValueError('Invalid or duplicate motor cap: '+spec)
            caps[motor] = int(limit)
        if set(caps) == set(choices) and sum(caps.values()) < total-start:
            raise ValueError('Motor caps cannot meet the new trial budget')
        return caps
    if not knee_specs and not ankle_specs:
        return None
    if start != 50 or total != 100:
        raise ValueError('Explicit motor caps require fresh 50+50 search')
    return dict(knees=parse(knee_specs,schema['knees']), ankles=parse(ankle_specs,schema['ankles']),
                scope='new_committed_observations', new_trials=total-start)


def motor_caps_gate(policy, allowed_knees, allowed_ankles, counts):
    gate = dict(completed_counts=deepcopy(counts))
    for axis, allowed in (('knees', allowed_knees), ('ankles', allowed_ankles)):
        caps = policy[axis]
        if set(counts[axis]) != set(caps) or any(type(n) is not int or not 0 <= n <= caps[m] for m,n in counts[axis].items()):
            raise ValueError('Invalid completed motor cap state')
        choices = [m for m in allowed if m not in caps or counts[axis][m] < caps[m]]
        if not choices:
            raise ValueError('Motor caps leave no eligible motor')
        gate['eligible_'+axis] = choices
    return gate


def ankle_quota_policy(start, total, allowed, *, imported):
    """Only a fresh formal 50+50 BO run receives the fixed ankle quotas."""
    if imported or start != INITIAL_PANEL_SIZE or total != 100:
        return None
    minimum, maximum, new_trials = 5, 15, total-start
    coverage_trials = minimum*len(allowed)
    if not coverage_trials <= new_trials <= maximum*len(allowed):
        raise ValueError('Ankle quota cannot fit 50 new trials with these allowed motors')
    return dict(kind='ankle_coverage_then_capped_cei_v1', scope='new_committed_observations',
                minimum_per_ankle=minimum, maximum_per_ankle=maximum,
                coverage_trials=coverage_trials, new_trials=new_trials)


def quota_gate(policy, allowed, counts, ordinal):
    """Compute the eligible acquisition domain from completed new trials only."""
    minimum, maximum = policy['minimum_per_ankle'], policy['maximum_per_ankle']
    if (set(counts) != set(allowed) or type(ordinal) is not int
            or not 0 <= ordinal < policy['new_trials']
            or any(type(v) is not int or not 0 <= v <= maximum for v in counts.values())
            or sum(counts.values()) != ordinal):
        raise ValueError('Invalid completed ankle quota state')
    if ordinal < policy['coverage_trials']:
        phase, threshold = 'minimum_coverage', minimum
        if any(v > minimum for v in counts.values()):
            raise ValueError('Ankle quota coverage phase exceeded its minimum target')
    else:
        phase, threshold = 'capped_improvement', maximum
        if any(v < minimum for v in counts.values()):
            raise ValueError('Ankle quota coverage phase did not reach every minimum')
    eligible = [motor for motor in allowed if counts[motor] < threshold]
    if not eligible:
        raise ValueError('Ankle quota has no eligible motor for the next proposal')
    return dict(phase=phase, new_completed_before=ordinal,
                completed_counts=dict(counts), eligible_ankles=eligible)


def effective_quota(policy, amendment, ordinal):
    if amendment is not None and ordinal >= amendment['effective_after_proposals']:
        return amendment['updated_policy']
    return policy


def quota_amendment(bo, work, start, total, old, new, allowed):
    # Keep the original manifest and every frozen proposal byte-for-byte.
    if old != dict(new, maximum_per_ankle=20) or new['maximum_per_ankle'] != 15:
        raise ValueError('Unsupported ankle quota amendment')
    path = work/'ankle_quota_amendment.json'
    def evidence(n):
        if type(n) is not int or not 0 <= n <= total-start:
            raise ValueError('Invalid ankle quota amendment prefix length')
        proposals = []
        counts = dict.fromkeys(allowed,0)
        for ordinal in range(n):
            request = work/f'trial_{start+ordinal:04d}'/'proposal.json'
            proposal = bo.read(request)
            counts[proposal['structure_key'][3]] += 1
            proposals.append(bo.sha(request))
        if max(counts.values()) > new['maximum_per_ankle']:
            raise ValueError('Existing ankle quota proposals already exceed revised cap')
        return dict(kind='ankle_quota_cap_amendment_v1',
                    manifest_sha256=bo.sha(work/'manifest.json'),
                    original_policy=old, updated_policy=new,
                    effective_after_proposals=n, prefix_proposal_sha256=proposals)
    if path.is_file():
        saved = bo.read(path)
        if saved != evidence(saved.get('effective_after_proposals')):
            raise ValueError('Frozen ankle quota amendment differs')
        return saved
    verify_quota_prefix(bo,work,start,total,old,allowed)
    n = sum((work/f'trial_{i:04d}'/'proposal.json').is_file() for i in range(start,total))
    amended = evidence(n)
    bo.freeze(path,amended)
    return amended


def verify_quota_prefix(bo, work, start, total, policy, allowed, amendment=None):
    """Read-only preflight: no gap or inconsistent frozen proposal may launch work."""
    counts = dict.fromkeys(allowed,0)
    ended = False
    for i in range(start,total):
        trial = work/f'trial_{i:04d}'
        request, observation = trial/'proposal.json', trial/'observation.json'
        if not request.is_file():
            if observation.exists() or (trial.is_dir() and any(trial.iterdir())):
                raise ValueError('Ankle quota trial has artifacts without its frozen proposal')
            ended = True
            continue
        if ended:
            raise ValueError('Ankle quota has a proposal after an unfinished trial')
        proposal = bo.read(request)
        gate = quota_gate(effective_quota(policy,amendment,i-start),allowed,counts,i-start)
        if (proposal.get('trial_number') != i+1 or proposal.get('ankle_quota') != gate
                or proposal.get('acquisition',{}).get('allowed_ankles') != gate['eligible_ankles']
                or len(proposal.get('structure_key',[])) != 4
                or proposal['structure_key'][3] not in gate['eligible_ankles']):
            raise ValueError(f'Frozen ankle quota proposal is inconsistent: {request}')
        if observation.is_file():
            committed = bo.read(observation)
            if any(committed.get(k) != v for k,v in proposal.items()):
                raise ValueError(f'Ankle quota proposal and observation differ: {observation}')
            counts[proposal['structure_key'][3]]+=1
        else:
            ended = True
    return counts

EXACT_PRICE_METHODS = ('physical-matern', 'categorical-price')


def resolve_surrogate(requested, existing):
    """Keep legacy output and an explicitly selected physical run disjoint."""
    if requested not in (None, 'legacy', *EXACT_PRICE_METHODS):
        raise ValueError('Unknown BO surrogate')
    if existing is None:
        return requested or 'legacy'
    frozen = existing.get('search_surrogate', {}).get('method', 'legacy')
    if frozen not in ('legacy', *EXACT_PRICE_METHODS) or requested not in (None, frozen):
        raise ValueError('Frozen BO surrogate differs; use a separate output directory')
    return frozen


def exact_price_identity(bo, schema, scoring, surrogate):
    from rough_bo.physical_price_gp import search_descriptor

    return dict(method=surrogate, version=1, descriptor=search_descriptor(schema, scoring),
                implementation_sha256=bo.sha(bo.REPO/'rough_bo/physical_price_gp.py'))


def propose(schema, observations, seen, seed, allowed_ankles=None, allowed_knees=None, *, price_scoring=None, surrogate='legacy'):
    """Constrained EI, fitted on every observation, over requested motor pairs."""
    from itertools import product

    import numpy as np
    from scipy.optimize import minimize
    from scipy.stats import qmc
    from rough_bo.constrained_gp import ConstrainedSurrogate

    allowed_ankles = allowed_choices(schema, allowed_ankles)
    allowed_knees = allowed_knee_choices(schema, allowed_knees)
    if (surrogate in EXACT_PRICE_METHODS) != (price_scoring is not None) or surrogate not in ('legacy', *EXACT_PRICE_METHODS):
        raise ValueError('BO surrogate and frozen price scoring must match')
    if price_scoring is None:
        model = ConstrainedSurrogate(schema['ranges_m'], schema['knees'], schema['ankles'],
                                     seed=seed, objective_key='objective')
    else:
        from rough_bo.physical_price_gp import PriceAwareSurrogate
        model = PriceAwareSurrogate(schema, price_scoring, seed=seed, physical=surrogate == 'physical-matern')
    # Do not narrow the surrogate's schema or discard excluded-motor evidence.
    # Its EI threshold is the same unrestricted global feasible incumbent.
    model.fit(observations)
    proposal_seed = seed + len(observations)
    points = qmc.Sobol(2, scramble=True, seed=proposal_seed).random_base2(8)
    points = np.vstack((points, [[.5, .5]]))
    pairs = list(product([i for i, motor in enumerate(schema['knees']) if motor in allowed_knees], [
        i for i, motor in enumerate(schema['ankles']) if motor in allowed_ankles]))
    raw = np.vstack([np.column_stack((points, np.tile(pair, (len(points), 1)))) for pair in pairs])
    existing = set(seen)

    def unseen_rows(X, used):
        rows = []
        for x in X:
            if not np.isfinite(x).all():
                continue
            k = key(model.decode([x])[0], schema)
            if k in used:
                continue
            used.add(k)
            rows.append(k)
        return rows

    proposal_keys = unseen_rows(raw, existing)
    if not proposal_keys:
        raise ValueError('No unevaluated continuous candidate in acquisition domain')
    pool = model.encode([parameters(k) for k in proposal_keys])
    if model.regressor is not None:
        extras = []
        scores = model.acquisition(pool)
        for pair in pairs:
            ix = np.where((pool[:, 2:] == pair).all(axis=1))[0]
            if not len(ix):
                continue
            start = pool[ix[np.argmax(scores[ix])], :2]
            result = minimize(lambda u: -float(model.acquisition([[*u, *pair]])[0]),
                              start, bounds=[(0, 1), (0, 1)], method='L-BFGS-B',
                              options={'maxiter': 25})
            extras.append(np.array([*result.x, *pair]))
        extra_keys = unseen_rows(extras, existing)
        if extra_keys:
            proposal_keys += extra_keys
            pool = np.vstack((pool, model.encode([parameters(k) for k in extra_keys])))
    if price_scoring is not None:
        values, method = model.ranked_acquisition(pool)
    else:
        values = model.acquisition(pool)
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite continuous constrained EI')
        method = 'EI_times_probability_feasible'
        if model.regressor is None or values.max() <= 1e-16:
            distance = np.min(np.sum((pool[:, None, :2] - model.X[None, :, :2])**2, axis=-1)
                              + np.sum(pool[:, None, 2:] != model.X[None, :, 2:], axis=-1), axis=1)
            _, std, probability = model.predict(pool)
            values = probability * (1 + distance) if model.regressor is None else probability * (std + 1e-12)
            method = 'feasibility_exploration' if model.regressor is None else 'EI_underflow_uncertainty_fallback'
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite continuous acquisition fallback')
    index = int(np.argmax(values))
    mean, std, probability = model.predict(pool[index:index+1])
    result = checked_key(proposal_keys[index], schema, seen)
    audit = dict(
        method=method, seed=proposal_seed, candidate_pool_size=len(pool),
        global_best_observed_composite_cost=model.best,
        predicted_composite_cost=float(mean[0]) if model.regressor is not None else None,
        predicted_composite_cost_std=float(std[0]) if model.regressor is not None else None,
        predicted_feasibility=float(probability[0]), acquisition_value=float(values[index]),
        performance_kernel=str(model.regressor.kernel_) if model.regressor is not None else None,
        feasibility_kernel=str(model.classifier.kernel_) if model.classifier is not None else None,
        classifier='logistic_GPC_Laplace' if model.classifier is not None else 'one_class_Beta_prior',
        fit_warnings=model.fit_warnings, search_space='continuous_thigh_calf_exact_motor_categories',
        allowed_ankles=allowed_ankles, allowed_knees=allowed_knees, motor_pairs=len(pairs),
        sobol_points_per_motor_pair=256, bounded_local_refinement=True,
        canonical_length_decimals=10, fit_performance_rows=model.performance_count,
        fit_feasibility_rows=model.feasibility_count)
    if price_scoring is not None:
        price = float(model.price_cost(pool[index:index+1])[0])
        audit.update(surrogate=surrogate, exact_price_cost=price,
                     predicted_motion_cost=float(mean[0])-price if model.regressor is not None else None)
    return result, audit

def check_separation(history, output):
    old, new = Path(history).resolve(), Path(output).resolve()
    if old == new or old.is_relative_to(new) or new.is_relative_to(old):
        raise ValueError('Continuous search output must be separate from its immutable history')


def grid_lookup(bo, plan):
    keys = {tuple(k) for k in plan['selected_structure_keys']}
    rows = bo.read(plan['shared_bank'])['structures']
    grid = {tuple(row['key']): row for row in rows if tuple(row['key']) in keys}
    if len(grid) != len(keys):
        raise ValueError('Original common-bank structure map is incomplete')
    return grid


def scoring_protocol(bo, scoring, conditions):
    bo.validate_scoring(scoring, dict(domain='simulation',
                        conditions_sha256=bo.digest(conditions), conditions=conditions))
    if (scoring['method'] not in bo.ACTIVE_ORIGINAL_RPO_METHODS
            or conditions.get('measurement_dt_s') != bo.PHYSICS_DT
            or conditions.get('reset_mode') != 'fixed'
            or bo.scoring_cot_basis(scoring) != bo.ABSOLUTE_COT_BASIS
            or len(bo.required_panel_pairs(conditions)) != 1):
        raise ValueError('Continuous extension needs the original fixed 200 Hz reference-ratio BO protocol')


def score_report(bo, report, scoring, conditions):
    bo.check_panel_pairs(report['pairs'], bo.required_panel_pairs(conditions))
    scored = bo.objective(report, scoring)
    if (scored['valid_pairs'] != len(bo.required_panel_pairs(conditions))
            or scored['complete_objectives'] != scored['joint_successes']):
        raise ValueError('Successful BO trial has incomplete performance measurements')
    return scored


def verify_candidate(bo, folder, benchmark, conditions):
    """Native evidence checks only: never launch or repair an old worker."""
    path = folder/'bo_evaluation.json'
    report = bo.initial_report(path, dict(sha256=bo.sha(path)), benchmark)
    return bo.checked_candidate_measurements(folder, report, benchmark, conditions, folder/'tuning')


def summary(result):
    return {k: result[k] for k in SUMMARY_KEYS}


def history_identity(bo, a, source, actor, conditions):
    identity = dict(kind='rpo_shared_bo_search_v1', source_plan_sha256=bo.sha(source),
                initial_actor_sha256=bo.sha(actor), conditions_sha256=bo.digest(conditions),
                scoring_sha256=bo.sha(a.scoring), coordinator_sha256=bo.sha(Path(bo.__file__)),
                surrogate_sha256=bo.sha(bo.REPO/'rough_bo/constrained_gp.py'),
                updates=a.updates, seed=a.seed)
    if getattr(a, 'ppo_algorithm', None) is not None:
        identity['ppo_algorithm'] = a.ppo_algorithm
    return identity


def candidate_benchmark(bo, a, source, actor):
    benchmark = dict(source_plan_sha256=bo.sha(source), initial_actor_sha256=bo.sha(actor),
                     updates=a.updates)
    if getattr(a, 'ppo_algorithm', None) is not None:
        benchmark['ppo_algorithm'] = a.ppo_algorithm
    if getattr(a, 'critic_warmup_updates', None) == 0:
        benchmark['critic_warmup_updates'] = 0
    return benchmark


def append_observations(observations, result):
    observations.extend(dict(o, params=parameters(result['structure_key']))
                        for o in result['observations'])


def load_initial(bo, a, source, plan, actor, conditions, scoring, grid):
    """The first 50 measurements are fixed; do not run calibration workers."""
    protocol = history_identity(bo, a, source, actor, conditions)
    # Verifies frozen original reference, initial panel traces, policy hashes,
    # fixed conditions and all scoring/initial observation receipts.
    panel, benchmark = bo.read_search_benchmark(a.scoring, scoring, conditions)
    keys = bo.calibration_keys()
    if (len(keys) != INITIAL_PANEL_SIZE or len(benchmark['reports']) != INITIAL_PANEL_SIZE
            or any(benchmark[k] != protocol[k] for k in
                   ('source_plan_sha256', 'initial_actor_sha256', 'updates'))
            or benchmark.get('ppo_algorithm') != protocol.get('ppo_algorithm')):
        raise ValueError('Original reference-ratio calibration does not match the search')
    results, observations, evidence, seen = [], [], [], set()
    for k, receipt in zip(keys, benchmark['reports'], strict=True):
        k = checked_key(k, plan['schema'], seen)
        row = grid[k]
        path = panel/receipt['report']
        report = bo.initial_report(path, receipt, benchmark)
        if (report['candidate']['design_ids'] != row['design_ids']
                or tuple(report['candidate']['structure_key']) != k
                or report['ppo_updates'] != a.updates):
            raise ValueError('Initial BO observation is attached to another candidate or budget')
        result = dict(design_id=row['design_ids']['stairs'], structure_key=list(k), evaluation=str(path),
                      **score_report(bo, report, scoring, conditions))
        results.append(result)
        append_observations(observations, result)
        evidence.append(dict(design_id=result['design_id'], structure_key=list(k), report=str(path),
            report_sha256=bo.sha(path), observation_sha256=None, proposal_sha256=None))
        seen.add(k)
    return results, observations, evidence


def history_budget_path(root, requested):
    if requested is not None:
        if requested < INITIAL_PANEL_SIZE:
            raise ValueError('Historical BO budget must include the first 50 structures')
        candidate = root/f'budget_{requested:04d}.json'
        if not candidate.is_file():
            raise ValueError(f'Completed historical budget not found: {candidate}')
        return candidate, requested
    choices = [(int(m.group(1)), p) for p in root.glob('budget_*.json')
               if (m := re.fullmatch(r'budget_([0-9]{4,})\.json',p.name))]
    if not choices:
        raise ValueError(f'No completed historical budget in {root}')
    count, path = max(choices)
    return path, count


def load_history(bo, a, source, plan, actor, conditions, scoring, grid):
    """Read original panel, optionally append verified completed BO budgets without old writes."""
    results, observations, evidence = load_initial(bo, a, source, plan, actor, conditions, scoring, grid)
    if getattr(a, 'history', None) is None:
        if getattr(a, 'history_budget', None) is not None:
            raise ValueError('--history-budget requires --history')
        return results, observations, dict(history=None, scoring_sha256=bo.sha(a.scoring), records=evidence)
    root = Path(a.history).resolve()
    identity = history_identity(bo, a, source, actor, conditions)
    manifest_path = root/'manifest.json'
    manifest = bo.read(manifest_path)
    kinds = ('rpo_shared_bo_search_v1', 'rpo_shared_continuous_bo_extension_v1', 'rpo_shared_continuous_bo_search_v2')
    if manifest.get('kind') not in kinds:
        raise ValueError('Unknown historical BO protocol')
    saved = manifest.get('original_protocol',manifest)
    # Older coordinators are deliberately not rerun/rewritten; their recorded
    # sources stay frozen in the source manifest. Independently check every
    # measurement/checkpoint and the exact scientific protocol/score identity.
    if any(saved.get(k) != v for k,v in identity.items() if k != 'coordinator_sha256'):
        raise ValueError('Historical search must use the same actor, plan, scoring, surrogate, updates and seed')
    if not re.fullmatch(r'[0-9a-f]{64}',saved.get('coordinator_sha256','')):
        raise ValueError('Historical coordinator identity missing')
    budget_path, count = history_budget_path(root, getattr(a,'history_budget',None))
    budget = bo.read(budget_path)
    entries = budget['candidates']
    if (count < INITIAL_PANEL_SIZE or budget['trials'] != count or len(entries) != count
            or [summary(r) for r in results] != entries[:INITIAL_PANEL_SIZE]):
        raise ValueError('Historical BO budget does not match the frozen first 50 structures')
    inherited = manifest.get('historical_trials', INITIAL_PANEL_SIZE)
    prior_records = []
    if inherited != INITIAL_PANEL_SIZE or manifest.get('history_sha256') is not None:
        receipt_path = root/f'verified_history_{inherited:04d}.json'
        if (not INITIAL_PANEL_SIZE <= inherited <= count or bo.sha(receipt_path) != manifest['history_sha256']):
            raise ValueError('Frozen inherited BO history receipt changed')
        prior_records = bo.read(receipt_path)['records']
        if len(prior_records) != inherited or prior_records[:INITIAL_PANEL_SIZE] != evidence:
            raise ValueError('Inherited BO history does not match the initial calibration')
    seen = {tuple(r['structure_key']) for r in results}
    for i,row in enumerate(entries[INITIAL_PANEL_SIZE:],INITIAL_PANEL_SIZE):
        k = checked_key(row['structure_key'], plan['schema'], seen)
        path = Path(row['evaluation'])
        if i < inherited:
            prior = prior_records[i]
            if str(path) != prior['report'] or bo.sha(path) != prior['report_sha256']:
                raise ValueError('Inherited historical report identity changed')
            trial = path.parent.parent
        else:
            prior = None
            trial = root/f'trial_{i:04d}'
        if path.resolve() != (trial/'candidate/bo_evaluation.json').resolve():
            raise ValueError('Historical BO measurement is outside its exact committed trial')
        proposal_path, obs_path = trial/'proposal.json', trial/'observation.json'
        proposal = bo.read(proposal_path)
        if (tuple(proposal['structure_key']) != k or proposal.get('design_id',row['design_id']) != row['design_id']
                or proposal.get('trial_number',i+1) != i+1
                or (prior and (prior['proposal_sha256'] != bo.sha(proposal_path)
                              or prior['observation_sha256'] != bo.sha(obs_path)))):
            raise ValueError('Historical trial proposal identity changed')
        candidate_source, candidate_plan, design_id = verify_materialized(bo, trial, source, plan, k, grid)
        benchmark = candidate_benchmark(bo, a, candidate_source, actor)
        transition = trial.parent/'critic_warmup_transition.json'
        if transition.exists():
            policy = bo.read(transition)
            if policy['manifest_sha256'] != bo.sha(trial.parent/'manifest.json'):
                raise ValueError('Historical Critic warmup transition identity differs')
            if i+1 >= policy['first_zero_warmup_trial']:
                benchmark['critic_warmup_updates'] = 0
        report = verify_candidate(bo, path.parent, benchmark, conditions)
        design_ids = candidate_ids(k, grid, candidate_plan)
        if (report['candidate']['design_ids'] != design_ids or tuple(report['candidate']['structure_key']) != k
                or report['ppo_updates'] != a.updates or design_id != row['design_id']):
            raise ValueError('Historical measured candidate differs from its budget entry')
        if k not in grid and bo.read(path.parent/'native_asset_evidence.json') != native_usd_evidence(bo,path.parent,a.updates,design_ids):
            raise ValueError('Historical native USD evidence changed')
        result = dict(proposal,design_id=design_id, evaluation=str(path), **score_report(bo, report, scoring, conditions))
        if summary(result) != row or bo.read(obs_path) != result:
            raise ValueError('Historical score differs from the frozen BO observation')
        results.append(result)
        append_observations(observations, result)
        evidence.append(dict(design_id=row['design_id'], structure_key=list(k),
                             report=str(path), report_sha256=bo.sha(path),
                             observation_sha256=bo.sha(obs_path), proposal_sha256=bo.sha(proposal_path)))
        seen.add(k)
    if len({r['design_id'] for r in results}) != count:
        raise ValueError('Duplicate design identities in historical budget')
    return results, observations, dict(history=str(root), budget_sha256=bo.sha(budget_path),
        original_manifest_sha256=bo.sha(manifest_path), scoring_sha256=bo.sha(a.scoring), records=evidence)


def load_reweighted_history(bo, a, source, plan, actor, conditions, scoring, grid):
    """Validate the immutable history under its original scoring, then rescore its reports."""
    if getattr(a, 'history', None) is None:
        raise ValueError('--history-scoring requires --history')
    old_path = Path(a.history_scoring).resolve()
    old_scoring = bo.read(old_path)
    def without_weights(value):
        protocol = deepcopy(value)
        for metrics in protocol['metrics'].values():
            for metric in metrics.values():
                del metric['weight']
        return protocol
    if without_weights(old_scoring) != without_weights(scoring):
        raise ValueError('Historical reweighting may change only metric weights')
    # Both scoring receipts must independently match the same measured reference and panel.
    bo.read_search_benchmark(a.scoring, scoring, conditions)
    original_args = copy(a)
    original_args.scoring = old_path
    original_args.history_scoring = None
    historical, _, evidence = load_history(
        bo, original_args, source, plan, actor, conditions, old_scoring, grid)
    results, observations = [], []
    for result, record in zip(historical, evidence['records'], strict=True):
        path = Path(record['report'])
        if bo.sha(path) != record['report_sha256']:
            raise ValueError('Historical report changed during reweighting')
        updated = dict(result, **score_report(bo, bo.read(path), scoring, conditions))
        results.append(updated)
        append_observations(observations, updated)
    return results, observations, dict(evidence, source_scoring_sha256=bo.sha(old_path),
                                       scoring_sha256=bo.sha(a.scoring))


def materialize(bo, a, trial, donor_source, donor_plan, k, grid, prepare):
    if k in grid:
        return donor_source, donor_plan, grid[k]['design_ids']['stairs']
    return prepare(bo, a, trial/'assets', donor_source, donor_plan, k)


def candidate_ids(k, grid, native_plan):
    return grid[k]['design_ids'] if k in grid else {
        task: spec['design_ids'][0] for task, spec in native_plan['teachers'].items()}


def verify_materialized(bo, trial, donor_source, donor_plan, k, grid):
    """Verify accepted exact native assets without re-running a generator or worker."""
    if k in grid:
        return donor_source, donor_plan, grid[k]['design_ids']['stairs']
    from bo_continuous_assets import BANKS, singleton_config, _audit_common
    from amp_engine.amp_references import validate_library
    from contract import reference_context

    work = trial/'assets'
    identity = bo.read(work/'native_identity.json')
    source = work/'candidate_plan.json'
    plan = bo.load_plan(source)
    schema = donor_plan['schema']
    if (identity['donor_plan_sha256'] != bo.sha(donor_source) or identity['key'] != list(k)
            or identity['donor_banks'] != {t:donor_plan['teachers'][t]['bank_sha256'] for t in BANKS}
            or plan['schema'] != schema or plan['reference_structure_key'] != list(k)
            or plan['selected_structure_keys'] != [list(k)]):
        raise ValueError('Historical off-grid candidate does not share original donor identity')
    config = singleton_config(list(k),schema)
    if bo.read(work/'singleton_config.json') != config:
        raise ValueError('Historical singleton config changed')
    donor = {t:bo.read(donor_plan['teachers'][t]['bank']) for t in BANKS}
    paths = {t:Path(plan['teachers'][t]['bank']).resolve() for t in BANKS}
    for task,label in BANKS.items():
        stage = work/'native_banks'/label
        receipt = bo.read(stage/'completed.json')
        if (paths[task] != (stage/receipt['attempt']/'bank.json').resolve()
                or bo.sha(paths[task]) != receipt['evidence']['bank_sha256']
                or plan['teachers'][task]['design_ids'] != [receipt['evidence']['design_id']]):
            raise ValueError('Historical native singleton bank receipt changed')
    common = _audit_common(bo,paths,donor,config,schema,list(k))
    if bo.read(work/'bank_audit.json') != common:
        raise ValueError('Historical exact common morphology audit changed')
    if bo.read(plan['shared_bank'])['structures'] != [dict(key=list(k),design_ids=common['design_ids'])]:
        raise ValueError('Historical candidate common bank changed')
    context = bo.read(work/'actor_context.json')
    for task in BANKS:
        bank = bo.read(paths[task]); (row,) = bank['designs']
        if (context != dict(schema=schema['context_schema'],key=list(k),
                            normalization=schema['context_normalization'],values=reference_context(bank,row,schema,list(k)))):
            raise ValueError('Historical candidate actor context changed')
    ref = Path(plan['teachers']['run']['reference_library']).resolve()
    stage = work/'native_references'; receipt = bo.read(stage/'completed.json')
    if (ref != (stage/receipt['attempt']/'library.json').resolve()
            or not bo.sha(ref) == receipt['evidence']['library_sha256'] == plan['teachers']['run']['reference_library_sha256']
            or receipt['evidence']['urdf_sha256'] != common['actual_urdf_hashes']['run']):
        raise ValueError('Historical AMP reference identity changed')
    validate_library(bo.read(paths['run']),paths['run'],ref)
    return source,plan,common['design_ids']['stairs']

def native_usd_evidence(bo, candidate_root, updates, design_ids):
    """Verify the exact native USD used by the final committed PPO session."""
    tuning = candidate_root/'tuning'
    checkpoint = tuning/'checkpoints'/f'update_{updates:06d}.json'
    session_id = bo.read(checkpoint)['training_reward']['session_id']
    attempts = (tuning/'attempts').resolve()
    session = (attempts/session_id).resolve()
    if session.parent != attempts or not session.is_dir():
        raise ValueError('Invalid Native USD evidence training session')
    tasks = {}
    for task, design_id in design_ids.items():
        audit_path = session/task/'asset_cache_audit.json'
        entries = bo.read(audit_path)
        if len(entries) != 1 or entries[0]['design'] != design_id:
            raise ValueError(f'Native USD asset audit not bound to exact candidate: {task}')
        row = entries[0]
        cache = Path(row['cache']).resolve()
        usd = cache/('robot_with_backpack.usd' if task == 'backpack' else 'rpo.usd')
        asset_hash = cache/'.asset_hash'
        if (not asset_hash.is_file() or not (cache/'config.yaml').is_file() or not usd.is_file()
                or usd.stat().st_size <= 0 or not row['exact_hash']
                or asset_hash.read_text(encoding='utf8').strip() != row['exact_hash']):
            raise ValueError(f'Native USD cache does not match converter audit: {task}')
        tasks[task] = dict(design_id=design_id, converter_hash=row['exact_hash'], usd=str(usd),
                           audit_sha256=bo.sha(audit_path), reused=row['reused'])
    return dict(training_session=session_id, checkpoint_receipt_sha256=bo.sha(checkpoint), tasks=tasks)

def trial_arguments(args, trial_number, first_zero):
    trial = copy(args)
    if first_zero is not None and trial_number >= first_zero:
        trial.critic_warmup_updates = 0
    return trial


def measurement_sources(bo, coordinator_sha256=None):
    sources = {p.name:bo.sha(p) for p in (Path(bo.__file__), Path(__file__),
        HERE/'bo_continuous_assets.py', HERE/'bo_joint.py',
        bo.SHARED/'mixed_finetune.py', bo.SHARED/'bo_capture.py', bo.SHARED/'joint_evaluation.py')}
    if coordinator_sha256 is not None:
        sources[Path(__file__).name] = coordinator_sha256
    return sources


def sensitivity_extension_evidence(bo, work):
    """Identity proof for an already complete native 60-observation group."""
    work=Path(work).resolve()
    if (work.name!='search' or work.parent.name not in SENSITIVITY_EXTENSION_GROUPS
            or work.parent.parent.name!='groups'):
        raise ValueError('Extension is limited to the six existing sensitivity groups')
    if bo.sha(Path(bo.__file__))!=SENSITIVITY_EXTENSION_ENTRY_SHA256:
        raise ValueError('Extension requires the frozen 0ac88f0 runtime entrypoint')
    manifest_path=work/'manifest.json'; manifest=bo.read(manifest_path)
    budget_path=work/'budget_0060.json'; budget=bo.read(budget_path)
    protocol=manifest['original_protocol']; condition_hash=bo.digest(bo.read_conditions(bo.PHYSICS_CONDITIONS))
    scoring_path=work.parent/'scoring/scoring.json'; scoring=bo.read(scoring_path)
    if (manifest.get('kind')!='rpo_shared_continuous_bo_search_v2' or manifest.get('total_trials')!=60
            or manifest.get('historical_trials')!=50 or manifest.get('coordinator_sha256')!=SENSITIVITY_EXTENSION_COORDINATOR_SHA256
            or protocol.get('coordinator_sha256')!=SENSITIVITY_EXTENSION_ENTRY_SHA256
            or protocol.get('conditions_sha256')!=condition_hash or protocol.get('scoring_sha256')!=bo.sha(scoring_path)
            or scoring.get('conditions_sha256')!=condition_hash or protocol.get('updates')!=200 or protocol.get('seed')!=42
            or manifest.get('search_surrogate',{}).get('method')!='physical-matern'
            or manifest.get('first_zero_warmup_trial')!=51 or manifest.get('ankle_quota_disabled') is not True
            or any(k in manifest for k in ('ankle_quota','motor_caps','allowed_knees'))
            or budget.get('trials')!=60 or len(budget.get('candidates',[]))!=60):
        raise ValueError('Not the frozen completed 60-trial sensitivity protocol')
    cache=Path(manifest['measurement_cache']).resolve()
    if cache != (work.parent.parent.parent/'measurements_cache').resolve():
        raise ValueError('Extension must retain the original shared measurement cache')
    sources=measurement_sources(bo,SENSITIVITY_EXTENSION_COORDINATOR_SHA256)
    prior=[]
    for n in range(51,61):
        trial=work/f'trial_{n-1:04d}'; observation_path=trial/'observation.json'; proposal_path=trial/'proposal.json'
        observation=bo.read(observation_path); proposal=bo.read(proposal_path)
        pointer_path=trial/'measurement_cache.json'; pointer=bo.read(pointer_path)
        token=pointer['identity_sha256']; material=cache/token
        if (pointer['root']!=str(material) or material.resolve()!=material or not re.fullmatch('[0-9a-f]{64}', token)
                or observation['trial_number']!=n or any(observation.get(k)!=v for k,v in proposal.items())
                or summary(observation)!=budget['candidates'][n-1]):
            raise ValueError('Extension predecessor observation or cache binding changed')
        identity_path=material/'identity.json'; identity=bo.read(identity_path)
        report=material/'candidate/bo_evaluation.json'; done_path=material/'measurement_completed.json'; done=bo.read(done_path)
        if (bo.digest(identity)!=token or identity.get('sources')!=sources
                or identity.get('structure_key')!=observation['structure_key']
                or identity.get('conditions_sha256')!=condition_hash or identity.get('initial_actor_sha256')!=protocol['initial_actor_sha256']
                or identity.get('donor_plan_sha256')!=protocol['source_plan_sha256'] or identity.get('updates')!=200
                or identity.get('training_seed')!=20261104 or identity.get('algorithm')!=bo.CURRENT_PPO_ALGORITHM
                or identity.get('native_settings')!=bo.candidate_settings(bo.CURRENT_PPO_ALGORITHM,0)
                or observation['evaluation']!=str(report) or done['report_sha256']!=bo.sha(report)
                or done['actor_sha256']!=bo.read(report)['student_sha256']):
            raise ValueError('Extension predecessor cache physical identity changed')
        prior.append(dict(trial=n,proposal_sha256=bo.sha(proposal_path),observation_sha256=bo.sha(observation_path),
                          cache_pointer_sha256=bo.sha(pointer_path),cache_identity_sha256=token,
                          completed_sha256=bo.sha(done_path),report_sha256=done['report_sha256']))
    cutoff_path=work/'critic_warmup_transition.json'; cutoff=bo.read(cutoff_path)
    if (cutoff.get('first_zero_warmup_trial')!=51 or cutoff.get('manifest_sha256')!=bo.sha(manifest_path)
            or cutoff.get('entry_sha256')!=SENSITIVITY_EXTENSION_ENTRY_SHA256
            or cutoff.get('coordinator_sha256')!=SENSITIVITY_EXTENSION_COORDINATOR_SHA256):
        raise ValueError('Extension predecessor Critic warmup receipt changed')
    return dict(kind='authorized_sensitivity_budget_extension_v1',group=work.parent.name,previous_budget=60,new_budget=70,
                manifest_sha256=bo.sha(manifest_path),budget_sha256=bo.sha(budget_path),
                scoring_sha256=bo.sha(scoring_path),warmup_transition_sha256=bo.sha(cutoff_path),
                predecessor_sources=sources,extension_coordinator_sha256=bo.sha(Path(__file__)),prior=prior)


def checked_sensitivity_extension(bo, work, total, existing_manifest):
    receipt=Path(work)/SENSITIVITY_EXTENSION_RECEIPT
    if total!=70 or existing_manifest is None or not receipt.is_file():
        raise ValueError('60-to-70 sensitivity extension needs an explicit authorization receipt')
    proof=sensitivity_extension_evidence(bo,work)
    if bo.read(receipt)!=proof:
        raise ValueError('Sensitivity budget extension authorization or predecessor evidence changed')
    return proof


def authorize_sensitivity_extension(bo, work):
    work=Path(work).resolve();receipt=work/SENSITIVITY_EXTENSION_RECEIPT
    proof=sensitivity_extension_evidence(bo,work)
    if not receipt.exists() and any((work/f'trial_{i:04d}').exists() for i in range(60,70)):
        raise ValueError('Untracked extension artifacts exist before authorization')
    bo.freeze(receipt,proof)
    return proof


def sensitivity_prefix_budget(bo, results, conditions):
    complete=[r for r in results if r['mean_objective'] is not None
              and r['complete_objectives']==len(bo.required_panel_pairs(conditions))]
    return dict(trials=len(results),best_observed=min(complete,key=lambda r:r['mean_objective']) if complete else None,
                candidates=[summary(r) for r in results])


def cutoff_for_search(bo, work, manifest, start, total, requested, *, extension=None):
    """Freeze a change only at the first uncommitted, unstarted candidate."""
    receipt = work/'critic_warmup_transition.json'
    if not receipt.exists() and requested is None:
        return None
    saved = bo.read(receipt) if receipt.exists() else None
    first = saved['first_zero_warmup_trial'] if requested is None else requested
    if type(first) is not int or not start < first <= total:
        raise ValueError('Critic warmup transition is outside the new trial budget')
    frozen = bo.read(manifest)
    prefix = []
    for number in range(start+1, first):
        trial = work/f'trial_{number-1:04d}'
        prefix.append(dict(trial=number, observation_sha256=bo.sha(trial/'observation.json')))
    if saved is None:
        for number in range(first, total+1):
            trial = work/f'trial_{number-1:04d}'
            if (trial/'candidate').exists() or (trial/'observation.json').exists():
                raise ValueError('Cannot change the Critic warmup of a started candidate')
    # The new initial panel already uses zero warmup. Historical panels used ten.
    algorithm = frozen.get('original_protocol', {}).get('ppo_algorithm')
    previous = (bo.candidate_settings(algorithm) or {}).get('critic_warmup_updates', 10)
    proof = dict(first_zero_warmup_trial=first, previous_warmup=previous, new_warmup=0,
                 manifest_sha256=bo.sha(manifest), prefix=prefix,
                 coordinator_sha256=bo.sha(Path(__file__)), entry_sha256=bo.sha(Path(bo.__file__)))
    if saved and frozen.get('search_surrogate', {}).get('method', 'legacy') in ('legacy', 'physical-matern'):
        coordinator = saved.get('coordinator_sha256')
        sources = bo.PHYSICAL_RELEASE_SOURCES
        if 'search_surrogate' not in frozen:
            sources = {**sources, **PRE_PHYSICAL_SOURCES}
        if coordinator in sources and saved.get('entry_sha256') == sources[coordinator]:
            proof.update(coordinator_sha256=coordinator, entry_sha256=sources[coordinator])
    if extension is not None:
        if saved is None:
            raise ValueError('Missing predecessor warmup receipt')
        proof.update(coordinator_sha256=SENSITIVITY_EXTENSION_COORDINATOR_SHA256,
                     entry_sha256=SENSITIVITY_EXTENSION_ENTRY_SHA256)
    bo.freeze(receipt, proof)
    return first


def shared_measurement_trial(bo, cache, group_trial, key, donor_source, actor, conditions, updates, *, extension=None):
    # Task weights are deliberately absent: they never affect the trajectory.
    identity = dict(kind='heading_exact_measurement_v1', structure_key=list(key),
                    donor_plan_sha256=bo.sha(donor_source), initial_actor_sha256=bo.sha(actor),
                    conditions_sha256=bo.digest(conditions), updates=updates, training_seed=20261104,
                    algorithm=bo.CURRENT_PPO_ALGORITHM, native_settings=bo.candidate_settings(bo.CURRENT_PPO_ALGORITHM, 0),
                    sources=measurement_sources(bo,SENSITIVITY_EXTENSION_COORDINATOR_SHA256 if extension is not None else None))
    token = bo.digest(identity)
    path = cache/token
    path.mkdir(parents=True, exist_ok=True)
    bo.freeze(path/'identity.json', identity)
    bo.freeze(group_trial/'measurement_cache.json', dict(identity_sha256=token, root=str(path)))
    return path


def search(bo, a, work, donor_source, donor_plan, actor, conditions, *, prepare=None):
    """Run continuous BO; imported and already completed evidence stays read-only."""
    if prepare is None:
        from bo_continuous_assets import prepare_candidate as prepare
    work = Path(work).resolve()
    a.search_root = work
    manifest_path = work/'manifest.json'
    existing_manifest = bo.read(manifest_path) if manifest_path.is_file() else None
    surrogate = resolve_surrogate(getattr(a, 'surrogate', None), existing_manifest)
    if existing_manifest is not None and existing_manifest.get('kind') != 'rpo_shared_continuous_bo_search_v2':
        raise ValueError('The existing output belongs to a different BO protocol; choose a new output and --history')
    if (work/'USER_PAUSED').exists() and not a.resume_paused:
        raise RuntimeError('USER_PAUSED; pass --resume-paused to continue this run')
    if getattr(a,'history',None) is not None:
        check_separation(a.history,work)
    if a.trials < INITIAL_PANEL_SIZE or a.updates != bo.DEFAULT_BO_UPDATES:
        raise ValueError('BO requires >=50 total structures with the current 200-update PPO protocol')
    scoring = bo.read(a.scoring)
    scoring_protocol(bo, scoring, conditions)
    cache = getattr(a, 'measurement_cache', None)
    extension = None
    if cache is not None:
        cache = Path(cache).resolve()
        if a.trials==70:
            extension=checked_sensitivity_extension(bo,work,a.trials,existing_manifest)
        if (bo.official_conditions_path(bo.digest(conditions)) not in bo.OFFICIAL_200HZ_CONDITIONS
                or surrogate != 'physical-matern'
                or (a.trials != 60 and extension is None) or getattr(a,'history',None) is not None
                or not getattr(a,'no_ankle_quota',False) or cache.is_relative_to(work)
                or work.is_relative_to(cache)):
            raise ValueError('Shared measurements require independent fresh official 200 Hz 60-trial sensitivity groups')
    requested = getattr(a, 'no_critic_warmup_from', None)
    if (getattr(a, 'ppo_algorithm', None) == bo.CURRENT_PPO_ALGORITHM
            and requested not in (None, INITIAL_PANEL_SIZE + 1)):
        raise ValueError('Fixed-terrain PPO has zero Critic warmup for the entire panel and search')
    if surrogate in EXACT_PRICE_METHODS:
        if requested not in (None, INITIAL_PANEL_SIZE+1) or (existing_manifest is not None
                and existing_manifest.get('first_zero_warmup_trial') != INITIAL_PANEL_SIZE+1):
            raise ValueError('Exact-price BO requires zero Critic warmup from trial 51')
        requested = INITIAL_PANEL_SIZE+1
    grid = grid_lookup(bo, donor_plan)
    schema = donor_plan['schema']
    price_identity = None
    if surrogate in EXACT_PRICE_METHODS:
        if scoring['method'] != bo.ORIGINAL_RPO_FOUR_METRIC_METHOD:
            raise ValueError('Exact-price BO requires current four-metric scoring')
        price_identity = exact_price_identity(bo, schema, scoring, surrogate)
        if existing_manifest is not None and existing_manifest.get('search_surrogate') != price_identity:
            raise ValueError('Frozen exact-price surrogate descriptor or implementation differs')
    if schema['ranges_m'] != {'thigh':[.2,.4], 'calf':[.25,.45]}:
        raise ValueError('Original morphology search schema changed')
    allowed_ankles = allowed_choices(schema,getattr(a,'allowed_ankles',None))
    knee_filter = getattr(a,'allowed_knees',None)
    allowed_knees = allowed_knee_choices(schema,knee_filter)
    history_loader = (load_reweighted_history if getattr(a, 'history_scoring', None)
                      is not None else load_history)
    results, observations, evidence = history_loader(
        bo, a, donor_source, donor_plan, actor, conditions, scoring, grid)
    start = len(results)
    if price_identity is not None and start != INITIAL_PANEL_SIZE:
        raise ValueError('Exact-price BO starts at trial 51 from the frozen initial 50 measurements')
    if a.trials < start:
        raise ValueError('Total BO trial budget cannot be below imported completed history count')
    legacy_no_quota = (existing_manifest is not None
                       and existing_manifest.get('coordinator_sha256') in PRE_QUOTA_COORDINATOR_SHA256
                       and 'ankle_quota' not in existing_manifest)
    caps = motor_caps_policy(schema,getattr(a,'knee_motor_cap',None),getattr(a,'ankle_motor_cap',None),start,a.trials)
    if caps and (getattr(a,'history',None) is not None or knee_filter is not None or getattr(a,'allowed_ankles',None) is not None):
        raise ValueError('Explicit motor caps require the full fresh motor pool')
    quota = None if caps or legacy_no_quota or getattr(a, 'no_ankle_quota', False) else ankle_quota_policy(start, a.trials, allowed_ankles,
                                     imported=getattr(a,'history',None) is not None)
    recorded_history = work/f'verified_history_{start:04d}.json'
    # An incompatible resume must not create even a new history receipt in an
    # existing run. If the coordinator was interrupted just before publishing
    # its first manifest, an identical standalone history receipt is reusable.
    if existing_manifest is not None:
        if (existing_manifest.get('historical_trials') != start
                or not recorded_history.is_file()
                or existing_manifest.get('history_sha256') != bo.sha(recorded_history)
                or bo.read(recorded_history) != evidence):
            raise ValueError('Frozen BO history does not match the existing output')
    else:
        if any(p != recorded_history and p.name != 'USER_PAUSED' for p in work.iterdir()):
            raise ValueError('The existing output contains untracked artifacts; use a separate BO output')
        bo.freeze(recorded_history,evidence)
    manifest = dict(kind='rpo_shared_continuous_bo_search_v2',
                    history_sha256=bo.sha(recorded_history), historical_trials=start,
                    total_trials=a.trials, original_protocol=history_identity(
                        bo, a, donor_source, actor, conditions),
                    search_schema={field:schema[field] for field in ('ranges_m','knees','ankles')},
                    allowed_ankles=allowed_ankles,
                    acquisition='sobol_local_refined_global_incumbent_constrained_EI',
                    coordinator_sha256=bo.sha(Path(__file__)),
                    asset_builder_sha256=bo.sha(HERE/'bo_continuous_assets.py'))
    if cache is not None:
        manifest['measurement_cache'] = str(cache)
    if price_identity is not None:
        manifest['search_surrogate'] = price_identity
    elif existing_manifest and existing_manifest.get('coordinator_sha256') in PRE_PHYSICAL_SOURCES:
        manifest['coordinator_sha256'] = existing_manifest['coordinator_sha256']
    if existing_manifest and surrogate in ('legacy', 'physical-matern'):
        coordinator = existing_manifest.get('coordinator_sha256')
        if (coordinator in bo.PHYSICAL_RELEASE_SOURCES and bo.PHYSICAL_RELEASE_SOURCES[coordinator]
                == existing_manifest.get('original_protocol', {}).get('coordinator_sha256')):
            manifest['coordinator_sha256'] = coordinator
            manifest['original_protocol']['coordinator_sha256'] = bo.PHYSICAL_RELEASE_SOURCES[coordinator]
    if knee_filter is not None:
        manifest['allowed_knees'] = allowed_knees
    if caps:
        manifest['motor_caps'] = caps
    if getattr(a, 'no_ankle_quota', False):
        manifest['ankle_quota_disabled'] = True
    amendment = None
    frozen_quota = quota
    cap_upgrade = (quota is not None and existing_manifest is not None
                   and existing_manifest.get('coordinator_sha256') in PRE_CAP15_COORDINATOR_SHA256
                   and existing_manifest.get('ankle_quota') == dict(quota, maximum_per_ankle=20))
    if cap_upgrade:
        frozen_quota = existing_manifest['ankle_quota']
        manifest['coordinator_sha256'] = existing_manifest['coordinator_sha256']
    if quota is not None:
        manifest['ankle_quota'] = frozen_quota
    if legacy_no_quota:
        # Accept only the exact old coordinator with every other manifest field
        # unchanged; never silently introduce quotas into a pre-quota run.
        manifest['coordinator_sha256'] = existing_manifest['coordinator_sha256']
    pool_amendment = None
    if existing_manifest is not None and (work/'motor_pool_amendment.json').is_file():
        pool_amendment = motor_pool_amendment(bo, work, existing_manifest, schema)
        if existing_manifest.get('coordinator_sha256') in PRE_POOL_EXPANSION_SHA256:
            manifest['coordinator_sha256'] = existing_manifest['coordinator_sha256']
    # This predecessor differs by the prospective warmup option; validate every
    # other frozen field, including quotas, calibration, actor, and acquisition.
    if (existing_manifest is not None
            and existing_manifest.get('coordinator_sha256') == '09c59e3e56898c1a5a73065757d55e2d1dd295055ad592eef781e3353ff9e1a2'
            and existing_manifest['original_protocol']['coordinator_sha256'] == '716b3c3ee6350b6bca50ddb869bef4c4a8fdf6fc990509c30af786754b75fb4c'):
        manifest['coordinator_sha256'] = existing_manifest['coordinator_sha256']
        manifest['original_protocol']['coordinator_sha256'] = existing_manifest['original_protocol']['coordinator_sha256']
    if price_identity is not None:
        manifest['first_zero_warmup_trial'] = INITIAL_PANEL_SIZE+1
    elif existing_manifest is None and hasattr(a, 'no_critic_warmup_from') and start < a.trials:
        manifest['first_zero_warmup_trial'] = start+1 if requested is None else requested
    elif existing_manifest and 'first_zero_warmup_trial' in existing_manifest:
        manifest['first_zero_warmup_trial'] = existing_manifest['first_zero_warmup_trial']
    if 'first_zero_warmup_trial' in manifest:
        if requested is not None and requested != manifest['first_zero_warmup_trial']:
            raise ValueError('Frozen Critic warmup boundary changed')
        requested = manifest['first_zero_warmup_trial']
    if extension is not None:
        # Preserve the original manifest and prove only the authorized budget differs.
        manifest.update(total_trials=60,coordinator_sha256=SENSITIVITY_EXTENSION_COORDINATOR_SHA256)
        if manifest!=existing_manifest:
            raise ValueError('Sensitivity extension differs from the exact frozen predecessor protocol')
    bo.freeze(manifest_path, manifest)
    first_zero = cutoff_for_search(bo, work, manifest_path, start, a.trials, requested, extension=extension) if start < a.trials else None
    if first_zero is not None:
        print('BO_ZERO_CRITIC_WARMUP_FROM', first_zero, flush=True)
    if pool_amendment is not None:
        print('BO_MOTOR_POOL_EXPANDED_AFTER', start+pool_amendment['effective_after_proposals'], flush=True)
    if cap_upgrade:
        amendment = quota_amendment(bo,work,start,a.trials,frozen_quota,quota,allowed_ankles)
        print('BO_ANKLE_CAP_AMENDED',amendment['effective_after_proposals'],15,flush=True)
    if quota is not None:
        verify_quota_prefix(bo,work,start,a.trials,frozen_quota,allowed_ankles,amendment)
    bo.resume_pause(work, a.resume_paused)
    counts = dict.fromkeys(allowed_ankles,0)
    cap_counts = {axis:dict.fromkeys(caps[axis],0) for axis in ('knees','ankles')} if caps else None
    seen = {tuple(r['structure_key']) for r in results}
    print('BO_CONTINUOUS_HISTORY_VERIFIED', start, '/', start, flush=True)

    for i in range(start, a.trials):
        if extension is not None and i==60:
            if sensitivity_prefix_budget(bo,results,conditions)!=bo.read(work/'budget_0060.json'):
                raise ValueError('Reverified first 60 observations differ from the committed budget')
            print('BO_SENSITIVITY_PREFIX_VERIFIED',60,flush=True)
        trial = work/f'trial_{i:04d}'
        trial.mkdir(exist_ok=True)
        request, observation = trial/'proposal.json', trial/'observation.json'
        gate = quota_gate(effective_quota(frozen_quota,amendment,i-start),allowed_ankles,counts,i-start) if quota is not None else None
        eligible = gate['eligible_ankles'] if gate is not None else allowed_ankles
        eligible_knees = allowed_knees
        caps_gate = motor_caps_gate(caps,allowed_knees,allowed_ankles,cap_counts) if caps else None
        if caps_gate:
            eligible = caps_gate['eligible_ankles']
            eligible_knees = caps_gate['eligible_knees']
        pool_expanded = pool_amendment is not None and i-start >= pool_amendment['effective_after_proposals']
        if pool_expanded:
            eligible = pool_amendment['allowed_ankles']
            eligible_knees = pool_amendment['allowed_knees']
        existing_request = request.is_file()
        if existing_request:
            proposal = bo.read(request)
            k = checked_key(proposal['structure_key'], schema, seen)
        else:
            if any(trial.iterdir()):
                raise ValueError('Unexpected uncommitted candidate without a frozen proposal')
            options = {}
            if knee_filter is not None or pool_expanded or caps_gate:
                options['allowed_knees'] = eligible_knees
            if price_identity is not None:
                options.update(price_scoring=scoring, surrogate=surrogate)
            k, audit = propose(schema, observations, seen, a.seed, allowed_ankles=eligible, **options)
            proposal = dict(kind='continuous_bo_proposal_v1', trial_number=i+1,
                            structure_key=list(k), acquisition=audit,
                            existing_grid_design_id=grid[k]['design_ids']['stairs'] if k in grid else None)
            if gate is not None:
                proposal['ankle_quota'] = gate
            if caps_gate:
                proposal['motor_caps'] = caps_gate
            if price_identity is not None:
                proposal['search_surrogate_sha256'] = bo.digest(price_identity)
        if price_identity is not None and (proposal.get('search_surrogate_sha256') != bo.digest(price_identity)
                or proposal.get('acquisition', {}).get('surrogate') != surrogate):
            raise ValueError('Frozen proposal surrogate identity differs')
        if (k[2] not in eligible_knees or k[3] not in eligible or proposal['kind'] != 'continuous_bo_proposal_v1'
                or proposal['trial_number'] != i+1
                or proposal['existing_grid_design_id'] != (grid[k]['design_ids']['stairs'] if k in grid else None)):
            raise ValueError('Frozen continuous proposal identity or ankle quota eligibility changed')
        if (knee_filter is not None or pool_expanded) and proposal.get('acquisition',{}).get('allowed_knees') != eligible_knees:
            raise ValueError('Frozen continuous proposal knee eligibility changed')
        if pool_expanded and proposal.get('acquisition',{}).get('allowed_ankles') != eligible:
            raise ValueError('Expanded motor pool proposal ankle eligibility changed')
        if gate is not None and (proposal.get('ankle_quota') != gate
                or proposal.get('acquisition',{}).get('allowed_ankles') != eligible):
            raise ValueError('Frozen continuous proposal ankle quota state changed')
        if caps_gate and (proposal.get('motor_caps') != caps_gate or proposal.get('acquisition',{}).get('allowed_knees') != eligible_knees or proposal.get('acquisition',{}).get('allowed_ankles') != eligible):
            raise ValueError('Frozen continuous proposal motor cap state changed')
        if not existing_request:
            bo.freeze(request, proposal)
        if (work/'USER_PAUSED').exists():
            raise KeyboardInterrupt
        material_trial = (shared_measurement_trial(bo,cache,trial,k,donor_source,actor,conditions,a.updates,extension=extension)
                          if cache is not None else trial)
        target = material_trial/'candidate'
        cached = cache is not None and (material_trial/'measurement_completed.json').is_file()
        if cached:
            receipt = bo.read(material_trial/'measurement_completed.json')
            if receipt['report_sha256'] != bo.sha(target/'bo_evaluation.json'):
                raise ValueError('Shared measurement changed')
            print('BO_SHARED_MEASUREMENT_REUSED',i+1,material_trial.name,flush=True)
        print('BO_TRIAL', i+1, '/', a.trials, list(k), flush=True)
        if observation.is_file() or cached:
            source, native_plan, design_id = verify_materialized(bo,material_trial,donor_source,donor_plan,k,grid)
        else:
            source, native_plan, design_id = materialize(bo, a, material_trial, donor_source, donor_plan, k, grid, prepare)
        if native_plan['schema'] != schema or bo.load_plan(source) != native_plan:
            raise ValueError('Candidate preparation changed the original policy encoding')
        trial_args = trial_arguments(a, i+1, first_zero)
        benchmark = candidate_benchmark(bo, trial_args, source, actor)
        if observation.is_file() or cached:
            report = verify_candidate(bo, target, benchmark, conditions)
        else:
            report = bo.evaluate(trial_args, target, source, native_plan, actor, design_id, conditions)
        design_ids = candidate_ids(k, grid, native_plan)
        if (tuple(report['candidate']['structure_key']) != k or report['candidate']['design_ids'] != design_ids
                or design_id != design_ids['stairs'] or report['ppo_updates'] != a.updates):
            raise ValueError('Measured candidate differs from the frozen exact proposal')
        if k not in grid:
            assets = target/'native_asset_evidence.json'
            checked = native_usd_evidence(bo,target,a.updates,design_ids)
            if observation.is_file() or cached:
                if bo.read(assets) != checked:
                    raise ValueError('Committed native USD evidence changed')
            else:
                bo.freeze(assets,checked)
        if cache is not None:
            tuning = bo.read(target/'tuning/manifest.json')
            if tuning['seed'] != 20261104:
                raise ValueError('Shared measurement training seed differs')
            bo.freeze(material_trial/'measurement_completed.json',dict(report_sha256=bo.sha(target/'bo_evaluation.json'),
                    actor_sha256=report['student_sha256']))
        result = dict(proposal, design_id=design_id, evaluation=str(target/'bo_evaluation.json'),
                      **score_report(bo, report, scoring, conditions))
        bo.freeze(observation, result)
        results.append(result)
        append_observations(observations, result)
        seen.add(k)
        if quota is not None:
            counts[k[3]]+=1
        if caps:
            for axis,motor in (('knees',k[2]),('ankles',k[3])):
                if motor in cap_counts[axis]:
                    cap_counts[axis][motor]+=1
    complete = [r for r in results if r['mean_objective'] is not None
                and r['complete_objectives'] == len(bo.required_panel_pairs(conditions))]
    best = min(complete, key=lambda r:r['mean_objective']) if complete else None
    output = work/f'budget_{a.trials:04d}.json'
    budget = dict(trials=len(results), best_observed=best, candidates=[summary(r) for r in results])
    if quota is not None:
        if (sum(counts.values()) != quota['new_trials'] or any(
                not quota['minimum_per_ankle'] <= n <= quota['maximum_per_ankle'] for n in counts.values())):
            raise ValueError('Completed BO ankle quota not satisfied')
        budget['ankle_quota'] = dict(policy=quota, completed_counts=counts)
        if amendment is not None:
            budget['ankle_quota']['amendment'] = amendment
    if caps:
        if any(n>caps[axis][motor] for axis in cap_counts for motor,n in cap_counts[axis].items()):
            raise ValueError('Completed BO motor caps exceeded')
        budget['motor_caps'] = dict(policy=caps,completed_counts=cap_counts)
    bo.freeze(output,budget)
    print('BO_CONTINUOUS_COMPLETE', output, flush=True)
