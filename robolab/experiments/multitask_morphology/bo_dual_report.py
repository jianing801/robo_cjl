"""汇总 6144 环境的原机复验或完整 BO 预算，只读取已经发布的测量。

原机和 BO 都使用训练种子 20261104 第 200 代的实测分母。任务失败时
保留该次观测和成功任务的单项代价，综合代价和排名留空。
"""
import argparse
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, stdev

import bo
import bo_compare_searches as compare
from bo_continuous import score_report
from prefix_reference import BASELINE_SEED, MILESTONES, official_milestone, price_normalization, price_scoring


SEEDS = (BASELINE_SEED, 20261109, 20261110, 20261111)
REWARDS = ('mean_reward', *(task + '_mean_reward' for task in bo.TASKS))
COSTS = (*(task + '_cost' for task in bo.TASKS), 'combined_cost')
COLORS = ('#365B79', '#328374', '#B57542', '#80678F')
RAW = ('absolute_mechanical_cot', 'forward_rmse_mps', 'roll_pitch_rms_rad_s',
       'knee_ankle_max_rated_ratio', 'absolute_mechanical_work_j')


def require(value, message):
    if not value:
        raise ValueError(str(message))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reference(root):
    ref = root/f'original_{BASELINE_SEED}'/'eval_200'
    report = bo.checked_report(ref/'bo_evaluation.json')
    identity = bo.read(ref/'reference_identity.json')
    conditions = bo.read_conditions(bo.PHYSICS_CONDITIONS)
    require(report['training_seed'] == identity['training_seed'] == BASELINE_SEED
            and report['ppo_updates'] == identity['updates'] == 200
            and report['conditions'] == conditions and report['ppo_algorithm'] == bo.CURRENT_PPO_ALGORITHM,
            'Expected the formal original seed at update 200')
    benchmark = dict(updates=200, initial_actor_sha256=identity['initial_actor_sha256'],
                     ppo_algorithm=bo.CURRENT_PPO_ALGORITHM, native_ppo_settings=bo.CURRENT_PPO_SETTINGS)
    actual = price_normalization(bo, ref, report, conditions, benchmark)
    require(actual == bo.read(ref/'normalization.json'), 'Original normalization differs from measured metrics')
    source = dict(root=str(ref), report_sha256=actual['report_sha256'],
                  normalization_sha256=bo.sha(ref/'normalization.json'))
    return price_scoring(bo, report, conditions, source, benchmark)


def measurement(report, scoring):
    """Independently check the three task ratios, including successful tasks in a failed run."""
    result = score_report(bo, report, scoring, report['conditions'])
    pair, = report['pairs']
    key = report['candidate']['structure_key']
    price = bo.motor_total_price(key, scoring['motor_prices_cny'])
    row = dict(design_id=report['candidate']['design_ids']['stairs'], thigh_m=key[0], calf_m=key[1],
               knee_motor=key[2], ankle_motor=key[3], evaluation_seed=pair['seed'],
               feasible=pair['feasible'], combined_cost=result['mean_objective'], motor_total_price_cny=price)
    for task in bo.TASKS:
        trial = pair['tasks'][task]
        observed = trial.get('observed') or {}
        raw = {name: observed.get(name) for name in RAW}
        cost = None
        if trial['status'] == 'success':
            values = dict(raw, cot=raw['absolute_mechanical_cot'], motor_total_price_cny=price)
            cost = sum(spec['weight'] * values[name] / spec['baseline']
                       for name, spec in scoring['metrics'][task].items())
            if pair['feasible']:
                expected = result['observations'][0]['task_objectives'][task]
                require(isclose(cost, expected, rel_tol=0, abs_tol=1e-12), 'Task cost mismatch')
        row[task + '_cost'] = cost
        row[task + '_status'] = trial['status']
        row[task + '_reason'] = trial.get('reason')
        row[task + '_forward_m'] = trial.get('forward_m')
        row.update({task + '_' + name: value for name, value in raw.items()})
    if pair['feasible']:
        value = sum(scoring['task_weights'][t] * row[t + '_cost'] for t in bo.TASKS)
        require(isclose(value, row['combined_cost'], rel_tol=0, abs_tol=1e-12), 'Joint cost mismatch')
    return row, result


def reward_rows(path, seed):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        raw = list(csv.DictReader(stream))
    require([int(r['update']) for r in raw] == list(range(1, 1001)), f'Incomplete reward history for {seed}')
    previous = None
    for r in raw:
        session = r['session_id']
        require(session and all(r[name] == '' or isfinite(float(r[name])) for name in REWARDS),
                f'Invalid reward record for {seed} update {r["update"]}')
        yield dict(training_seed=seed, restart=previous is not None and previous != session, **r)
        previous = session


def statistics(rows):
    for update in MILESTONES:
        selected = [r for r in rows if r['updates'] == update]
        for name in COSTS:
            xs = [r[name] for r in selected if r[name] is not None]
            yield dict(updates=update, metric=name, total=len(selected), n=len(xs),
                       failed=len(selected)-len(xs), mean=fmean(xs) if xs else None,
                       sample_sd=stdev(xs) if len(xs) > 1 else None)


def original(root, out):
    scoring = reference(root)
    measurements, traces, hashes = [], {}, {}
    for seed in SEEDS:
        folder = root/f'original_{seed}'
        rewards = folder/'tuning/mean_reward.csv'
        traces[seed] = list(reward_rows(rewards, seed))
        hashes[str(seed)] = bo.sha(rewards)
        for update in MILESTONES:
            stage = folder/f'eval_{update}'
            path = stage/'bo_evaluation.json'
            report = bo.checked_report(path)
            require(report['training_seed'] == seed and report['ppo_updates'] == update
                    and tuple(report['candidate']['structure_key']) == bo.RPO_REFERENCE_KEY, path)
            row, result = measurement(report, scoring)
            digest = bo.sha(path)
            if not official_milestone(seed, update):
                comparison = bo.read(stage/'comparison.json')
                require(comparison['training_seed'] == seed and comparison['updates'] == update
                        and comparison['report_sha256'] == digest and comparison['performance'] == result
                        and all(comparison['reference'][k] == scoring['original_rpo_reference'][k]
                                for k in ('report_sha256', 'normalization_sha256')),
                        f'Control comparison differs for {seed} update {update}')
            measurements.append(dict(training_seed=seed, updates=update, **row, report_sha256=digest))
    stats = list(statistics(measurements))
    write_csv(out/'costs.csv', measurements)
    write_csv(out/'statistics.csv', stats)
    write_csv(out/'mean_reward.csv', [row for rows in traces.values() for row in rows])
    plot_original(out, traces, measurements, stats)
    return dict(reference=scoring['original_rpo_reference'], statistics=stats, reward_sha256=hashes,
                restarts={str(s): [int(r['update']) for r in rows if r['restart']] for s, rows in traces.items()})


def search(root, out):
    folder = root/'search'
    scoring, score_hash, initial = compare.read_scoring(root/'scoring/scoring.json')
    baseline = reference(root)
    require(all(scoring[k] == baseline[k] for k in ('conditions_sha256', 'metrics', 'task_weights', 'motor_prices_cny'))
            and scoring['measurement_panel'] == bo.measurement_panel_source(root/'panel')
            and scoring['benchmark']['initial_actor_sha256'] == baseline['benchmark']['initial_actor_sha256']
            and scoring['original_rpo_reference']['report_sha256'] == baseline['original_rpo_reference']['report_sha256'],
            'Scoring differs from the official panel or original')
    run = compare.read_run(folder, scoring, score_hash, initial)
    require(run['complete'] and run['completed_new'] == 50, 'Expected the complete 50 + 50 search')
    path = folder/'budget_0100.json'
    budget = bo.read(path)
    rows, best = [], None
    for number, frozen in enumerate(budget['candidates'], 1):
        if number <= 50:
            evidence = scoring['benchmark']['reports'][number-1]
            target = root/'panel'/f'design_{number:02d}/bo_evaluation.json'
            report = bo.initial_report(target, evidence, scoring['benchmark'])
            require(tuple(report['candidate']['structure_key']) == bo.calibration_keys()[number-1], target)
        else:
            target = folder/f'trial_{number-1:04d}/candidate/bo_evaluation.json'
            report = bo.checked_report(target)
        row, result = measurement(report, scoring)
        require(report['ppo_updates'] == 200 and report['candidate']['structure_key'] == frozen['structure_key']
                and row['design_id'] == frozen['design_id'] and row['combined_cost'] == compare.checked_cost(frozen)
                and (number > 50 or all(initial[number-1][k] == v for k, v in result.items())),
                f'Budget and raw measurements disagree at trial {number}')
        cost = row['combined_cost']
        if cost is not None and (best is None or cost < best):
            best = cost
        rows.append(dict(rank=None, trial=number, phase='panel' if number <= 50 else 'search',
                         **row, best_so_far=best, report_sha256=bo.sha(target)))
    successful = sorted((r for r in rows if r['feasible']), key=lambda r: r['combined_cost'])
    for rank, row in enumerate(successful, 1):
        row['rank'] = rank
    failed = [r for r in rows if not r['feasible']]
    winner = successful[0] if successful else None
    require((winner is None and budget['best_observed'] is None) or
            (winner and winner['design_id'] == budget['best_observed']['design_id']
             and winner['combined_cost'] == budget['best_observed']['mean_objective']), 'Budget winner changed')
    write_csv(out/'ranking.csv', successful + failed)
    plot_search(out, rows)
    return dict(scoring_sha256=score_hash, budget_sha256=bo.sha(path), trials=len(rows),
                failed_trials=[r['trial'] for r in failed], best_panel_cost=rows[49]['best_so_far'], best=winner)

def plotting():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import font_manager, pyplot as plt
    names = {f.name for f in font_manager.fontManager.ttflist}
    font = next((name for name in ('Microsoft YaHei', 'Noto Sans CJK SC', 'Source Han Sans SC',
                                  'WenQuanYi Zen Hei', 'SimHei', 'PingFang SC') if name in names), None)
    style = {'font.family': font or 'DejaVu Sans', 'font.size': 10, 'axes.labelsize': 11,
             'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#65727C',
             'axes.unicode_minus': False, 'axes.titlelocation': 'left',
             'xtick.direction': 'in', 'ytick.direction': 'in', 'legend.frameon': False,
             'axes.facecolor': 'white', 'figure.facecolor': 'white'}
    return plt, style, lambda zh, en: zh if font else en


def finish(plt, fig, out, name):
    fig.savefig(out/(name + '.png'), dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_original(out, traces, measurements, stats):
    plt, style, label = plotting()
    tasks = [label('楼梯', 'Stairs'), label('负重', 'Backpack'), label('跑步', 'Running')]
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 2, figsize=(13, 7.8), sharex=True, sharey=True)
        restarted = False
        for ax, (seed, rows) in zip(axes.flat, traces.items(), strict=True):
            boundaries = [i for i, r in enumerate(rows) if r['restart']]
            edges = [0, *boundaries, len(rows)]
            for i in boundaries:
                ax.axvline(int(rows[i]['update']), color='#915949', ls='--', lw=1,
                           label=None if restarted else label('重启', 'Restart'))
                restarted = True
            for name, title, color in zip(REWARDS, [label('总体', 'Overall'), *tasks], COLORS, strict=True):
                for left, right in zip(edges, edges[1:]):
                    part = rows[left:right]
                    ax.plot([int(r['update']) for r in part],
                            [float(r[name]) if r[name] else float('nan') for r in part],
                            color=color, lw=.92, marker='.' if len(part) == 1 else None,
                            label=title if left == 0 and ax is axes[0, 0] else None)
            ax.set_title(label('训练种子 ', 'Training seed ') + str(seed))
            ax.set_xlim(0, 1000)
            ax.grid(axis='y', lw=.45, alpha=.3)
        fig.supylabel(label('平均回报', 'Mean reward'), x=.026)
        fig.supxlabel(label('PPO 更新次数', 'PPO update'), y=.026)
        fig.legend(loc='upper center', ncol=5)
        fig.tight_layout(rect=(.015, .018, 1, .93))
        finish(plt, fig, out, 'mean_reward')

        fig, axes = plt.subplots(2, 2, figsize=(13, 7.7))
        for ax, metric, title in zip(axes.flat, COSTS, [*tasks, label('综合代价', 'Combined')], strict=True):
            ax.set_title(title)
            ax.axhline(1, color='#A1A8AB', lw=.9, ls='--', zorder=0)
            ax.axvline(3.48, color='#DADEDE', lw=1)
            for update, shift, color, marker in ((200, -.105, COLORS[0], 'o'), (1000, .105, COLORS[2], 's')):
                group = [r for r in measurements if r['updates'] == update]
                x = [i + shift for i in range(len(group))]
                y = [r[metric] for r in group]
                ax.scatter(x, y, color=color, marker=marker, s=30,
                           label=label(f'第 {update} 代', f'Update {update}') if ax is axes[0, 0] else None)
                for i, v in zip(x, y, strict=True):
                    if v is None:
                        ax.plot(i, .045, 'x', color=color, transform=ax.get_xaxis_transform())
                stat, = [s for s in stats if s['updates'] == update and s['metric'] == metric]
                if stat['n']:
                    ax.errorbar(4 + shift, stat['mean'], yerr=stat['sample_sd'], color=color,
                                marker=marker, capsize=4, lw=1.3)
            ax.set_xticks(range(5), [*map(str, SEEDS), label('均值 ± 标准差', 'Mean ± SD')])
            ax.set_xlim(-.5, 4.55)
            ax.margins(y=.18)
        fig.supylabel(label('归一化代价', 'Normalized cost'), x=.018)
        fig.legend(loc='upper center', ncol=2)
        fig.text(.5, .018, label('虚线为原机基准，叉号表示失败。误差棒为成功样本的样本标准差。',
                                'Dashed line = original reference. Crosses = failures. Error bars show sample SD across successful seeds.'),
                 ha='center', color='#505D67')
        fig.tight_layout(rect=(.012, .05, 1, .93))
        finish(plt, fig, out, 'costs')


def plot_search(out, rows):
    plt, style, label = plotting()
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(12, 5.8))
        for phase, color, title in [('panel', COLORS[0], label('初始面板', 'Initial panel')),
                                    ('search', COLORS[2], label('贝叶斯优化', 'BO proposals'))]:
            group = [r for r in rows if r['phase'] == phase and r['feasible']]
            ax.scatter([r['trial'] for r in group], [r['combined_cost'] for r in group],
                       color=color, s=24, alpha=.83, label=title)
        xs = [r['trial'] for r in rows]
        ax.step(xs, [r['best_so_far'] for r in rows], where='post', color=COLORS[1],
                lw=2, label=label('当前最优', 'Best so far'))
        ax.axhline(1, color='#859198', ls='--', lw=.95, label=label('原机', 'Original'))
        ax.axvline(50.5, color='#BDC3C6', lw=.9)
        failed = [r['trial'] for r in rows if not r['feasible']]
        if failed:
            ax.scatter(failed, [.035] * len(failed), transform=ax.get_xaxis_transform(), marker='x',
                       color='#A25454', s=40, label=label('失败，无代价', 'Failed, unscored'))
        ax.set(xlim=(0, 101), xlabel=label('评估顺序', 'Evaluation order'),
               ylabel=label('综合代价', 'Combined cost'))
        ax.margins(y=.16)
        ax.set_xticks([1, *range(10, 101, 10)])
        ax.grid(axis='y', lw=.45, alpha=.3)
        fig.legend(loc='upper center', ncol=5)
        fig.tight_layout(rect=(0, 0, 1, .91))
        finish(plt, fig, out, 'search')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--mode', choices=('original', 'search'), required=True)
    args = parser.parse_args(argv)
    root = args.root.resolve(strict=True)
    out = root/'reports'/args.mode
    out.mkdir(parents=True, exist_ok=True)
    result = (original if args.mode == 'original' else search)(root, out)
    (out/'summary.json').write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
                                    encoding='utf8')
    print('BO_REPORT_READY', out, flush=True)


if __name__ == '__main__':
    main()
