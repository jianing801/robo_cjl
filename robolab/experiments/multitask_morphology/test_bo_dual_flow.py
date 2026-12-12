"""双卡队列的预算和冻结基准约束。"""
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bo_dual_flow as flow


def val(command, key):
    return command[command.index('--'+key)+1]


def test_shards_are_disjoint_and_cover_fixed_order(tmp_path):
    ids = []
    for stage in ('first', 'last'):
        cmd, = flow.initial_commands(tmp_path, tmp_path/'shared', 0, stage, None)
        ids += list(range(val(cmd, 'first-index'), val(cmd, 'last-index')+1))
        assert val(cmd, 'updates') == 200
        assert '--reuse-finetuned-panel' not in cmd
    assert ids == list(range(1,51))


def test_seed_controls_never_change_reference(tmp_path):
    for seed in (20261104, 20261109, 20261110, 20261111):
        train, early, late = flow.original_commands(tmp_path, 'actor', 0, seed, 'design')
        assert val(train,'student') == 'actor' and val(train,'seed') == seed
        assert val(train,'updates') == 1000 and val(train,'num-envs') == 6144
        assert '--skip-critic-warmup' in train and '--resume' not in train
        assert val(early,'update') == 200 and val(late,'update') == 1000
        assert ('--reference' in early) == (seed != 20261104)
        for c in (early, late):
            assert val(c, 'training-root') == val(train,'output')
            if '--reference' in c:
                assert val(c, 'reference') == tmp_path/'original_20261104/eval_200'
    with pytest.raises(ValueError):
        flow.original_commands(tmp_path, 'actor', 0, 123, 'design')


def test_search_finalizes_and_uses_new_panel(tmp_path):
    finalize, freeze, search, report = flow.initial_commands(tmp_path, tmp_path/'shared', 0, 'search', 'amp')
    assert '--finalize-only' in finalize and val(finalize,'output') == val(freeze,'measurements-root')
    assert val(freeze,'original-rpo-reference') == val(search,'round5-reference')
    assert val(freeze,'metric-weights').name == 'bo_metric_weights_price005.json'
    assert val(search,'scoring') == val(freeze,'output')/'scoring.json'
    assert val(search,'seed') == 42 and val(search,'trials') == 100
    assert val(search,'no-critic-warmup-from') == 51 and '--no-ankle-quota' in search
    assert val(search,'surrogate') == 'physical-matern' and '--history' not in search
    assert val(report,'mode') == 'search'
