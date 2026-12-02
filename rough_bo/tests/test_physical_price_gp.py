import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone

from rough_bo.physical_price_gp import PriceAwareSurrogate, search_descriptor


def inputs():
    config = Path(__file__).resolve().parents[2] / 'robolab/experiments/multitask_morphology/configs'
    prices = json.loads((config / 'bo_motor_prices_cny.json').read_text())
    weights = {'stairs': .4, 'backpack': .3, 'run': .3}
    scoring = dict(motor_prices_cny=prices, task_weights=weights, metrics={
        name: {'motor_total_price_cny': {'weight': .1, 'baseline': 5900}} for name in weights})
    schema = dict(ranges_m={'thigh': [.2,.4], 'calf': [.25,.45]},
                  knees=list(prices['knee']), ankles=list(prices['ankle']))
    return schema, scoring


def observed(model, X, totals):
    return [dict(params=p, feasible=value is not None, objective=value)
            for p, value in zip(model.decode(X), totals)]


def test_three_factor_kernel_covariance_and_log_scale_gradients():
    schema, scoring = inputs()
    model = PriceAwareSurrogate(schema, scoring, optimize=False)
    X = np.array([[0, .5, 0, 1], [1, .5, 2, 1], [.3,.2,1,3], [.2,.4,3,4]])
    model.fit(observed(model, X, [1., None, .8, .91]))
    kernel = model.regressor.kernel_.k1.k2
    assert type(kernel) is type(model.classifier.kernel_.k2)
    K, grad = kernel(X, eval_gradient=True)
    assert np.allclose(kernel.diag(X), np.diag(K))
    assert np.linalg.eigvalsh(K).min() >= -1e-12
    assert np.allclose(clone(kernel)(X[:1], X[1:]), K[:1, 1:])
    assert grad.shape == (4, 4, 4)
    for j in range(4):
        eps = np.zeros(4)
        eps[j] = 1e-5
        plus = kernel.clone_with_theta(kernel.theta + eps)(X)
        minus = kernel.clone_with_theta(kernel.theta - eps)(X)
        assert np.allclose((plus - minus)/(2e-5), grad[:,:,j], atol=1e-8)
    pair = [[.5, .5, 0, schema['ankles'].index(name)] for name in
            ('DM-J8009P-2EC-V1.1', 'DM-J6216P-2EC', 'DM-J4340P-2EC-V1.1-48V')]
    assert kernel(pair)[0, 1] > kernel(pair)[0, 2]


@pytest.mark.parametrize('physical', [True, False])
def test_incumbent_is_total_but_only_motion_is_fitted(physical):
    schema, scoring = inputs()
    model = PriceAwareSurrogate(schema, scoring, physical=physical, optimize=False)
    X = np.array([[0., .2, 0, 0], [.4,.1,1,1], [.6,.7,2,1], [.8,.9,0,3]])
    price = model.price_cost(X)
    assert price[1] == pytest.approx(.1)  # original RPO 10010L and 4340P
    assert price[0] == pytest.approx(.1*(2*1600+4*850)/5900)
    totals = [.81, .8, None, .79]
    model.fit(observed(model, X, totals))
    assert model.best == .79
    motion, std = model.regressor.predict(X, return_std=True)
    total, returned_std, prob = model.predict(X)
    assert np.allclose(total, motion+price) and np.allclose(returned_std, std)
    assert model.regressor._y_train_mean == pytest.approx(np.mean(np.array([.81,.8,.79])-price[[0,1,3]]))
    assert model.performance_count == 3 and model.feasibility_count == 4
    assert np.all((prob > 0) & (prob < 1))


def test_known_candidate_price_changes_selection_at_equal_motion_and_uncertainty():
    schema, scoring = inputs()
    model = PriceAwareSurrogate(schema, scoring, optimize=False)
    model.fit(observed(model, [[.1,.1,1,1]], [1.]))
    class ConstantMotion:
        def predict(self, x, return_std):
            return np.full(len(x), .75), np.full(len(x), .02)
    model.regressor = ConstantMotion()
    X = [[.5,.5,0,2], [.5,.5,1,4]]
    assert model.price_cost(X)[1] < model.price_cost(X)[0]
    vals, mode = model.ranked_acquisition(X)
    assert mode == 'EI_times_probability_feasible' and vals[1] > vals[0]


def test_all_failures_avoid_performance_fit_and_include_motor_distance():
    schema, scoring = inputs()
    model = PriceAwareSurrogate(schema, scoring, optimize=False)
    model.fit(observed(model, [[0,0,0,0]], [None]))
    values, method = model.ranked_acquisition([[0,0,0,0],[0,0,2,1]])
    assert model.regressor is None and model.best is None
    assert method == 'feasibility_exploration' and values[1] > values[0]


def test_descriptor_is_json_stable_and_price_inputs_checked():
    schema, scoring = inputs()
    data = search_descriptor(schema, scoring)
    assert json.loads(json.dumps(data, allow_nan=False)) == data
    scoring['motor_prices_cny']['knee']['RS04'] += 1
    assert search_descriptor(schema, scoring) != data
    del scoring['motor_prices_cny']['knee']['RS04']
    with pytest.raises(ValueError, match='RS04'):
        PriceAwareSurrogate(schema, scoring)


def test_success_without_complete_measurements_only_trains_feasibility():
    schema, scoring = inputs()
    model = PriceAwareSurrogate(schema, scoring, optimize=False)
    rows = observed(model, [[.1,.2,1,0], [.4,.5,2,1], [.6,.7,0,0]], [None,None,.94])
    rows[0]['feasible'] = True
    model.fit(rows)
    assert model.performance_count == 1 and model.feasible_count == 2
    assert model.feasibility_count == 3 and model.classifier is not None
    assert model.best == pytest.approx(.94)


def test_reject_changed_recorded_hardware_price_in_observation():
    schema, scoring = inputs()
    model = PriceAwareSurrogate(schema, scoring, optimize=False)
    rows = observed(model, [[.1,.2,1,1]], [.9])
    rows[0]['motor_total_price_cny'] = 6000  # frozen price of this pair is 5900
    with pytest.raises(ValueError, match='price'):
        model.fit(rows)
