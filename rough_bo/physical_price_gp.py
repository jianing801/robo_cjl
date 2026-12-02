"""Descriptor-based constrained BO with a deterministic motor-price term."""
from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.distance import cdist
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Hyperparameter, Kernel, Matern, WhiteKernel

from .constrained_gp import ConstrainedSurrogate, MixedKernel


FEATURES = ('mass_kg', 'peak_torque_nm', 'max_speed_rpm', 'armature_kgm2')


def _catalogue():
    # Editable Isaac installations expose robolab.assets; a plain CPU checkout
    # exposes robolab.robolab.assets. Both must resolve to this source tree.
    try:
        from robolab.robolab.assets import rpo_motor_catalog
    except ModuleNotFoundError as exc:
        if exc.name != 'robolab.robolab':
            raise
        from robolab.assets import rpo_motor_catalog
    expected = Path(__file__).resolve().parents[1] / 'robolab/robolab/assets/rpo_motor_catalog.py'
    if Path(rpo_motor_catalog.__file__).resolve() != expected:
        raise ValueError(f'Motor catalogue must come from this checkout: {expected}')
    return rpo_motor_catalog


def search_descriptor(schema, scoring):
    """Freeze the indexed hardware table and the exact additive price rule."""
    catalogue = _catalogue()
    groups = {}
    for joint, field in [('knee', 'knees'), ('ankle', 'ankles')]:
        ids = list(schema[field])
        if not ids or len(ids) != len(set(ids)):
            raise ValueError(f'Empty or duplicate {joint} motor IDs')
        rows = []
        prices = []
        for name in ids:
            motor = catalogue.get_motor_spec(name)
            row = [getattr(motor, feature) for feature in FEATURES]
            if any(v is None or not np.isfinite(v) or v <= 0 for v in row):
                raise ValueError(f'Missing or invalid physical descriptors for {name}')
            price = scoring['motor_prices_cny'][joint].get(name)
            if type(price) not in (int,float) or not np.isfinite(price) or price <= 0:
                raise ValueError(f'Missing or invalid {joint} price for {name}')
            rows.append(row)
            prices.append(price)
        raw = np.asarray(rows, dtype=float)
        lo, hi = raw.min(axis=0), raw.max(axis=0)
        normalized = (raw-lo)/np.where(hi > lo, hi-lo, 1.)
        groups[joint] = dict(ids=ids, prices_cny=prices, raw=rows, minimum=lo.tolist(),
                             maximum=hi.tolist(), normalized=normalized.tolist())

    if set(scoring['task_weights']) != {'stairs', 'backpack', 'run'}:
        raise ValueError('Expected frozen stairs, backpack and run weights')
    price_terms = {}
    for task, task_weight in scoring['task_weights'].items():
        price = scoring['metrics'][task]['motor_total_price_cny']
        w, baseline = price['weight'], price['baseline']
        if (not np.isfinite([task_weight,w,baseline]).all()
                or not 0 <= task_weight <= 1 or not 0 <= w <= 1 or baseline <= 0):
            raise ValueError(f'Invalid frozen {task} price term')
        price_terms[task] = dict(task_weight=task_weight, price_weight=w, reference_cny=baseline)
    if not np.isclose(sum(scoring['task_weights'].values()), 1):
        raise ValueError('Task weights must sum to one')
    return dict(features=list(FEATURES), motors=groups, price_terms=price_terms,
                quantities={'knee': 2, 'ankle': 4})


def _matching_scale(penalty):
    """Match historical categorical covariance at one normalized unit of distance."""
    def difference(scale):
        t = np.sqrt(5.) / scale
        return (1. + t + t*t/3.) * np.exp(-t) - np.exp(-penalty)
    return brentq(difference, .001, 100.)


_INITIAL_MOTOR_SCALE = _matching_scale(1.)
_MOTOR_BOUNDS = (_matching_scale(5.), _matching_scale(.05))


def _indices(column, count):
    if (not np.isfinite(column).all() or (column < 0).any()
            or (column >= count).any() or (column != np.floor(column)).any()):
        raise ValueError('Invalid discrete motor index')
    return column.astype(np.intp)


class PhysicalMotorKernel(Kernel):
    """Product of three Matérn-5/2 factors with four trainable length scales."""

    def __init__(self, motor_tables, length_scale=(.25,.25), length_scale_bounds=(.03,3.),
                 motor_scale=(_INITIAL_MOTOR_SCALE,)*2, motor_scale_bounds=_MOTOR_BOUNDS):
        self.motor_tables = motor_tables
        self.length_scale = length_scale
        self.length_scale_bounds = length_scale_bounds
        self.motor_scale = motor_scale
        self.motor_scale_bounds = motor_scale_bounds

    @property
    def hyperparameter_length_scale(self):
        return Hyperparameter('length_scale', 'numeric', self.length_scale_bounds, 2)

    @property
    def hyperparameter_motor_scale(self):
        return Hyperparameter('motor_scale', 'numeric', self.motor_scale_bounds, 2)

    def __call__(self, X, Y=None, eval_gradient=False):
        X = np.asarray(X)
        if eval_gradient and Y is not None:
            raise ValueError('Kernel gradients require Y=None')
        Y = X if Y is None else np.asarray(Y)
        legs = Matern(self.length_scale, self.length_scale_bounds, nu=2.5)
        if eval_gradient:
            leg_kernel, leg_grad = legs(X[:,:2], eval_gradient=True)
        else:
            leg_kernel = legs(X[:,:2], Y[:,:2])
        motors, motor_grads = [], []
        for joint, table in enumerate(self.motor_tables):
            left = _indices(X[:,2+joint], len(table))
            right = _indices(Y[:,2+joint], len(table))
            indices = np.ix_(left, right)
            # At most five unique feature vectors per joint. Compute the small
            # Gram table once rather than repeating descriptor distances per row.
            kernel = Matern(self.motor_scale[joint], self.motor_scale_bounds, nu=2.5)
            if eval_gradient:
                values, gradient = kernel(table, eval_gradient=True)
                motor_grads.append(gradient[indices])
            else:
                values = kernel(table)
            motors.append(values[indices])
        knee, ankle = motors
        result = leg_kernel * knee * ankle
        if not eval_gradient:
            return result
        return result, np.concatenate((leg_grad * (knee*ankle)[:,:,None],
                                       motor_grads[0] * (leg_kernel*ankle)[:,:,None],
                                       motor_grads[1] * (leg_kernel*knee)[:,:,None]), axis=2)

    def diag(self, X):
        return np.ones(len(X))

    def is_stationary(self):
        # As a function of encoded motor IDs, translation has no physical meaning.
        return False


class PriceAwareSurrogate(ConstrainedSurrogate):
    """The GP predicts weighted motion cost; EI and its incumbent use total cost."""

    def __init__(self, schema, scoring, *, seed=42, physical=True, optimize=True):
        super().__init__(schema['ranges_m'], schema['knees'], schema['ankles'],
                         seed=seed, optimize=optimize, objective_key='objective')
        self.physical = physical
        descriptor = search_descriptor(schema, scoring)
        motors = [descriptor['motors'][joint] for joint in ('knee','ankle')]
        self.tables = tuple(np.asarray(group['normalized']) for group in motors)
        self.prices = tuple(np.asarray(group['prices_cny']) for group in motors)
        self.price_factor = sum(term['task_weight'] * term['price_weight'] / term['reference_cny']
                                for term in descriptor['price_terms'].values())

    def _kernel(self):
        return PhysicalMotorKernel(self.tables) if self.physical else MixedKernel()

    def _price_cny(self, X):
        X = np.asarray(X, dtype=float).reshape(-1,4)
        knees, ankles = self.prices
        return 2*knees[_indices(X[:,2],len(knees))] + 4*ankles[_indices(X[:,3],len(ankles))]

    def price_cost(self, X):
        return self.price_factor * self._price_cny(X)

    def fit(self, observations):
        self.observations = list(observations)
        if not self.observations:
            raise ValueError('Constrained GP requires evaluated observations')
        if any(type(o['feasible']) is not bool for o in self.observations):
            raise ValueError('Feasibility labels must be booleans')
        self.X = self.encode([o['params'] for o in self.observations])
        prices = self._price_cny(self.X)
        if any('motor_total_price_cny' in o and o['motor_total_price_cny'] != price
               for o, price in zip(self.observations, prices)):
            raise ValueError('Recorded motor price differs from frozen scoring')
        labels = np.asarray([o['feasible'] for o in self.observations])
        scored = labels & np.asarray([o.get('objective') is not None for o in self.observations])
        y = np.asarray([o['objective'] for o, keep in zip(self.observations, scored) if keep], dtype=float)
        if not np.isfinite(y).all():
            raise ValueError('Successful observations require a finite measured total')
        self.feasibility_count = len(labels)
        self.feasible_count = int(labels.sum())
        self.performance_count = len(y)
        self.best = float(y.min()) if len(y) else None
        self.regressor = self.classifier = None
        optimizer = 'fmin_l_bfgs_b' if self.optimize else None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            if len(y):
                self.regressor = GaussianProcessRegressor(
                    kernel=ConstantKernel(1., (.05,20.))*self._kernel() + WhiteKernel(.001, (1e-6,.2)),
                    normalize_y=True, alpha=1e-8, optimizer=optimizer, random_state=self.seed)
                self.regressor.fit(self.X[scored], y - self.price_factor * prices[scored])
            if 0 < self.feasible_count < self.feasibility_count:
                self.classifier = GaussianProcessClassifier(
                    kernel=ConstantKernel(2., (.1,30.))*self._kernel(), optimizer=optimizer,
                    random_state=self.seed, max_iter_predict=100)
                self.classifier.fit(self.X, labels.astype(int))
        self.fit_warnings = [str(w.message) for w in caught]
        self.constant_probability = (self.feasible_count+1) / (self.feasibility_count+2)
        return self

    def predict(self, X):
        motion, std, probability = super().predict(X)
        return motion + self.price_cost(X), std, probability

    def exploration_distance(self, X):
        X = np.asarray(X, dtype=float).reshape(-1,4)
        distances = cdist(X[:,:2], self.X[:,:2], metric='sqeuclidean')
        for joint, table in enumerate(self.tables):
            left = _indices(X[:,joint+2], len(table))
            right = _indices(self.X[:,joint+2], len(table))
            if self.physical:
                distances += cdist(table,table,metric='sqeuclidean')[np.ix_(left,right)]
            else:
                distances += left[:,None] != right
        return distances.min(axis=1)

    def ranked_acquisition(self, X):
        """Shared finite-pool decision, including the two production exploration fallbacks."""
        if self.regressor is None:
            _, _, probability = self.predict(X)
            return probability * (1 + self.exploration_distance(X)), 'feasibility_exploration'
        values = self.acquisition(X)
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite constrained expected improvement')
        if values.max() <= 1e-16:
            _, std, probability = self.predict(X)
            return probability * (std + 1e-12), 'EI_underflow_uncertainty_fallback'
        return values, 'EI_times_probability_feasible'
