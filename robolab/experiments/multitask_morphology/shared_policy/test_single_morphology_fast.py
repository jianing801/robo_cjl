"""CPU checks for the single-morphology motor shortcut, without Isaac."""
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from single_morphology_fast import install_single_morphology_actuators

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from hybrid_layout import interpolate_validated_envelope
sys.path.pop(0)


def motor_type(export):
    # Reproduce both the plain and wrapped teacher actuator methods.
    class Motor:
        def __init__(self, *groups):
            self.original_calls = 0
            self._joint_vel = torch.tensor([[0., -2.], [1., 3.], [-4., 5.]])
            self.computed_effort = torch.tensor([[9., -9.], [1., -1.], [-8., 8.]])
            self.effort_limit = torch.tensor([[4., 5.], [3., 4.], [2., 3.]])
            self.spatial_curves = [
                (torch.tensor(rows), torch.tensor([[0., 6. - i], [5., float(i)]]))
                for i, rows in enumerate(groups)
            ]

        def _clip_effort(self, effort):
            self.original_calls += 1
            result = torch.empty_like(effort)
            if not hasattr(self, 'dynamic_effort_limit'):
                self.dynamic_effort_limit = torch.empty_like(effort)
            for ids, table in self.spatial_curves:
                limit = interpolate_validated_envelope(self._joint_vel[ids], table, self.effort_limit[ids])
                self.dynamic_effort_limit[ids] = limit
                result[ids] = torch.clamp(effort[ids], -limit, limit)
            return result

    if export:
        # Match engine/full_body_torque.py, including the original method default.
        def clip(self, effort, _original=Motor._clip_effort):
            self.dynamic_effort_limit = _original(self, torch.full_like(effort, 1.e20)).clone()
            return _original(self, effort)

        clip._exports_full_body_limit = True
        Motor._clip_effort = clip
    return Motor


def task(**motors):
    return SimpleNamespace(raw=SimpleNamespace(robot=SimpleNamespace(actuators=motors)))


@pytest.mark.parametrize("export", [False, True], ids=["plain", "full_body"])
def test_only_full_ordered_rows_skip_original_after_first_check(export):
    motor = motor_type(export)
    original = motor._clip_effort
    first = motor([0, 1, 2])
    second = motor([0, 1, 2])
    grouped = motor([0, 2], [1])
    shuffled = motor([2, 0, 1])
    install_single_morphology_actuators([
        task(knees=first, feet=grouped), task(knees=second, feet=shuffled),
    ])

    for step in range(1, 4):
        for actuator in (first, second, grouped, shuffled):
            actuator._joint_vel.add_(0.5)
            effort = actuator.computed_effort * (-1) ** step
            reference = deepcopy(actuator)
            expected = original(reference, effort)
            assert torch.equal(actuator._clip_effort(effort), expected)
            assert torch.equal(actuator.dynamic_effort_limit, reference.dynamic_effort_limit)
            checks = 1 if actuator in (first, second) else step
            assert actuator.original_calls == checks * (2 if export else 1)


@pytest.mark.parametrize("mismatch", ["effort", "limit"])
def test_failed_verification_keeps_using_original(mismatch, monkeypatch):
    interpolate = Mock(wraps=interpolate_validated_envelope)
    monkeypatch.setattr(sys.modules[__name__], "interpolate_validated_envelope", interpolate)
    motor = motor_type(False)

    def clip(self, effort, _original=motor._clip_effort):
        result = _original(self, effort)
        if mismatch == "effort":
            result[0, 0] = 0.
        else:
            self.dynamic_effort_limit[0, 0] = 0.
        return result

    clip._exports_full_body_limit = True
    motor._clip_effort = clip
    actuator = motor([0, 1, 2])
    install_single_morphology_actuators([task(knees=actuator)])
    for step in (1, 2):
        result = actuator._clip_effort(actuator.computed_effort)
        assert result[0, 0] == (0. if mismatch == "effort" else 4.)
        assert actuator.dynamic_effort_limit[0, 0] == (0. if mismatch == "limit" else 4.)
        assert actuator.original_calls == step
        # Only the first step should also evaluate the rejected shortcut.
        assert interpolate.call_count == step + 1
