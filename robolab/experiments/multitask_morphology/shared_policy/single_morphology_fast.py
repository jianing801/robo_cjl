"""Use the frozen teacher's torque envelope directly for a full, ordered batch."""
from types import MethodType

import torch


def _install(motor, label):
    curves = getattr(motor, 'spatial_curves', ())
    if len(curves) != 1 or '_clip_effort' in vars(motor):
        return False
    indices, table = curves[0]
    rows = torch.arange(len(motor.computed_effort), device=indices.device, dtype=indices.dtype)
    if not torch.equal(indices, rows):
        return False

    # Frozen Rough and AMP runtimes may wrap the method to expose the limit
    # to the reward. Keep both the original wrapper and its own interpolator.
    original = type(motor)._clip_effort
    base = original
    if getattr(original, '_exports_full_body_limit', False):
        defaults = getattr(original, '__defaults__', None)
        if not defaults or len(defaults) != 1:
            return False
        base = defaults[0]
    interpolate = getattr(base, '__globals__', {}).get('interpolate_validated_envelope')
    if not callable(interpolate):
        return False

    def clip(self, effort):
        limit = interpolate(self._joint_vel, table, self.effort_limit)
        self.dynamic_effort_limit.copy_(limit)
        return torch.clamp(effort, -limit, limit)

    def verify(self, effort):
        # Use the unmodified result for this step, even when verification fails.
        expected = original(self, effort)
        limit = interpolate(self._joint_vel, table, self.effort_limit)
        if (torch.equal(limit, self.dynamic_effort_limit)
                and torch.equal(torch.clamp(effort, -limit, limit), expected)):
            self._clip_effort = MethodType(clip, self)
            print('ACCEL_ACTUATOR_VERIFIED', label, flush=True)
        else:
            del self._clip_effort
            print('ACCEL_ACTUATOR_FALLBACK', label, flush=True)
        return expected

    motor._clip_effort = MethodType(verify, motor)
    return True


def install_single_morphology_actuators(tasks):
    """Patch only the current training instances, never the teacher class."""
    for i, task in enumerate(tasks):
        name = getattr(task, 'name', str(i))
        motors = task.raw.robot.actuators
        eligible = sum(_install(motor, f'{name}/{key}') for key, motor in motors.items())
        print('ACCEL_SINGLE_MORPHOLOGY_ACTUATORS', name, eligible, '/', len(motors), flush=True)
