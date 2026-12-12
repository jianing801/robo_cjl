"""CPU PPOAMP updates with real Adam and synthetic rollouts. No Isaac Lab required."""
import pytest
import torch

from test_native_ppo import Actor, amp_settings, amp_obs, observation, teacher_priors
from native_ppo import TASKS
from finetune_settings import ALL_FIXED_STD_PROFILE, CURRENT_PPO_SETTINGS, correction_settings
from mixed_finetune import build_configured_learner


SETTINGS = CURRENT_PPO_SETTINGS


def _learner(settings=SETTINGS):
    cfg, state = amp_settings()
    actor = Actor()
    actor.schema = {'tasks': list(TASKS)}
    actor.architecture = {'hidden_dims': []}
    return build_configured_learner(actor, (12, 12, 12), (4, 6, 3), cfg, state, None, 'cpu',
                                    teacher_priors(), settings, steps=4)


def _rollout(alg):
    n = sum(alg.counts)
    done = torch.zeros(n, dtype=torch.bool)
    obs = observation(alg.counts)
    with torch.inference_mode():
        for i in range(alg.storage.num_transitions_per_env):
            alg.act(obs)
            obs = observation(alg.counts)
            alg.process_mixed_env_step(obs, torch.randn(n), done, done, amp_obs(alg.counts[-1], 1.+i))
    return obs


def test_first_update_fixes_all_twenty_steps_without_freezing_discriminator():
    torch.manual_seed(20261107)
    alg = _learner()
    assert alg.learning_rate == alg.optimizer.param_groups[0]['lr'] == 1e-5
    original_std = alg.policy.std.detach().clone()
    original_disc = alg.amp_discriminator.disc_linear.weight.detach().clone()
    rates = []

    def capture(optimizer, *_):
        rates.append(optimizer.param_groups[0]['lr'])

    with alg.optimizer.register_step_pre_hook(capture):
        obs = _rollout(alg)
        alg.configure_update_schedule(1, SETTINGS)
        result = alg.compute_returns_and_update(obs)
        assert rates == [1e-5] * 20
        assert result['learning_rate'] == alg.learning_rate == 1e-5
        assert torch.equal(original_std, alg.policy.std)
        assert not torch.equal(original_disc, alg.amp_discriminator.disc_linear.weight)
        assert all(g['lr'] == 1e-4 for g in alg.disc_optimizer.param_groups)
        steps = result['first_update_steps']
        assert [s['step'] for s in steps] == list(range(1, 21))
        assert [s['learning_rate'] for s in steps] == rates
        assert all(set(s['first_frame_kl']) == set(TASKS) for s in steps)
        with torch.no_grad():
            st = alg.storage
            change = alg.policy.act_inference(st.observations[0]) - st.mu[0]
            reference_kl = .5 * (change / st.sigma[0]).square().sum(-1)
        for task, kl in zip(TASKS, reference_kl.split(alg.counts), strict=True):
            assert steps[-1]['first_frame_kl'][task] == pytest.approx(float(kl.mean()), abs=1e-6)
            assert 'kl' in result['tasks'][task]
        obs = _rollout(alg)
        alg.configure_update_schedule(2, SETTINGS)
        assert alg.schedule == 'adaptive' and alg.learning_rate == 1e-5
        next_result = alg.compute_returns_and_update(obs)
        assert 'first_update_steps' not in next_result
        assert len(rates) == 40 and any(rate > 1e-5 for rate in rates[20:])
        assert next_result['learning_rate'] == alg.optimizer.param_groups[0]['lr']


def test_absolute_update_preserves_restored_rate_and_legacy_settings():
    legacy = correction_settings(ALL_FIXED_STD_PROFILE)
    alg = _learner(legacy)
    alg.configure_update_schedule(1, legacy)
    assert alg.schedule == 'adaptive' and alg.learning_rate == 1e-4
    restored_lr = 7.5e-5
    alg.learning_rate = restored_lr
    for group in alg.optimizer.param_groups:
        group['lr'] = restored_lr
    alg.configure_update_schedule(101, SETTINGS)
    assert alg.schedule == 'adaptive'
    assert alg.learning_rate == alg.optimizer.param_groups[0]['lr'] == restored_lr
    with pytest.raises(ValueError):
        alg.configure_update_schedule(0, SETTINGS)


def test_restart_after_first_update_matches_continuous_cpu_update(tmp_path):
    from finetune_settings import CURRENT_PPO_ALGORITHM
    from finetune_state import save_native_checkpoint, load_native_checkpoint

    torch.manual_seed(20261108)
    alg = _learner()
    digest = 'a' * 64
    args = dict(warmup_completed=0, ppo_algorithm=CURRENT_PPO_ALGORITHM)
    save_native_checkpoint(tmp_path, alg, 0, digest, **args)
    alg.configure_update_schedule(1, SETTINGS)
    metrics = alg.compute_returns_and_update(_rollout(alg))
    save_native_checkpoint(tmp_path, alg, 1, digest, metrics, **args)
    alg.configure_update_schedule(2, SETTINGS)
    expected = alg.compute_returns_and_update(_rollout(alg))

    other = _learner()
    state = load_native_checkpoint(tmp_path, other, digest, ppo_algorithm=CURRENT_PPO_ALGORITHM)
    other.configure_update_schedule(state['completed_updates'] + 1, SETTINGS)
    assert other.schedule == 'adaptive'
    actual = other.compute_returns_and_update(_rollout(other))
    assert 'first_update_steps' not in actual
    assert expected['learning_rate'] == actual['learning_rate']
    for left, right in zip(alg.policy.parameters(), other.policy.parameters(), strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
