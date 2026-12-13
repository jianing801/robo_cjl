"""Formal backpack symmetry against the native RPO transforms and CPU PPOAMP."""
import pytest
import torch

from native_observations import NativeObservationAdapter
from finetune_settings import CURRENT_PPO_SETTINGS
from test_native_observations import CORES, TASKS, WIDTHS, _native_mirrors, _rows
from test_native_ppo import Actor, amp_obs, amp_settings, teacher_priors


def test_backpack_mirror_matches_native_flat_history_and_shuffled_action_target():
    original, inputs, _ = _rows()
    adapter = NativeObservationAdapter(WIDTHS, symmetry_tasks=CURRENT_PPO_SETTINGS['symmetry_tasks'])
    obs = adapter.concat(inputs)[torch.tensor([4, 8, 6, 0, 2, 1, 3, 7, 5])]
    n = len(obs)
    backpack = obs["task_id"][:, 0] == TASKS.index("backpack")
    actions = torch.arange(n * 23, dtype=torch.float32).reshape(n, 23)
    direct, _ = _native_mirrors()
    old_obs, old_actions = original.augment(obs=obs, actions=actions)
    aug, act = adapter.augment(obs=obs, actions=actions)
    mirrored = aug[n:]
    for key in obs.keys():
        assert torch.equal(aug[key][:n], obs[key])
        assert torch.equal(old_obs[key][n:][backpack], obs[key][backpack])
        assert torch.equal(mirrored[key][~backpack], old_obs[key][n:][~backpack])
    assert torch.equal(old_actions[n:][backpack], actions[backpack])
    assert torch.equal(mirrored["task_id"], obs["task_id"])
    assert torch.equal(mirrored["policy"][:, 780:], obs["policy"][:, 780:])
    assert torch.equal(mirrored["policy"][backpack, :780],
                       direct["mirror_policy_observation"](obs["policy"][backpack, :780]))

    # Each 139-feature Flat frame is the prefix of a 326-feature Rough frame.
    # Pad only the height scan to use the native Rough mirror as a reference.
    flat = obs["critic"][backpack, :CORES[1]].reshape(-1, 10, 139)
    padded = torch.nn.functional.pad(flat, (0, 187)).flatten(1)
    expected = direct["mirror_critic_observation"](padded).reshape(-1, 10, 326)[:, :, :139]
    assert torch.equal(mirrored["critic"][backpack, :CORES[1]], expected.flatten(1))
    assert torch.equal(mirrored["critic"][backpack, CORES[1]:], obs["critic"][backpack, CORES[1]:])

    assert torch.equal(act, torch.cat((actions, direct["mirror_actions"](actions))))
    means = actions + .5
    _, targets = adapter.augment(actions=means)
    assert torch.equal(targets, torch.cat((means, direct["mirror_actions"](means))))
    with pytest.raises(ValueError, match="minibatch"):
        adapter.augment(actions=means)
    restored, restored_actions = adapter.augment(obs=mirrored, actions=act[n:])
    for key in obs.keys():
        assert torch.equal(restored[key][n:], obs[key])
    assert torch.equal(restored_actions[n:], actions)


@torch.random.fork_rng(devices=[])
def test_backpack_mirror_contributes_to_pcgrad_with_three_frozen_expert_stds(monkeypatch):
    from mixed_finetune import build_configured_learner

    class WideActor(Actor):
        width = 1161

    torch.random.default_generator.manual_seed(51)
    adapter = NativeObservationAdapter(WIDTHS, symmetry_tasks=CURRENT_PPO_SETTINGS['symmetry_tasks'])
    _, inputs, _ = _rows()
    obs = adapter.concat([batch[:2] for batch in inputs])
    cfg, state = amp_settings()
    alg = build_configured_learner(WideActor(), (2, 2, 2), WIDTHS, cfg, state, adapter.augment,
                                   "cpu", teacher_priors(WIDTHS),
                                   dict(CURRENT_PPO_SETTINGS, epochs=1, minibatches=1), steps=2)
    assert alg.actor_projection and alg.symmetry["mirror_loss_coeff"] == .2
    alg.inspect_actor_gradients = True
    std = alg.policy.std.detach().clone()
    before = alg.policy.actor.network.weight.detach().clone()
    backward = alg._backward_policy_loss
    backpack_id = TASKS.index("backpack")
    expected_norms = []

    def check_backward(loss, batch, terms, pairs, n):
        # Inspect the actual detached PPOAMP target, isolating just backpack rows.
        predicted, target = pairs
        assert not target.requires_grad
        rows = batch["task_id"][:, 0] == backpack_id
        residual = (predicted - target).square().mean(-1)
        mirror = alg.symmetry["mirror_loss_coeff"] * residual[rows[n:]].sum() / n
        params = tuple(alg.policy.actor.parameters())
        mirror_grad = torch.autograd.grad(mirror, params, retain_graph=True)
        assert mirror.item() > 0 and torch.nn.utils.parameters_to_vector(mirror_grad).norm() > 0
        objective = terms[rows].sum() / len(terms) + mirror
        grads = torch.autograd.grad(objective, params, retain_graph=True)
        expected_norms.append(torch.nn.utils.parameters_to_vector(grads).norm().item())
        backward(loss, batch, terms, pairs, n)

    monkeypatch.setattr(alg, "_backward_policy_loss", check_backward)
    dones = torch.zeros(len(obs), dtype=torch.bool)
    with torch.inference_mode():
        for step in range(2):
            alg.act(obs)
            alg.process_mixed_env_step(obs, torch.arange(1., 7.), dones, dones, amp_obs(value=1. + step))
    metrics = alg.compute_returns_and_update(obs)
    assert metrics["samples"] == 12 and metrics["symmetry"] > 0
    assert expected_norms == pytest.approx([metrics["actor_gradient_sample"]["norms"][backpack_id]])
    assert torch.equal(alg.policy.std, std)
    assert not torch.equal(alg.policy.actor.network.weight, before)
