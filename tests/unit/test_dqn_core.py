"""Unit tests for DQN/Double DQN targets, truncation bootstrapping, and determinism."""

from __future__ import annotations

import numpy as np

from finrl.agents.dqn import DQNAgent, DQNConfig
from finrl.agents.replay import TransitionBatch


def test_truncation_bootstraps_while_termination_zeros_bootstrap() -> None:
    """Guards v1 defect 7: truncated window ends must still bootstrap next-state Q."""
    cfg = DQNConfig(obs_dim=4, n_actions=2, hidden_dim=8, gamma=0.95, double_dqn=False)
    agent = DQNAgent(cfg, seed=11)
    obs = np.zeros((2, 4), dtype=np.float64)
    next_obs = np.array([[1.0, 0.5, -0.2, 0.3], [1.0, 0.5, -0.2, 0.3]], dtype=np.float64)
    rewards = np.array([1.0, 1.0], dtype=np.float64)
    actions = np.array([0, 0], dtype=np.int64)
    # Row 0: truncated (not terminated -> terminated=0.0); Row 1: terminated=1.0
    terminated = np.array([0.0, 1.0], dtype=np.float64)

    batch = TransitionBatch(obs, actions, rewards, next_obs, terminated)
    targets = agent.compute_td_targets(batch)

    q_next, _ = agent.target_net.forward(next_obs)
    expected_truncated = 1.0 + 0.95 * float(np.max(q_next[0]))
    expected_terminated = 1.0

    assert np.isclose(targets[0], expected_truncated, rtol=1e-12)
    assert np.isclose(targets[1], expected_terminated, rtol=1e-12)
    assert not np.isclose(targets[0], targets[1])


def test_double_dqn_decouples_action_selection_from_target_evaluation() -> None:
    cfg = DQNConfig(obs_dim=3, n_actions=2, hidden_dim=4, gamma=0.9, double_dqn=True)
    agent = DQNAgent(cfg, seed=5)

    # Make online_net prefer action 0, while target_net gives much higher Q to action 1.
    for p in agent.q_net.named_parameters().values():
        p.fill(0.0)
    agent.q_net.l3.b[:] = np.array([10.0, 1.0])

    for p in agent.target_net.named_parameters().values():
        p.fill(0.0)
    agent.target_net.l3.b[:] = np.array([2.0, 50.0])

    batch = TransitionBatch(
        obs=np.zeros((1, 3)),
        actions=np.array([0], dtype=np.int64),
        rewards=np.array([0.5]),
        next_obs=np.zeros((1, 3)),
        terminated=np.array([0.0]),
    )
    ddqn_target = agent.compute_td_targets(batch)[0]
    assert np.isclose(ddqn_target, 0.5 + 0.9 * 2.0)

    # Compare against vanilla DQN which takes max over target_net (50.0)
    vanilla = DQNAgent(
        DQNConfig(obs_dim=3, n_actions=2, hidden_dim=4, gamma=0.9, double_dqn=False), seed=5
    )
    vanilla.target_net.load_state_dict(agent.target_net.state_dict())
    dqn_target = vanilla.compute_td_targets(batch)[0]
    assert np.isclose(dqn_target, 0.5 + 0.9 * 50.0)


def test_dqn_agent_is_strictly_deterministic_per_seed() -> None:
    """Guards v1 defects 3 and 12: same seed + same transitions produce identical weights."""

    def run_once(seed: int) -> dict[str, np.ndarray]:
        cfg = DQNConfig(
            obs_dim=4,
            n_actions=2,
            hidden_dim=16,
            batch_size=8,
            min_buffer_size=8,
            buffer_capacity=100,
        )
        agent = DQNAgent(cfg, seed=seed)
        env_rng = np.random.default_rng(999)
        for _ in range(30):
            s = env_rng.normal(size=4)
            a = agent.select_action(s, epsilon=0.3)
            s2 = env_rng.normal(size=4)
            r = float(env_rng.normal())
            agent.observe_and_learn(s, a, r, s2, terminated=False)
        return agent.get_weights()

    w1 = run_once(42)
    w2 = run_once(42)
    w3 = run_once(43)
    for k in w1:
        assert np.array_equal(w1[k], w2[k])
    assert any(not np.array_equal(w1[k], w3[k]) for k in w1)
