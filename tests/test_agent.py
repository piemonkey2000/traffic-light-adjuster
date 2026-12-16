"""The DQN agent learns from transitions and produces valid actions."""
import numpy as np

from agent.dqn import DQNAgent, DQNConfig, GreedyPolicy


def test_agent_learns_and_round_trips(tmp_path):
    cfg = DQNConfig(learning_starts=32, batch_size=16, target_update_every=20, buffer_size=500)
    agent = DQNAgent(obs_dim=6, num_actions=3, config=cfg)
    rng = np.random.default_rng(0)
    losses = []
    for _ in range(100):
        obs = rng.random(6, dtype=np.float32)
        a = agent.act(obs)
        assert 0 <= a < 3
        loss = agent.observe(obs, a, -float(a), rng.random(6, dtype=np.float32), False)
        if loss is not None:
            losses.append(loss)
    assert losses and all(np.isfinite(losses))
    agent.save(tmp_path / "q.keras")
    policy = GreedyPolicy(tmp_path / "q.keras")
    assert 0 <= policy.act(rng.random(6, dtype=np.float32)) < 3
