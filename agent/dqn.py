"""Double DQN agent in TensorFlow / Keras 3.

The network maps the lane-state observation to one Q-value per green phase:
the expected future reward of asking for that phase now. The agent acts
epsilon-greedily while training and greedily when evaluated.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf
import keras


@dataclass
class DQNConfig:
    hidden: tuple[int, ...] = (128, 128)
    learning_rate: float = 5e-4
    gamma: float = 0.99
    batch_size: int = 64
    buffer_size: int = 100_000
    learning_starts: int = 2_000
    train_every: int = 1
    target_update_every: int = 1_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 30_000


def build_q_network(obs_dim: int, num_actions: int, hidden=(128, 128)) -> keras.Model:
    inputs = keras.Input(shape=(obs_dim,), name="lane_state")
    x = inputs
    for i, units in enumerate(hidden):
        x = keras.layers.Dense(units, activation="relu", name=f"dense_{i}")(x)
    outputs = keras.layers.Dense(num_actions, name="q_values")(x)
    return keras.Model(inputs, outputs, name="q_network")


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, seed: int = 0, num_actions: int = 1):
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.actions = np.zeros(capacity, np.int32)
        self.rewards = np.zeros(capacity, np.float32)
        self.dones = np.zeros(capacity, np.float32)
        self.next_masks = np.ones((capacity, num_actions), np.float32)
        self.capacity, self.size, self.pos = capacity, 0, 0
        self.rng = np.random.default_rng(seed)

    def add(self, obs, action, reward, next_obs, done, next_mask=None):
        i = self.pos
        self.obs[i], self.actions[i], self.rewards[i] = obs, action, reward
        self.next_obs[i], self.dones[i] = next_obs, float(done)
        self.next_masks[i] = 1.0 if next_mask is None else next_mask
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n: int):
        idx = self.rng.integers(0, self.size, n)
        return (self.obs[idx], self.actions[idx], self.rewards[idx], self.next_obs[idx], self.dones[idx],
                self.next_masks[idx])


class DQNAgent:
    def __init__(self, obs_dim: int, num_actions: int, config: DQNConfig | None = None, seed: int = 0):
        self.cfg = config or DQNConfig()
        keras.utils.set_random_seed(seed)
        self.num_actions = num_actions
        self.q = build_q_network(obs_dim, num_actions, self.cfg.hidden)
        self.target = build_q_network(obs_dim, num_actions, self.cfg.hidden)
        self.target.set_weights(self.q.get_weights())
        self.optimizer = keras.optimizers.Adam(self.cfg.learning_rate)
        self.buffer = ReplayBuffer(self.cfg.buffer_size, obs_dim, seed, num_actions)
        self.rng = np.random.default_rng(seed)
        self.steps = 0

    @property
    def epsilon(self) -> float:
        frac = min(self.steps / self.cfg.epsilon_decay_steps, 1.0)
        return self.cfg.epsilon_start + frac * (self.cfg.epsilon_end - self.cfg.epsilon_start)

    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.num_actions))
        return int(np.argmax(self._q_values(obs[None, :])[0]))

    def act_batch(self, obs: np.ndarray, masks: np.ndarray, greedy: bool = False) -> np.ndarray:
        """One action per row (one per signal), only among each row's allowed actions."""
        q = np.asarray(self._q_values(obs)) - (1.0 - masks) * 1e9
        actions = np.argmax(q, axis=1)
        if not greedy:
            for k in range(len(actions)):
                if self.rng.random() < self.epsilon:
                    actions[k] = self.rng.choice(np.flatnonzero(masks[k]))
        return actions

    @tf.function(reduce_retracing=True)
    def _q_values(self, obs):
        return self.q(obs, training=False)

    @tf.function(reduce_retracing=True)
    def _train_step(self, obs, actions, rewards, next_obs, dones, next_masks):
        # Double DQN: online net picks the next (allowed) action, target net scores it.
        next_a = tf.argmax(self.q(next_obs, training=False) - (1.0 - next_masks) * 1e9, axis=1, output_type=tf.int32)
        next_q = tf.gather(self.target(next_obs, training=False), next_a, axis=1, batch_dims=1)
        target = rewards + self.cfg.gamma * (1.0 - dones) * next_q
        with tf.GradientTape() as tape:
            q = tf.gather(self.q(obs, training=True), actions, axis=1, batch_dims=1)
            loss = tf.reduce_mean(keras.losses.huber(target[:, None], q[:, None]))
        grads = tape.gradient(loss, self.q.trainable_variables)
        grads, _ = tf.clip_by_global_norm(grads, 10.0)
        self.optimizer.apply_gradients(zip(grads, self.q.trainable_variables))
        return loss

    def observe(self, obs, action, reward, next_obs, done, next_mask=None) -> float | None:
        """Store a transition and learn from a batch. Returns the loss when a step was taken."""
        self.buffer.add(obs, action, reward, next_obs, done, next_mask)
        self.steps += 1
        loss = None
        if self.buffer.size >= self.cfg.learning_starts and self.steps % self.cfg.train_every == 0:
            loss = float(self._train_step(*self.buffer.sample(self.cfg.batch_size)))
        if self.steps % self.cfg.target_update_every == 0:
            self.target.set_weights(self.q.get_weights())
        return loss

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.q.save(path)


class GreedyPolicy:
    """A trained Q-network used for control only (no exploration, no learning)."""

    def __init__(self, model_path: Path):
        self.q = keras.models.load_model(model_path)

    def act(self, obs: np.ndarray) -> int:
        return int(np.argmax(self.q(obs[None, :], training=False)[0]))

    def act_batch(self, obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
        q = np.asarray(self.q(obs, training=False)) - (1.0 - masks) * 1e9
        return np.argmax(q, axis=1)
