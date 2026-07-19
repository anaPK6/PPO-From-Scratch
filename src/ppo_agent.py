"""
ppo_agent.py — PPO from scratch (NumPy only)

Proximal Policy Optimization for discrete action spaces.
No external RL libraries — demonstrates deep understanding of:
  - Policy gradients with clipped surrogate objective
  - GAE (Generalized Advantage Estimation)
  - Actor-Critic architecture
"""
import numpy as np
from typing import List, Tuple, Dict
from dataclasses import dataclass, field


@dataclass
class Trajectory:
    states: List[np.ndarray] = field(default_factory=list)
    actions: List[int] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    log_probs: List[float] = field(default_factory=list)
    values: List[float] = field(default_factory=list)
    dones: List[bool] = field(default_factory=list)


class NeuralNetwork:
    def __init__(self, in_dim, hid_dim, out_dim, seed=42):
        rng = np.random.RandomState(seed)
        self.W1 = rng.randn(in_dim, hid_dim) * np.sqrt(2.0 / in_dim)
        self.b1 = np.zeros(hid_dim)
        self.W2 = rng.randn(hid_dim, out_dim) * np.sqrt(2.0 / hid_dim)
        self.b2 = np.zeros(out_dim)

    def forward(self, x):
        self.x = x
        self.h = np.tanh(x @ self.W1 + self.b1)
        self.out = self.h @ self.W2 + self.b2
        return self.out


class PPOAgent:
    def __init__(self, state_dim, action_dim, hidden_dim=64, lr=3e-3,
                 gamma=0.99, gae_lambda=0.95, clip_epsilon=0.2, seed=42):
        self.action_dim = action_dim
        self.lr = lr; self.gamma = gamma; self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.policy_net = NeuralNetwork(state_dim, hidden_dim, action_dim, seed)
        self.value_net = NeuralNetwork(state_dim, hidden_dim, 1, seed + 1)
        self.rng = np.random.RandomState(seed)
        self.history = []

    def _softmax(self, logits):
        e = np.exp(logits - np.max(logits))
        return e / e.sum()

    def select_action(self, state):
        logits = self.policy_net.forward(state)
        probs = self._softmax(logits)
        action = self.rng.choice(self.action_dim, p=probs)
        return int(action), float(np.log(probs[action] + 1e-8)), float(self.value_net.forward(state)[0])

    def get_action_probs(self, state):
        return self._softmax(self.policy_net.forward(state))

    def compute_gae(self, traj):
        rewards = np.array(traj.rewards)
        values = np.array(traj.values)
        dones = np.array(traj.dones, dtype=float)
        T = len(rewards)
        advantages = np.zeros(T)
        last_gae = 0.0
        for t in reversed(range(T)):
            nv = 0.0 if t == T - 1 else values[t + 1]
            delta = rewards[t] + self.gamma * nv * (1 - dones[t]) - values[t]
            advantages[t] = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * last_gae
            last_gae = advantages[t]
        return advantages, advantages + values

    def update(self, traj, n_epochs=4):
        advs, rets = self.compute_gae(traj)
        if len(advs) > 1:
            advs = (advs - advs.mean()) / (advs.std() + 1e-8)
        states = np.array(traj.states)
        actions = np.array(traj.actions)
        old_lps = np.array(traj.log_probs)

        for _ in range(n_epochs):
            for i in range(len(states)):
                logits = self.policy_net.forward(states[i])
                probs = self._softmax(logits)
                new_lp = np.log(probs[actions[i]] + 1e-8)
                value = self.value_net.forward(states[i])[0]
                ratio = np.exp(new_lp - old_lps[i])
                self._update_policy(states[i], actions[i], advs[i], probs, ratio)
                self._update_value(states[i], rets[i], value)

        self.history.append({"mean_reward": float(np.sum(traj.rewards))})

    def _update_policy(self, state, action, adv, probs, ratio):
        """Apply the gradient of the PPO clipped surrogate objective.

        L_CLIP = min( ratio * A , clip(ratio, 1-eps, 1+eps) * A ).

        The gradient of ratio w.r.t. the policy logits is  ratio * (e_a - probs),
        where e_a is the one-hot of the taken action. The `min` and `clip` mean the
        surrogate contributes NO gradient when the ratio has moved outside the trust
        region in the direction that would keep increasing the objective — this is
        exactly what stops PPO from taking destructively large policy steps. We
        replicate that gating explicitly below (vanilla policy gradient does not).
        """
        eps = self.clip_epsilon
        # Is the clipped branch active (i.e. does clipping cap the objective)?
        if adv >= 0:
            # Objective increases with ratio; clip caps it at 1+eps. No gradient
            # once ratio exceeds the ceiling.
            use_grad = ratio <= (1 + eps)
        else:
            # Objective increases as ratio drops; clip floors it at 1-eps.
            use_grad = ratio >= (1 - eps)
        if not use_grad:
            return  # clipped: skip the policy step for this sample

        # d ratio / d logits = ratio * (one_hot(action) - probs)
        dlogits = -probs.copy()
        dlogits[action] += 1.0
        grad = dlogits * ratio * adv * self.lr
        self.policy_net.W2 += np.outer(self.policy_net.h, grad)
        self.policy_net.b2 += grad
        gh = grad @ self.policy_net.W2.T * (1 - self.policy_net.h ** 2)
        self.policy_net.W1 += np.outer(state, gh)
        self.policy_net.b1 += gh

    def _update_value(self, state, target, predicted):
        g = (predicted - target) * self.lr * 0.5
        self.value_net.W2 -= self.value_net.h.reshape(-1, 1) * g
        self.value_net.b2 -= g
        gh = (self.value_net.W2.flatten() * g) * (1 - self.value_net.h ** 2)
        self.value_net.W1 -= np.outer(state, gh)
        self.value_net.b1 -= gh
