# Reinforcement Learning-Inspired Decision Optimization

PPO (Proximal Policy Optimization) agent built **from scratch with NumPy** — applied to reward-based decision optimization problems across varying reward structures.

## Architecture

```
┌─────────────────────────────────────────┐
│             PPO Agent                    │
│                                          │
│   Policy Network (Actor)                 │
│   ┌──────────────────────────────┐      │
│   │ State → Hidden (tanh) → π(a|s) │    │
│   └──────────────────────────────┘      │
│                                          │
│   Value Network (Critic)                 │
│   ┌──────────────────────────────┐      │
│   │ State → Hidden (tanh) → V(s)   │    │
│   └──────────────────────────────┘      │
│                                          │
│   PPO-Clip Objective:                    │
│   L = min(r(θ)A, clip(r(θ), 1±ε)A)     │
│                                          │
│   + Entropy Bonus (exploration)          │
│   + GAE Advantage Estimation             │
└─────────────────────────────────────────┘
         │                    │
         ▼                    ▼
  ┌──────────────┐   ┌──────────────────┐
  │ Multi-Armed  │   │ Decision Tree    │
  │ Bandit       │   │ Environment      │
  │ (contextual) │   │ (sequential)     │
  └──────────────┘   └──────────────────┘
```

## Key Components

| Component       | Description                                        |
|-----------------|----------------------------------------------------|
| PPO Agent       | From-scratch PPO with clipped objective + GAE      |
| Neural Network  | 2-layer MLP with tanh activation, Xavier init      |
| Multi-Armed Bandit | Contextual bandit with Gaussian reward distributions |
| Decision Tree Env  | Sequential binary decisions with depth-dependent rewards |
| Trainer         | Episode collection, batch updates, evaluation      |

## Experiments

1. **Bandit Optimization**: Agent learns to select optimal arms based on context
2. **Decision Tree Navigation**: Agent learns optimal paths through a reward tree
3. **Reward Structure Comparison**: Same agent trained under different reward scales

## Setup

```bash
pip install -r requirements.txt  # Only numpy and matplotlib needed!
```

## Project Structure

```
├── src/
│   ├── environment.py   # MultiArmedBandit + DecisionTreeEnv
│   ├── ppo_agent.py     # PPO from scratch (NumPy only)
│   └── trainer.py       # Training loop + visualization
├── notebook.ipynb       # Full experiment walkthrough
├── requirements.txt
└── README.md
```

## No External RL Libraries

This implementation uses **only NumPy** — no Gym, Stable-Baselines, or PyTorch. This demonstrates deep understanding of PPO internals: policy gradients, GAE, clipped objectives, and neural network backpropagation.
