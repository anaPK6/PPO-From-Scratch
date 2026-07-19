"""
trainer.py — Training loop for PPO threshold optimization
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .ppo_agent import PPOAgent, Trajectory
from typing import Dict, List


def collect_episode(agent, env, max_steps=30):
    traj = Trajectory()
    state = env.reset()
    for _ in range(max_steps):
        action, lp, val = agent.select_action(state)
        ns, reward, done, info = env.step(action)
        traj.states.append(state)
        traj.actions.append(action)
        traj.rewards.append(reward)
        traj.log_probs.append(lp)
        traj.values.append(val)
        traj.dones.append(done)
        state = ns
        if done: break
    return traj


def train(agent, env, n_episodes=300, update_every=5, verbose=True):
    history = {"rewards": [], "thresholds": [], "f1s": [], "aucs": []}
    batch = []
    for ep in range(n_episodes):
        traj = collect_episode(agent, env)
        ep_reward = sum(traj.rewards)
        history["rewards"].append(ep_reward)
        history["thresholds"].append(env.threshold)
        final_metrics = env.history[-1] if env.history else {}
        history["f1s"].append(final_metrics.get("f1", 0))
        history["aucs"].append(final_metrics.get("auc", 0))
        batch.append(traj)

        if (ep + 1) % update_every == 0:
            merged = Trajectory()
            for t in batch:
                merged.states.extend(t.states)
                merged.actions.extend(t.actions)
                merged.rewards.extend(t.rewards)
                merged.log_probs.extend(t.log_probs)
                merged.values.extend(t.values)
                merged.dones.extend(t.dones)
            agent.update(merged)
            batch = []

        if verbose and (ep + 1) % 50 == 0:
            avg = np.mean(history["rewards"][-50:])
            print(f"Ep {ep+1:4d} | AvgReward={avg:.3f} | Threshold={env.threshold:.3f} | F1={history['f1s'][-1]:.4f}")
    return history


def plot_results(history, env, save_path="ppo_threshold_results.png"):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Reward curve
    ax = axes[0, 0]
    r = history["rewards"]
    ax.plot(r, alpha=0.3, color="steelblue")
    if len(r) >= 20:
        ma = np.convolve(r, np.ones(20)/20, mode="valid")
        ax.plot(range(19, len(r)), ma, color="navy", lw=2)
    ax.set_title("Training Reward"); ax.set_xlabel("Episode"); ax.grid(alpha=0.3)

    # Threshold evolution
    ax = axes[0, 1]
    ax.plot(history["thresholds"], color="coral", lw=1.5)
    ax.axhline(y=0.5, color="gray", ls="--", label="Default (0.5)")
    ax.set_title("Learned Threshold"); ax.set_xlabel("Episode"); ax.legend(); ax.grid(alpha=0.3)

    # F1 evolution
    ax = axes[1, 0]
    ax.plot(history["f1s"], color="mediumseagreen", lw=1.5)
    ax.set_title("F1 Score Over Training"); ax.set_xlabel("Episode"); ax.grid(alpha=0.3)

    # Before vs After comparison
    ax = axes[1, 1]
    from sklearn.metrics import f1_score as f1_fn, roc_auc_score
    default_preds = (env.probas >= 0.5).astype(int)
    optimal_preds = (env.probas >= env.threshold).astype(int)
    metrics = {
        "F1 (default 0.5)": f1_fn(env.y_test, default_preds, zero_division=0),
        f"F1 (PPO {env.threshold:.3f})": f1_fn(env.y_test, optimal_preds, zero_division=0),
        "AUC (unchanged)": roc_auc_score(env.y_test, env.probas),
    }
    colors = ["#94a3b8", "#4ade80", "#38bdf8"]
    bars = ax.barh(list(metrics.keys()), list(metrics.values()), color=colors)
    for bar, val in zip(bars, metrics.values()):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2, f"{val:.4f}", va="center")
    ax.set_xlim(0, 1); ax.set_title("Before vs After PPO"); ax.grid(alpha=0.3, axis="x")

    plt.suptitle("PPO Decision Tree Threshold Optimization", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Results saved: {save_path}")
    return save_path, metrics
