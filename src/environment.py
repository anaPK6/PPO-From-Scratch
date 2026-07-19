"""
environment.py — Decision Tree Threshold Optimization Environment

The agent learns to adjust the decision threshold of a sklearn DecisionTree
to maximize AUC-ROC. Instead of using the default 0.5 threshold,
PPO learns the optimal threshold per dataset.

State:  [current_threshold, current_auc, precision, recall, f1, fpr, fnr]
Action: discrete — shift threshold by [-0.1, -0.05, -0.01, 0, +0.01, +0.05, +0.1]
Reward: change in AUC-ROC after threshold adjustment
"""
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict


class DecisionTreeThresholdEnv:
    """
    RL Environment: optimize decision tree prediction threshold.

    WHY this matters:
    - Default threshold of 0.5 is rarely optimal
    - In imbalanced datasets, a lower threshold catches more positives
    - In cost-sensitive scenarios, threshold directly impacts business value
    - PPO learns the optimal threshold automatically
    """

    THRESHOLD_ACTIONS = [-0.10, -0.05, -0.01, 0.0, +0.01, +0.05, +0.10]

    def __init__(self, n_samples=2000, n_features=10, class_weight=0.3, seed=42):
        self.action_space = len(self.THRESHOLD_ACTIONS)
        self.observation_space = 7  # [threshold, auc, precision, recall, f1, fpr, fnr]
        self.seed = seed

        # Generate imbalanced dataset
        X, y = make_classification(
            n_samples=n_samples, n_features=n_features,
            n_informative=5, n_redundant=2,
            weights=[1 - class_weight, class_weight],
            random_state=seed, flip_y=0.05,
        )
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.3, random_state=seed, stratify=y
        )

        # Train base decision tree
        self.tree = DecisionTreeClassifier(max_depth=5, random_state=seed)
        self.tree.fit(self.X_train, self.y_train)
        self.probas = self.tree.predict_proba(self.X_test)[:, 1]

        # F1 at the default 0.5 threshold — the baseline the agent must beat.
        default_preds = (self.probas >= 0.5).astype(int)
        self.default_f1 = f1_score(self.y_test, default_preds, zero_division=0)

        # State
        self.threshold = 0.5
        self.step_count = 0
        self.max_steps = 30
        self.best_f1 = 0.0
        self.history = []

    def _get_metrics(self) -> Dict:
        preds = (self.probas >= self.threshold).astype(int)
        auc = roc_auc_score(self.y_test, self.probas)
        prec = precision_score(self.y_test, preds, zero_division=0)
        rec = recall_score(self.y_test, preds, zero_division=0)
        f1 = f1_score(self.y_test, preds, zero_division=0)
        fpr = ((preds == 1) & (self.y_test == 0)).sum() / max((self.y_test == 0).sum(), 1)
        fnr = ((preds == 0) & (self.y_test == 1)).sum() / max((self.y_test == 1).sum(), 1)
        return {"auc": auc, "precision": prec, "recall": rec, "f1": f1, "fpr": fpr, "fnr": fnr}

    def _get_obs(self) -> np.ndarray:
        m = self._get_metrics()
        return np.array([self.threshold, m["auc"], m["precision"],
                        m["recall"], m["f1"], m["fpr"], m["fnr"]], dtype=np.float32)

    def reset(self) -> np.ndarray:
        self.threshold = 0.5
        self.step_count = 0
        self.best_f1 = self._get_metrics()["f1"]
        self.history = [{"step": 0, "threshold": 0.5, **self._get_metrics()}]
        return self._get_obs()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        old_metrics = self._get_metrics()

        # Apply threshold shift
        shift = self.THRESHOLD_ACTIONS[action]
        self.threshold = np.clip(self.threshold + shift, 0.05, 0.95)
        self.step_count += 1

        new_metrics = self._get_metrics()

        # Dense shaping: reward the step-to-step change in F1 (telescopes to the
        # overall improvement over the episode).
        reward = (new_metrics["f1"] - old_metrics["f1"]) * 10

        # Absolute-position signal: reward how far the CURRENT threshold's F1 beats
        # the default-0.5 baseline. Unlike a pure delta reward, this directly
        # incentivises the agent to *reach and stay at* a genuinely better
        # threshold rather than merely make locally-improving moves.
        reward += (new_metrics["f1"] - self.default_f1) * 5

        # One-off bonus each time it sets a new best F1 within the episode.
        if new_metrics["f1"] > self.best_f1:
            reward += 1.0
            self.best_f1 = new_metrics["f1"]

        done = self.step_count >= self.max_steps

        self.history.append({
            "step": self.step_count,
            "threshold": round(self.threshold, 4),
            "action": shift,
            **{k: round(v, 4) for k, v in new_metrics.items()},
        })

        return self._get_obs(), float(reward), done, new_metrics
