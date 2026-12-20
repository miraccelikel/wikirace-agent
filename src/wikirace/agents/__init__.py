"""Deterministic policies for the frozen v1 decision space."""

from collections.abc import Callable
from pathlib import Path

from nav_env import DecisionPoint, decision_features, fixed_policy, observation

Policy = Callable[[DecisionPoint], int]


def load_policy(agent: str, seed: int, verify: Callable[[str], Path]) -> Policy:
    if agent == "n4":
        return fixed_policy("a0")
    if agent == "b":
        from lightgbm import Booster

        model = Booster(model_file=str(verify("b")))

        def select(point):
            row = decision_features(point).reshape(1, -1)
            return int(model.predict(row, num_threads=1)[0] > 0.5)

        return select
    if agent != "ppo_v1" or seed not in (0, 1, 2):
        raise ValueError("Choose n4, b or ppo_v1 (seed 0, 1 or 2)")
    from stable_baselines3 import PPO

    policy = PPO.load(verify(f"ppo_v1_{seed}"), device="cpu")

    def predict(point):
        action, _ = policy.predict(observation(decision_features(point)), deterministic=True)
        return int(action.item())

    return predict
