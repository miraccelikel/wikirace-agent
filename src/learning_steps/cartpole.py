"""RL learning step 1: train a PPO agent on CartPole with Stable-Baselines3.

CartPole is the classic first RL problem: a pole stands on a cart and the agent pushes the cart left or
right to keep it upright. The observation is four numbers (cart position and velocity, pole angle and
angular velocity), there are two actions, and every step the pole stays up gives reward 1. An episode
ends when the pole falls or after 500 steps, so the best possible return is 500.

The step shows the full loop the project's RL agent will use later: an environment with the Gymnasium
interface, an agent trained by interaction, evaluation on separate episodes and training curves in
TensorBoard.

Usage: python -m learning_steps.cartpole [--timesteps 50000] [--seed 0] [--tensorboard runs/cartpole]
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

ENV_ID = "CartPole-v1"
SOLVED = 475  # Gymnasium's threshold for CartPole-v1


@dataclass
class Evaluation:
    mean: float
    std: float
    returns: list[float]


def evaluate(policy, episodes: int, seed: int) -> Evaluation:
    """Plays whole episodes and returns the episode returns; policy(observation) -> action.

    Every episode starts from its own seed (seed, seed + 1, ...), so two policies evaluated with the same
    seed face exactly the same starting states.
    """
    env = gym.make(ENV_ID)
    returns = []
    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + episode)
        total, done = 0.0, False
        while not done:
            observation, reward, terminated, truncated, _ = env.step(policy(observation))
            total += float(reward)
            done = terminated or truncated
        returns.append(total)
    env.close()
    return Evaluation(float(np.mean(returns)), float(np.std(returns)), returns)


def random_policy(seed: int):
    """Baseline: pushes the cart left or right at random."""
    rng = np.random.default_rng(seed)
    return lambda observation: int(rng.integers(2))


def train(timesteps: int, seed: int, tensorboard: Path | None = None) -> PPO:
    """PPO with Stable-Baselines3's default settings; the seed fixes the network and the environment."""
    env = gym.make(ENV_ID)
    model = PPO("MlpPolicy", env, seed=seed, verbose=0, device="cpu",
                tensorboard_log=str(tensorboard) if tensorboard else None)
    model.learn(total_timesteps=timesteps)
    env.close()
    return model


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="RL öğrenme basamağı 1: CartPole üzerinde PPO")
    parser.add_argument("--timesteps", type=int, default=50_000, help="eğitimde ortamla etkileşim adımı sayısı")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=20, help="değerlendirme bölüm sayısı")
    parser.add_argument("--tensorboard", type=Path, help="eğitim eğrilerinin yazılacağı klasör")
    args = parser.parse_args(argv)

    eval_seed = 10_000 + args.seed  # evaluation episodes differ from the training episodes
    baseline = evaluate(random_policy(args.seed), args.episodes, eval_seed)
    print(f"Rastgele politika: ortalama getiri {baseline.mean:.1f} ± {baseline.std:.1f}")

    model = train(args.timesteps, args.seed, args.tensorboard)
    trained = evaluate(lambda obs: int(model.predict(obs, deterministic=True)[0]), args.episodes, eval_seed)
    print(f"PPO ({args.timesteps} adım, tohum {args.seed}): ortalama getiri {trained.mean:.1f} ± {trained.std:.1f} "
          f"({'çözüldü' if trained.mean >= SOLVED else 'çözülmedi'}; eşik {SOLVED}, en fazla 500)")


if __name__ == "__main__":
    main()
