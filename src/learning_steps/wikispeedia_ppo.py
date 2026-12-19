"""RL learning step 4: the information-cost environment with 10 candidates and masked PPO on Wikispeedia.

The environment is peek_env.PeekEnv, the one Phase 5 moves to the Turkish graph. Title and intro scores
come from Wikispeedia's TF-IDF representation (as in Phase 2); there is no reward shaping here, because
the intro distance model used for shaping in Phase 5 exists only for the Turkish graph.

The agent is Maskable PPO from sb3-contrib: PPO that never picks an action the mask forbids (clicking an
empty candidate slot, peeking twice at the same candidate). One agent is trained for each c and compared
with never peeking, always peeking and the oracle (agents.OracleAgent) on the same evaluation pairs.

Two policies can be trained: "mlp", SB3's default MLP over the flat observation, and "candidate"
(candidate_policy.CandidatePolicy), which scores every candidate with the same small network. The first
trial with "mlp" and unscaled rewards never learned to use intro scores (docs/1-bilgi-maliyetli/ogrenme-basamaklari.md).
The candidate policy's inputs are standardised with peek_env.feature_scaling, measured on games of random
actions before training. Rewards are divided by reward_scale during training only: a lost game can cost up
to 100, and returns of that size make the critic's errors, and with them the policy updates, large.

On Wikispeedia the break-even cost of always peeking is c* ≈ 0.056 (docs/1-bilgi-maliyetli/asama2-kapi.md), so c =
0.01 favours
peeking, c = 0.05 is close to the break-even point and c = 0.2 favours never peeking.

Usage: python -m learning_steps.wikispeedia_ppo [--timesteps 300000] [--costs 0.01,0.05,0.2] [--seed 0]
       [--policy candidate|mlp] [--reward-scale 100] [--save models/ppo]
"""
import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch as th
from sb3_contrib import MaskablePPO

from agents import IntroGreedyAgent, OracleAgent, TitleGreedyAgent
from candidate_policy import CandidatePolicy
from evaluate import paired_penalized_cost, run_agent, summarize_games
from pairs import random_pairs
from peek_env import PeekEnv, feature_scaling

MAX_CLICKS = 100
POLICIES = {"mlp": "MlpPolicy", "candidate": CandidatePolicy}


@dataclass
class PolicyGame:
    """One evaluation game of a trained policy, in the form evaluate.paired_penalized_cost reads."""

    clicks: int
    peeks: int
    reached: bool


def make_env(graph, information, c: float, train_nodes: np.ndarray, seed: int) -> PeekEnv:
    def sample(rng: np.random.Generator) -> tuple[int, int]:
        start, target = rng.choice(train_nodes, 2, replace=False)
        return int(start), int(target)

    return PeekEnv(graph, information, c, sample, max_clicks=MAX_CLICKS, seed=seed)


def train(env: PeekEnv, timesteps: int, seed: int, tensorboard: Path | None = None, policy: str = "candidate",
          reward_scale: float = 100.0) -> MaskablePPO:
    """Maskable PPO with Stable-Baselines3's defaults, except gamma = 0.999: a game's penalty for failing can
    come 100 clicks after the decision that caused it, and gamma = 0.99 would shrink it to a third."""
    kwargs = {}
    if policy == "candidate":
        loc, scale = feature_scaling(env, seed=seed)
        kwargs["policy_kwargs"] = {"feature_loc": loc, "feature_scale": scale}
    scaled = gym.wrappers.TransformReward(env, lambda r: r / reward_scale)
    model = MaskablePPO(POLICIES[policy], scaled, gamma=0.999, seed=seed, verbose=0, device="cpu",
                        tensorboard_log=str(tensorboard) if tensorboard else None, **kwargs)
    model.learn(total_timesteps=timesteps, tb_log_name=f"{policy}_c{env.c:g}")
    return model


def evaluate_model(env: PeekEnv, model: MaskablePPO, pairs) -> dict:
    """Plays every evaluation pair once with the deterministic policy; "games" keeps every game for paired tests."""
    games = []
    for start, target in zip(pairs.starts.tolist(), pairs.targets.tolist(), strict=True):
        obs, info = env.reset(options={"start": start, "target": target})
        done = info["done"]
        while not done:
            action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
            obs, _, done, _, _ = env.step(int(action))
        games.append(PolicyGame(env.clicks, env.peeks, env.reached))
    cost = [(g.clicks if g.reached else env.max_clicks) + env.c * g.peeks for g in games]
    return {"cost": float(np.mean(cost)), "success": float(np.mean([g.reached for g in games])),
            "peeks": float(np.mean([g.peeks for g in games])), "games": games}


def main(argv: list[str] | None = None) -> None:
    from data import wikispeedia
    from information import TfidfInformation

    parser = argparse.ArgumentParser(description="RL öğrenme basamağı 4: Wikispeedia'da eylem maskeli PPO")
    parser.add_argument("--timesteps", type=int, default=300_000, help="her c için ortamla etkileşim adımı")
    parser.add_argument("--costs", default="0.01,0.05,0.2", help="göz atma maliyetleri c, virgülle ayrılmış")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pairs", type=int, default=1000, help="değerlendirme çifti sayısı")
    parser.add_argument("--policy", choices=sorted(POLICIES), default="candidate",
                        help="candidate: her adayı aynı ağla puanlayan politika; mlp: düz gözlem üstünde MLP")
    parser.add_argument("--reward-scale", type=float, default=100.0, help="eğitimde ödüller buna bölünür")
    parser.add_argument("--tensorboard", type=Path, help="eğitim eğrilerinin yazılacağı klasör")
    parser.add_argument("--save", type=Path, help="eğitilen modellerin yazılacağı klasör (c başına bir dosya)")
    parser.add_argument("--eval-seed", type=int, default=10_000,
                        help="değerlendirme çiftlerinin tohumu; bütün eğitim tohumları aynı çiftlerde ölçülür")
    parser.add_argument("--threads", type=int, default=4,
                        help="PyTorch iş parçacığı sayısı; sonuç buna bağlı olduğu için sabitlenir")
    args = parser.parse_args(argv)
    # The thread count changes the order of floating-point sums, and PPO training amplifies such differences
    # into a different policy: the same seed reproduces a result only with the same thread count.
    th.set_num_threads(args.threads)

    graph, articles = wikispeedia.build_graph()
    information = TfidfInformation(*wikispeedia.load_title_intro_tfidf(articles))
    core = graph.largest_scc()
    pairs = random_pairs(graph, args.pairs, np.random.default_rng(args.eval_seed))
    print(f"Wikispeedia · {len(core)} maddelik bileşen · {len(pairs)} değerlendirme çifti · "
          f"{args.timesteps} adım × c · politika {args.policy} · ödül ölçeği {args.reward_scale:g} · tohum {args.seed}",
          f"· değerlendirme tohumu {args.eval_seed} · {args.threads} iş parçacığı", flush=True)

    baselines = {name: run_agent(graph, information, agent, pairs, MAX_CLICKS, args.seed)
                 for name, agent in [("hiç bakmayan", TitleGreedyAgent()), ("hep bakan", IntroGreedyAgent()),
                                     ("kâhin", OracleAgent(information))]}
    print(f"\n{'c':>6}  {'hiç bakmayan':>13}  {'hep bakan':>10}  {'kâhin':>7}  {'PPO':>7}  {'PPO − hiç bakmayan':>19}  "
          f"{'PPO − hep bakan':>16}  {'başarı PPO':>10}  "
          f"{'göz atma/oyun PPO':>18}  {'eğitim':>8}", flush=True)
    for c in [float(x) for x in args.costs.split(",")]:
        reference = {name: summarize_games(name, results, pairs.distances, [c], MAX_CLICKS).penalized_costs[c]
                     for name, results in baselines.items()}
        env = make_env(graph, information, c, core, args.seed)
        started = time.perf_counter()
        model = train(env, args.timesteps, args.seed, args.tensorboard, args.policy, args.reward_scale)
        elapsed = time.perf_counter() - started
        if args.save:
            model.save(args.save / f"{args.policy}_c{c:g}_seed{args.seed}")
        result = evaluate_model(env, model, pairs)
        gaps = [paired_penalized_cost(result["games"], baselines[name], c, MAX_CLICKS)
                for name in ("hiç bakmayan", "hep bakan")]
        gap_text = [f"{mean:+.2f} ± {half:.2f}" for mean, half in gaps]
        print(f"{c:>6g}  {reference['hiç bakmayan']:>13.2f}  {reference['hep bakan']:>10.2f}  "
              f"{reference['kâhin']:>7.2f}  {result['cost']:>7.2f}  {gap_text[0]:>19}  {gap_text[1]:>16}  "
              f"{result['success']:>10.1%}  "
              f"{result['peeks']:>18.1f}  {elapsed:>6.0f} sn", flush=True)
    print("\nDeğerler cezalı maliyettir (düşük olan iyi; kazanılamayan oyun 100 tıklama). Farklar aynı çiftlerde\n"
          "eşleştirilmiş, ± %95 güven aralığı; eksi değer PPO'nun daha ucuz olduğunu gösterir.")


if __name__ == "__main__":
    main()
