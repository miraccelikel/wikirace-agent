"""Compare greedy navigation on the same short Turkish test games across text encoders."""
import numpy as np

import datasets
import training
from agents import IntroGreedyAgent, TitleGreedyAgent
from evaluate import paired_penalized_cost, run_agent
from pairs import random_pairs

COSTS = (0, 0.005, 0.01, 0.02, 0.025, 0.03, 0.05, 0.1, 0.2, 0.5)


def cost_curve(clicks, peeks):
    return {c: clicks + c * peeks for c in COSTS}


def main():
    graph, articles, _, _, splits = training.load_trained("trwiki")
    pairs = random_pairs(graph, 2000, np.random.default_rng(0), target_nodes=splits["test"], max_distance=3)
    reference = {}
    for text in datasets.EVAL_TEXTS["trwiki"]:
        info = datasets.load_information("trwiki", text, articles)
        for agent in (TitleGreedyAgent(), IntroGreedyAgent()):
            games = run_agent(graph, info, agent, pairs, 100, 0)
            reference.setdefault(agent.name, games)
            success = np.mean([g.reached for g in games])
            clicks = np.mean([g.clicks if g.reached else 100 for g in games])
            peeks = np.mean([g.peeks for g in games])
            diff, ci = paired_penalized_cost(games, reference[agent.name], 0.01, 100)
            print(f"{text} {agent.name}: success={success:.2%}, penalized clicks={clicks:.4f}, peeks={peeks:.4f}, "
                  f"cost at 0.01={clicks + 0.01 * peeks:.4f}, vs TF-IDF={diff:+.4f} +/- {ci:.4f}", flush=True)
            if peeks:
                print("Cost curve: " + ", ".join(f"{c:g}={v:.4f}" for c, v in cost_curve(clicks, peeks).items()))


if __name__ == "__main__":
    main()
