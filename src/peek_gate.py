"""Classifier-gated peeking (Phase 5, step 2): a learned rule for when to peek, tested on the gate's games.

The learnability classifier (learnability.py) predicts from the pre-peek observation the probability that
peeking at this page leads to a strictly better click. The gated agent peeks only where that probability is
above θ, and then either at all candidates (mode "all", the always-peek agent's step) or at the first three
in title order (mode "top3"), clicking the best intro prediction; elsewhere it clicks the title ranking's first
candidate. θ = ∞ is the never-peek agent.

θ and the mode are chosen for each c on validation-target pairs (shortest path <= 3; drawn with their own
generator, so they are not the games whose states stopped the classifier's training), then the chosen agents
are played once on the gate's test pairs and compared, paired, with the gate reference for each c (the agent
the Phase 5 gate decision fixed: the threshold rule with τ = 0.5 for c = 0.005 and 0.01, τ = 0.2 for c = 0.02,
never-peek for c = 0.03).

A game's behaviour depends on θ and the mode but not on c, so each setting is played once and its cost computed
for every c. Settings are played in parallel processes.

If a fixed learned rule like this beats the reference, the observation carries enough to pass the gate and the
RL agent has a concrete target; if not, RL needs more than better peek timing on the never-peek path.
"""
import argparse
import os
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgb
import numpy as np

from agents import ThresholdAgent, TitleGreedyAgent
from evaluate import run_agent
from game import N_CANDIDATES, GameState
from learnability import MAX_CLICKS, States, observation_names, state_features, train_classifier
from pairs import random_pairs

COSTS = (0.005, 0.01, 0.02, 0.03)
MODES = {"all": N_CANDIDATES, "top3": 3}
PEEK_SHARES = (0.025, 0.05, 0.1, 0.2, 0.35, 0.5)  # θ grid: these shares of validation states would be gated
# Gate reference agent per c (decision of 8 Dec 2026, measured on the same test pairs)
REFERENCE = {0.005: ("threshold τ=0.5", 0.5), 0.01: ("threshold τ=0.5", 0.5), 0.02: ("threshold τ=0.2", 0.2),
             0.03: ("never-peek", 0.0)}


class GatedPeekAgent:
    """Peeks where the classifier's probability of a helpful peek is above θ (see the module docstring)."""

    sees_all_links = False

    def __init__(self, classifier: lgb.Booster, information, log_degree: np.ndarray, theta: float, mode: str,
                 k: int = N_CANDIDATES):
        self.classifier = classifier
        self.information = information
        self.log_degree = log_degree
        self.theta = theta
        self.n_peek = MODES[mode]
        self.k = k
        self.name = f"gate θ={theta:.3g} {mode}"

    def probability(self, state: GameState) -> float:
        page = np.array([state.current])
        page_score = float(self.information.intro_scores(page, state.target, state.current, state.clicks)[0])
        features = state_features(state.title_scores, self.log_degree[state.candidates], page_score, state.clicks,
                                  self.k)
        return float(self.classifier.predict(features[None, :], num_threads=1)[0])

    def act(self, state: GameState, peek: Callable[[int], float]) -> int:
        if len(state.candidates) < 2 or self.probability(state) <= self.theta:
            return 0
        shown = min(self.n_peek, len(state.candidates))
        return int(np.argmax([peek(i) for i in range(shown)]))  # ties go to the earlier title rank


# --- Parallel play: each worker loads the data once --------------------------------------------------------
_worker: dict = {}


def validation_pairs(graph, splits: dict[str, np.ndarray], n_pairs: int, seed: int, max_distance: int):
    """Phase 5 tuning pairs: validation targets, their own generator [seed, 3]."""
    return random_pairs(graph, n_pairs, np.random.default_rng([seed, 3]), target_nodes=splits["validation"],
                        max_distance=max_distance)


def gate_pairs(graph, splits: dict[str, np.ndarray], sizes: dict[str, int], seed: int, max_distance: int) -> dict:
    """Tuning pairs on validation targets (own generator) and the gate's test pairs (wikirace eval's generator)."""
    return {
        "validation": validation_pairs(graph, splits, sizes["validation"], seed, max_distance),
        "test": random_pairs(graph, sizes["test"], np.random.default_rng(seed), target_nodes=splits["test"],
                             max_distance=max_distance),
    }


def _init_worker(classifier_path: str, sizes: dict[str, int], seed: int, max_distance: int) -> None:
    import training

    graph, _articles, information, _meta, splits = training.load_trained("trwiki")
    _worker.update(
        graph=graph,
        information=information,
        classifier=lgb.Booster(model_file=classifier_path),
        log_degree=np.log1p(graph.out_degree()).astype(np.float32),
        pairs=gate_pairs(graph, splits, sizes, seed, max_distance),
        seed=seed,
    )


def _make_agent(setting: tuple):
    kind = setting[0]
    if kind == "gate":
        _, theta, mode = setting
        return GatedPeekAgent(_worker["classifier"], _worker["information"], _worker["log_degree"], theta, mode)
    if kind == "threshold":
        return ThresholdAgent(setting[1])
    return TitleGreedyAgent()


def _play(task: tuple[str, tuple]) -> tuple[str, tuple, np.ndarray, np.ndarray]:
    """(split, setting, penalized clicks per game, peeks per game)."""
    split, setting = task
    results = run_agent(_worker["graph"], _worker["information"], _make_agent(setting), _worker["pairs"][split],
                        MAX_CLICKS, _worker["seed"])
    clicks = np.array([r.clicks if r.reached else MAX_CLICKS for r in results], dtype=np.float64)
    peeks = np.array([r.peeks for r in results], dtype=np.float64)
    return split, setting, clicks, peeks


def label(setting: tuple) -> str:
    if setting[0] == "gate":
        return f"kapılı θ={setting[1]:.3f} {setting[2]}"
    if setting[0] == "threshold":
        return f"eşik τ={setting[1]:g}"
    return "hiç göz atmayan"


class Games:
    """Per-game penalized clicks (a lost game counts MAX_CLICKS) and peeks of one setting."""

    def __init__(self, clicks: np.ndarray, peeks: np.ndarray):
        self.clicks, self.peeks = clicks, peeks

    def penalized(self, c: float) -> np.ndarray:
        return self.clicks + c * self.peeks

    def cost(self, c: float) -> float:
        return float(self.penalized(c).mean())


def paired_difference(a: Games, b: Games, c: float) -> tuple[float, float]:
    """Mean penalized cost difference a - b on the same pairs and its 95% half-width (as in evaluate.py)."""
    diff = a.penalized(c) - b.penalized(c)
    return float(diff.mean()), float(1.96 * diff.std(ddof=1) / np.sqrt(len(diff)))


def main(argv: list[str] | None = None) -> None:
    import datasets

    parser = argparse.ArgumentParser(description="Sınıflandırıcıyla göz atan ajan: θ doğrulamada seçilir, kapının "
                                                 "test oyunlarında referansla karşılaştırılır (5. aşama)")
    parser.add_argument("--validation-pairs", type=int, default=2000)
    parser.add_argument("--test-pairs", type=int, default=2000)
    parser.add_argument("--max-distance", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 2)))
    parser.add_argument("--states", default="learnability_d3_s0_3000_1000_2000",
                        help="python -m learnability'nin kaydettiği durum klasörü (sınıflandırıcının eğitim verisi)")
    args = parser.parse_args(argv)

    states_dir = datasets.model_dir("trwiki") / args.states
    train, valid = States.load(states_dir / "train.npz"), States.load(states_dir / "validation.npz")
    classifier = train_classifier(train.observation, train.helps, valid.observation, valid.helps,
                                  observation_names(), args.seed)
    classifier_path = states_dir / "gate_classifier.txt"
    classifier.save_model(str(classifier_path), num_iteration=classifier.best_iteration)
    # θ grid from the classifier's probabilities on the stored validation states
    probabilities = classifier.predict(valid.observation, num_iteration=classifier.best_iteration)
    thetas = [float(np.quantile(probabilities, 1 - share)) for share in PEEK_SHARES]
    print(f"Sınıflandırıcı: {classifier.best_iteration} ağaç · θ ızgarası (doğrulama durumlarının "
          f"{', '.join(f'%{100 * s:g}' for s in PEEK_SHARES)}'i): {', '.join(f'{t:.3f}' for t in thetas)}")

    sizes = {"validation": args.validation_pairs, "test": args.test_pairs}
    settings = [("never",)] + [("gate", t, m) for m in MODES for t in thetas]
    started = time.perf_counter()
    games: dict[tuple[str, tuple], Games] = {}
    with ProcessPoolExecutor(args.workers, initializer=_init_worker,
                             initargs=(str(classifier_path), sizes, args.seed, args.max_distance)) as pool:
        print(f"\nDoğrulama: {len(settings)} ayar × {args.validation_pairs} oyun ({args.workers} süreç)", flush=True)
        for split, setting, clicks, peeks in pool.map(_play, [("validation", s) for s in settings]):
            games[(split, setting)] = Games(clicks, peeks)
            print(f"  {label(setting):28s} cezalı tıklama {clicks.mean():6.2f} · göz atma {peeks.mean():6.2f} · "
                  f"{time.perf_counter() - started:5.0f} sn", flush=True)

        chosen = {c: min(settings, key=lambda s, c=c: games[("validation", s)].cost(c)) for c in COSTS}
        print("\nDoğrulamada seçilen: " + ", ".join(f"c={c:g}: {label(s)}" for c, s in chosen.items()))

        references = {("threshold", 0.5), ("threshold", 0.2), ("never",)}
        test_settings = sorted(set(chosen.values()) | references, key=str)
        print(f"\nTest: {len(test_settings)} ayar × {args.test_pairs} oyun", flush=True)
        for split, setting, clicks, peeks in pool.map(_play, [("test", s) for s in test_settings]):
            games[(split, setting)] = Games(clicks, peeks)
            print(f"  {label(setting):28s} cezalı tıklama {clicks.mean():6.2f} · göz atma {peeks.mean():6.2f} · "
                  f"{time.perf_counter() - started:5.0f} sn", flush=True)

    print(f"\ntrwiki · kapı test oyunları · {args.test_pairs} çift · en kısa yol ≤ {args.max_distance} · "
          f"tohum {args.seed}")
    print(f"{'c':>6s} {'kapılı ajan (doğrulamada seçilen)':34s} {'maliyet':>8s} {'referans':22s} {'maliyet':>8s} "
          f"{'fark (± %95 GA)':>18s}")
    for c in COSTS:
        name, tau = REFERENCE[c]
        reference = ("never",) if tau == 0 else ("threshold", tau)
        agent, ref = games[("test", chosen[c])], games[("test", reference)]
        mean, half = paired_difference(agent, ref, c)
        print(f"{c:6g} {label(chosen[c]):34s} {agent.cost(c):8.2f} {name:22s} {ref.cost(c):8.2f} "
              f"{f'{mean:+.2f} ±{half:.2f}':>18s}")


if __name__ == "__main__":
    main()
