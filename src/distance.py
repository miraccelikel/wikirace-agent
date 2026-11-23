"""Title and intro distance models (Phase 4, items 3 and 4).

Both LightGBM models predict the same quantity: the shortest path length to the target
left after clicking a candidate. The title model sees only the free information; the
intro model also sees the information revealed by peeking (features.py). BFS distances
are used only as labels; they never enter the agent's observation.

Samples are collected from games played on pairs whose target is in the given split
(train / validation / test): the agent follows the title score and with probability ε
picks a random one of the 10 candidates, so states on both good and bad paths are seen.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np

from features import FeatureBuilder
from game import N_CANDIDATES
from graph import Graph
from information import Information
from pairs import Pairs

EPSILON = 0.3  # probability of a random candidate while collecting samples
MAX_ROLLOUT_CLICKS = 30
TRAIN_CANDIDATES = 100  # at most this many candidates per state in training (for pages with many links)
PARAMS = {
    "objective": "regression",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}


@dataclass
class State:
    current: int
    target: int
    step: int
    links: np.ndarray  # unvisited links (the target is not among them)


def collect_states(
    graph: Graph, information: Information, pairs: Pairs, seed: int, epsilon: float = EPSILON
) -> list[State]:
    """Decision states in games played under the information-cost rules.

    If the target's link is on the page there is no decision (the game clicks it); such states are skipped.
    """
    states = []
    for i in np.argsort(pairs.targets, kind="stable").tolist():
        rng = np.random.default_rng([seed, i])
        start, target = int(pairs.starts[i]), int(pairs.targets[i])
        path = [start]
        visited = np.zeros(graph.n_nodes, dtype=bool)
        visited[start] = True
        while len(path) - 1 < MAX_ROLLOUT_CLICKS:
            links = graph.neighbors(path[-1])
            links = links[~visited[links]]
            if links.size == 0 or np.any(links == target):
                break
            states.append(State(path[-1], target, len(path) - 1, links))
            order = np.argsort(-information.title_scores(links, target), kind="stable")[:N_CANDIDATES]
            chosen = int(links[order[0] if rng.random() >= epsilon else rng.choice(order)])
            path.append(chosen)
            visited[chosen] = True
    return states


@dataclass
class Examples:
    """Candidate rows; the candidates of a state are consecutive."""

    features: dict[str, np.ndarray]  # level -> (rows x features)
    distance: np.ndarray  # label: shortest path from the candidate to the target
    state: np.ndarray  # state index of the row
    target: np.ndarray  # target of the row
    current_distance: np.ndarray  # per state: shortest path from the current page to the target


def build_examples(
    builder: FeatureBuilder, graph: Graph, states: list[State], max_candidates: int | None, seed: int
) -> Examples:
    rng = np.random.default_rng(seed)
    intro_names, title_names = builder.names("intro"), builder.names("title")
    title_columns = [intro_names.index(name) for name in title_names]
    blocks, distances, state_ids, targets, current_distance = [], [], [], [], []
    cache: tuple[int, np.ndarray] | None = None
    for s, state in enumerate(states):
        if cache is None or cache[0] != state.target:
            cache = (state.target, graph.distances_to(state.target))
        candidates = state.links
        if max_candidates and len(candidates) > max_candidates:
            candidates = np.sort(rng.choice(candidates, max_candidates, replace=False))
        blocks.append(builder.build(state.current, candidates, state.target, state.step, "intro"))
        distances.append(cache[1][candidates])
        state_ids.append(np.full(len(candidates), s, dtype=np.int32))
        targets.append(np.full(len(candidates), state.target, dtype=np.int32))
        current_distance.append(cache[1][state.current])
    intro = np.concatenate(blocks)
    return Examples(
        {"title": intro[:, title_columns], "intro": intro},
        np.concatenate(distances).astype(np.float32),
        np.concatenate(state_ids),
        np.concatenate(targets),
        np.array(current_distance, dtype=np.int32),
    )


def train(train: Examples, validation: Examples, level: str, names: list[str], seed: int) -> lgb.Booster:
    """LightGBM regression that stops when the validation error stops improving."""
    train_set = lgb.Dataset(train.features[level], train.distance, feature_name=names, free_raw_data=False)
    valid_set = lgb.Dataset(validation.features[level], validation.distance, reference=train_set)
    return lgb.train(
        {**PARAMS, "seed": seed},
        train_set,
        num_boost_round=3000,
        valid_sets=[valid_set],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )


@dataclass
class Metrics:
    title_mae: float
    intro_mae: float
    mae_difference_ci: tuple[float, float]  # title - intro, cluster bootstrap over targets (95%)
    title_rmse: float
    intro_rmse: float
    recall_at_10: float  # the title model's top 10 candidates contain at least one good link
    baseline_recall_at_10: float  # ranking by TF-IDF title similarity only
    title_precision_at_1: float  # the title model's best candidate is a good link
    intro_precision_at_1: float  # the intro model's best among the title model's 10 candidates is a good link
    states: int


def evaluate(examples: Examples, title_pred: np.ndarray, intro_pred: np.ndarray, baseline_score: np.ndarray,
             seed: int, n_candidates: int = N_CANDIDATES) -> Metrics:
    """Good link: its distance to the target is one less than the current page's (it reduces the distance)."""
    title_error = np.abs(title_pred - examples.distance)
    intro_error = np.abs(intro_pred - examples.distance)

    # Cluster bootstrap over targets: rows with the same target are not independent
    unique_targets, target_index = np.unique(examples.target, return_inverse=True)
    sums = np.bincount(target_index, weights=title_error - intro_error, minlength=len(unique_targets))
    counts = np.bincount(target_index, minlength=len(unique_targets))
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(1000):
        sample = rng.integers(0, len(unique_targets), len(unique_targets))
        boot.append(sums[sample].sum() / counts[sample].sum())

    starts = np.flatnonzero(np.r_[True, np.diff(examples.state) != 0])
    ends = np.r_[starts[1:], len(examples.state)]
    hits = {"recall": [], "baseline": [], "title_top1": [], "intro_top1": []}
    for begin, end in zip(starts.tolist(), ends.tolist(), strict=True):
        good = examples.distance[begin:end] == examples.current_distance[examples.state[begin]] - 1
        if not good.any():
            continue
        top = np.argsort(title_pred[begin:end], kind="stable")[:n_candidates]
        baseline_top = np.argsort(-baseline_score[begin:end], kind="stable")[:n_candidates]
        hits["recall"].append(good[top].any())
        hits["baseline"].append(good[baseline_top].any())
        hits["title_top1"].append(good[top[0]])
        hits["intro_top1"].append(good[top[np.argmin(intro_pred[begin:end][top])]])
    return Metrics(
        title_mae=float(title_error.mean()),
        intro_mae=float(intro_error.mean()),
        mae_difference_ci=(float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))),
        title_rmse=float(np.sqrt(np.mean((title_pred - examples.distance) ** 2))),
        intro_rmse=float(np.sqrt(np.mean((intro_pred - examples.distance) ** 2))),
        recall_at_10=float(np.mean(hits["recall"])),
        baseline_recall_at_10=float(np.mean(hits["baseline"])),
        title_precision_at_1=float(np.mean(hits["title_top1"])),
        intro_precision_at_1=float(np.mean(hits["intro_top1"])),
        states=len(hits["recall"]),
    )


class ModelInformation:
    """Predictions of the distance models; score = -predicted distance (higher is better)."""

    def __init__(self, builder: FeatureBuilder, title_model: lgb.Booster, intro_model: lgb.Booster):
        self.builder = builder
        self.models = {"title": title_model, "intro": intro_model}

    def _scores(self, level: str, candidates: np.ndarray, target: int, current: int, step: int) -> np.ndarray:
        features = self.builder.build(current, candidates, target, step, level)
        return -self.models[level].predict(features, num_threads=1)

    def title_scores(self, candidates: np.ndarray, target: int, current: int = -1, step: int = 0) -> np.ndarray:
        return self._scores("title", candidates, target, current, step)

    def intro_scores(self, candidates: np.ndarray, target: int, current: int = -1, step: int = 0) -> np.ndarray:
        return self._scores("intro", candidates, target, current, step)


def save(directory: Path, title_model: lgb.Booster, intro_model: lgb.Booster, meta: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    title_model.save_model(directory / "title.txt")
    intro_model.save_model(directory / "intro.txt")
    (directory / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def load(directory: Path) -> tuple[lgb.Booster, lgb.Booster, dict]:
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    return (
        lgb.Booster(model_file=str(directory / "title.txt")),
        lgb.Booster(model_file=str(directory / "intro.txt")),
        meta,
    )
