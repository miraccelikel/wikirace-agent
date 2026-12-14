"""Learnability test before the RL agent (Phase 5, step 1).
Question: can the pre-peek observation predict when reading introductions improves the next click?
This diagnostic only covers states visited by the title-greedy policy.

States: the decision points of never-peek (title-greedy) games with the distance models, on short pairs
(shortest path <= 3 clicks, the Phase 5 gate's games), with train, validation and test targets kept apart. The
test pairs are the gate's test pairs (wikirace eval --text models --pairs 2000 --max-distance 3).

Labels (analysis only, from true BFS distances that no agent sees):
- changes: the always-peek agent would click another candidate than the title ranking's first
- helps: that candidate is strictly closer to the target than the first one
- gain: distance of the first candidate minus distance of the always-peek choice (one-step value of peeking)

Features:
- observation: exactly the RL observation before any peek (title scores, log degrees, number of candidates,
  current page's score, click count), plus the gaps between the first title score and the others
- extended: observation plus the raw text similarities behind the title model (per representation, for the
  top 3 candidates and the current page), to see whether a richer observation would help

Classifiers: LightGBM, trained on train-target states and stopped on validation-target states; measured once on
test-target states. Baseline: the gap between the top two title scores, the only signal the threshold rule uses.
"""
import argparse
import time
from dataclasses import dataclass, fields

import lightgbm as lgb
import numpy as np

from game import N_CANDIDATES
from graph import Graph
from pairs import Pairs

MAX_CLICKS = 100
TOP_EXTENDED = 3
PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbose": -1,
    "num_threads": 4,
}


@dataclass
class States:
    """Decision states; one row per state."""

    observation: np.ndarray  # (states x observation features)
    extended: np.ndarray  # (states x extended features)
    gap: np.ndarray  # title score of the first candidate minus the second's (threshold rule's signal)
    changes: np.ndarray  # bool
    helps: np.ndarray  # bool
    gain: np.ndarray  # int: d(first) - d(always-peek choice)
    game: np.ndarray  # index of the pair the state comes from

    def __len__(self) -> int:
        return len(self.gap)

    def save(self, path) -> None:
        np.savez_compressed(path, **{f.name: getattr(self, f.name) for f in fields(self)})

    @classmethod
    def load(cls, path) -> "States":
        with np.load(path) as data:
            return cls(**{f.name: data[f.name] for f in fields(cls)})


def observation_names(k: int = N_CANDIDATES) -> list[str]:
    return ([f"title_{i}" for i in range(k)] + [f"gap_0_{i}" for i in range(1, k)]
            + [f"log_degree_{i}" for i in range(k)] + ["candidates", "page_score", "clicks"])


def extended_names(texts: list[str], k: int = N_CANDIDATES) -> list[str]:
    raw = [f"{text}_title_sim_{i}" for i in range(TOP_EXTENDED) for text in texts]
    return observation_names(k) + raw + [f"{text}_page_sim" for text in texts]


def state_features(
    title: np.ndarray, log_degree: np.ndarray, page_score: float, clicks: int, k: int = N_CANDIDATES
) -> np.ndarray:
    """Observation features of one state: title scores sorted from best, padded with NaN to k slots."""
    n = len(title)
    padded_title = np.full(k, np.nan, dtype=np.float32)
    padded_title[:n] = title
    padded_degree = np.full(k, np.nan, dtype=np.float32)
    padded_degree[:n] = log_degree
    gaps = padded_title[0] - padded_title[1:]
    return np.concatenate([padded_title, gaps, padded_degree, [n, page_score, clicks]]).astype(np.float32)


def collect(graph: Graph, information, texts: dict, pairs: Pairs, max_clicks: int = MAX_CLICKS,
            k: int = N_CANDIDATES, log=None) -> States:
    """Plays never-peek games on the pairs and records every decision state with its labels.

    information gives the title and intro scores (the distance models); texts are the raw text representations
    used for the extended features. Games are played sorted by target so each target's BFS runs once.
    """
    log_degree = np.log1p(graph.out_degree()).astype(np.float32)
    rows: dict[str, list] = {name: [] for name in ("observation", "extended", "gap", "changes", "helps", "gain",
                                                    "game")}
    dist, dist_target = None, -1
    started = time.perf_counter()
    order = np.argsort(pairs.targets, kind="stable").tolist()
    for done, i in enumerate(order, 1):
        start, target = int(pairs.starts[i]), int(pairs.targets[i])
        if target != dist_target:
            dist, dist_target = graph.distances_to(target), target
        visited = np.zeros(graph.n_nodes, dtype=bool)
        current, clicks = start, 0
        visited[start] = True
        while clicks < max_clicks:
            links = graph.neighbors(current)
            links = links[~visited[links]]
            if links.size == 0 or np.any(links == target):
                break  # dead end, or the game clicks the target: no decision
            title_all = information.title_scores(links, target, current, clicks)
            top = np.argsort(-title_all, kind="stable")[:k]
            candidates, title = links[top], title_all[top]
            intro = information.intro_scores(candidates, target, current, clicks)
            best = int(np.argmax(intro))  # the always-peek agent's choice; ties go to the earlier title rank
            page_score = float(information.intro_scores(np.array([current]), target, current, clicks)[0])

            observation = state_features(title, log_degree[candidates], page_score, clicks, k)
            raw_title = np.full((TOP_EXTENDED, len(texts)), np.nan, dtype=np.float32)
            for j, text in enumerate(texts.values()):
                raw_title[: min(TOP_EXTENDED, len(candidates)), j] = text.title_scores(candidates[:TOP_EXTENDED],
                                                                                       target)
            raw_page = [float(text.intro_scores(np.array([current]), target)[0]) for text in texts.values()]
            rows["observation"].append(observation)
            rows["extended"].append(np.concatenate([observation, raw_title.ravel(), raw_page]).astype(np.float32))
            rows["gap"].append(float(title[0] - title[1]) if len(title) > 1 else np.inf)
            rows["changes"].append(best != 0)
            rows["helps"].append(bool(dist[candidates[best]] < dist[candidates[0]]))
            rows["gain"].append(int(dist[candidates[0]] - dist[candidates[best]]))
            rows["game"].append(i)

            current = int(candidates[0])  # never-peek agent
            visited[current] = True
            clicks += 1
        if log and done % 500 == 0:
            log(f"  {done}/{len(order)} games, {len(rows['gap'])} states, {time.perf_counter() - started:.0f} s")
    return States(
        observation=np.array(rows["observation"], dtype=np.float32).reshape(-1, len(observation_names(k))),
        extended=np.array(rows["extended"], dtype=np.float32).reshape(
            -1, len(observation_names(k)) + (TOP_EXTENDED + 1) * len(texts)),
        gap=np.array(rows["gap"], dtype=np.float64),
        changes=np.array(rows["changes"], dtype=bool),
        helps=np.array(rows["helps"], dtype=bool),
        gain=np.array(rows["gain"], dtype=np.int64),
        game=np.array(rows["game"], dtype=np.int64),
    )


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve: the probability that a positive state scores above a negative one (ties 1/2)."""
    labels = np.asarray(labels, dtype=bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # Average ranks over ties (Mann-Whitney U): a value's ranks run from (number below) + 1 to (number up to it)
    _, inverse, counts = np.unique(np.asarray(scores, dtype=np.float64), return_inverse=True, return_counts=True)
    upper = np.cumsum(counts)
    ranks = ((upper - counts + 1 + upper) / 2)[inverse]
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bootstrap_auc(scores: dict[str, np.ndarray], labels: np.ndarray, groups: np.ndarray, rng: np.random.Generator,
                  n_boot: int = 500) -> dict[str, np.ndarray]:
    """AUCs on resamples of whole games (states of one game are not independent); one array per score."""
    unique, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(unique))]
    out = {name: np.empty(n_boot) for name in scores}
    for b in range(n_boot):
        picked = np.concatenate([members[g] for g in rng.integers(len(unique), size=len(unique)).tolist()])
        for name, score in scores.items():
            out[name][b] = auc(score[picked], labels[picked])
    return out


def capture(scores: np.ndarray, gain: np.ndarray, fractions=(0.05, 0.1, 0.2, 0.3)) -> list[tuple[float, float]]:
    """Peeking on the top fraction of states by score: (share of all states, share of the total positive gain).

    The total positive gain is what an agent that peeks exactly where it helps would collect; peeking where
    it hurts (negative gain) counts against the captured share.
    """
    order = np.argsort(-scores, kind="stable")
    total = gain[gain > 0].sum()
    return [(f, float(gain[order[: int(round(f * len(scores)))]].sum() / total)) for f in fractions]


def train_classifier(train_x: np.ndarray, train_y: np.ndarray, valid_x: np.ndarray, valid_y: np.ndarray,
                     names: list[str], seed: int) -> lgb.Booster:
    train_set = lgb.Dataset(train_x, train_y.astype(np.float32), feature_name=names, free_raw_data=False)
    valid_set = lgb.Dataset(valid_x, valid_y.astype(np.float32), reference=train_set)
    return lgb.train({**PARAMS, "seed": seed, "metric": "auc"}, train_set, num_boost_round=2000,
                     valid_sets=[valid_set], callbacks=[lgb.early_stopping(50, verbose=False)])


def build_pairs(graph: Graph, splits: dict[str, np.ndarray], sizes: dict[str, int], seed: int,
                max_distance: int) -> dict[str, Pairs]:
    """Short pairs per target split; validation and test use the generators of wikirace eval --text models."""
    from pairs import random_pairs

    generators = {"train": np.random.default_rng([seed, 2]), "validation": np.random.default_rng([seed, 1]),
                  "test": np.random.default_rng(seed)}
    return {name: random_pairs(graph, sizes[name], generators[name], target_nodes=splits[name],
                               max_distance=max_distance) for name in ("train", "validation", "test")}


def main(argv: list[str] | None = None) -> None:
    import datasets
    import training

    parser = argparse.ArgumentParser(description="Predict the one-step benefit of peeking from visible features.")
    parser.add_argument("--train-pairs", type=int, default=3000)
    parser.add_argument("--validation-pairs", type=int, default=1000)
    parser.add_argument("--test-pairs", type=int, default=2000)
    parser.add_argument("--max-distance", type=int, default=3, help="Maximum shortest path length")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bootstrap", type=int, default=500, help="Number of bootstrap resamples")
    args = parser.parse_args(argv)

    graph, _articles, information, meta, splits = training.load_trained("trwiki")
    texts = information.builder.texts
    sizes = {"train": args.train_pairs, "validation": args.validation_pairs, "test": args.test_pairs}
    cache = datasets.model_dir("trwiki") / (
        f"learnability_d{args.max_distance}_s{args.seed}_{args.train_pairs}_{args.validation_pairs}_"
        f"{args.test_pairs}")
    cache.mkdir(exist_ok=True)

    states = {}
    pairs = None
    for name in ("train", "validation", "test"):
        path = cache / f"{name}.npz"
        if path.exists():
            states[name] = States.load(path)
            print(f"{name}: loaded from cache ({len(states[name])} states)")
            continue
        if pairs is None:
            pairs = build_pairs(graph, splits, sizes, args.seed, args.max_distance)
        print(f"{name}: {len(pairs[name])} pairs in progress", flush=True)
        states[name] = collect(graph, information, texts, pairs[name], log=lambda m: print(m, flush=True))
        states[name].save(path)

    print(f"\ntrwiki | shortest path <= {args.max_distance} | seed {args.seed} | title-only states | "
          f"distance models ({', '.join(meta['texts'])})")
    print(f"{'split':12s} {'pairs':>6s} {'states':>8s} {'changes':>11s} {'helps':>9s} {'hurts':>9s}")
    for name, s in states.items():
        print(f"{name:12s} {sizes[name]:6d} {len(s):8d} {100 * s.changes.mean():10.1f}% "
              f"{100 * s.helps.mean():8.1f}% {100 * (s.gain < 0).mean():8.1f}%")

    test = states["test"]
    rng = np.random.default_rng(args.seed)
    names = {"observation": observation_names(), "extended": extended_names(list(texts))}
    for label in ("helps", "changes"):
        scores = {"gap (threshold rule)": -test.gap}
        for feature_set, feature_names in names.items():
            model = train_classifier(getattr(states["train"], feature_set), getattr(states["train"], label),
                                     getattr(states["validation"], feature_set), getattr(states["validation"], label),
                                     feature_names, args.seed)
            scores[f"classifier, {feature_set}"] = (
                model.predict(getattr(test, feature_set), num_iteration=model.best_iteration))
            if feature_set == "observation" and label == "helps":
                importance = dict(zip(feature_names, model.feature_importance("gain"), strict=True))
                top = sorted(importance, key=importance.get, reverse=True)[:8]
                total = sum(importance.values())
                important = ", ".join(f"{n} %{100 * importance[n] / total:.0f}" for n in top)

        labels = getattr(test, label)
        boot = bootstrap_auc(scores, labels, test.game, rng, args.bootstrap)
        print(f"\nLabel: {label} (test targets, {labels.mean() * 100:.1f}% positive) | AUC and 95% CI "
              f"(game bootstrap, {args.bootstrap})")
        baseline = "gap (threshold rule)"
        for name, score in scores.items():
            low, high = np.percentile(boot[name], [2.5, 97.5])
            line = f"  {name:34s} {auc(score, labels):.3f} [{low:.3f}, {high:.3f}]"
            if name != baseline:
                diff = boot[name] - boot[baseline]
                d_low, d_high = np.percentile(diff, [2.5, 97.5])
                line += f"   vs gap {auc(score, labels) - auc(scores[baseline], labels):+.3f} " \
                        f"[{d_low:+.3f}, {d_high:+.3f}]"
            print(line)
        if label == "helps":
            print("\n  Net gain from peeking at the top scoring states (share of all positive gain):")
            oracle = capture(test.gain.astype(np.float64), test.gain)
            print(f"  {'score':34s}" + "".join(f"{f'%{100 * f:.0f} states':>12s}" for f, _ in oracle))
            for name, score in [*scores.items(), ("oracle (actual gain)", test.gain.astype(np.float64))]:
                print(f"  {name:34s}" + "".join(f"{f'%{100 * v:.0f}':>12s}" for _, v in capture(score, test.gain)))
            print(f"\n  Top observation features (helps): {important}")


if __name__ == "__main__":
    main()
