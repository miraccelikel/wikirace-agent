"""N1 and N2 of the navigation protocol (AS1, AS2 in its first draft): representations and ranking objectives.

Representations (docs/navigasyon-protokolu.md, section 7):

- A: TF-IDF
- B: TF-IDF + multilingual + BERTurk (the Phase 4 features)
- C: B + Bilge
- D: TF-IDF + Bilge (not Bilge alone)

Objectives: "regression" (the Phase 4 distance model: predicted shortest distance, score = -prediction) and
"lambdarank" (LightGBM LambdaRank over the candidates of a state, relevance 2 / 1 / 0 for a candidate that
reduces / keeps / increases the distance; score = prediction). Only title-level (free) information is used:
the candidate's title against the target's intro, the current page's intro against the target's intro, the
candidate's out-degree and the step.

Data, as in Phase 4 (training.py, distance.py):

- training states: epsilon-greedy TF-IDF rollouts on the Phase 4 training pairs (train targets, same seed, so the
  same states), at most 100 candidates per state;
- early stopping: 1,000 pairs on validation half A targets that are neither in the selection set nor in the
  pilot (the confirmation half B is not used);
- offline metrics (Recall@k, precision@1): states of the same rollouts on the selection set's pairs.

    python -m nav_rankers train          # trains the 8 models, writes nav/rankers_v1
    python -m nav_rankers evaluate       # greedy G1 on the selection set, the top-k oracles
"""
import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np

from features import FeatureBuilder
from graph import Graph

VERSION = "rankers_v1"
ALL_TEXTS = ("tfidf", "multilingual", "berturk", "bilge")
REPRESENTATIONS = {"A": ("tfidf",), "B": ("tfidf", "multilingual", "berturk"),
                   "C": ("tfidf", "multilingual", "berturk", "bilge"), "D": ("tfidf", "bilge")}
OBJECTIVES = ("regression", "lambdarank")
RECALL_K = (1, 5, 10, 20, 50)
LAMBDARANK_PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "ndcg_eval_at": [1, 10],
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


def title_columns(texts) -> list[str]:
    """FeatureBuilder.names("title") for these texts."""
    return [f"{t}_title_sim" for t in texts] + [f"{t}_page_sim" for t in texts] + ["log_degree", "step"]


@dataclass
class TitleExamples:
    """Candidate rows of decision states (all texts' columns); the rows of a state are consecutive."""

    features: np.ndarray
    names: list[str]
    distance: np.ndarray  # label: shortest distance from the candidate to the target (unreachable: max + 1)
    state: np.ndarray
    current_distance: np.ndarray  # per state

    def columns(self, texts) -> np.ndarray:
        return self.features[:, [self.names.index(n) for n in title_columns(texts)]]

    def group_sizes(self) -> np.ndarray:
        return np.bincount(self.state)

    def relevance(self) -> np.ndarray:
        """2 / 1 / 0: the candidate reduces / keeps / increases the distance (unreachable: 0)."""
        current = self.current_distance[self.state]
        return np.clip(1 + current - self.distance, 0, 2).astype(np.int32)


def build_examples(builder: FeatureBuilder, graph: Graph, states, max_candidates: int | None,
                   seed: int) -> TitleExamples:
    rng = np.random.default_rng(seed)
    blocks, distances, state_ids, current = [], [], [], []
    cache: tuple[int, np.ndarray] | None = None
    for s, st in enumerate(states):
        if cache is None or cache[0] != st.target:
            d = graph.distances_to(st.target).astype(np.float32)
            d[d < 0] = d.max() + 1
            cache = (st.target, d)
        candidates = st.links
        if max_candidates and len(candidates) > max_candidates:
            candidates = np.sort(rng.choice(candidates, max_candidates, replace=False))
        blocks.append(builder.build(st.current, candidates, st.target, st.step, "title"))
        distances.append(cache[1][candidates])
        state_ids.append(np.full(len(candidates), s, dtype=np.int32))
        current.append(cache[1][st.current])
    return TitleExamples(np.concatenate(blocks), builder.names("title"), np.concatenate(distances),
                         np.concatenate(state_ids), np.array(current, dtype=np.float32))


def train_model(train: TitleExamples, valid: TitleExamples, texts, objective: str, seed: int) -> lgb.Booster:
    from distance import PARAMS

    names = title_columns(texts)
    if objective == "regression":
        params = {**PARAMS, "seed": seed}
        train_set = lgb.Dataset(train.columns(texts), train.distance, feature_name=names, free_raw_data=False)
        valid_set = lgb.Dataset(valid.columns(texts), valid.distance, reference=train_set)
    elif objective == "lambdarank":
        params = {**LAMBDARANK_PARAMS, "seed": seed}
        train_set = lgb.Dataset(train.columns(texts), train.relevance(), group=train.group_sizes(),
                                feature_name=names, free_raw_data=False)
        valid_set = lgb.Dataset(valid.columns(texts), valid.relevance(), group=valid.group_sizes(),
                                reference=train_set)
    else:
        raise ValueError(f"Unknown objective: {objective}")
    return lgb.train(params, train_set, num_boost_round=3000, valid_sets=[valid_set],
                     callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)])


def scores_from(model: lgb.Booster, features: np.ndarray, objective: str) -> np.ndarray:
    """Higher is better: -predicted distance for regression, the ranking score for LambdaRank."""
    prediction = model.predict(features, num_threads=1)
    return -prediction if objective == "regression" else prediction


class RankerInformation:
    """title_scores of one trained ranker (the interface nav_game expects)."""

    def __init__(self, builder: FeatureBuilder, model: lgb.Booster, objective: str):
        self.builder, self.model, self.objective = builder, model, objective

    def title_scores(self, candidates, target, current=-1, step=0):
        return scores_from(self.model, self.builder.build(current, candidates, target, step, "title"),
                           self.objective)


def offline_metrics(examples: TitleExamples, scores: np.ndarray, ks=RECALL_K) -> dict[str, float]:
    """Recall@k: some candidate in the top k reduces the distance (Recall@1 = precision@1), over all states and
    over the states that have such a candidate at all (the share of those is reported too)."""
    good = examples.distance == examples.current_distance[examples.state] - 1
    starts = np.r_[0, np.cumsum(examples.group_sizes())[:-1]]
    hits = {k: [] for k in ks}
    has_good = []
    for begin, size in zip(starts.tolist(), examples.group_sizes().tolist(), strict=True):
        g = good[begin:begin + size]
        order = np.argsort(-scores[begin:begin + size], kind="stable")
        has_good.append(g.any())
        for k in ks:
            hits[k].append(g[order[:k]].any())
    has_good = np.array(has_good)
    out = {"states": len(has_good), "states_with_good_link": float(has_good.mean())}
    for k in ks:
        h = np.array(hits[k])
        out[f"recall_at_{k}"] = float(h.mean())
        out[f"recall_at_{k}_given_good"] = float(h[has_good].mean())
    return out


# --- Loading ---------------------------------------------------------------------------------------------------
def load_texts(texts, articles) -> dict:
    """Text representations; embeddings are memory-mapped so that worker processes share them."""
    import datasets
    from data.embeddings import embedding_path
    from information import EmbeddingInformation

    out = {}
    for t in texts:
        if t == "tfidf":
            out[t] = datasets.load_information("trwiki", "tfidf", articles)
        else:
            out[t] = EmbeddingInformation(np.load(embedding_path(t, "title"), mmap_mode="r"),
                                          np.load(embedding_path(t, "intro"), mmap_mode="r"))
    return out


def model_name(rep: str, objective: str) -> str:
    return f"{rep}_{objective}"


def ranker_dir(version: str = VERSION) -> Path:
    import datasets

    return datasets.model_dir("trwiki").parent / "nav" / version


# --- Stages ----------------------------------------------------------------------------------------------------
def stage_train(args) -> None:
    import datasets
    import distance
    import training
    from nav_metrics import manifest, write_json
    from nav_pilot import validation_halves
    from nav_sets import load_pairs
    from pairs import random_pairs

    started = time.perf_counter()
    graph, articles, _info, meta, splits = training.load_trained("trwiki")
    out = ranker_dir(args.version)
    out.mkdir(parents=True, exist_ok=True)
    texts = load_texts(ALL_TEXTS, articles)
    builder = FeatureBuilder(graph, texts)
    nav = datasets.model_dir("trwiki").parent / "nav"
    selection = load_pairs(nav / "sets_v1" / "selection.npz")
    pilot = load_pairs(nav / "pilot_v1" / "pairs.npz")

    train_pairs = training.split_pairs(graph, splits, training.SIZES, meta["seed"])["train"]
    half_a, _ = validation_halves(splits, meta["seed"])
    stop_pool = np.setdiff1d(half_a, np.union1d(selection.targets, pilot.targets))
    stop_pairs = random_pairs(graph, args.stop_pairs, np.random.default_rng([meta["seed"], 40]),
                              target_nodes=stop_pool)
    if args.limit:
        train_pairs = type(train_pairs)(*(getattr(train_pairs, f)[:args.limit] for f in ("starts", "targets",
                                                                                         "distances")))
        stop_pairs = type(stop_pairs)(*(getattr(stop_pairs, f)[:args.limit] for f in ("starts", "targets",
                                                                                      "distances")))
        selection = type(selection)(*(getattr(selection, f)[:args.limit] for f in ("starts", "targets",
                                                                                   "distances")))
    tfidf = texts["tfidf"]
    examples = {}
    for name, pairs, cap in (("train", train_pairs, distance.TRAIN_CANDIDATES),
                             ("stop", stop_pairs, distance.TRAIN_CANDIDATES),
                             ("selection", selection, None)):
        t0 = time.perf_counter()
        states = distance.collect_states(graph, tfidf, pairs, meta["seed"])
        examples[name] = build_examples(builder, graph, states, cap, meta["seed"])
        print(f"{name}: {len(pairs)} pairs, {len(states)} states, {len(examples[name].distance)} rows "
              f"({time.perf_counter() - t0:.0f} s)", flush=True)

    record = {"models": {}, "rows": {k: int(len(v.distance)) for k, v in examples.items()},
              "stop_pairs": len(stop_pairs), "train_pairs": len(train_pairs)}
    for rep, rep_texts in REPRESENTATIONS.items():
        for objective in OBJECTIVES:
            t0 = time.perf_counter()
            model = train_model(examples["train"], examples["stop"], rep_texts, objective, meta["seed"])
            name = model_name(rep, objective)
            model.save_model(out / f"{name}.txt")
            sel = examples["selection"]
            metrics = offline_metrics(sel, scores_from(model, sel.columns(rep_texts), objective))
            record["models"][name] = {"texts": list(rep_texts), "objective": objective,
                                      "trees": model.best_iteration, "features": title_columns(rep_texts),
                                      "selection_offline": metrics,
                                      "importance_gain": dict(zip(title_columns(rep_texts),
                                                                  model.feature_importance("gain").round(1).tolist(),
                                                                  strict=True)),
                                      "seconds": round(time.perf_counter() - t0, 1)}
            print(f"{name}: {model.best_iteration} trees, Recall@10 {metrics['recall_at_10']:.3f}, "
                  f"P@1 {metrics['recall_at_1']:.3f} ({time.perf_counter() - t0:.0f} s)", flush=True)
    # The Phase 4 title model on the same selection states, for reference
    phase4 = datasets.model_dir("trwiki")
    old = lgb.Booster(model_file=str(phase4 / "title.txt"))
    sel = examples["selection"]
    record["phase4_title_model"] = offline_metrics(sel, scores_from(old, sel.columns(REPRESENTATIONS["B"]),
                                                                    "regression"))
    from data.embeddings import embedding_path

    files = {"phase4_title_model": phase4 / "title.txt", "selection_set": nav / "sets_v1" / "selection.npz",
             **{f"{t}_{lvl}": embedding_path(t, lvl) for t in ALL_TEXTS[1:] for lvl in ("title", "intro")},
             **{name: out / f"{name}.txt" for name in record["models"]}}
    write_json(out / "train_record.json", record)
    write_json(out / "train_manifest.json", manifest(files, {**vars(args),
                                                             "split_seed": meta["seed"]}, started))
    print(f"Saved: {out} ({time.perf_counter() - started:.0f} s)")


_WORLD: dict = {}


def _init_worker(names: list[str], version: str) -> None:
    import training

    graph, articles, info, _meta, _splits = training.load_trained("trwiki")
    texts = load_texts(ALL_TEXTS, articles)
    rankings = {"phase4_B_regression": info}
    for name in names:
        if name == "phase4_B_regression":
            continue
        rep, objective = name.split("_", 1)
        builder = FeatureBuilder(graph, {t: texts[t] for t in REPRESENTATIONS[rep]})
        rankings[name] = RankerInformation(builder, lgb.Booster(model_file=str(ranker_dir(version) / f"{name}.txt")),
                                           objective)
    _WORLD.update(graph=graph, rankings=rankings)


def _play_chunk(task):
    from nav_game import DistanceOracle, first_candidate, play

    name, kind, k, starts, targets = task
    graph = _WORLD["graph"]
    policy = first_candidate if kind == "greedy" else DistanceOracle(graph)
    return [play(graph, _WORLD["rankings"][name], policy, s, t, "g1", 100, k)
            for s, t in zip(starts, targets, strict=True)]


def stage_evaluate(args) -> None:
    import json
    from concurrent.futures import ProcessPoolExecutor

    import datasets
    from nav_metrics import NavRecords, by_stratum, manifest, spl, summary, target_bootstrap, write_json
    from nav_sets import load_pairs

    started = time.perf_counter()
    out = ranker_dir(args.version)
    nav = datasets.model_dir("trwiki").parent / "nav"
    pairs = load_pairs(nav / "sets_v1" / "selection.npz")
    names = ["phase4_B_regression"] + [model_name(r, o) for r in REPRESENTATIONS for o in OBJECTIVES]
    runs = [(name, "greedy", 10) for name in names]
    order = np.argsort(pairs.targets, kind="stable")
    starts, targets = pairs.starts[order].tolist(), pairs.targets[order].tolist()
    records: dict[str, NavRecords] = {}

    def run_all(pool, run_list):
        for name, kind, k in run_list:
            t0 = time.perf_counter()
            tasks = [(name, kind, k, starts[i:i + 40], targets[i:i + 40]) for i in range(0, len(starts), 40)]
            played = [r for part in pool.map(_play_chunk, tasks) for r in part]
            results = [None] * len(played)
            for i, r in zip(order.tolist(), played, strict=True):
                results[i] = r
            key = name if kind == "greedy" else f"oracle{k if k else 'all'}_{name}"
            records[key] = NavRecords.from_results(results, pairs.distances)
            records[key].save(out / f"selection_games_{key}.npz")
            s = summary(records[key])
            print(f"  {key}: success {s['success']:.3f}, SPL {s['spl']:.3f}, optimal {s['optimal']:.3f} "
                  f"({time.perf_counter() - t0:.0f} s)", flush=True)

    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(names, args.version)) as pool:
        run_all(pool, runs)
        means = {n: float(spl(r.reached, r.d, r.clicks).mean()) for n, r in records.items()}
        best = max(names[1:], key=lambda n: means[n])
        print(f"Best ranker by selection SPL: {best}", flush=True)
        run_all(pool, [(best, "oracle", k) for k in args.oracle_k])

    base = records["phase4_B_regression"]
    base_spl = spl(base.reached, base.d, base.clicks)
    comparisons = {}
    for key, r in records.items():
        diff = spl(r.reached, r.d, r.clicks) - base_spl
        comparisons[key] = target_bootstrap(diff, r.d, r.target, n_boot=2000)
    result = {"set": "selection", "pairs": len(pairs), "best": best,
              "summaries": {k: {"all": summary(r), "by_stratum": by_stratum(r)} for k, r in records.items()},
              "versus_phase4_B_regression": comparisons}
    write_json(out / "selection_eval.json", json.loads(json.dumps(result, default=float)))
    files = {"selection_set": nav / "sets_v1" / "selection.npz",
             **{n: out / f"{n}.txt" for n in names[1:]}}
    write_json(out / "evaluate_manifest.json", manifest(files, vars(args), started))
    print(f"Saved: {out} ({time.perf_counter() - started:.0f} s)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="N1/N2: representations and ranking objectives (navigation)")
    parser.add_argument("stage", choices=["train", "evaluate"])
    parser.add_argument("--stop-pairs", type=int, default=1000, help="early-stopping pairs (validation half A)")
    parser.add_argument("--limit", type=int, default=0, help="use only this many training and stopping pairs "
                                                             "(timing runs)")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--version", default=VERSION, help="output folder under nav/ (a timing run uses its own)")
    parser.add_argument("--oracle-k", type=lambda s: [int(x) if x != "all" else None for x in s.split(",")],
                        default=[5, 10, 20, 50])
    args = parser.parse_args(argv)
    stage_train(args) if args.stage == "train" else stage_evaluate(args)


if __name__ == "__main__":
    main()
