"""Phase 5: the RL agent on the Turkish graph.

Environment: peek_env.PeekEnv with the Phase 4 distance models (distance.ModelInformation) as title and intro
scores. Training pairs have train-split targets and shortest path <= 3 clicks, like the gate's games; the
agent's checkpoint is chosen on validation-target pairs. This module never plays test pairs: the final test is a
separate, one-time step (rl_evaluation.py --stage final), so settings cannot be tuned on test results.

The agent peeks at one candidate at a time and decides after each peek whether to click or peek again, using
what it has seen: the step the fixed rules cannot take. The classifier-gated agent (peek_gate.py) decides only
*whether* to peek at a page; the RL agent can also choose *which* candidates to peek at.

Training, for each c:

1. Behaviour cloning. The threshold rule with Phase 4's τ for that c (agents.ThresholdAgent) can be written as
   a policy over the environment's actions (peek the close candidates one by one, then click the best). The
   candidate policy (candidate_policy.CandidatePolicy, with the gap to the best title as an extra input) is
   trained to imitate it on demonstration games, and its critic to predict the demonstrations' returns. The
   agent thus starts where the gate reference is instead of from random actions.
2. Masked PPO from there, with a small learning rate and clipping so that it improves on the rule rather than
   forgetting it. Several environments run in parallel processes.
3. Model selection: the cloned policy and checkpoints during PPO are played on validation pairs; the one with
   the lowest penalized cost is kept. Because the cloned policy is a candidate, the kept agent is not worse than
   the threshold rule on validation (up to how well cloning imitates it).

Rewards are divided by reward_scale during training only (as in learning step 4). The first round used
gamma = 0.999 (the default, so that its commands reproduce); with every peek a step of its own, that discount
makes a peek cheaper during training than in the measured cost, by about (1 - gamma) times one plus the expected
remaining cost. The second round (docs/1-bilgi-maliyetli/asama5-kapi.md, section 9) uses --gamma 1: the game is
finite, and an
undiscounted return is exactly minus the penalized cost. The thread count is fixed because PPO results depend
on it.

--pair-set round2 chooses checkpoints on the second round's selection set (rl_evaluation.round2_sets) instead of
the first round's validation pairs. Every training also keeps the cloned policy it started from as
ppo_c{c}_seed{seed}_bc.zip, so that what PPO added to it can be measured.

--privileged is a diagnostic only (the positive control of docs/1-bilgi-maliyetli/asama5-kapi.md, section 9): the
observation gets
the BFS label "peeking at every candidate helps on this page". If PPO learns to peek where the label is set and
not elsewhere, the training setup can learn selective peeking and the bottleneck is the observation's signal; if
not, the setup itself is the problem. After training it reports the cost of the fixed rule that peeks exactly on
labelled pages and how often the chosen model and its cloned policy peek on pages with and without the label.

Demonstrations and evaluation games run in a pool of worker processes (Workers), in chunks of games. Results do
not depend on the number of workers: evaluation games are independent and the policies deterministic, and each
demonstration chunk has its own seed.

For each c and seed the chosen model is saved as ppo_c{c}_seed{seed}.zip with a .json file of its settings and
validation results.

Usage: python -m rl_agent --costs 0.02 --seed 0 [--timesteps 300000] [--eval-at 50000,...]
"""
import argparse
import functools
import json
import shutil
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch as th
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from candidate_policy import CandidatePolicy
from game import N_CANDIDATES
from pairs import Pairs, random_pairs
from peek_env import PeekEnv, feature_scaling
from peek_metrics import GameMetrics, agent_policy, play_measured

MAX_CLICKS = 100
GAMMA = 0.999
REWARD_SCALE = 100.0

Policy = Callable[[np.ndarray, np.ndarray], int]


# --- Expert --------------------------------------------------------------------------------------------------
def threshold_expert(tau: float, k: int = N_CANDIDATES) -> Policy:
    """agents.ThresholdAgent as a policy over PeekEnv's actions, reading only the observation.

    Candidates within τ of the best title score are peeked at one by one in title order; once all of them are
    revealed, the best value is clicked (intro score where peeked, title score elsewhere). With fewer than two
    close candidates it clicks the first one. τ = 0 is the never-peek agent.
    """

    def act(obs: np.ndarray, mask: np.ndarray) -> int:
        title = obs[:k].astype(np.float64)
        exists, peeked, intro = obs[2 * k : 3 * k] > 0, obs[3 * k : 4 * k] > 0, obs[4 * k : 5 * k]
        close = np.flatnonzero(exists & (title[0] - title < tau))
        if len(close) < 2:
            return 0
        waiting = close[~peeked[close]]
        if waiting.size:
            return k + int(waiting[0])
        values = np.where(exists, title, -np.inf)
        values[close] = intro[close]
        return int(np.argmax(values))

    return act


def page_expert(tau: float, k: int = N_CANDIDATES) -> Policy:
    """The threshold rule in PeekEnv's "page" mode: where at least two candidates are within τ of the best title
    score, peek at every candidate (action k) and click the best intro score; elsewhere click the first one.
    τ = 0 is the never-peek agent and τ = ∞ the always-peek agent, with the same games as in "single" mode."""

    def act(obs: np.ndarray, mask: np.ndarray) -> int:
        title = obs[:k].astype(np.float64)
        exists, peeked, intro = obs[2 * k : 3 * k] > 0, obs[3 * k : 4 * k] > 0, obs[4 * k : 5 * k]
        if np.count_nonzero(exists & (title[0] - title < tau)) < 2:
            return 0
        if not peeked.any():
            return k
        return int(np.argmax(np.where(exists, intro, -np.inf)))

    return act


def expert_for(tau: float, page_mode: bool, k: int = N_CANDIDATES) -> Policy:
    return page_expert(tau, k) if page_mode else threshold_expert(tau, k)


def labelled_expert(k: int = N_CANDIDATES, page_mode: bool = False) -> Policy:
    """The positive control's fixed rule, for PeekEnv(privileged=True) only: where the privileged label says that
    peeking helps, peek at every candidate and click the best intro score (the always-peek step); elsewhere click
    the first candidate without peeking."""
    always, never = expert_for(np.inf, page_mode, k), expert_for(0.0, page_mode, k)

    def act(obs: np.ndarray, mask: np.ndarray) -> int:
        return always(obs, mask) if obs[5 * k + 3] > 0 else never(obs, mask)

    return act


def label_use(env: PeekEnv, policy: Policy, pairs) -> dict[str, float]:
    """Positive control: the share of decision pages on which the policy peeks at least once, separately for pages
    with and without the privileged label (env must be privileged)."""
    counts = {True: [0, 0], False: [0, 0]}  # label -> [pages, pages with a peek]
    for start, target in zip(pairs.starts.tolist(), pairs.targets.tolist(), strict=True):
        obs, info = env.reset(options={"start": start, "target": target})
        done, page = info["done"], None
        while not done:
            if env.page_peeks == 0:  # first decision on a new page
                page = counts[bool(obs[5 * env.k + 3] > 0)]
                page[0] += 1
            action = policy(obs, env.action_masks())
            if action >= env.k and env.page_peeks == 0:
                page[1] += 1
            obs, _, done, _, _ = env.step(action)
    return {"pages_label": counts[True][0], "pages_no_label": counts[False][0],
            "peek_share_label": counts[True][1] / max(counts[True][0], 1),
            "peek_share_no_label": counts[False][1] / max(counts[False][0], 1)}


# --- Environments ---------------------------------------------------------------------------------------------
def pool_sampler(starts: np.ndarray, targets: np.ndarray) -> Callable[[np.random.Generator], tuple[int, int]]:
    """Draws training pairs uniformly from a fixed pool (short pairs are found once, by rejection sampling)."""

    def sample(rng: np.random.Generator) -> tuple[int, int]:
        i = int(rng.integers(len(starts)))
        return int(starts[i]), int(targets[i])

    return sample


def page_potential(information) -> Callable[[int, int], float]:
    """Φ(page, target) = minus the intro model's predicted distance from the page (its intro score)."""

    def phi(page: int, target: int) -> float:
        return float(information.intro_scores(np.array([page]), target, page, 0)[0])

    return phi


def _training_env(c: float, starts: np.ndarray, targets: np.ndarray, seed: int, shaping: bool,
                  reward_scale: float, privileged: bool = False, peek_mode: str = "single") -> gym.Env:
    """One training environment; built inside each worker process, which loads the data itself."""
    import training

    graph, _articles, information, _meta, _splits = training.load_trained("trwiki")
    env = PeekEnv(graph, information, c, pool_sampler(starts, targets), max_clicks=MAX_CLICKS,
                  potential=page_potential(information) if shaping else None, seed=seed, privileged=privileged,
                  peek_mode=peek_mode)
    return gym.wrappers.TransformReward(env, lambda r: r / reward_scale)


def training_vec_env(c: float, pool: Pairs, seed: int, n_envs: int, shaping: bool, reward_scale: float,
                     privileged: bool = False, peek_mode: str = "single"):
    fns = [functools.partial(_training_env, c, pool.starts, pool.targets, seed * 1000 + i, shaping, reward_scale,
                             privileged, peek_mode)
           for i in range(n_envs)]
    return SubprocVecEnv(fns, start_method="spawn") if n_envs > 1 else DummyVecEnv(fns)


def cached_pairs(path: Path, make: Callable[[], Pairs]) -> Pairs:
    """Pairs drawn once and reused from path: drawing short pairs takes a BFS per target, which is minutes for the
    training pool. The file is written under a temporary name and renamed, so parallel runs never read half a file.
    """
    if path.exists():
        data = np.load(path)
        return Pairs(data["starts"], data["targets"], data["distances"])
    pairs = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.{time.time_ns()}.tmp.npz")
    np.savez(temporary, starts=pairs.starts, targets=pairs.targets, distances=pairs.distances)
    temporary.replace(path)
    return pairs


def phase5_pairs(graph, splits: dict[str, np.ndarray], pair_seed: int, n_validation: int, n_pool: int,
                 max_distance: int, folder: Path) -> tuple[Pairs, Pairs]:
    """The validation pairs (peek_gate.validation_pairs) and the training pool (train targets, generator
    [pair_seed, 4]), both cached in folder."""
    from peek_gate import validation_pairs


    validation = cached_pairs(folder / f"validation_s{pair_seed}_{n_validation}_d{max_distance}.npz",
                              lambda: validation_pairs(graph, splits, n_validation, pair_seed, max_distance))
    pool = cached_pairs(folder / f"train_pool_s{pair_seed}_{n_pool}_d{max_distance}.npz",
                        lambda: random_pairs(graph, n_pool, np.random.default_rng([pair_seed, 4]),
                                             target_nodes=splits["train"], max_distance=max_distance))
    return validation, pool


# --- Behaviour cloning ---------------------------------------------------------------------------------------
def demonstrations(env: PeekEnv, expert: Policy, n_games: int, reward_scale: float = REWARD_SCALE,
                   gamma: float = GAMMA) -> dict[str, np.ndarray]:
    """Observations, masks and actions of the expert's games, with the scaled discounted return from each step."""
    obs_rows, masks, actions, returns = [], [], [], []
    for _ in range(n_games):
        obs, info = env.reset()
        done, rewards = info["done"], []
        while not done:
            mask = env.action_masks()
            action = expert(obs, mask)
            obs_rows.append(obs)
            masks.append(mask)
            actions.append(action)
            obs, reward, done, _, _ = env.step(action)
            rewards.append(reward / reward_scale)
        g, game_returns = 0.0, []
        for reward in reversed(rewards):
            g = reward + gamma * g
            game_returns.append(g)
        returns.extend(reversed(game_returns))
    return {"obs": np.array(obs_rows, dtype=np.float32), "masks": np.array(masks, dtype=bool),
            "actions": np.array(actions, dtype=np.int64), "returns": np.array(returns, dtype=np.float32)}


def behaviour_cloning(model: MaskablePPO, data: dict[str, np.ndarray], epochs: int = 10, batch_size: int = 256,
                      lr: float = 3e-4, value_coef: float = 0.5, seed: int = 0) -> float:
    """Fits the policy to the expert's actions (masked log-likelihood) and the critic to the returns.

    Returns the share of demonstration steps where the policy's most likely action is the expert's.
    """
    policy = model.policy
    policy.set_training_mode(True)
    optimizer = th.optim.Adam(policy.parameters(), lr=lr)
    obs, masks = th.as_tensor(data["obs"]), th.as_tensor(data["masks"])
    actions, returns = th.as_tensor(data["actions"]), th.as_tensor(data["returns"])
    generator = th.Generator().manual_seed(seed)
    for _ in range(epochs):
        for batch in th.randperm(len(actions), generator=generator).split(batch_size):
            values, log_prob, _ = policy.evaluate_actions(obs[batch], actions[batch], action_masks=masks[batch])
            loss = -log_prob.mean() + value_coef * ((values.flatten() - returns[batch]) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    policy.set_training_mode(False)
    with th.no_grad():
        chosen = []
        for batch in th.arange(len(actions)).split(4096):
            distribution = policy.get_distribution(obs[batch], action_masks=masks[batch].numpy())
            chosen.append(distribution.distribution.probs.argmax(dim=1))
    return float((th.cat(chosen) == actions).float().mean())


# --- Evaluation ----------------------------------------------------------------------------------------------
def play(env: PeekEnv, policy: Policy, pairs: Pairs) -> tuple[np.ndarray, np.ndarray]:
    """Penalized clicks (a lost game counts max_clicks) and peeks of every pair, in pair order."""
    clicks, peeks = [], []
    for start, target in zip(pairs.starts.tolist(), pairs.targets.tolist(), strict=True):
        obs, info = env.reset(options={"start": start, "target": target})
        done = info["done"]
        while not done:
            obs, _, done, _, _ = env.step(policy(obs, env.action_masks()))
        clicks.append(env.clicks if env.reached else env.max_clicks)
        peeks.append(env.peeks)
    return np.array(clicks, dtype=np.float64), np.array(peeks, dtype=np.float64)


def model_policy(model: MaskablePPO) -> Policy:
    def act(obs: np.ndarray, mask: np.ndarray) -> int:
        action, _ = model.predict(obs, action_masks=mask, deterministic=True)
        return int(action)

    return act


# --- Parallel play ----------------------------------------------------------------------------------------
CHUNK = 100  # games per task
_worker: dict = {}


def _init_worker(world, starts: np.ndarray, targets: np.ndarray, shaping: bool,
                 classifier_path: str | None = None, privileged: bool = False, peek_mode: str = "single") -> None:
    """Loads the data once per worker: world is "trwiki" (the Phase 4 models) or a (graph, information) pair.

    classifier_path: the learnability classifier, needed only for the classifier-gated agent ("gate" specs).
    privileged: every game is played in PeekEnv(privileged=True) (the positive control).
    peek_mode: PeekEnv's peek actions ("single" or "page"); experts follow it, other game.py agents need "single".
    """
    th.set_num_threads(1)
    if world == "trwiki":
        import training

        graph, _articles, information, _meta, _splits = training.load_trained("trwiki")
    else:
        graph, information = world
    classifier = None
    if classifier_path:
        import lightgbm as lgb

        classifier = lgb.Booster(model_file=classifier_path)
    _worker.update(graph=graph, information=information, sample=pool_sampler(starts, targets), shaping=shaping,
                   models={}, classifier=classifier, privileged=privileged, peek_mode=peek_mode)


def _worker_env(c: float, seed=0, shaping: bool = False, peek_mode: str | None = None) -> PeekEnv:
    information = _worker["information"]
    return PeekEnv(_worker["graph"], information, c, _worker["sample"], max_clicks=MAX_CLICKS,
                   potential=page_potential(information) if shaping else None, seed=seed,
                   privileged=_worker["privileged"], peek_mode=peek_mode or _worker["peek_mode"])


def _worker_model(path: str) -> MaskablePPO:
    if path not in _worker["models"]:
        _worker["models"] = {path: MaskablePPO.load(path, device="cpu")}  # keep only the latest checkpoint
    return _worker["models"][path]


def model_peek_mode(model: MaskablePPO, k: int = N_CANDIDATES) -> str:
    """The PeekEnv peek mode a trained model acts in, read from its action count (k + 1 in "page" mode)."""
    return "page" if int(model.action_space.n) == k + 1 else "single"


def _spec_env(spec: tuple, c: float) -> PeekEnv:
    """The environment a spec is played in: a model in the mode it was trained in, the rest in the workers' mode.
    So the round-3 page-level models and the per-candidate references are measured side by side on the same
    pairs; the game and its penalized cost are the same in both modes."""
    mode = model_peek_mode(_worker_model(spec[1])) if spec[0] == "model" else None
    return _worker_env(c, peek_mode=mode)


def _worker_policy(spec: tuple, env: PeekEnv) -> Policy:
    kind = spec[0]
    if kind == "expert":
        return expert_for(spec[1], env.page_mode)
    if kind == "labelled":
        return labelled_expert(env.k, env.page_mode)
    if kind == "oracle":
        from agents import OracleAgent

        return agent_policy(env, OracleAgent(_worker["information"]))
    if kind == "gate":
        from peek_gate import GatedPeekAgent

        log_degree = np.log1p(_worker["graph"].out_degree()).astype(np.float32)
        return agent_policy(env, GatedPeekAgent(_worker["classifier"], _worker["information"], log_degree,
                                                spec[1], spec[2]))
    return model_policy(_worker_model(spec[1]))


def _play_task(task: tuple) -> tuple[np.ndarray, np.ndarray]:
    spec, c, starts, targets = task
    env = _spec_env(spec, c)
    return play(env, _worker_policy(spec, env), SimpleNamespace(starts=starts, targets=targets))


def _measure_task(task: tuple) -> GameMetrics:
    spec, c, starts, targets = task
    env = _spec_env(spec, c)
    return play_measured(env, _worker_policy(spec, env), starts, targets)


def _demo_task(task: tuple) -> dict[str, np.ndarray]:
    tau, c, seed, n_games, reward_scale, gamma = task
    env = _worker_env(c, seed, _worker["shaping"])
    return demonstrations(env, expert_for(tau, env.page_mode), n_games, reward_scale, gamma)


class Workers:
    """Plays games in a pool of processes started with _init_worker.

    A policy is given as ("expert", τ), ("model", path of a saved MaskablePPO), ("oracle",) or
    ("gate", θ, mode); models are passed by file because the workers load them themselves.
    """

    def __init__(self, executor: ProcessPoolExecutor, chunk: int = CHUNK):
        self.executor, self.chunk = executor, chunk

    def play(self, spec: tuple, c: float, pairs) -> tuple[np.ndarray, np.ndarray]:
        """Same result as play() in one process: penalized clicks and peeks of every pair, in pair order."""
        tasks = [(spec, c, pairs.starts[i : i + self.chunk], pairs.targets[i : i + self.chunk])
                 for i in range(0, len(pairs.starts), self.chunk)]
        parts = list(self.executor.map(_play_task, tasks))
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    def measure(self, spec: tuple, c: float, pairs) -> GameMetrics:
        """peek_metrics.play_measured over every pair, in pair order."""
        tasks = [(spec, c, pairs.starts[i : i + self.chunk], pairs.targets[i : i + self.chunk])
                 for i in range(0, len(pairs.starts), self.chunk)]
        return GameMetrics.concatenate(list(self.executor.map(_measure_task, tasks)))

    def demonstrations(self, tau: float, c: float, seed: int, n_games: int, reward_scale: float = REWARD_SCALE,
                       gamma: float = GAMMA) -> dict[str, np.ndarray]:
        """The expert's games in chunks; chunk j samples its pairs with the generator [seed, 7, j]."""
        sizes = [min(self.chunk, n_games - i) for i in range(0, n_games, self.chunk)]
        tasks = [(tau, c, [seed, 7, j], size, reward_scale, gamma) for j, size in enumerate(sizes)]
        parts = list(self.executor.map(_demo_task, tasks))
        return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


class CheckpointEvaluation(BaseCallback):
    """Plays the policy on the validation pairs at the given step counts; every checkpoint is saved to its own
    file (the workers load it from there) and the best one is remembered."""

    def __init__(self, workers: Workers, c: float, pairs: Pairs, at: list[int], path: Path, best: dict, log=print):
        super().__init__()
        self.workers, self.c, self.pairs, self.at, self.path = workers, c, pairs, sorted(at), path
        self.best, self.log, self.files = best, log, []

    def evaluate(self, steps: int) -> None:
        file = self.path.with_name(f"{self.path.name}_step{steps}.zip")
        self.model.save(file)
        self.files.append(file)
        clicks, peeks = self.workers.play(("model", str(file)), self.c, self.pairs)
        cost = float((clicks + self.c * peeks).mean())
        better = cost < self.best["cost"]
        if better:
            self.best.update(cost=cost, steps=steps, file=file)
        self.log(f"    {steps:>8d} adım: doğrulama maliyeti {cost:.2f} (tıklama {clicks.mean():.2f}, "
                 f"göz atma {peeks.mean():.1f}){' ← en iyi' if better else ''}")

    def keep_best(self) -> Path:
        """Copies the best checkpoint to path.zip and the cloned policy (step 0) to path_bc.zip, and removes the
        checkpoint files."""
        final = self.path.with_name(f"{self.path.name}.zip")
        shutil.copyfile(self.best["file"], final)
        clone = self.path.with_name(f"{self.path.name}_step0.zip")
        if clone in self.files:
            shutil.copyfile(clone, self.path.with_name(f"{self.path.name}_bc.zip"))
        for file in self.files:
            file.unlink(missing_ok=True)
        return final

    def _on_step(self) -> bool:
        while self.at and self.num_timesteps >= self.at[0]:
            self.at.pop(0)
            self.evaluate(self.num_timesteps)
        return True


def positive_control_report(workers: Workers, c: float, pairs: Pairs, final: Path, graph, information,
                            sample, peek_mode: str = "single") -> dict:
    """Positive control: the labelled fixed rule's cost on pairs, and how often the chosen model and the cloned
    policy it started from peek on pages with and without the privileged label."""
    clicks, peeks = workers.play(("labelled",), c, pairs)
    out = {"labelled_rule_cost": float((clicks + c * peeks).mean()), "labelled_rule_peeks": float(peeks.mean())}
    print(f"    etiketli sabit kural: maliyet {out['labelled_rule_cost']:.2f} (tıklama {clicks.mean():.2f}, "
          f"göz atma {peeks.mean():.1f})", flush=True)
    env = PeekEnv(graph, information, c, sample, max_clicks=MAX_CLICKS, privileged=True, peek_mode=peek_mode)
    clone = final.with_name(f"{final.stem}_bc.zip")
    for name, path in (("seçilen model", final), ("taklit modeli", clone)):
        if not path.exists():
            continue
        use = label_use(env, model_policy(MaskablePPO.load(path, device="cpu")), pairs)
        out[name] = use
        print(f"    {name}: etiketli sayfalarda göz atma %{100 * use['peek_share_label']:.1f} "
              f"({use['pages_label']} sayfa), etiketsiz sayfalarda %{100 * use['peek_share_no_label']:.1f} "
              f"({use['pages_no_label']} sayfa)", flush=True)
    return out


def main(argv: list[str] | None = None) -> None:
    import training

    parser = argparse.ArgumentParser(description="5. aşama RL ajanı: eşik kuralını taklitle başlayan maskeli PPO, "
                                                 "Türkçe grafta kısa yollu oyunlar. Yalnızca eğitim ve doğrulama; "
                                                 "nihai test: python -m rl_evaluation --stage final")
    parser.add_argument("--costs", default="0.005,0.01,0.02,0.03")
    parser.add_argument("--seed", type=int, default=0, help="eğitim tohumu")
    parser.add_argument("--pair-seed", type=int, default=0, help="doğrulama ve test çiftlerinin tohumu (kapı: 0)")
    parser.add_argument("--timesteps", type=int, default=300_000)
    parser.add_argument("--eval-at", default="50000,100000,200000,300000",
                        help="PPO sırasında doğrulamada ölçülen adım sayıları (taklit politikası her zaman ölçülür)")
    parser.add_argument("--train-pool", type=int, default=20000, help="eğitim çifti havuzu (eğitim hedefleri)")
    parser.add_argument("--validation-pairs", type=int, default=2000)
    parser.add_argument("--max-distance", type=int, default=3)
    parser.add_argument("--bc-games", type=int, default=3000, help="taklit için uzman oyunu sayısı (0: taklit yok)")
    parser.add_argument("--bc-epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--clip-range", type=float, default=0.1)
    parser.add_argument("--target-kl", type=float, default=0.02, help="0: sınır yok")
    parser.add_argument("--ent-coef", type=float, default=0.0, help="entropi katsayısı (keşif)")
    parser.add_argument("--tensorboard", type=Path, help="eğitim eğrilerinin yazılacağı klasör")
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--shaping", action="store_true", help="mesafe modeliyle potansiyel tabanlı ödül şekillendirme")
    parser.add_argument("--tau-source", choices=["validation", "phase4"], default="validation",
                        help="taklit edilen τ: kısa yollu doğrulamada seçilen (rl_evaluation --stage thresholds) "
                             "ya da Aşama 4'ün")
    parser.add_argument("--skip-existing", action="store_true",
                        help="ayar dosyası (.json) olan c ve tohumları atla: kesilen bir çalıştırmayı tamamlamak için")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8, help="gösterim ve değerlendirme oyunları için süreç sayısı")
    parser.add_argument("--save", type=Path, help="seçilen modellerin klasörü (varsayılan: modeller klasöründe rl/)")
    parser.add_argument("--gamma", type=float, default=GAMMA,
                        help="indirim katsayısı (ilk tur 0.999; ikinci tur 1: getiri tam olarak eksi cezalı maliyet)")
    parser.add_argument("--pair-set", choices=["phase5", "round2"], default="phase5",
                        help="ara kayıtların seçildiği çiftler: ilk turun doğrulama çiftleri ya da ikinci turun "
                             "seçim kümesi")
    parser.add_argument("--privileged", action="store_true",
                        help="yalnızca tanı (pozitif kontrol): gözleme BFS'ten gelen 'göz atmak yarar' etiketi "
                             "eklenir; bu ajan oynanabilir değildir")
    parser.add_argument("--peek-actions", choices=["single", "page"], default="single",
                        help="single: her adaya ayrı göz atma eylemi; page: sayfada tek 'hepsine göz at' eylemi")
    args = parser.parse_args(argv)
    th.set_num_threads(args.threads)
    th.manual_seed(args.seed)

    import datasets

    graph, _articles, information, meta, splits = training.load_trained("trwiki")
    costs = [float(x) for x in args.costs.split(",")]
    if args.tau_source == "phase4":
        taus = training.choose_thresholds(meta["threshold_table"], costs)
    else:
        from rl_evaluation import load_thresholds

        taus = load_thresholds(datasets.model_dir("trwiki") / "rl", args.pair_seed, args.validation_pairs,
                               args.max_distance)
    pair_folder = datasets.model_dir("trwiki") / "rl" / "pairs"
    validation, pool = phase5_pairs(graph, splits, args.pair_seed, args.validation_pairs, args.train_pool,
                                    args.max_distance, pair_folder)
    if args.pair_set == "round2":
        from rl_evaluation import round2_sets

        validation = round2_sets(graph, splits, args.pair_seed, args.max_distance, pair_folder)["selection"]
    save_dir = args.save or datasets.model_dir("trwiki") / "rl"
    save_dir.mkdir(parents=True, exist_ok=True)
    eval_at = [int(x) for x in args.eval_at.split(",") if x]
    selection_name = "ikinci turun seçim kümesi" if args.pair_set == "round2" else "doğrulama"
    print(f"trwiki · en kısa yol ≤ {args.max_distance} · eğitim havuzu {len(pool)} çift · {selection_name} "
          f"{len(validation)} · tohum {args.seed} · {args.timesteps} adım · γ {args.gamma:g} · "
          f"{args.n_envs} ortam · lr {args.learning_rate:g} · kırpma {args.clip_range:g} · "
          f"hedef KL {args.target_kl:g} · "
          f"entropi {args.ent_coef:g} · şekillendirme {'açık' if args.shaping else 'kapalı'} · "
          f"{args.threads} iş parçacığı · {args.workers} oyun süreci · göz atma eylemi {args.peek_actions}",
          flush=True)
    if args.privileged:
        print("POZİTİF KONTROL: gözlemde ayrıcalıklı etiket var; bu ajan oynanabilir değildir ve kapıda kullanılmaz",
              flush=True)

    executor = ProcessPoolExecutor(args.workers, initializer=_init_worker,
                                   initargs=("trwiki", pool.starts, pool.targets, args.shaping, None, args.privileged,
                                             args.peek_actions))
    workers = Workers(executor)
    summary = []
    for c in costs:
        tau = taus[f"{c:g}"]
        done = save_dir / f"ppo_c{c:g}_seed{args.seed}.json"
        if args.skip_existing and done.exists():
            # Written after the model file is complete, so an interrupted training is never skipped
            record = json.loads(done.read_text(encoding="utf-8"))
            print(f"\nc = {c:g} · tohum {args.seed} daha önce eğitilmiş, atlanıyor ({done.name})", flush=True)
            summary.append((c, record["validation_cost"], record["expert_validation_cost"], record["chosen_steps"]))
            continue
        started = time.perf_counter()
        print(f"\nc = {c:g} · taklit edilen eşik kuralı τ = {tau:g} ({args.tau_source})", flush=True)
        sample = pool_sampler(pool.starts, pool.targets)
        scaling_env = PeekEnv(graph, information, c, sample, max_clicks=MAX_CLICKS, seed=args.seed + 7,
                              privileged=args.privileged, peek_mode=args.peek_actions)
        loc, scale = feature_scaling(scaling_env, seed=args.seed)

        vec_env = training_vec_env(c, pool, args.seed, args.n_envs, args.shaping, REWARD_SCALE, args.privileged,
                                   args.peek_actions)
        model = MaskablePPO(
            CandidatePolicy, vec_env, learning_rate=args.learning_rate, n_steps=2048 // args.n_envs,
            batch_size=256, n_epochs=5, gamma=args.gamma, clip_range=args.clip_range, ent_coef=args.ent_coef,
            target_kl=args.target_kl or None, seed=args.seed, verbose=0, device="cpu",
            tensorboard_log=str(args.tensorboard) if args.tensorboard else None,
            policy_kwargs={"feature_loc": loc, "feature_scale": scale, "relative_title": True,
                           "page_peek": args.peek_actions == "page"},
        )
        agreement = None
        if args.bc_games > 0:
            data = workers.demonstrations(tau, c, args.seed, args.bc_games, gamma=args.gamma)
            agreement = behaviour_cloning(model, data, epochs=args.bc_epochs, seed=args.seed)
            print(f"  taklit: {args.bc_games} uzman oyunu, {len(data['actions'])} adım, uzmanla aynı eylem "
                  f"%{100 * agreement:.1f} ({time.perf_counter() - started:.0f} sn)", flush=True)
        else:  # PPO from the randomly initialised policy; "step 0" below is that policy
            print("  taklit yok: PPO rastgele başlatılmış politikadan başlıyor", flush=True)

        path = save_dir / f"ppo_c{c:g}_seed{args.seed}"
        best = {"cost": np.inf, "steps": -1}
        callback = CheckpointEvaluation(workers, c, validation, eval_at, path, best,
                                        log=lambda m: print(m, flush=True))
        callback.init_callback(model)
        expert_clicks, expert_peeks = workers.play(("expert", tau), c, validation)
        rule = "sayfa düzeyinde eşik kuralı" if args.peek_actions == "page" else "eşik kuralı"
        print(f"    uzman ({rule} τ={tau:g}): doğrulama maliyeti {(expert_clicks + c * expert_peeks).mean():.2f} "
              f"(tıklama {expert_clicks.mean():.2f}, göz atma {expert_peeks.mean():.1f})", flush=True)
        callback.evaluate(0)  # the cloned policy (the initial one with --bc-games 0)
        if args.timesteps > 0:
            model.learn(total_timesteps=args.timesteps, callback=callback, reset_num_timesteps=True,
                        tb_log_name=f"c{c:g}_seed{args.seed}")
        vec_env.close()
        final = callback.keep_best()
        print(f"  eğitim ve doğrulama {time.perf_counter() - started:.0f} sn; seçilen: {best['steps']} adım "
              f"({final.name})", flush=True)

        control = {}
        if args.privileged:
            control = positive_control_report(workers, c, validation, final, graph, information, sample,
                                              args.peek_actions)
        expert_cost = float((expert_clicks + c * expert_peeks).mean())
        record = {"c": c, "seed": args.seed, "tau": tau, "tau_source": args.tau_source, "gamma": args.gamma,
                  "pair_set": args.pair_set, "privileged": args.privileged, "peek_actions": args.peek_actions,
                  "positive_control": control,
                  "chosen_steps": best["steps"],
                  "validation_cost": best["cost"], "expert_validation_cost": expert_cost,
                  "bc_agreement": agreement, "seconds": round(time.perf_counter() - started),
                  "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
        final.with_suffix(".json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        summary.append((c, best["cost"], expert_cost, best["steps"]))
    executor.shutdown()

    print(f"\ntrwiki · doğrulama · {len(validation)} çift · en kısa yol ≤ {args.max_distance} · "
          f"çift tohumu {args.pair_seed} · eğitim tohumu {args.seed}")
    print(f"{'c':>6s} {'RL':>8s} {'uzman':>8s} {'fark':>7s} {'seçilen adım':>13s}")
    for c, cost, expert_cost, steps in summary:
        print(f"{c:6g} {cost:8.2f} {expert_cost:8.2f} {cost - expert_cost:+7.2f} {steps:13d}")
    print("Nihai test bu komutta yapılmaz: python -m rl_evaluation --stage final")


if __name__ == "__main__":
    main()
