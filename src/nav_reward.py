"""Mathematical audit of reward options for a future RL experiment (prompt 05, section 3). No training here.

S: success (0/1), d0: the start pair's true shortest distance, L: all clicks of the game, the automatic target click
included. The options, as episode returns with gamma = 1:

- R1 (current proposal): S - 0.01 L. Every click costs 0.01; reaching the target adds 1 in the same transition as
  the last click. A lost game keeps only its click costs, so an early dead end (L small) costs less than a game lost
  at the budget (L = 100). "R1 with a full-budget loss" (S - 0.01 (S L + (1 - S) 100)) is the variant that charges
  every loss like a budget loss, the convention of the old peek environment (scaled); it is a different reward.
- R2 (terminal SPL): S d0 / max(d0, L). Needs d0 when the reward is computed (never as an observation).
- R3 (no true distance): S / max(1, L). For a fixed task R2 = d0 R3, so both order the outcomes of one task in the
  same way; they weigh tasks differently (R3 favours short tasks).

Transitions: the policy acts only at disagreements (a0 != a1). Agreements and the automatic target click are moves
without a policy step; their clicks are charged to the transition in which they happen, so with gamma = 1 the
return does not depend on how forced moves are grouped. With gamma < 1 it does (discounting counts policy steps,
not clicks), which is why gamma = 1 is proposed for an episodic game with a hard click limit.
"""
import numpy as np

CLICK_COST = 0.01
BUDGET = 100
EVENTS = ("choice", "agree", "auto_target")  # a policy decision, a forced click (a0 == a1), the target's click


def r1(success, clicks, loss_counts_budget: bool = False, budget: int = BUDGET):
    s = np.asarray(success, dtype=np.float64)
    length = np.asarray(clicks, dtype=np.float64)
    if loss_counts_budget:
        length = np.where(s > 0, length, budget)
    return s - CLICK_COST * length


def r2(success, d0, clicks):
    s = np.asarray(success, dtype=np.float64)
    d = np.asarray(d0, dtype=np.float64)
    return s * d / np.maximum(d, np.asarray(clicks, dtype=np.float64))


def r3(success, clicks):
    return np.asarray(success, dtype=np.float64) / np.maximum(1.0, np.asarray(clicks, dtype=np.float64))


def transitions(events: list[str], success: bool, d0: int, reward: str) -> tuple[float, list[float]]:
    """Rewards of a game played as a list of click events.

    Returns (reward collected before the first policy step, rewards of the policy steps): a policy step starts at a
    "choice" and collects every click until the next choice or the end; clicks before the first choice (forced ones)
    belong to the reset. The success bonus (R1) or the terminal reward (R2, R3) is paid in the last transition."""
    if any(e not in EVENTS for e in events):
        raise ValueError(f"unknown event in {events}")
    groups: list[int] = [0]  # clicks per segment; segment 0 is the reset
    for e in events:
        if e == "choice":
            groups.append(0)
        groups[-1] += 1
    clicks = len(events)
    if reward == "r1":
        rewards = [-CLICK_COST * g for g in groups]
        rewards[-1] += float(success)
    elif reward in ("r2", "r3"):
        rewards = [0.0] * len(groups)
        rewards[-1] = float(r2(success, d0, clicks) if reward == "r2" else r3(success, clicks))
    else:
        raise ValueError(f"unknown reward: {reward}")
    return rewards[0], rewards[1:]


def discounted(initial: float, step_rewards: list[float], gamma: float) -> float:
    """Return from the reset: the reset reward undiscounted, then the policy steps discounted by gamma^t."""
    return initial + float(sum(r * gamma ** t for t, r in enumerate(step_rewards)))


def terminal_return(reward, policy_steps, gamma: float) -> np.ndarray:
    """Discounted return of a terminal-only reward seen from the first policy step: reward * gamma^max(m - 1, 0),
    m = policy steps (disagreements only; agreements and automatic clicks are not steps). A game with m = 0 keeps
    its reward although no policy step saw it."""
    m = np.asarray(policy_steps, dtype=np.float64)
    return np.asarray(reward, dtype=np.float64) * gamma ** np.maximum(m - 1, 0)


def mean_over_tasks(values: np.ndarray, d0: np.ndarray, equal_strata: bool = True) -> float:
    """Mean of per-game values, either plain or with the four main strata weighted equally."""
    from nav_metrics import MAIN_STRATA, stratum

    if not equal_strata:
        return float(np.mean(values))
    labels = stratum(np.asarray(d0))
    return float(np.mean([values[labels == s].mean() for s in MAIN_STRATA]))


def rescore(success, d0, clicks) -> dict[str, float]:
    """Stratum-equal mean of every reward for the recorded games of one policy."""
    d0 = np.asarray(d0)
    return {"r1": mean_over_tasks(r1(success, clicks), d0),
            "r1_full_budget_loss": mean_over_tasks(r1(success, clicks, loss_counts_budget=True), d0),
            "r2_spl": mean_over_tasks(r2(success, d0, clicks), d0),
            "r3": mean_over_tasks(r3(success, clicks), d0),
            "success": mean_over_tasks(np.asarray(success, dtype=np.float64), d0)}


def kendall_tau(a: list[float], b: list[float]) -> float:
    """Kendall's tau-a between two score lists over the same policies (ties count zero)."""
    n = len(a)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    s = sum(np.sign(a[i] - a[j]) * np.sign(b[i] - b[j]) for i, j in pairs)
    return float(s / len(pairs)) if pairs else float("nan")


HAND_GAMES = {  # name: (success, d0, clicks)
    "optimal": (1, 3, 3),
    "long_win": (1, 3, 40),
    "win_on_the_last_allowed_click": (1, 3, 100),
    "early_dead_end": (0, 3, 4),
    "budget_loss": (0, 3, 100),
}


def hand_table() -> dict[str, dict[str, float]]:
    return {name: {"r1": float(r1(s, L)), "r1_full_budget_loss": float(r1(s, L, loss_counts_budget=True)),
                   "r2_spl": float(r2(s, d, L)), "r3": float(r3(s, L))}
            for name, (s, d, L) in HAND_GAMES.items()}


def two_policy_example() -> dict:
    """Two tasks with d0 = 2, both won by both policies: A takes 2 and 20 clicks, B 5 and 5."""
    a, b = np.array([2, 20]), np.array([5, 5])
    one, two = np.ones(2), np.full(2, 2)
    return {"A": {"r1": float(r1(one, a).mean()), "spl": float(r2(one, two, a).mean())},
            "B": {"r1": float(r1(one, b).mean()), "spl": float(r2(one, two, b).mean())}}


def success_tradeoff_example() -> dict:
    """d0 = 2: P wins 60% of games optimally (2 clicks) and loses the rest at the budget; Q always wins in 4."""
    p = {"r1": 0.6 * float(r1(1, 2)) + 0.4 * float(r1(0, 100)), "spl": 0.6 * 1.0, "success": 0.6}
    q = {"r1": float(r1(1, 4)), "spl": 0.5, "success": 1.0}
    return {"P": p, "Q": q}


def gamma_table(gammas=(1.0, 0.999)) -> dict:
    """The hand games as event lists: every click a policy step except the target's automatic click."""
    out = {}
    for name, (s, d, L) in HAND_GAMES.items():
        events = ["choice"] * (L - 1) + ["auto_target" if s else "choice"]
        out[name] = {f"{reward}_gamma{g}": discounted(*transitions(events, bool(s), d, reward), g)
                     for reward in ("r1", "r2", "r3") for g in gammas}
    return out
