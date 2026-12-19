# What does the agent do in its games? Game results of PPO-Full v1

*English translation of [navigasyon-v1-ajan-davranisi.md](navigasyon-v1-ajan-davranisi.md).*

This document describes the games of the PPO-Full v1 agent that passed the final test. The questions are: how
many games does it win, how close to the shortest path are its wins, and where does it get stuck when it loses?

**In short:** the agent is good at getting close to the target and struggles to find the last link. It wins 81%
of its games. In about half of its wins it finds the shortest path or a path only one click longer. In 82% of the
games it loses, it gets within two clicks of the target. In 92% of those losses, the right link never entered the
two options the agent can choose from.

> **Level of evidence.** Sections 1–4 and 6 are descriptive breakdowns computed from the final-test records. The
> preregistered decision measure (the SPL difference) is in the [final test report](navigasyon-ppo-nihai-test.en.md).
> Section 5 comes from the selection-set games and is exploratory, because the final-test records do not store the
> remaining distance step by step.

## The rules of the game (reminder)

- The connected graph of the 29,178 most-read articles of Turkish Wikipedia. Start and target are drawn at random;
  the shortest-path length d is 2, 3, 4 or 5+ clicks (equal numbers of tasks in the four strata).
- The G1 game: no going back, at most 100 clicks. When the target is visible on the page it is clicked
  automatically.
- At every step the agent picks one of two options: the first candidate of the N4 ranker (a0), or the candidate
  that the Bilge embedding rates best within the top 10 (a1). PPO only decides between these two.
- The measure is SPL = success × d / max(d, route length). A game won by the shortest path scores 1, a lost game 0.

Numbers: 12,000 tasks × 3 training seeds = **36,000 games**. For comparison, the values of the N4 greedy agent on
the same tasks (deterministic, 12,000 games) are also given.

## 1. Win rate

| Outcome | Games | Rate |
|---|---:|---:|
| Won | 29,280 | 81.33% |
| Lost | 6,720 | 18.67% |
| **Total** | **36,000** | 100% |

About 81 of every 100 games are won. N4 wins 77.98% of the same tasks.

## 2. How close to the shortest path are the wins?

The denominator is the 29,280 won games only. "Extra clicks" = route length − shortest-path length.

| Deviation from the shortest path | Games | Rate |
|---|---:|---:|
| Exactly the shortest path | 9,241 | 31.56% |
| 1 extra click | 5,351 | 18.28% |
| 2 extra clicks | 2,651 | 9.05% |
| 3–5 extra clicks | 3,276 | 11.19% |
| 6–10 extra clicks | 2,283 | 7.80% |
| 11–20 extra clicks | 2,192 | 7.49% |
| 21 or more extra clicks | 4,286 | 14.64% |

Cumulatively:

| Among won games | PPO-Full v1 | N4 |
|---|---:|---:|
| Shortest path | 31.56% | 26.56% |
| At most 1 extra click | 49.84% | 44.45% |
| At most 2 extra clicks | 58.89% | 52.72% |
| At most 5 extra clicks | 70.08% | 64.69% |
| At most 10 extra clicks | 77.88% | 72.89% |

In about half of its wins, the agent finds the shortest path or one that is a single click longer.

## 3. Mean and median route: a long tail

| Among won games | PPO-Full v1 | N4 |
|---|---:|---:|
| Mean shortest path | 3.49 clicks | 3.50 clicks |
| Mean route | 12.83 clicks | 15.74 clicks |
| Mean extra clicks | 9.34 | 12.24 |
| Median route | 5 clicks | 6 clicks |
| Median extra clicks | 2 | 2 |
| Median route / shortest path | 1.50× | 1.67× |

The median is 5 clicks while the mean is 12.83. The gap comes from games in which the agent wanders for a long
time:

- in the longest 25% of wins, the extra clicks are 8 or more;
- in the longest 10%, 32 or more;
- in the longest 5%, 53 or more (63 for N4).

So most of the distribution is good, but long routes pull the mean up.

## 4. By starting distance

| Shortest path | Win rate | Shortest path among wins | At most +1 among wins | Mean route among wins |
|---|---:|---:|---:|---:|
| 2 clicks | 82.69% | 38.75% | 56.68% | 10.06 |
| 3 clicks | 81.14% | 28.80% | 47.31% | 12.75 |
| 4 clicks | 80.81% | 30.26% | 48.11% | 13.81 |
| 5+ clicks | 80.69% | 28.27% | 47.09% | 14.78 |

The win rate barely changes with the starting distance. Even tasks that start only two clicks from the target
are lost 17.31% of the time. The difficulty is not the length of the path but the target's neighbourhood: the
last approach.

## 5. How close do lost games get to the target? (selection set, exploratory)

The final-test records do not store the remaining distance step by step. The **1,800 lost PPO games** of the
selection set (3,200 tasks × 3 seeds), where detailed decision records exist, were therefore examined.

| In the lost game, the agent… | Games | Rate |
|---|---:|---:|
| was 3 or fewer clicks from the target at least once | 1,770 | 98.33% |
| was 2 clicks from the target at least once | 1,475 | 81.94% |
| reached 2 clicks after the first click | 1,394 | 77.44% |

- Leaving out tasks that already start two clicks away, the agent reaches two clicks from the target in 1,049
  (76.35%) of the remaining 1,374 losses.
- Per lost game, the agent is two clicks from the target an average of **7.13 times** while it still has enough
  budget to finish. Among the 1,475 games that reach that distance, the number is 8.70.

**Why can't it win?** In the 1,475 lost games that reached two clicks, all states visited at that distance with
enough budget left were examined together. Each game was assigned a class by the best of those states:

| Situation | Games | Rate |
|---|---:|---:|
| The link that leads to the target never entered N4's top 10 | 1,018 | 69.02% |
| It entered the top 10 but never one of the two options (a0, a1) | 338 | 22.92% |
| It was one of the two options but PPO did not choose it | 119 | 8.07% |

In **91.93%** of these losses, the right link never entered the two options the agent could choose from. The share
of the decision-maker (PPO) is 8%. This points the same way as the [route diagnosis](navigasyon-v1-rota-tanisi.md)
(Turkish), and it explains why the second-generation study focused on candidate generation
([decision report](../3-ikinci-nesil/navigasyon-v2-karar.en.md)).

## 6. All games in one table

The distribution of the 36,000 final-test games:

| Outcome | Rate |
|---|---:|
| Won by the shortest path | 25.67% |
| Won with 1 extra click | 14.86% |
| Won with 2 extra clicks | 7.36% |
| Won with 3–5 extra clicks | 9.10% |
| Won with 6–10 extra clicks | 6.34% |
| Won with 11 or more extra clicks | 17.99% |
| Lost | 18.67% |

## Reproduction

```bash
cd src
python nav_v1_behaviour.py
```

- It only reads existing records; it plays no games and trains no models:
  - `nav/ppo_final_v1/results.npz` (final-test results);
  - `nav/ppo_pilot_v1/selection/seed{0,1,2}_full.npz` and `nav/route_audit_v1/replay.npz` (selection set).
- Output: `nav/v1_behaviour/summary.json`. Every number in this document matches that file.
- Tests: `tests/test_nav_v1_behaviour.py` (synthetic, no data needed).
- The "entered the top 10" and "one of the two options" classes come from the route diagnosis fields `pool_ok`,
  `a0_ok` and `a1_ok`: whether a link that lowers the distance to the target by one is in the corresponding set in
  that state.

---

← [Final test](navigasyon-ppo-nihai-test.en.md) · [Reading guide](../README.md) · [Route diagnosis](navigasyon-v1-rota-tanisi.md) (Turkish) →
