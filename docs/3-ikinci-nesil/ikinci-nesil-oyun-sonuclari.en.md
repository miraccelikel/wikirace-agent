# Game results of the second-generation agents

*English translation of [ikinci-nesil-oyun-sonuclari.md](ikinci-nesil-oyun-sonuclari.md).*

The same breakdown as in the [game results of the v1 agent](../2-navigasyon-v1/navigasyon-v1-ajan-davranisi.en.md),
for the six agents compared in the second generation. The question: how do the games change when a supervised
selector or a simple tree takes PPO's place?

**In short:** the six agents play very similar games. All of them win 78–81% of their games, and in about 82% of
the games they lose they get within two clicks of the target. The difference is in the detail: the supervised
selector B wins fewer games but finds the shortest path more often when it wins; PPO (D) wins more games, but those
extra wins are long routes. In games lost within two clicks of the target, for every selector the right link never
enters the two options in about 90% of cases.

> **Level of evidence.** All numbers come from the selection set (3,200 tasks) and are exploratory. None of these
> agents was tested independently. The preregistered comparisons and intervals are in
> [20A](raporlar/20A-p4-dort-ajan.md) (Turkish) and the [decision report](navigasyon-v2-karar.en.md).

## The agents

All six agents play the same game (G1), with the same information (R0) and the same two options (a0: N4's first
candidate, a1: Bilge's best within the top 10). Only the way they decide between the two options differs.

| Agent | How it decides | Games |
|---|---|---:|
| A | Always a0 (N4 greedy) | 3,200 |
| B | One-step supervised selector (BFS labels) | 3,200 |
| B′ | B + extra labels | 3,200 |
| C | Depth-3 tree imitating PPO (3 seeds) | 9,600 |
| G | B relabelled on its own states with DAgger (20C) | 3,200 |
| D | PPO-Full v1 (3 seeds) | 9,600 |

## 1. Win rate and SPL

| Agent | Win rate | SPL | d = 2 | d = 3 | d = 4 | d = 5+ |
|---|---:|---:|---:|---:|---:|---:|
| A | 77.97% | 0.4406 | 79.25% | 77.38% | 77.38% | 77.88% |
| B | 79.31% | 0.5035 | 81.25% | 79.38% | 78.25% | 78.38% |
| B′ | 79.72% | 0.5018 | 81.00% | 80.13% | 79.25% | 78.50% |
| C | 80.94% | 0.5030 | 82.08% | 81.04% | 80.42% | 80.21% |
| G | 80.28% | 0.5033 | 81.50% | 80.50% | 80.00% | 79.13% |
| D | 81.25% | 0.5049 | 82.25% | 81.54% | 80.54% | 80.67% |

As in v1, the win rate barely changes with the starting distance. In SPL, the five agents other than A differ
from each other by at most 0.0031.

## 2. How close to the shortest path are the wins?

The denominator is each agent's won games.

| Agent | Shortest path | At most +1 | At most +2 | At most +5 | Mean route | Median route | Bound of the longest 5% |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 27.21% | 44.65% | 53.27% | 64.13% | 15.12 | 6 | 57 extra clicks |
| B | **33.85%** | **51.81%** | 61.35% | 73.64% | **12.92** | 5 | 58 |
| B′ | 33.05% | 51.16% | 60.64% | 73.54% | 13.05 | 5 | 59 |
| C | 31.88% | 50.30% | 60.26% | 71.56% | 13.26 | 5 | 58 |
| G | 33.32% | 50.49% | 59.63% | 73.10% | 13.28 | 5 | 59 |
| D | 32.19% | 50.44% | 60.00% | 71.44% | 13.08 | 5 | 56 |

Every selector shortens A's long routes: the median route falls from 6 to 5 and the mean from 15 to 13. The long
tail does not go away for any of them; the bound of the longest 5% of wins is 56–59 extra clicks for every agent.

## 3. All games in one table

The denominator is all games.

| Agent | Won by the shortest path | Won with at most +1 | Won with 11+ extra clicks | Lost |
|---|---:|---:|---:|---:|
| A | 21.22% | 34.81% | 21.72% | 22.03% |
| B | **26.84%** | **41.09%** | **15.72%** | 20.69% |
| B′ | 26.34% | 40.78% | 16.12% | 20.28% |
| C | 25.80% | 40.71% | 17.41% | 19.06% |
| G | 26.75% | 40.53% | 16.59% | 19.72% |
| D | 26.16% | 40.98% | 17.58% | **18.75%** |

This table is what the decision report's "D − B: no difference in SPL, +1.94 points in success" looks like in the
games. The games D wins over B become long-route wins (11+ extra clicks: 17.58% vs 15.72%), while B is slightly
ahead on wins by the shortest path. That is why their SPLs are almost equal.

## 4. What happens near the target in lost games?

The classification from the v1 document: by the best of the states visited two clicks from the target while there
was still enough budget to finish.

| Agent | Losses | Came within 2 clicks | Right link never in the top 10 | In the top 10 but never one of the two options | An option but not chosen |
|---|---:|---:|---:|---:|---:|
| A | 705 | 573 (81.28%) | 63.22% | 18.21% | 18.56% |
| B | 662 | 542 (81.87%) | 67.72% | 21.89% | 10.39% |
| B′ | 649 | 530 (81.66%) | 68.11% | 21.70% | 10.19% |
| C | 1,830 | 1,512 (82.62%) | 67.68% | 23.64% | 8.68% |
| G | 631 | 522 (82.73%) | 67.62% | 22.99% | 9.39% |
| D | 1,800 | 1,475 (81.94%) | 69.02% | 22.92% | 8.07% |

The denominator of the last three columns is the losses that reached two clicks from the target with enough budget
left (571 for A; the same as the second column for the others).

- **Learning a selector halves the errors a selector can fix.** The "an option but not chosen" share is 18.6% for
  A and 8–10% for every learned selector.
- **Almost all remaining errors are out of the selector's hands.** For every learned selector, in 90–92% of these
  losses the right link never enters one of the two options. Even a perfect selector could not save them.
- The agents follow different routes, so their loss counts and denominators differ. The rates are therefore for a
  rough comparison.

## What it means

v1 asked "does RL add anything over a greedy ranker?"; the answer is yes. The second generation's games show that
nearly all of that contribution comes from **a learned choice between two options**; whether PPO or a one-step
supervised model makes that choice hardly changes the games. Better games need not a better selector but better
candidate generation that gets the right link into the options ([decision report](navigasyon-v2-karar.en.md),
section 2.5).

## Reproduction

```bash
cd src
python nav_v2_behaviour.py
```

- It only reads existing game records; the loaders check the records' hashes:
  - A: `nav/pre_rl_v1/selection/a0_games.npz`, `a0_decisions.npz`;
  - B, B′, C: `nav/v2_local/20A/chunks/`;
  - G: `nav/v2_local/20C/chunks/selection_G3_*` (the version chosen in 20C);
  - D: `nav/ppo_pilot_v1/selection/` and `nav/route_audit_v1/replay.npz`.
- Output: `nav/v2_behaviour/summary.json`. Every number in this document matches that file.
- Win rates and SPLs match the values in the 20A and 20C reports; D's loss breakdown matches section 5 of the v1
  document.
- Tests: `tests/test_nav_v2_behaviour.py` (synthetic).

---

← [Decision report](navigasyon-v2-karar.en.md) · [Reading guide](../README.md) · [Games of the v1 agent](../2-navigasyon-v1/navigasyon-v1-ajan-davranisi.en.md) →
