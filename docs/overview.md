# Project overview

*[Türkçe](proje-ozeti.md)*

**Wikirace agent on Turkish Wikipedia.** In Wikirace you start on one Wikipedia article and try to reach a target
article by clicking links only. This project builds an agent that plays the game on Turkish Wikipedia, and asks
what reinforcement learning (RL) actually contributes to playing it well. It is a graduation project in Software
Engineering.

## The question changed once

**Phase 1: an information-cost agent (stages 1–5).** The first version of the game charged for information. The
agent sees link titles for free, but reading a candidate's intro ("peeking") costs c, and the total cost is
clicks + c × peeks. The goal was an RL agent that learns *when* peeking is worth it.

- A prototype was built on the English Wikispeedia dataset, then moved to a 29,178-article subgraph of the most-read
  Turkish Wikipedia articles (dump of 1 October 2026).
- Distance models, fixed-rule agents, imitation learning and PPO were built step by step.
- The first final test (14 December 2026) did **not** pass the gate. A third round, planned in advance, passed it:
  on 20,000 new pairs the RL agent was cheaper than the gate reference by 1.43 ± 0.20 clicks at c = 0.02 and
  1.67 ± 0.21 at c = 0.03. ([Stage 5 report](1-bilgi-maliyetli/asama5-kapi.md), Turkish.)

The gains were small compared with how often agents failed to reach the target at all. The harder problem was
navigation itself: finding the right link.

**Phase 2: navigation (v1).** The new question: how close to the shortest path can the agent get, and does RL add
anything over a strong supervised ranker?

- Main game G1: no going back, at most 100 clicks. Measure: SPL = success × d / max(d, route length), where d is
  the shortest-path length.
- Reference ranker N4: LambdaRank on TF-IDF, two multilingual embeddings and Bilge (a Turkish embedding model).
- RL agent PPO-Full: at each step it chooses between N4's first candidate and Bilge's best within the top 10.
- Preregistered final test on 12,000 tasks, run once: PPO-Full beat N4 by **+0.060 SPL [+0.054, +0.067]** and
  **+3.4 points of success**. ([Final test](2-navigasyon-v1/navigasyon-ppo-nihai-test.en.md).)
- The agent wins 81% of its games but struggles with the last link: in 92% of the lost games that came within two
  clicks of the target, the right link was never one of its two options.
  ([What the agent does](2-navigasyon-v1/navigasyon-v1-ajan-davranisi.en.md).)

**Phase 3: second generation (v2).** Where does the remaining gap come from, and would RL help more with a stronger
ranker?

- A preregistration fixed the thresholds before any results were seen.
- Stronger candidate pools (H6, H8) raised the number of tasks where the full optimal route is reachable, but the
  preregistered threshold for building a stronger ranker (N4+) was not met.
- On the same two options, a one-step supervised selector matched PPO in SPL (difference +0.0014
  [−0.0061, +0.0088]). PPO's edge was in success only (+1.94 points), from long wins.
- Conclusion: the bottleneck is local information and candidate generation, not the decision algorithm. No new
  PPO was trained. ([Decision report](3-ikinci-nesil/navigasyon-v2-karar.en.md).)

## What the project shows

1. **RL helps, but less than it seems.** RL beat the greedy ranker clearly and under preregistered rules. Most of
   that gain is also reachable with simple supervised selection.
2. **The candidates matter more than the chooser.** An agent choosing between two options can complete the optimal
   route in at most 1,228 of 3,200 selection tasks, however good its choices are.
3. **Process.** Every gate, preregistration and final test was written down before results were seen, and the
   protected test sets were opened once. Negative results were reported as they came.

## How it was built

The author designed the study and made every decision. Coding, experiments and report drafts were carried out with
AI coding agents (Claude Code and GPT Codex), and independent checks were run with a second agent.

## Where to go next

- [Reading guide](README.md): every document, in order.
- Application: a static site in `app/` that replays the agent's games and lets you play the same tasks
  ([guide](../app/README.md)).
