# Documentation · Reading guide

*[Türkçe](README.tr.md)*

This folder holds the full research record of a Wikirace agent for Turkish Wikipedia. Documents marked **EN** are
in English. The detailed reports are in Turkish (**TR**): they are the original records, and many of them were
written before their results were known.

## Where to start

**Quick read (about 20 minutes, English):**

1. [Project overview](overview.md) **EN**: the whole story on one page.
2. [Final test](2-navigasyon-v1/navigasyon-ppo-nihai-test.en.md) **EN**: the main result. PPO-Full v1 beats N4 by
   +0.060 SPL [+0.054, +0.067] and +3.4 points of success.
3. [What the agent does in its games](2-navigasyon-v1/navigasyon-v1-ajan-davranisi.en.md) **EN**: won and lost
   games. The agent gets close to the target but misses the last link.
4. [Second-generation decision report](3-ikinci-nesil/navigasyon-v2-karar.en.md) **EN**: why no new PPO was
   trained; separating the effects.

## A few terms

| Term | Meaning |
|---|---|
| d | Shortest-path length from start to target, in clicks. Tasks are split evenly into d = 2, 3, 4, 5+. |
| SPL | Success × d / max(d, route length). Winning by the shortest path scores 1, losing scores 0. |
| G1 | The main game: no going back, at most 100 clicks; the target is clicked automatically when visible. |
| N4 | Reference ranker (`C_lambdarank`): LambdaRank on TF-IDF, two multilingual embeddings and Bilge features. |
| a0, a1 | The agent's two options: N4's first candidate, and Bilge's best within the top 10. |
| PPO-Full v1 | The RL agent that chooses between a0 and a1 and passed the final test. Used in the application. |
| Selection / confirmation / test | Development set, a one-time confirmation set and a final test set opened once. |
| H1–H8, N4+ | Candidate pools and the stronger ranker tried in the second generation. |
| R0, R1, R2 | Information regimes: v1's information; full page text plus the target's links; candidate intros (diagnosis only). |
| A, B, C, D | The four second-generation agents: N4, supervised selector, tree imitating PPO, PPO. |

**Level of evidence.** Results on preregistered sets opened once (stage 5 final test, navigation confirmation and
final test) are confirmatory. Every result on the selection set, including the whole second generation, is
exploratory.

## Folder layout

| Folder | Contents |
|---|---|
| [1-bilgi-maliyetli/](1-bilgi-maliyetli/) | Information-cost agent: stage 1–5 gate reports and side experiments |
| [2-navigasyon-v1/](2-navigasyon-v1/) | Navigation v1: protocol, diagnosis, PPO pilot, confirmation, final test, agent behaviour |
| [3-ikinci-nesil/](3-ikinci-nesil/) | Second generation: preregistration, decision report and [step reports](3-ikinci-nesil/raporlar/) |
| [arsiv/](arsiv/) | Plans and working notes that later documents replaced |

## 1. Information-cost agent (stages 1–5)

| # | Document | What it covers |
|---|---|---|
| 1 | [Stage 1: preparation](1-bilgi-maliyetli/asama1-kapi.md) TR | Wikispeedia and Turkish Wikipedia data, dump parser, feasibility. |
| 2 | [Stage 2: Wikispeedia prototype](1-bilgi-maliyetli/asama2-kapi.md) TR | Graph, TF-IDF, game, evaluation tool; first sign of the value of peeking; comparison with West and Leskovec. |
| 3 | [Stage 3: Turkish data pipeline](1-bilgi-maliyetli/asama3-kapi.md) TR | Page views, the 29,178-article subgraph, intros, embeddings (including Bilge). |
| 4 | [Stage 4: distance models](1-bilgi-maliyetli/asama4-kapi.md) TR | Distance models, fixed-rule agents and the decision point on the value of peeking. |
| 4a | [RL learning steps](1-bilgi-maliyetli/ogrenme-basamaklari.md) TR | CartPole, Q-learning on a small graph, West–Leskovec SARSA, masked PPO on Wikispeedia. |
| 4b | [Four experiments before RL](1-bilgi-maliyetli/rl-oncesi-deneyler.md) TR | Paired SARSA, Turkish embeddings, learnability of peeking, live cost measurement. |
| 4c | [Link ranking on Wikispeedia](1-bilgi-maliyetli/wikispeedia-siralama.md) TR | LambdaRank, MiniLM and E5; SARSA's long routes. |
| 4d | [Search without revisits on Wikispeedia](1-bilgi-maliyetli/wikispeedia-tekrarsiz-arama.md) TR | The effect of revisiting pages. |
| 5 | [Stage 5: information-cost RL agent](1-bilgi-maliyetli/asama5-kapi.md) TR | Imitation + PPO, gated agent; first final test (gate not met), third round and final test on 20,000 pairs (gate met). |

## 2. Navigation v1

| # | Document | What it covers |
|---|---|---|
| 6 | [Protocol](2-navigasyon-v1/navigasyon-protokolu.md) TR | The new question, game rules (G1/G2), SPL, sets, power analysis; approved 16 December 2026. |
| 7 | [Diagnosis](2-navigasyon-v1/navigasyon-tani.md) TR | Where agents lose clicks; counterfactual branching, games with going back, candidate-pool oracles. |
| 8 | [Rankers and the RL decision](2-navigasyon-v1/navigasyon-karar.md) TR | Nine ranker candidates, choosing N4, last-approach analyses, RL design. |
| 9 | [Three studies before RL](2-navigasyon-v1/navigasyon-rl-oncesi.md) TR | The a0/a1 actions, a single threshold rule, an audit of the reward function. |
| 10 | [Final preparation before RL](2-navigasyon-v1/navigasyon-rl-son-hazirlik.md) TR | First-click signal, the G1 environment, the γ fix, training draft. |
| 11 | [PPO pilot](2-navigasyon-v1/navigasyon-ppo-pilot.md) TR | Three seeds × 300,000 steps; PPO-Full and controls on the selection set. |
| 12 | [PPO confirmation](2-navigasyon-v1/navigasyon-ppo-teyit.md) TR | Frozen models on the confirmation set, once: ΔSPL +0.063, passed. |
| 13 | [**PPO final test**](2-navigasyon-v1/navigasyon-ppo-nihai-test.en.md) EN · [TR](2-navigasyon-v1/navigasyon-ppo-nihai-test.md) | 12,000 tasks, once: ΔSPL +0.060 [+0.054, +0.067], success +3.4 pp; passed. |
| 14 | [**What the agent does**](2-navigasyon-v1/navigasyon-v1-ajan-davranisi.en.md) EN · [TR](2-navigasyon-v1/navigasyon-v1-ajan-davranisi.md) | Win rate, closeness to the shortest path, long routes, and what happens near the target in lost games. |
| 15 | [Route diagnosis](2-navigasyon-v1/navigasyon-v1-rota-tanisi.md) TR | At which step the agent loses the shortest route; with two options the full route is reachable in 1,228 / 3,200 tasks. |

## 3. Second generation (v2)

The study began with a plan ([archived](arsiv/navigasyon-v2-calisma-plani.md)) and a preregistration written
before any results were seen. It then ran in 15 steps and closed with a decision report.

| Document | What it covers |
|---|---|
| [Preregistration](3-ikinci-nesil/navigasyon-v2-onkayit.md) TR | Information regimes, sample, thresholds; approved 18 December 2026. |
| [**Decision report**](3-ikinci-nesil/navigasyon-v2-karar.en.md) EN · [TR](3-ikinci-nesil/navigasyon-v2-karar.md) | Separating the effects, power analysis and the conclusion. Read this first. |

<a id="v2-raporlar"></a>

### Step reports (TR)

| Step | Report | Result |
|---|---|---|
| P1 | [09 · v1 audit and preregistration](3-ikinci-nesil/raporlar/09-p1-v1-kapanis.md) | v1 records and identities verified; preregistration drafted. |
| P2 | [10 · Text and link index](3-ikinci-nesil/raporlar/10-p2-metin-dizini.md) | All 29,178 articles indexed with text and link context. |
| P2 | [11 · Last-approach errors](3-ikinci-nesil/raporlar/11-p2-son-yaklasma.md) | First errors by remaining distance; context of right and wrong candidates at d = 2. |
| P3 | [12 · R0 candidate pools](3-ikinci-nesil/raporlar/12-p3-r0-havuzlari.md) | H1–H6 compared; by the preregistered rule the best R0 pool is H6. |
| P3 | [13 · Training-state records](3-ikinci-nesil/raporlar/13-p3-egitim-durumlari.md) | 9,600 games, 277,201 decision states; shared training data for later steps. |
| P3 | [14 · H7 and embedding-free H8](3-ikinci-nesil/raporlar/14-p3-h7-h8.md) | H7 beats N4 at d = 2 and falls behind at d ≥ 3. |
| P3 | [15 · MiniLM and Bilge pilot](3-ikinci-nesil/raporlar/15-p3-bilge-pilot.md) | Context embeddings did not pass the preregistered benefit threshold. |
| P3 | [17 · N4+ set-up decision](3-ikinci-nesil/raporlar/17-p3-n4-arti.md) | Condition not met: H7 +0.58, H8 +0.04 points; threshold +2 points. N4+ not trained. |
| P3 | [18A · Measuring the R1 pools](3-ikinci-nesil/raporlar/18A-p3-r1-olcum.md) | Full-route reachability 2,353 / 3,200 with H8, 2,137 with H1. |
| P3 | [18B · Candidate-intro diagnosis (AS6)](3-ikinci-nesil/raporlar/18B-p3-as6.md) | Seeing candidate intros gives no consistent gain over titles. |
| P4 | [19 · Selectors B, B′, C](3-ikinci-nesil/raporlar/19-p4-seciciler.md) | Supervised selectors and trees imitating PPO trained. |
| P4 | [20A · Four agents](3-ikinci-nesil/raporlar/20A-p4-dort-ajan.md) | PPO − supervised selector: SPL +0.0014 [−0.0061, +0.0088]. RL ≈ supervised selection. |
| P4 | [20B · Action space](3-ikinci-nesil/raporlar/20B-p4-eylem-alani.md) | More options raise reachability (4→10: +643 tasks) but cannot be learned with R0 features. |
| P4 | [20C · DAgger selector](3-ikinci-nesil/raporlar/20C-p4-dagger.md) | DAgger did not change SPL: G − B −0.0002. |
| P5 | [21 · Final evaluation](3-ikinci-nesil/raporlar/21-p5-karar.md) | No new v2 PPO recommended; power analysis. |

Steps 16 (Bilge with H8) and 20D (CMA-ES) were skipped by decision.

## Archive (TR)

Plans and working notes written along the way. Their content moved into later reports; they are kept unchanged as
a historical record.

| Document | What it covers | Replaced by |
|---|---|---|
| [Route diagnosis plan](arsiv/navigasyon-v1-tani-plani.md) | The route diagnosis measures, written before the study. | [Route diagnosis](2-navigasyon-v1/navigasyon-v1-rota-tanisi.md) |
| [Approaching the shortest path](arsiv/navigasyon-kisa-yol-notlari.md) | Data sizes, Optimal@0 and Optimal@1, the limit of two actions, research ideas. | [Preregistration](3-ikinci-nesil/navigasyon-v2-onkayit.md) |
| [Second-generation work plan](arsiv/navigasyon-v2-calisma-plani.md) | Steps P1–P5, four-agent comparison, time and resource plan. | [Step reports](3-ikinci-nesil/raporlar/) and [decision report](3-ikinci-nesil/navigasyon-v2-karar.en.md) |

## Project status

| Part | Status |
|---|---|
| Stages 1–4 | Done. In stage 3, a manual check of 20 sample articles' links against the live pages is still open. |
| Stage 5: information-cost RL agent | Gate met in the third-round final test. |
| Navigation v1 | Done: confirmation and final test passed (17 December 2026). |
| Second generation | Done (19 December 2026). The preregistered N4+ condition was not met, so the change in RL's contribution could not be measured. |
| Application | Starting: a static site in `app/` (Watch and Play) that reads only exported game records. |

## Other

- [Tests](testler.md) TR: list of test files and how to run them.
- Setup and data download: the repository [README](../README.md).
