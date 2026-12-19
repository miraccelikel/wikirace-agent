# Navigation PPO: final test

*English translation of [navigasyon-ppo-nihai-test.md](navigasyon-ppo-nihai-test.md). The Turkish original is the
record of the test; if the two disagree, the original holds.*

17 December 2026. Protocol v2 (section 6, decision 7) and Addendum v2.1 ([navigasyon-protokolu.md](navigasyon-protokolu.md), Turkish).
Earlier steps: [pilot](navigasyon-ppo-pilot.md) and [confirmation](navigasyon-ppo-teyit.md) (Turkish). The final test was
run once, after the confirmation had passed, with the user's separate approval on 17 December 2026.

## Decision summary

**FINAL TEST PASSED.** On the `sets_v2` test set (3,000 test targets × 4 strata = 12,000 tasks), the three frozen
PPO-Full models beat N4 in SPL and kept the success rate.

| Primary measure (PPO-Full − N4) | Estimate | Two-sided 95% interval | Condition | Result |
|---|---|---|---|---|
| Overall ΔSPL | **+0.0602** | [+0.0537; +0.0667] | lower bound > 0 | **passed** |
| Success difference | **+3.36 pp** | [+2.61; +4.05] pp | lower bound ≥ −2 pp | **passed** |

- The SPL lower bound, +0.0537, exceeds the practical-importance reference of +0.03. Under the protocol, the claim
  **"at least +0.03 SPL"** can be made.
- Each of the three seeds points the same way on its own. Their ΔSPL lower bounds lie between +0.053 and +0.055.

**Secondary family** (tested because the primary decision held; one-sided, family-level α = 0.025, Holm):

| Effect | Estimate | One-sided p | Holm order and bound | Result |
|---|---|---|---|---|
| E1 far effect, PPO-Full − N4 (d = 4 and 5+) | +0.0514 | 0.0001 | 1; 0.0083 | **rejected: better on far tasks** |
| E3 PPO-Full − frozen full threshold rule | +0.0450 | 0.0001 | 2; 0.0125 | **rejected: better than the threshold rule** |
| E2 H (far effect − near effect) | −0.0176 | 1.0000 | 3; 0.025 | not rejected |

p = 0.0001 = 1/(B + 1); that is, none of the 10,000 bootstrap draws reached zero or below.

H could not be rejected: **the claim "the gain grows with distance" cannot be made**. The estimate of H is negative.
The gain is largest at d = 2 and similar at d = 3, 4 and 5+. This last observation is a description, not a tested
hypothesis.

## 1. Primary decision and strata

**Method.**
- In each task, the three seeds' SPL and success were first averaged within the game, then the same task's N4
  value was subtracted.
- The four strata were combined with equal weight.
- Intervals came from `nav_metrics.target_bootstrap`: targets were resampled together with their four strata,
  2,000 replicates, seed 0, percentile interval.
- The decision rule, seeds and implementation details were written to `registration.json` before the test was
  opened.

| d₀ | ΔSPL [95%] | Success difference, pp [95%] |
|---|---|---|
| 2 | +0.0872 [+0.0780; +0.0964] | +3.82 [+3.04; +4.62] |
| 3 | +0.0509 [+0.0434; +0.0589] | +3.51 [+2.70; +4.27] |
| 4 | +0.0500 [+0.0422; +0.0576] | +3.14 [+2.32; +3.97] |
| 5+ | +0.0529 [+0.0448; +0.0607] | +2.96 [+2.17; +3.72] |
| **Overall** | **+0.0602 [+0.0537; +0.0667]** | **+3.36 [+2.61; +4.05]** |

**Per seed** (each seed against N4, same bootstrap; intervals not averaged):

| Seed (checkpoint) | ΔSPL [95%] | Success difference, pp [95%] | Far effect | H |
|---|---|---|---|---|
| 0 (200k) | +0.0593 [+0.0526; +0.0660] | +3.23 [+2.45; +3.98] | +0.0525 | −0.0137 |
| 1 (300k) | +0.0616 [+0.0552; +0.0681] | +3.64 [+2.86; +4.38] | +0.0513 | −0.0207 |
| 2 (300k) | +0.0597 [+0.0531; +0.0663] | +3.21 [+2.45; +3.93] | +0.0505 | −0.0185 |

## 2. Measurements

Rates are over all tasks. **Optimal** means won with L = d₀; **≤ 1 extra** means won with L ≤ d₀ + 1. Overall
values are equal-weight averages of the four strata.

| Policy | Success | SPL | Optimal | ≤ 1 extra | Median extra clicks when won |
|---|---|---|---|---|---|
| N4 | 0.7798 | 0.4406 | 0.2071 | 0.3466 | 2 |
| Frozen full threshold rule (τ = 2.630) | 0.7849 | 0.4558 | 0.2092 | 0.3414 | 2 |
| PPO-Full seed 0 | 0.8120 | 0.4999 | 0.2569 | 0.4037 | 2 |
| PPO-Full seed 1 | 0.8162 | 0.5022 | 0.2579 | 0.4079 | 2 |
| PPO-Full seed 2 | 0.8118 | 0.5003 | 0.2553 | 0.4044 | 2 |
| **PPO-Full mean** | **0.8133** | **0.5008** | **0.2567** | **0.4053** | 2 |

**By stratum** (N4 → PPO-Full mean):

| d₀ | Success | SPL | Optimal | ≤ 1 extra | Median extra clicks |
|---|---|---|---|---|---|
| 2 | 0.789 → 0.827 | 0.420 → 0.507 | 0.231 → 0.320 | 0.374 → 0.469 | 2 → 1 |
| 3 | 0.776 → 0.811 | 0.423 → 0.474 | 0.198 → 0.234 | 0.341 → 0.384 | 2 → 2 |
| 4 | 0.777 → 0.808 | 0.453 → 0.503 | 0.214 → 0.245 | 0.343 → 0.389 | 2 → 2 |
| 5+ | 0.777 → 0.807 | 0.466 → 0.519 | 0.185 → 0.228 | 0.329 → 0.380 | 2 → 2 |

In the 5+ stratum, 2,972 of the 3,000 tasks have d₀ = 5, 27 have d₀ = 6 and one has d₀ = 8. SPL uses the true
distance.

**Threshold rule.** Its difference from N4 is +0.0153 (descriptive). On the selection set this difference was
+0.0193. Most of its gain comes from d = 2; at d = 3 and 4 it is below N4.

**Losses.**
- Every loss is by budget (100 clicks); there are no dead-end or no-option losses.
- Number of losses: N4 2,643, threshold 2,581, PPO-Full 2,256 / 2,206 / 2,258.

**Own wins and shared wins** were kept apart. For shared wins, the denominator is the tasks that both agents won.

| Seed | Shared wins (denominator) | Paired click difference PPO − N4 | Mean clicks in PPO's own wins | Mean clicks in N4's own wins |
|---|---|---|---|---|
| 0 | 9,175 / 12,000 | −3.37 | 12.86 | 15.74 |
| 1 | 9,214 / 12,000 | −3.62 | 13.03 | 15.74 |
| 2 | 9,212 / 12,000 | −3.53 | 12.62 | 15.74 |

By stratum, the paired difference lies between −3.3 and −3.9 clicks for every seed. Denominators are about
2,280–2,340 tasks per stratum.

**Behaviour.**
- PPO-Full chose a1 in ~61–74% of its decisions: 2,465–3,263 times on the first click and 182,776–220,837 times
  in later decisions. This matches the behaviour in the pilot.
- The 627 tasks that need no decision ended the same way under every policy.

## 3. Interpretation and limits

- **Where does the gain come from?** Success (+3.4 pp), the optimal rate (+5.0 pp) and the "≤ 1 extra" rate
  (+5.9 pp) rose together. On shared wins, PPO used ~3.5 fewer clicks.
- **What the SPL gain does not mean.** It is not evidence that the agent plans ahead. PPO only chooses between
  N4's first candidate and Bilge's candidate. In the pilot this choice was tightly tied to the ranking gap.
- **The source of the gain was not decomposed.** The shuffled-feature control suggested in the pilot was not run.
  How much of the gain comes from the features and how much from the high a1 rate is unknown.
- **Consistency with earlier estimates.** The overall differences on selection (+0.064), confirmation (+0.063) and
  the final test (+0.060) are very close.
- **Earlier use of the test targets.** The protocol asks for this to be reported explicitly.
  - The directed-pair overlap with every earlier file is zero.
  - Target overlaps (per file; `active_sets.json`):
    - stage 5, third-round final test: 2,622;
    - first-round final test: 1,776;
    - old gate test: 1,038;
    - archived `sets_v1` test: 534.
  - None of these targets was used to train any model.
  - Because the stage 4 test pairs were not stored, no "never-used targets" claim is made.
- **Limits of generalisation.** The results are conditional on the graph of the 30,000 most-read Turkish
  Wikipedia articles, the G1 game (k = 10, budget 100, no going back) and the three trained seeds. In practice
  the 5+ stratum is d = 5.

## 4. Integrity and reproduction

**Pre-check** (before the test data was opened):
- Verified:
  - the models and their success safeguards;
  - the pilot lock and the locked code;
  - that the confirmation decision was "passed";
  - `threshold.json` (`837ca785…`, τ = 2.6296);
  - the test path and hash in `active_sets.json` (`21c2bbaf…`).
- New code was checked on development data only:
  - on the recorded selection results, the decision code reproduced the pilot report's intervals exactly;
  - on 200 selection tasks, the threshold-rule wrapper gave the same results as the recorded threshold games.

**Safe runner** `src/nav_ppo_final.py` (commit `013a2b7`).
- `run` opens `sets_v2/test.npz` only if its resolved path and hash match the record.
- The command line accepts no alternative set, path or model.
- Lock files, the part journal and overwrite protection work as in the confirmation.

**Data integrity** (`integrity.json`):
- 12,000 records and unique pairs, 3,000 targets; one task from each of the four strata per target.
- Distances match BFS.
- All targets are in the test split; none in training or validation.
- Overlap with selection, checkpoint selection and the training pool is 0. Overlap with the confirmation set is 0
  according to the manifest record; the confirmation set was not reopened.

**Run integrity.**
- All 1,200 parts were submitted and recorded exactly once; part hashes match the journal.
- 5 policies × 12,000 = 60,000 games; every task exactly once per policy.
- No NaN; no won game with more than 100 or fewer than d₀ clicks.
- No interruption, retry or replay.

**Records** (`data/interim/trwiki/20261001/nav/ppo_final_v1/`, local, outside Git):

| File | SHA-256 |
|---|---|
| `registration.json` | `c51d31984c77b09426b940868895a1fa2d2cbe0b777e18be5497ef7d57f047dc` |
| `integrity.json` | `d60eaab2e81b0ac17465a241b0ab3ccb6bbd72e587a83d7ba304b5525722b3cb` |
| `results.npz` | `9c8d3ed678803390377ef60c6133a7b05375265e6d9e7623a5943d7d330f2d20` |
| `run_manifest.json` | `3e24b5ff8f057e6c08ce7b95966520959af45caa36b34a6205c607d0818671cf` |
| `decision.json` | `00fad55881add014832d3a2414b1e2b0c75506369f50fea938df24413784c545` |
| `journal.jsonl` | `3a402e0b9ac72d87a3f8f81a4568706e812cf8cfbdbecefbe1b84d2a4e2ff9d9` |

Models:
- N4 `f02cecbb…`;
- PPO-Full `3bcf3f77…` (seed 0, 200k), `9d5f88dd…` (seed 1, 300k), `ba03b7c1…` (seed 2, 300k).

**Commands** (from `src/`):

```
python -m nav_ppo_final precheck --workers 2
python -m nav_ppo_final run --workers 2
python -m nav_ppo_final report
```

**Time and resources.**
- The run took 4,424 s (~74 min): 2 workers, CPU only, 11:35–12:48.
- Computing the report took 56 s.
- Free RAM stayed between 1.8 and 3.2 GB.

**Tests.**
- `tests/test_nav_ppo_final.py`: 6 synthetic tests. They cover:
  - the target × stratum matrix;
  - our own bootstrap draws giving the same intervals as `target_bootstrap`;
  - the one-sided p;
  - Holm's step-down stopping;
  - the primary decision bounds;
  - the secondary family;
  - protections against re-running.
- 64 related tests passed in total; `ruff check src tests` is clean.

**Implementation note.** The seed mean can drift by ~1e-17 in floating point. Values closer than 1e-12 to a bound
are therefore treated as equal to it. This rule was recorded before the test; the results were far from every
bound, so it did not affect the decision.

**Deviations.** None.

**Local commits** (no push):
- `013a2b7`: final-test runner and its tests; before the test;
- `ba4249a`: this report and the README link.

## 5. Conclusion

Under rules recorded in advance:
- The two-action PPO-Full policy trained with RL beat the best supervised ranker (N4) in SPL, with the same
  information and the same game.
- It kept the success rate; in fact success also rose.
- It was better on far tasks and against the frozen threshold rule.
- It could not be shown that the gain grows with distance.

The confirmation and final-test steps of this line of the protocol are complete. No new experiment or training
was started.
