# Second-generation navigation study · Decision report (P5)

*English translation of [navigasyon-v2-karar.md](navigasyon-v2-karar.md). The step reports it cites are in
Turkish; if the two versions disagree, the Turkish original holds.*

19 December 2026 · Session 21 · Branch `nav/v2`, HEAD `d3c8b33`

[Work plan](../arsiv/navigasyon-v2-calisma-plani.md) · [Preregistration](navigasyon-v2-onkayit.md) ·
[Step reports](raporlar/) · [21 · final evaluation report](raporlar/21-p5-karar.md)

> **Outcome (19 December 2026).** The project owner accepted the recommendation below: the second generation is
> closed, and PPO-Full v1 stays frozen as the agent used in the application.

## Decision

**No new v2 PPO training is recommended.**

- **Reasons.**
  - The preregistered N4+ set-up threshold was not met (17): the top-10 coverage difference at d = 2 and 3 is
    +0.58 points for H7 [−1.39, +2.52] and +0.04 points for H8 [−2.13, +2.12]. The threshold is +2 points with a
    lower bound > 0.
  - Since N4+ was not built, there is no strong-ranker row. I = G(N4+) − G(N4) therefore cannot be measured.
  - The plan's rule is explicit: "If N4+ cannot be built or does not meet its condition, no v2 PPO training is
    recommended."
- **The four-agent result does not call for a new PPO either.**
  - On the same two proposals, the supervised selector B cannot be told apart from PPO-Full v1 (D) in SPL:
    D − B +0.0014 [−0.0061, +0.0088].
  - D is ahead only in success: +1.94 points [+1.01, +2.92]. This comes from long wins that strayed from the
    optimum.
  - The depth-3 imitation tree C follows D closely: SPL +0.0019 [−0.0010, +0.0048].
- **User decisions.** 16 (full embedding) and 20D (CMA-ES) were skipped by the user's decision. The DAgger
  selector G from 20C was recorded as additional evidence.

**Branches of the plan's decision rule that apply:**

1. **B is close to D in SPL.** B is kept as the strong reference. There is no concrete extra problem a new PPO
   would be expected to solve.
2. **C keeps D's performance.** A small model can be considered for the application. But C learned by imitating
   PPO; it is not a method without PPO.
3. **The candidate source is the dominant problem.**
   - In about 80–83% of first optimal losses, neither of the two proposals is correct.
   - The sources that raise reachability most are H8 (R1, needs new information) and H6 (R0).
   - But single-step coverage does not carry over to d = 3. A single candidate scorer trained on free R0 features
     also cannot turn the extra candidates into hits (20B).

**The single recommended next decision** (a recommendation only; the user decides).

- Close the second-generation line "RL's contribution when the ranker gets stronger" on this data.
- Keep v1 PPO-Full frozen as the application reference.
- Treat candidate generation only under a separate, new plan and preregistration (an H8-based proposal in R1).
  This is not an RL experiment.
- The decision itself needs no computation. If the application route is chosen, an estimated 30–60 min for
  documentation and packaging.
- Every selection-set result is exploratory. No independent superiority or equivalence claim is made.

## 1. Integrity check (reports and development records only)

| Step | Status | Main output | Source |
|---|---|---|---|
| 09 · P1 | COMPLETED | v1 identities, preregistration; thresholds approved on 18 December | [09](raporlar/09-p1-v1-kapanis.md) |
| 10 · P2 | COMPLETED | Text and link index of 29,178 articles | [10](raporlar/10-p2-metin-dizini.md) |
| 11 · P2 | COMPLETED | Diagnosis of last-approach errors | [11](raporlar/11-p2-son-yaklasma.md) |
| 12 · P3 | COMPLETED | R0 pools; best is H6 | [12](raporlar/12-p3-r0-havuzlari.md) |
| 13 · P3 | COMPLETED | Training sample; 9,600 PPO games, 277,201 states | [13](raporlar/13-p3-egitim-durumlari.md) |
| 14 · P3.1 | COMPLETED | H7, embedding-free H8 | [14](raporlar/14-p3-h7-h8.md) |
| 15 · P3.1 | COMPLETED | Embedding threshold not met | [15](raporlar/15-p3-bilge-pilot.md) |
| 16 | **SKIPPED** (user) | — | report 17 |
| 17 · P3.1 | COMPLETED; **N4+ CONDITION NOT MET** | H7 / H8 frozen | [17](raporlar/17-p3-n4-arti.md) |
| 18A · P3 | COMPLETED | R1 pools; best is H8 | [18A](raporlar/18A-p3-r1-olcum.md) |
| 18B · P3.2 | COMPLETED | AS6 diagnosis | [18B](raporlar/18B-p3-as6.md) |
| 19 · P4.1 | COMPLETED | B, B′, C0–C2 trained | [19](raporlar/19-p4-seciciler.md) |
| 20A · P4.1 | COMPLETED | 16,000 selection games, four agents | [20A](raporlar/20A-p4-dort-ajan.md) |
| 20B · P4.2 | COMPLETED | Action space and learnability | [20B](raporlar/20B-p4-eylem-alani.md) |
| 20C · P4.3 | COMPLETED | DAgger selector G (additional evidence) | [20C](raporlar/20C-p4-dagger.md) |
| 20D · P4.3 | **SKIPPED** (user, 19 December) | — | this document |

**Checks in this session.** Only the hashes of the records 21 uses were checked (`v2_local/21/power.json` ›
`inputs`):

- the 20A and 20C manifests;
- the 20C checkpoint selection;
- the three D records.

The check values recomputed from these records match the reports:

- D − B: SPL +0.0014, success +1.94;
- G − B: SPL −0.0002, success +0.97;
- D − C: SPL +0.0019;
- D − A: SPL +0.0644.

The protected confirmation, test and archive files were not opened.

## 2. Separating the effects

### 2.1 Reachability (selection, 3,200 tasks, full optimal route)

| Scope | Reachable tasks | Rate | Source |
|---|---:|---:|---|
| Two proposals (N4's first + Bilge's first) | 1,228 | 38.38% | v1 route diagnosis, 20B |
| Three / four proposals | 1,468 / 1,494 | 45.9% / 46.7% | 20B |
| H1 (N4 top 10) | 2,137 | 66.78% | 12 |
| H2 / H3 (top 20 / 50, separate budget) | 2,491 / 2,855 | 77.84% / 89.22% | 12 |

Every two-action agent can complete the optimal route in at most 1,228 tasks. However good the selector is, this
upper bound does not change.

### 2.2 Candidate generation (same budget of 10 candidates)

| Pool | Regime | Reachable | vs H1 (tasks, 95%) | Source |
|---|---|---:|---|---|
| H4 (Bilge top 10) | R0 | 2,019 | −118 [−181, −53] | 12 |
| H5 (N4 + Bilge) | R0 | 2,286 | +149 [+105, +198] | 12 |
| **H6** (N4 + Bilge + TF-IDF) | R0 | 2,296 | +159 [+118, +206] | 12 |
| H7 (P(v → t)) | R1 | 2,323 | +186 [+136, +239] | 18A |
| **H8** (H7 + structural context) | R1 | 2,353 | +216 [+167, +269] | 18A |

- **Single step and full route diverge.** In internal validation H7 beats N4 at d = 2: MRR +0.073, Recall@2
  +9.1 points. But at d = 3 and d ≥ 4 it is clearly behind: MRR −0.10 and −0.13 (14).
- **The same picture on the selection states** (18A): about +4.6 points at d = 2, 7.5–7.7 points behind at d = 3.
  Even so, the reachability gain on the full route holds; it is largest for starts at d₀ = 4 and 5+.
- **Semantic context added no signal** (15). The MiniLM and Bilge embeddings did not pass the preregistered
  benefit threshold:
  - MiniLM d = 2 ΔMRR −0.0009 [−0.027, +0.024];
  - Bilge −0.0068 [−0.030, +0.016].
- **Candidate intros (R2, AS6, 18B and 19A).** For diagnosis only.
  - On optimal prefixes they are worse than titles: −4.55 / −3.44 points in the top 2.
  - Under task-weighted sensitivity, the d = 3 advantage disappears.
  - R2 information entered no game or selection.

### 2.3 Information regime (R0 → R1)

- The best pool in R1 is H8, the best in R0 is H6. The difference is +57 tasks [+10, +102].
- The extra information has two parts:
  - the context of the opened page;
  - the outgoing links in the target's intro (t → v).
- The t → v indicator contributes significantly to the top two ranks at d = 2: Recall@2 +3.7 points [+0.8, +6.6]
  (14).
- The regime difference is the joint effect of the ranker and the information; it is not attributed to the model
  architecture alone.
- R1 was used in no game. All P4 games are in R0.

### 2.4 Selector (same two proposals, R0, selection games)

| Agent | Success | SPL | Optimal@0 | Optimal@1 | Heavy detour |
|---|---:|---:|---:|---:|---:|
| A (N4) | 78.0% | 0.4406 | 21.2% | 34.8% | 43.8% |
| B (supervised) | 79.3% | 0.5035 | 26.8% | 41.1% | 36.4% |
| B′ (extra labels) | 79.7% | 0.5018 | 26.3% | 40.8% | 36.4% |
| C (imitation tree, 3 seeds) | 80.9% | 0.5030 | 25.8% | 40.7% | 36.5% |
| G (DAgger, 20C) | 80.3% | 0.5033 | 26.8% | 40.5% | 36.3% |
| D (PPO-Full v1, 3 seeds) | 81.3% | 0.5049 | 26.2% | 41.0% | 36.3% |

**Differences** (SPL in percentage points, SPL × 100; 95% interval in brackets):

| Difference | SPL | Success |
|---|---|---|
| **D − B (main)** | +0.14 [−0.61, +0.88] | **+1.94 [+1.01, +2.92]** |
| D − C (same seed) | +0.19 [−0.10, +0.48] | +0.31 [−0.31, +0.93] |
| B′ − B | −0.17 [−0.65, +0.29] | +0.41 [−0.56, +1.31] |
| G − B | −0.02 [−0.49, +0.44] | +0.97 [+0.00, +1.97] |
| D − G | +0.17 [−0.57, +0.88] | +0.97 [−0.09, +2.02] |
| D − A (v1 reproduction) | +6.44 [+5.13, +7.77] | +3.28 [+1.88, +4.70] |
| B − A | +6.29 [+5.06, +7.57] | +1.34 [+0.03, +2.63] |

**Reading:**

- **The selector's contribution over N4's greedy rule is large.** D − A and B − A are almost the same (about
  +6.3–6.4 points in SPL). Nearly all of this contribution is also obtained with one-step supervised selection.
- **RL's extra contribution over supervised selection does not show in SPL.** There is +1.94 points in success.
  This difference stays around zero up to an extra-click limit of 10 and appears at k ≥ 20 (20A, 20B).
- **G (B + expert labels on its own states) closes half of this success gap** (point estimate +0.97 / +0.97).
  - In SPL and in keeping the optimal route it does not differ from B: first optimal losses 2,344 vs 2,341.
  - The partial expert can label only 19% of disagreements (20C).
- **B′'s extra labels did not help.**

### 2.5 Where the first optimal loss comes from (selection, 20B and 20C)

| | B | G | D (3 seeds) |
|---|---:|---:|---:|
| First optimal loss | 2,341 | 2,344 | 7,089 |
| Wrong pairwise choice | 412 (17.6%) | 404 (17.2%) | 1,351 (19.1%) |
| Correct candidate elsewhere in H1 | 933 | 941 | 2,796 |
| Outside H1 | 996 | 999 | 2,942 |

The selector can only affect the losses in the first row. In all the other losses the correct candidate is outside
the two proposals, or there is none.

**Widening the action space** (20B):

- Reachable tasks: 2→3 +240, 3→4 +26, 4→10 +643.
- A candidate scorer trained in R0, however, barely raises the hit rate (task-weighted 54.6% → 55.2%). The direct
  2→10 hit difference is +0.64 points [+0.11, +1.17] (20C appendix).

## 3. Hypotheses, conditions, uncertainties and cancelled arms

**Hypotheses and results:**

| Hypothesis (plan) | Result | Status |
|---|---|---|
| Combining sources puts the right link in the pool more often at the same budget | Yes on the full route (H6 +159, H8 +216 tasks). In a single step only at d = 2. | Exploratory, supported |
| t → v in the target intro and context strengthen N4 (N4+) | d2 + d3 top-10 coverage +0.58 / +0.04 points | **Threshold not met** |
| A semantic context embedding beats embedding-free H8 | Bilge and MiniLM did not | **Threshold not met** |
| On the same two proposals, PPO beats the supervised selector in SPL | D − B +0.0014 [−0.0061, +0.0088] | Not shown (no equivalence claim) |
| PPO's behaviour can be reduced to a simple rule | D − C +0.0019 [−0.0010, +0.0048] | Largely yes; C depends on PPO |
| Wider labelling (B′) helps | B′ − B −0.0017 | Not shown |
| Labels on its own states (DAgger) help | G − B SPL −0.0002; success +0.97 [+0.00, +1.97] | No in SPL; borderline in success |
| Action expansion is learnable | Coverage grows, hit rate stays flat | Not with these features |

**Conditions:**

- All P4 results are conditional on R0, the two proposals and training states drawn from PPO routes.
- The training states of B, C and G came from states PPO visited.
- The selection set was used in many sessions; all results are exploratory.
- Training seeds were not counted as independent tasks.

**Uncertainties:**

- **Seed.** D's single-seed differences are scattered: D0 − B −0.13, D1 − B +0.47, D2 − B +0.09 SPL points. With
  three seeds, the between-seed variance is a rough estimate.
- **Sample size.** The 112-target control in 15 fell behind the 560-target H8. The embedding decision rests on a
  small sample.
- **Partial expert.** The labels of B and G cover only "exactly one is optimal" states. This cannot teach
  recovery after a detour.

**Cancelled or skipped arms:**

| Arm | Reason |
|---|---|
| 16 · full Bilge context embedding | Skipped by the user's decision; in 15 both embeddings failed the threshold |
| N4+ training and its matched N4 control | Set-up threshold not met in 17 |
| 18A · N4+ transition threshold, greedy N4+ games | Not applicable without N4+ |
| 20D · CMA-ES | User decision (19 December): C already showed that a simple rule can match PPO |
| P5 · two rankers × three decision methods design | No N4+; not written, as the plan requires (see section 4) |

## 4. Why the v2 PPO design was not written, and a simpler option

If the N4+ condition were met, the plan called for a 2 × 3 design: N4 / N4+ × greedy / B / PPO. Both rows would
have the same reward, γ = 1, seeds, 12 observations, two actions and a budget of 100 clicks. Since the condition
was not met, the design was not written.

**What the change of information regime means.** N4+ would carry R1 information. So even on the same states, the
difference between rows would be the joint effect of two things:

- a better ranker;
- more observed information.

I could not separate the two. This note holds if N4+ is built in the future.

**A simpler option** (discussion, not a recommendation).

- **2 × 2 design.** Without PPO: N4 / N4+ × greedy / B. It asks "does the contribution of learned selection change
  when the ranker gets stronger?" without new RL training.
  - B trains in seconds. In 20A, B matched D's SPL.
  - But it does not answer the RL-contribution question; it only measures the selector's contribution.
- **Single-row re-measurement.** Measure G(N4) = D − B more precisely with the current N4, new seeds and new tasks.
  It narrows the seed and task uncertainty of the +0.0014 in 20A. It does not answer the interaction question.

## 5. Power scenarios (paired, at target level)

**Source:** `v2_local/21/power.json`, code `src/nav_v2_decision.py`.

**What is computed.** The interaction I = G(N4+) − G(N4), where G(R) = SPL(PPO, R) − SPL(B, R). This is a scenario
only:

- N4+ and a new PPO were not trained.
- No value of G(N4+) is predicted.
- The calculation only shows which effect size a given design could detect.

**Proxy variance.**

- 20A's D − B contrast was used: target-bootstrap SE of 0.384 points in SPL and 0.498 points in success. It was
  measured on 800 targets, within-task averaging, equal stratum weights, 2,000 shared draws.
- The G estimates of the two rows are measured on the same tasks. The correlation ρ between them is unknown.
- **An anchor from real data.** A "placebo" interaction built with the ranker unchanged, (D − B) − (C − B′):
  - SPL +0.03 points, SE 0.274 [−0.52, +0.57];
  - success +0.72 [−0.30, +1.70];
  - ρ = 0.75 between the bootstrap replicates of the two contrasts.

  C and B′ are agents very similar to D and B. Since an N4+ row would produce different routes, the real ρ is
  most likely lower. So 0.75 is an optimistic upper anchor.
- **Seed component.** The between-seed SD of the D_s − B point estimates is 0.30 points in SPL and 0.49 points in
  success; a rough estimate from only three values.
  - If generalisation to new seeds is wanted, 2σ²/k is added for each PPO arm.
  - B is deterministic and has no extra seed variance.

**Minimum detectable effect for the SPL interaction** (two-sided 5%, 80% power; SPL × 100):

| ρ | 800 targets | 1,600 targets | 3,000 targets |
|---:|---|---|---|
| 0 | 1.52 / 1.67 / 1.61 | 1.08 / 1.28 / 1.20 | 0.79 / 1.05 / 0.95 |
| 0.25 | 1.32 / 1.49 / 1.42 | 0.93 / 1.16 / 1.08 | 0.68 / 0.97 / 0.87 |
| 0.5 | 1.08 / 1.28 / 1.20 | 0.76 / 1.03 / 0.93 | 0.56 / 0.89 / 0.77 |
| 0.75 | 0.76 / 1.03 / 0.93 | 0.54 / 0.88 / 0.76 | 0.39 / 0.79 / 0.66 |

Each cell holds three values:

1. task uncertainty only;
2. including new seeds, 3 seeds per arm;
3. including new seeds, 5 seeds per arm.

**Targets needed for power** (task uncertainty only, 80% power):

| ρ | I = 0.5 points | 1 point | 2 points | 3 points |
|---:|---:|---:|---:|---:|
| 0 | 7,424 | 1,856 | 464 | 207 |
| 0.25 | 5,568 | 1,392 | 348 | 155 |
| 0.5 | 3,712 | 928 | 232 | 104 |
| 0.75 | 1,856 | 464 | 116 | 52 |

**Power** (3,000 targets, 5 seeds per arm): for I = 1 point, 84% at ρ = 0 and 95% at ρ = 0.5.

**Success interaction.** The uncertainty is larger for success. With 800 targets, ρ = 0.25 and 3 seeds, the MDE
is 2.04 points; the power for I = 1 point is 28%. Details in `power.json` › `scenarios.success`.

**Context.** The measured G(N4) is only +0.14 SPL points.

- To detect I, RL's contribution would have to change by at least about 1 point in SPL. That is about seven times
  today's contribution.
- With 800 targets even this stays borderline once seed uncertainty is included.
- A half-point change is practically undetectable: even at ρ = 0.5 it needs 3,712 targets.

**Success safeguard** (new system − v1 ≥ −2 points, by lower bound). Proxy SE 0.50 points (800 targets). If the
true difference is zero, the probability that the lower bound stays above −2 points is:

- 98% with 800 targets;
- 99.99% with 1,600 targets.

MDE for the absolute SPL condition (lower bound > 0): 1.08 points with 800 targets, 0.56 points with 3,000.

**Secondary tests** (recommendation).

- Holm correction for the success, Optimal@0 and Optimal@1 differences.
- I is primary only in SPL.
- G against greedy (PPO − greedy) is descriptive only.

**Seed conditionality.** With three seeds, the result is conditional on the chosen seeds. Since the seed variance
is estimated from 3 values, the seed component of the scenarios is itself uncertain.

**A plan for new independent tasks** (from published numbers only; protected files were not opened).

- Stage 4 split: 20,425 training, 4,376 validation and 4,377 test targets.
- According to the published protocol, the three stage-5 tests alone used at least 3,958 of the test targets.
  The two halves of the validation targets were used for selection, confirmation and earlier rounds.
- The number of never-used evaluation targets cannot be pinned down from the published reports; for testing it
  is at most 419. That is not enough for the 900–1,900 targets the scenarios require.
- An exact count requires opening the protected set files; this session did not do so.
- **Options:**
  - a new graph or dump version;
  - reusing old targets with new starts (target exposure reported explicitly);
  - a narrower generalisation claim.

**Sufficiency uncertainty.** Without using protected data, it cannot be shown that there are enough independent
targets.

## 6. Resource use (second generation, 09–21)

**Session durations** (wall-clock times from the reports, approximate):

| | Duration |
|---|---|
| 09 · 10 · 11 · 12 · 13 | 20 · 55 · 25 · 27 · 33 min |
| 14 · 15 · 17 | 56 · 42 · 8 min |
| 18A · 18B · 19 | 23 · 20 · 10 min |
| 20A · 20B · 20C | 32 · 21 · 35 min |
| **Total (09–20C)** | **≈407 min ≈ 6 h 47 min** |

The plan estimated 5.5–11.5 hours. 21 is not included in this total.

**GPU.** Used only in 15:

- Bilge 16.3 min;
- MiniLM 1.5 min.

Far below one hour in total. 16 was skipped.

**New games:**

| Step | Games |
|---|---|
| 13 (PPO, training targets) | 9,600 |
| 20A (selection) | 16,000 |
| 20C: training / internal / selection | 6,720 / 1,920 / 3,200 |

20C's 11,840 games took about 17 min with 2 workers.

**Disk.** `v2_local` totals about 10.0 GB:

| Folder | Size |
|---|---|
| 14 (candidate features) | 8.5 GB |
| 15 | 1.6 GB |
| 10 | 41 MB |
| 20A | 34 MB |
| 20C | 29 MB |
| Others | < 30 MB |

**Memory.** Peak about 0.8–1.0 GB per worker.

**Deliberately not done.** Network, cloud, downloads, new RL training, confirmation and final test.

## 7. Gaps

- **No N4+.** I and the 2 × 3 design therefore cannot be measured.
- **Seed variance** was estimated from only three D seeds.
- **Sufficiency of independent targets** could not be verified without opening protected data.
- **No R1 game measurement.** H8 was assessed only by reachability and coverage; no game was played with R1.
- **The selection set** was used again and again; selection results carry no superiority claim.
