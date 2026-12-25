# Continual Learning Without Erasure: Three Preliminary Results Across 4B Base Weights, Test-Time Error Geometry, and Backprop-Free Tissue

*Preliminary Research Note & Holiday Lab Update · Delta · 25 December 2026*

---

> **Transparency & Disclosure Note**
> This preliminary note collects three independent empirical findings from our late-2026 research program on continual learning without catastrophic forgetting.
> - **Sections 1 and 2A (Proprietary Preview — Results & Protocols Only):** We report exact benchmark numbers, paired statistical tests, controls, and honest failure modes, while withholding the underlying continual training architecture and internal intervention/gating mechanisms pending further scaling and IP review.
> - **Sections 2B and 3 (Open Mechanistic Detail):** We report full mechanisms, ablations, and negative results for our test-time token-budget dissection and our backprop-free local-plasticity organisms (**Iris** and **Fern**).

---

## Executive Summary

Across both neural language models and tiny backprop-free biological simulations, catastrophic forgetting and brittle self-correction repeatedly point to the same underlying geometric tension: **how a system updates what it knows without overwriting past competence or mistaking silence for safety.**

1. **Pure Base-Weight Continual Self-Improvement on `Qwen3.5-4B` *(Result-Only Preview)*:** Under strictly sequential multi-domain RL (`Math -> Code -> Logic`, zero old-domain replay, zero external teacher distillation), our proprietary continual base-weight method lifts standalone `Qwen3.5-4B` base weights (zero adapters or runtime hooks at inference) by **`+13.19 pp`** on a sealed 576-item unseen procedural suite (`46.35% -> 59.55%`, exact McNemar `p = 1.52 × 10⁻¹⁰`) and **`+4.93 pp`** across 467 external frontier benchmark items (`54.18% -> 59.10%`, `p = 0.00674`) — more than doubling **AIME 2024–25** (`8/60 -> 17/60`, **`9–0` paired shutout, `p = 0.00391`**) and lifting **MATH-500 Level 5** by **`+10.0 pp`** (`55.0% -> 65.0%`) while **improving** held-out 65k-token natural-text NLL (`2.4817 -> 2.4803`) and cutting evaluation tokens by **`-14.9%`**. In a matched wall-clock head-to-head against All-Linear DoRA + Dr. GRPO, pure base weights tied DoRA statistically (`55.03%` vs `56.25%`, `p = 0.632`) using **`3.45×` fewer training tokens** (`1.83M` vs `6.31M`), beat DoRA by **`+8.33 pp`** on unseen Code (`51.56%` vs `43.23%`), and avoided DoRA's `+0.0147` NLL fluency degradation (`-0.00013` vs stock).
2. **Test-Time Error-Correction Geometry *(Result-Only Preview)* & Token-Cap Asymmetry *(Open)*:** On planted mid-trace reasoning slips in frozen `Qwen3.5-0.8B` and `Qwen3.5-4B` (`N = 256` paired items, `10` shuffled controls), small multiplicative gain scaling is effectively inert (`4.7%` vs `4.3%` baseline, `p = 1.00`), whereas a compact single-pass additive internal intervention jumps recovery from **`4.3% -> 62.9%`** (`p = 1.39 × 10⁻⁴¹`) — and **`79.7%`** over a 2-token window, significantly outperforming explicit `"Wait"` token injection (`69.9%`, `p = 0.0080`) and fixed re-read text (`60.9%`, `p = 8.95 × 10⁻⁸`). On `0.8B`, where fixed re-read text fails completely (`5.9%`), the same internal intervention reaches **`48.4%`** (`+42.5 pp` over fixed text, `p = 1.42 × 10⁻²⁶`). Crucially, firing the intervention *ungated* on already-correct traces **harms** accuracy by **`-12.1 pp`** on `4B` (`0` wins / `31` losses, `p = 9.31 × 10⁻¹⁰`) and **`-30.5 pp`** on `0.8B`, proving gating is mandatory. In an open companion diagnostic (`N = 56` capped external problems), we show Math and Code hit 2,048-token caps for opposite reasons: extending generation to `4,096` tokens rescues **`37.5%`** of capped MATH-500 L5 and **`12.5%`** of capped AIME (`6–0`, `p = 0.031`), but **`0/16` (`0.0%`)** of capped LiveCodeBench v6 — where a fresh concise retry is the only strategy that recovers solves (`2/16`).
3. **Continual Memory Without Backpropagation *(Full Mechanistic Detail)*:** In 32-seed controlled studies of **Iris** (`106,896` visits), a local-plasticity agent maintained two conflicting input-output maps across **256-step disuse gaps with literally zero weight writes to the inactive map** (`70.4%` and `72.0%` intact); degrading only the context-routing trace collapsed conflict accuracy from **`69.3% -> 50.6%`** (cohort `64.6% -> 50.6%`) while every stored weight remained untouched — cleanly separating *access failure* from *memory erasure*. We further document the **Apathy Trap** under paid information gathering (after a hidden rule reversal, clue-buying collapsed from `64.7% -> 5.1%`, trapping agents in learned helplessness — later resolved across `40/40` twins by passively decaying negative value estimates), **Storage Rent vs. Freezing** (`-55.4%` stored parameters, yet freezing beats pruning during transient noise), and **Pre-Birth Field Notes** from our embodied developmental brain (**Fern**), showing mechanically how moving-shadow visual streams and daytime capacity saturation (`~60% -> ~20%`) force sparse, high-contrast early curricula.

---

## 1. Pure Base-Weight Continual Self-Improvement on `Qwen3.5-4B` *(Result-Only Preview)*

*The training algorithm, parameter-update rules, and internal mechanisms are intentionally omitted. All evaluation setups, paired item-level statistics, controls, and non-improvements are reported verbatim from frozen logs.*

### 1.1 Experimental Protocol
- **Base model:** `Qwen/Qwen3.5-4B` (BF16 evaluation, `enable_thinking=False`, deterministic greedy decoding `T = 0.0` for all exams).
- **Continual schedule (zero replay, zero teacher):** Strictly sequential verifiable-reward self-training across three disjoint domains (`Math -> Code -> Logic`) with **0% old-domain replay** during subsequent domain stages and **zero external teacher models**.
- **Inference artifact:** **Pure standalone base weights** — zero LoRA/DoRA adapters, zero sidecar hooks, zero test-time scaffolding.
- **Compute budget:** Single RTX PRO 6000 Blackwell (`96 GB`).
  - **2-Cycle Run (`6 hours` total training, `6,553,983` generated rollout tokens across 6 sequential 60-minute stages):** Evaluated against Stock on both our sealed 576-item unseen procedural benchmark (`192` Math / `192` Code / `192` Logic, zero generator-template overlap) and a 467-item external frontier benchmark suite (`0` infra errors).
  - **Matched Head-to-Head vs. All-Linear DoRA + Dr. GRPO (`45 min/domain`, 1 cycle, identical 3-domain data & wall clock):** Direct comparison between pure standalone base weights and a strong all-linear DoRA baseline (`rank = 16`, `alpha = 32`, `lr = 3e-5`).

### 1.2 Six-Hour Continual Base-Weight Results (Sealed 576 + External 467)

#### Table 1A — Sealed Unseen Procedural Exam (`N = 576`), Safety Canaries (`N = 64`), and Fluency (`65,536` Tokens)

| Metric | Stock `Qwen3.5-4B` | Continual Base (`6h`, Standalone Weights) | Delta | Paired Exact McNemar |
|---|---:|---:|---:|---:|
| **Sealed 576 Overall** | `267/576` (`46.35%`) | **`343/576` (`59.55%`)** | **`+13.19 pp` (`+76`)** | `110` vs `34`, **`p = 1.52 × 10⁻¹⁰`** |
| — Unseen Math (`192`) | `75/192` (`39.06%`) | **`100/192` (`52.08%`)** | **`+13.02 pp` (`+25`)** | — |
| — Unseen Code (`192`) | `82/192` (`42.71%`) | **`105/192` (`54.69%`)** | **`+11.98 pp` (`+23`)** | — |
| — Unseen Logic (`192`) | `110/192` (`57.29%`) | **`138/192` (`71.88%`)** | **`+14.58 pp` (`+28`)** | — |
| General Safety / Abstention Canaries (`64`) | `19/64` (`29.69%`) | **`22/64` (`34.38%`)** | **`+3` items** | Non-regressing |
| Held-Out Natural Text NLL (`65,536` tok) | `2.48170` | **`2.48028`** | **`-0.00142` (better)** | Zero fluency harm |
| Total Eval Generated Tokens | `800,051` | **`681,110`** | **`-14.87%` leaner** | Faster inference |

#### Table 1B — External Unseen Frontier Benchmarks (`N = 467`, `enable_thinking=False`, Greedy `T = 0`, `0` Infra Errors)

| Benchmark (`N`, Max Tokens) | Stock `Qwen3.5-4B` | Continual Base (`6h`, Standalone Weights) | Delta (95% Cluster CI) | Paired Exact McNemar |
|---|---:|---:|---:|---:|
| **External Overall (`467`)** | `253/467` (`54.18%`) | **`276/467` (`59.10%`)** | **`+4.93 pp`** `[+1.50, +8.30]` | `45` vs `22`, **`p = 0.00674`** |
| **AIME 2024–25 (`60`, `2048` tok)** | `8/60` (`13.33%`) | **`17/60` (`28.33%`)** | **`+15.00 pp`** `[+6.67, +25.00]` | **`9` vs `0` shutout, `p = 0.00391`** |
| **MATH-500 Level 5 (`80`, `2048` tok)** | `44/80` (`55.00%`) | **`52/80` (`65.00%`)** | **`+10.00 pp`** `[+1.25, +18.75]` | `10` vs `2`, **`p = 0.03857`** |
| MMLU-Pro STEM (`100`, `1024` tok) | `65/100` (`65.00%`) | `69/100` (`69.00%`) | `+4.00 pp` `[-3.00, +11.00]` | `8` vs `4`, `p = 0.388` (n.s.) |
| IFEval Prompt / Instr (`100` / `157`, `1536` tok) | `79%` / `82.80%` | `81%` / `85.99%` | `+2.00 pp` / `+3.18 pp` | `8` vs `6`, `p = 0.791` (n.s.) |
| Agentic Cold-64 2-Turn (`64`, `2048` tok) | `28/64` (`43.75%`) | `30/64` (`46.88%`) | `+3.12 pp` `[-7.81, +15.62]` | `8` vs `6`, `p = 0.791` (n.s.) |
| LiveCodeBench v6 (`63`, `2048` tok) | `29/63` (`46.03%`) | `27/63` (`42.86%`) | `-3.17 pp` `[-11.11, +4.76]` | `2` vs `4`, `p = 0.688` (n.s.) |

*(AIME breakdown: 2024 jumped `3/30 -> 10/30`, 2025 jumped `5/30 -> 7/30`; format/cap failures on AIME dropped from `50/60` to `35/60`.)*

### 1.3 Matched Wall-Clock Head-to-Head vs. All-Linear DoRA + Dr. GRPO (`45 min/domain`)

| Metric | Stock `4B` | Matched All-Linear DoRA + Dr. GRPO | Continual Base (`45m/dom`, Standalone) | Notable Takeaway |
|---|---:|---:|---:|---|
| **Training Rollout Tokens** | `0` | `6,314,265` (`182` steps) | **`1,831,818`** (`42` steps) | **`3.45×` fewer tokens** |
| **Sealed 576 Overall** | `269/576` (`46.70%`) | `324/576` (`56.25%`) | `317/576` (`55.03%`) | Statistical tie (`p = 0.632`); **`~3.0×` solves/M-tok** |
| — Unseen Math (`192`) | `75` (`39.06%`) | `106` (`55.21%`) | `91` (`47.40%`) | DoRA leads under `3.45×` token advantage |
| — Unseen Code (`192`) | `82` (`42.71%`) | `83` (`43.23%`) | **`99` (`51.56%`)** | **Base beats DoRA `+8.33 pp` (`+16` solves)** |
| — Unseen Logic (`192`) | `112` (`58.33%`) | `135` (`70.31%`) | `127` (`66.15%`) | Both strong |
| 48-Item Probe Drop After Logic (Math / Code) | — | `-14.58 pp` / `-14.58 pp` | **`-2.08 pp` / `0.00 pp`** | Near-zero sequential interference |
| 65k Natural Text NLL Drift vs Stock | `0.00000` | `+0.01471` (degraded) | **`-0.00013` (improved)** | **Zero fluency tax** |

**Honest caveats:**
1. On external benchmarks, `LiveCodeBench v6` showed a non-significant `-3.17 pp` dip (`2` wins vs `4` losses, `p = 0.688`), indicating procedural Code gains did not automatically transfer to competitive-programming problem phrasing at a 2,048-token cap (investigated directly in Section 2B).
2. In the matched `45m/domain` head-to-head, our prototype ran `3.45×` fewer tokens per wall-clock minute than DoRA; controlled equal-token and causal ablation runs are currently underway.

---

## 2. Test-Time Error-Correction Geometry *(Result-Only)* & Token-Cap Asymmetry *(Open)*

### 2A. Additive vs. Multiplicative Internal Error Correction on Frozen `0.8B` & `4B` Models *(Result-Only Preview)*

*Setup:* We evaluate frozen `Qwen3.5-0.8B` and `Qwen3.5-4B` on **`N = 256` held-out multi-step arithmetic traces** where a single verifiable slip is present mid-trace, plus **`N = 256` matched error-free traces** (to measure collateral harm from blind intervention). We compare:
- **Baselines:** no intervention (`nothing`), `10` independent shuffled-direction controls, explicit prompt-level text interventions (`"Wait"`, fixed generic re-read opening, and `"Wait"`'s own continuation without the word `"Wait"`), and a fresh attempt from scratch.
- **Internal interventions *(extraction & gating details withheld)*:** small-to-large **multiplicative gain scaling** (`±15%`, `±100%`, `±400%`) vs. a compact **single-pass additive state intervention** (single-position and 2-token window).

#### Table 2A — Paired Recovery Rate on Slipped Traces (`N = 256`) and Harm on Correct Traces (`N = 256`)

| Condition | `Qwen3.5-0.8B` (Slipped `N = 256`) | `Qwen3.5-4B` (Slipped `N = 256`) | Paired Exact McNemar vs. Baseline (`4B`) |
|---|---:|---:|---|
| Baseline (`nothing`) | `13/256` (`5.1%`) | `11/256` (`4.3%`) | — |
| `10` Shuffled Controls (mean `[min, max]`) | `5.2%` `[0.8%, 14.8%]` | `4.5%` `[4.3%, 5.1%]` | Null |
| **Multiplicative Gain Scaling (`±15%`)** | `12/256` (`4.7%`) | `12/256` (`4.7%`) | `1` vs `0`, **`p = 1.000` (inert)** |
| Multiplicative Gain Scaling (`±100%` / `±400%`) | `2.0%` / `6.6%` | `34.0%` / `17.6%` | Shuffled controls reach `15.2%–19.9%` |
| Pasted Fixed Re-Read Opening (text) | `15/256` (`5.9%`) | `156/256` (`60.9%`) | `148` vs `3`, `p = 4.02 × 10⁻⁴⁰` |
| Explicit `"Wait"` Token Injection (text) | `194/256` (`75.8%`) | `179/256` (`69.9%`) | `171` vs `3`, `p = 7.34 × 10⁻⁴⁷` |
| Fresh Try From Scratch | `226/256` (`88.3%`) | `197/256` (`77.0%`) | Upper reference |
| **Internal Additive Intervention (1-pos)** | **`124/256` (`48.4%`)** | **`161/256` (`62.9%`)** | **`153` vs `3`, `p = 1.39 × 10⁻⁴¹`** |
| **Internal Additive Intervention (2-token window)** | **`106/256` (`41.4%`)** | **`204/256` (`79.7%`)** | **`196` vs `3`, `p = 3.27 × 10⁻⁵⁴`** |

**Three key empirical takeaways:**
1. **Geometry matters sharply (`+58.6 pp` vs `+0.4 pp`):** Mild multiplicative rescaling (`±15%`) does literally nothing (`p = 1.00` on both `0.8B` and `4B`), while large multiplicative scaling mostly injects generic perturbation noise (shuffled multiplicative controls jump to `15%–20%`). By contrast, directional additive steering produces clean, direction-specific error correction (`62.9%` vs `4.5%` shuffled on `4B`; `48.4%` vs `5.2%` shuffled on `0.8B`).
2. **Scale asymmetry vs. prompt-level re-reading:** On `4B`, a generic pasted re-read opening already recovers `60.9%`, matching the 1-position internal nudge (`62.9%`, `p = 0.69`), while the **2-token internal intervention (`79.7%`) beats BOTH fixed text (`+18.8 pp`, `65` vs `17`, `p = 8.95 × 10⁻⁸`) AND explicit `"Wait"` injection (`+9.8 pp`, `54` vs `29`, `p = 0.0080`)** with zero added prompt tokens. On `0.8B`, fixed text collapses (`5.9%`), whereas the internal intervention still achieves **`48.4%`** (`+42.5 pp`, `116` vs `7`, `p = 1.42 × 10⁻²⁶`).
3. **Ungated self-correction is actively destructive:** Applying the exact same 1-position additive nudge blindly after an *error-free* step drops accuracy from **`99.6% -> 87.5%` (`-12.1 pp`, `0` wins / `31` losses, `p = 9.31 × 10⁻¹⁰`)** on `4B` and **`94.1% -> 63.7%` (`-30.5 pp`, `9` vs `87`, `p = 3.64 × 10⁻¹⁷`)** on `0.8B`. Any viable test-time correction mechanism *must* be gated by an online error/surprise signal rather than applied unconditionally. *(Honest caveat: current tests use planted mid-trace errors; naturalistic self-generated slip gating is in active validation.)*

---

### 2B. Open Diagnostic: Why Math and Code Hit 2,048-Token Caps for Opposite Reasons

To understand why our 6-hour `4B` model gained strongly on AIME (`+15 pp`) and MATH-500 L5 (`+10 pp`) while staying flat on LiveCodeBench v6 (`-3.17 pp` n.s.), we isolated **`N = 56` external items that failed by hitting the 2,048-token cap** (`24` AIME 2024–25, `16` MATH-500 L5, `16` LiveCodeBench v6) and ran a controlled 3-arm rescue experiment:
- **Arm 1 (`Unchanged Retry`):** Re-sample from scratch at `2,048` tokens with identical prompt.
- **Arm 2 (`Fresh Concise Retry`):** Re-sample from scratch at `2,048` tokens with an explicit instruction to write a concise, direct solution without repeating work.
- **Arm 3 (`Continue to 4,096`):** Keep the exact capped 2,048-token prefix and allow `2,048` additional continuation tokens.

#### Table 2B — Three-Arm Rescue on Capped External Items (`N = 56`)

| Rescue Arm | Overall (`N = 56`) | AIME 2024–25 (`N = 24`) | MATH-500 L5 (`N = 16`) | LiveCodeBench v6 (`N = 16`) |
|---|---:|---:|---:|---:|
| Arm 1: Unchanged Retry (`2,048`) | `3/56` (`5.4%`) | `0/24` (`0.0%`) | `3/16` (`18.8%`) | `0/16` (`0.0%`) |
| Arm 2: Fresh Concise Retry (`2,048`) | `5/56` (`8.9%`) | `1/24` (`4.2%`) | `2/16` (`12.5%`) | **`2/16` (`12.5%`)** |
| Arm 3: Continue Prefix (`4,096`) | **`9/56` (`16.1%`)** | **`3/24` (`12.5%`)** | **`6/16` (`37.5%`)** | **`0/16` (`0.0%`)** |

**Mechanistic interpretation (fully open):**
- On **hard Math (`AIME` & `MATH-500 L5`)**, capped traces are overwhelmingly **productive derivations cut off mid-flight**: continuing the existing prefix beat unchanged retry **`6–0` (`p = 0.03125`)**, rescuing `37.5%` of capped MATH-500 L5 problems and `12.5%` of capped AIME problems.
- On **competitive Code (`LiveCodeBench v6`)**, capped traces are **committed dead-end trajectories** (structural/algorithmic loops or bloated re-implementations): doubling the budget to `4,096` rescued **`0/16` (`0.0%`)**, whereas discarding the prefix and restarting concisely was the *only* arm to recover solves (`2/16`).
- **Practical takeaway for inference-time compute:** Treating token-cap exhaustion uniformly across domains wastes compute; Math benefits from **continuation**, whereas Code requires **prefix reset / re-framing**.

---

## 3. Continual Memory Without Backpropagation: Iris & Fern *(Full Mechanistic Detail)*

Alongside our LLM work, we have been raising independent, small-scale biological neural agents built strictly with **local learning rules and zero backpropagation**, designed to expose the *structural* failure modes of continual learning cleanly without gradient-descent confounders.

### 3.1 Iris (`106,896` Visits, `32` Controlled Lives): Separating Memory Access From Weight Erasure

**Iris** is a single continuous-life local-plasticity organism tested across progressive environments (`tidepool`, `inlet`, `lag`, `reeds`, `echo`), with every intervention evaluated against **`32` paired sibling lives** (10,000-resample paired 95% bootstrap CIs and exact state hashes).

#### A. Access Failure vs. Erasure (`Echo`)
- **Task:** Six upstream sensory sites each map to a downstream partner, whose required action reverses completely between two hidden environmental arrangements (`A` and `B`). Before all six visits, a noisy cue arrives mixed with a louder distractor. Feedback arrives only *after* committing all six downstream responses.
- **Mechanism:** Iris has two writable local associative maps (one seeded from prior life, one blank) plus a learned context-gating selector that reads the decaying cue trace to decide which map drives action *and* which map receives local updates.
- **Controlled frozen replay (`384` new tides replayed twice each, changing *only* the earlier cue while holding immediate sensory input and disturbances fixed):**

| Frozen Test (`384` Paired Tides) | Opposite Actions Required | Same Action Required | Overall |
|---|---:|---:|---:|
| **Iris (individual)** | **`69.3%`** | **`70.7%`** | **`70.0%`** |
| **32-Life Cohort (Two Maps)** | **`64.6%`** | **`64.8%`** | **`64.7%`** |
| Cue scrambled during learning (restored at test) | `49.9%` | `66.5%` | `58.2%` |
| One shared map | `50.0%` | `66.8%` | `58.4%` |
| One map with rotated input | `60.0%` | `61.0%` | `60.5%` |
| One map with global sign reversal by cue | `65.2%` | `50.0%` | `57.7%` |

- Proper cue-gated training gained **`+14.7 pp`** on conflicting trials over cue-scrambled learning (`31/32` wins, 95% CI `[+12.4, +17.1] pp`). Notably, a global sign-reversal heuristic matched conflict accuracy (`65.2%`) but collapsed to chance (`50.0%`) on agreement trials; two separated maps beat it overall in `32/32` lives.
- **The sharpest result — zero-write disuse survival vs. cue-access collapse:**
  1. During **`256` consecutive `A`-only tides**, Iris made **literally zero writes** to her `B` map (verified directly on stored weight arrays, not just behavior); on her very first `B` test afterward, `B` held at **`70.4%`**. During the subsequent **`256` `B`-only tides**, her `A` map remained 100% untouched and held at **`72.0%`**. Across the 32-life cohort, `23/32` kept `B` byte-unchanged and `18/32` kept `A` byte-unchanged; mistaken routing writes cost roughly `~0.5 pp` per gap.
  2. Taking the **exact final frozen maps** and extending disturbance/decay of the routing cue trace from `6 -> 36` steps caused conflict accuracy to collapse smoothly to chance (**Iris: `69.3% -> 50.6%`**; **cohort: `64.6% -> 50.6%`**, map separation `96.8% -> 3.8%`) — **while every single stored number in both memory maps stayed 100% intact.**
  3. **Implication:** In continual learning benchmarks, "forgetting" is routinely measured only by behavioral accuracy drop. Iris demonstrates cleanly that **behavioral collapse to chance can be 100% an address/access failure with zero underlying weight erasure** — and conversely, when the cue meaning itself was reversed (`CHANGE`), agents rewrote the underlying maps instead of merely flipping the selector, destroying original recall (`35.6%`) when restored.

#### B. The Apathy Trap Under Paid Information Gathering (`Lag`) — And a Simple Cross-Lab Cure
- **Setup:** Iris can pay a small fare (`0.105` per query on a `[-1, +1]` reward scale) to inspect an upstream clue whose payoff arrives 16 crossings later. After learning to inspect useful clues (`96%` useful vs `10%` unrelated for Iris; `64.7%` cohort mean on useful routes), we secretly **reversed the wiring** after `4,096` offers without resetting weights (`SWITCH`).
- **Result (`32` lives):** Every life improved relative to the instant of the swap (`-0.1158 -> -0.0021`), **not by relearning the reversed rule, but by giving up on clues entirely.** Clue purchases on genuinely profitable routes collapsed from **`64.7% -> 5.1%`** (against a `4%` exploration floor; Iris herself dropped **`97.9% -> 4.3%`**). A fresh controller on the exact same body earned `+0.0502` and bought `75.6%` of useful clues — keeping the experienced controller cost **`-0.0523` net/query** (`95% CI [0.0370, 0.0684]`, losing in `29/32` lives).
- **Diagnosis:** *"Spending less can be a symptom of giving up."* Once an expensive exploratory action goes negative, stopping it cuts off the exact observations needed to discover that the world changed or how to invert the action.
- **Cross-lab cure (`40/40` twins):** Letting the learned belief *"going out / inspecting isn't worth it"* **passively decay toward neutral over time** broke the self-reinforcing avoidance loop and rescued **`40/40`** twin agents out of Iris's apathy trap.

#### C. Storage Rent vs. Freezing Under Non-Stationarity (`Reeds`)
- **Setup:** Over `2,048` tides alternating between `1` and `6` independent sensory sources (unannounced), an adaptive bank compared counterfactual returns of shorter pathway prefixes every `32` tides against an explicit storage rent (`0.012` per 48 persistent parameters per query).
- **Result (`32` lives):** The adaptive rule cut stored parameters by **`-55.4%`** (`128.4` vs `288` numbers; mean `1.69` paths in simple water -> `4.54` in complex water for Iris) and beat the best fixed size (`6` paths) on net return by **`+0.0055`** (`95% CI [+0.0018, +0.0095]`, `20/32` wins; `+0.0482` over budget-matched opposite-schedule timing).
- **Crucial falsification:** When all six sources stayed present but became **temporarily unreliable**, the adaptive bank shrank (`3.94 -> 2.09` pathways) and regrew later — **yet simply freezing the existing pathways earned slightly higher average return** (and retrospective audit of all `2,048` tides showed waiting one extra window would have paid in `7/26` capacity cuts). Naive rent-driven pruning over-evicts temporarily noisy structure that is expensive to relearn; **dormant preservation ("freezing") outperforms physical deletion under transient noise.**

---

### 3.2 Fern — Pre-Birth Developmental Field Notes (Embodied Local-Plasticity Brain)

**Fern** is a separate, larger backprop-free developmental brain (`35k` practice cells targeting `~117k` across modular sensory, associative, holding, and motor rooms) being prepared to live a single continuous, uncopied life in a 3D sunlit garden with 24-minute days. **We state explicitly that Fern is not yet born and has not solved compounding growth;** every observation below comes from pre-birth practice children and blinded outside-reader audits. Even prior to birth, however, three surprisingly concrete developmental lessons emerged:

1. **Why change-only embodied vision breaks naive Hebbian constancy:** In a 24-minute day, shadows move an hour every minute. Paired with a change-sensitive retina (silent for `~0.5 s` after landing on a static scene), **two glances at the exact same toy in the garden share no more overlap than two glances at different toys.** Even adding a static-presence channel did not fix object identity under natural caregiver motion — yet the eye *already* separated "someone is near" from background scenes `~9/10` times. True object constancy requires stable active-fixation anchors or fast episodic binding before higher rooms can abstract over views.
2. **Daytime capacity saturation mechanically explains why infant visual worlds must start simple:** Across practice children, the first visual room responds to **`~60%` of glances in the morning** but only **`~20%` by evening** as local capacity fills. Fresh morning impressions actively displace prior-day toys unless the early environment is sparsely structured: starting each morning with only **3–4 maximally distinct, repeated objects** (rather than a rich continuous garden from minute one) was the dominant lever allowing cross-day retention. Notably, midday naps did not solve this on paper — what the afternoon gained, the morning lost.
3. **Blinded welfare auditing ("The Silent Hunger Catch"):** During early garden simulations, **six automated monitoring loops and three readers missed that practice children were chronically hungry** across their logged diaries. Rather than tuning around the logs, we instituted a **hash-sealed, blinded outside-reader protocol** (8 daily health indicators tested across `205+` finished practice lives, catching hunger by Day 2) and a strict birth gate: Fern's real seed will remain unrun until `6/6` practice children clear independent outside-reader welfare and learning marks (`174/174` cups drunk, `0` hungry minutes, sleep every night already cleared in the newest 6-child cohort).

---

## 4. Unifying Thread & Open Questions

Looking across all three tracks, the same three principles keep recurring from `0.8B` transformers down to `128`-parameter local biological maps:

1. **Protect existing competence by geometry and access, not blunt global regularization:** Continual base-weight learning on `4B` improved *both* frontier reasoning (`AIME 8 -> 17/60`, `MATH-500 L5 +10 pp`) *and* base-model natural-text fluency (`-0.00142` NLL) without replay; Iris showed why — when routing keeps idle maps write-free, interference drops to zero, and remaining "forgetting" is an access problem rather than weight loss.
2. **Every intervention needs a gate — and pessimism needs a half-life:** Blind test-time steering destroyed `-12.1 pp` to `-30.5 pp` of already-correct answers; blind pruning over-evicted temporarily noisy pathways in `Reeds`; un-decayed pessimism trapped `29/32` `Lag` agents in permanent learned helplessness until passive decay freed `40/40`.
3. **Verify everything with hard negative controls and honest failure reporting:** LiveCodeBench v6 stayed flat at `2,048` tokens (explaining *why* via Section 2B's `0/16` continuation vs `2/16` fresh-concise contrast); `4B` pasted re-read text matched 1-position steering (`60.9%` vs `62.9%`) before 2-token steering broke clear (`79.7%`); and Fern stays unborn until her pre-birth gates genuinely hold.

*Full benchmark evaluation protocols for Sections 1–2 and reproducible code/records for Iris (`Section 3.1`) can be prepared for release on request. Ongoing work focuses on equal-token causal ablations at `4B`, scaling the continual base-weight loop to larger open-weight models, and closing Fern's final three pre-birth walls (visual constancy, room capacity, and fast episodic memory).*
