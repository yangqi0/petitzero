# PetitZero: accuracy, coverage and question type

PetitZero compares online post-training recipes on exact-verifier arithmetic. At the measured endpoints, single-sample success rises while 32-sample question coverage falls. The question-type breakdown explains the aggregate: gains concentrate on addition/subtraction-solvable questions, while coverage deteriorates sharply on questions requiring multiplication/division.

This report reanalyzes released success counts. Author: Yang Qi; [assistance disclosure](../AUTHORS.md). Historical identifiers, response accounting and checkpoint recovery details are in [provenance](provenance.md).

## Relation to prior work

[TinyZero (Pan et al., 2025)](https://github.com/Jiayi-Pan/TinyZero) studies reinforcement learning on Countdown and multiplication tasks. PetitZero uses a smaller, strict three-number expression task and a shared supervised initializer. [Yue et al. (2025)](https://arxiv.org/abs/2504.13837) report improved small-k pass rates alongside lower large-k coverage after RLVR. PetitZero reproduces that qualitative pattern in a narrow setting rather than establishing it as a new general result.

The useful additions here are the mathematical question-type split, inspectable loss/accounting contracts, and a later learned-versus-fixed-zero-value PPO comparison. The sparse-signal explanation below is a hypothesis to test. This project's control is an SFT adapter on an instruction-tuned model, rather than an unadapted base model.

## Task and experimental design

Each question supplies three integers in [1, 20] and a target in [1, 100]. An answer must use every supplied number exactly once, with `+`, `-`, `*`, `/` and parentheses. The entire answer is parsed as an expression and evaluated with exact fractions. Intermediate fractions are allowed. Prose, equations, unary signs, powers and repaired/extracted answers are rejected.

An exhaustive arithmetic oracle defines two equally sized bands independently of model performance:

- **Add/sub solvable:** at least one solution uses only addition and subtraction. A model may still use multiplication or division.
- **Requires mul/div:** every valid solution needs multiplication or division.

Qwen2.5-1.5B-Instruct (revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`) and a shared verified LoRA SFT initializer define all starting policies. SFT used 512 TRAIN demonstrations, two epochs and 64 updates. Each continuation independently starts from that same adapter.

| Setting | Recorded value |
| --- | --- |
| Training seeds | 17, 29, 43 |
| Per arm | 128 rollouts × 8 questions × 4 responses = 4,096 training responses |
| Endpoint | 256 nominal actor update opportunities; two passes per frozen rollout |
| Actor microbatch | 2 responses |
| Sampling | Temperature 1, top-p 1, top-k 0; up to 128 generated actions |
| DEV | 64 questions at updates 128 and 256; one greedy + four sampled responses each |
| Endpoint evaluation | Separate 256-question historical set and 128-question CONFIRM set; one greedy + 32 sampled responses per question |

Endpoints are fixed rather than selected by DEV performance. Each evaluation population has one SFT pool. CONFIRM was first evaluated after the main training arms; it consists of unused number multisets from the same range. Both populations were observed before the later fixed-zero PPO protocol. Their results remain separate.

Downstream training promotes stored BF16 base values to FP32, uses active unmerged FP32 LoRA with zero dropout, math SDPA, no autocast/TF32, and cached generation at physical batch size 1. This differs from the SFT initializer's BF16 base/autocast recipe. See [numerical consistency](numerical_consistency.md).

## Objectives and update accounting

| Method | Training signal and normalization |
| --- | --- |
| GRPO | Four-response group advantages, population standard deviation + 1e-4; policy clip 0.2 and sampled k3 regularization with β = 0.02. Mean over tokens per response, then divide by all 32 rollout responses. Constant-reward groups retain zero reward advantage and remain in the denominator. |
| Online RFT | Supervised cross-entropy on the actor's own verified-positive responses, retaining duplicates. Mean over tokens per response, then divide by the full rollout's positive count. Empty-positive updates skip backward and optimizer calls. |
| Learned PPO | Sampled k1 reward shaping with coefficient −0.02, plus binary task reward on the final real action. GAE with γ = 1 and λ = 0.95; frozen targets, global valid-token population whitening (ε = 1e-8), policy/value clips 0.2 and value-loss factor 0.5. Divide by all valid rollout actions. |
| Fixed-zero PPO | Same PPO shaping, GAE, whitening and actor loss, with every old value fixed to FP32 zero and no critic/head/critic optimizer. A later intervention. |

Learned PPO has independent actor, frozen reference and critic models; its biased 1536 → 1 value head is zero-initialized. AdamW uses actor LR 1e-5, critic LR 1e-4, eight nominal-update warmup, betas (0.9, 0.999), ε = 1e-8, weight decay 0 and gradient norm cap 1. These recipes match requests and nominal actor updates; the critic adds compute and memory. RFT is a supervised comparator.

Real sampled EOS actions are distinguished from padding by masks. Action scoring uses prompt-length − 1 + action-index positions. Denominators and targets are frozen across microbatches and both update passes. The [walkthrough](code_walkthrough.md) illustrates these contracts with synthetic tensors.

## Results by question type

CONFIRM contains 64 questions per band. Percentages are method means ± sample SD across three training seeds; SFT has one pool. Display rounding is one decimal; [full-precision band summaries](../results/reader_summary/confirm_by_band.csv) and [individual seed results](../results/seed_points.csv) preserve the underlying values.

| Policy | Add/sub pass@1 | Mul/div pass@1 | Add/sub pass@32 | Mul/div pass@32 |
| --- | ---: | ---: | ---: | ---: |
| SFT | 34.2 | 9.4 | 93.8 | 76.6 |
| GRPO | 55.5 ± 2.7 | 8.0 ± 0.4 | 89.1 ± 7.2 | 39.1 ± 2.7 |
| Online RFT | 60.0 ± 4.9 | 6.9 ± 0.9 | 78.6 ± 3.6 | 13.5 ± 2.4 |
| Learned PPO | 55.4 ± 2.2 | 6.7 ± 2.9 | 84.4 ± 6.2 | 25.5 ± 8.9 |
| Fixed-zero PPO | 59.3 ± 2.7 | 9.3 ± 2.5 | 90.6 ± 4.7 | 29.2 ± 3.3 |

Every post-training method mean improves on add/sub pass@1 and falls below SFT on mul/div pass@1. Thus the aggregate mean gain comes entirely from the add/sub band. This is a statement about method means: individual seeds can improve on mul/div, including learned PPO seed 17. Mul/div coverage falls in every post-training endpoint.

The evidence supports concentration of success on the easier band. It does not identify which operators the model actually chooses: that needs raw expressions and operator-use/error analysis. “Collapse to only addition/subtraction” would overstate what these counts show.

### Aggregate results

| Policy | CONFIRM pass@1 | CONFIRM pass@32 | Historical 256 pass@1 | Historical 256 pass@32 |
| --- | ---: | ---: | ---: | ---: |
| SFT | 21.8 | 85.2 | 22.2 | 81.6 |
| GRPO | 31.8 ± 1.4 | 64.1 ± 2.3 | 35.5 ± 2.5 | 64.2 ± 4.3 |
| Online RFT | 33.4 ± 2.1 | 46.1 ± 0.8 | 35.0 ± 2.4 | 46.6 ± 2.4 |
| Learned PPO | 31.0 ± 1.7 | 54.9 ± 7.5 | 32.4 ± 2.5 | 57.3 ± 7.9 |
| Fixed-zero PPO | 34.3 ± 0.4 | 59.9 ± 0.9 | 35.8 ± 1.3 | 61.8 ± 2.6 |

[Original curves for both populations](../results/figures/) include all k values, bands and individual seeds. There is no pooled 384-question headline.

## Sparse reward signal: a testable hypothesis

For a fixed question with independent sample success probability p, a group of g responses is all wrong with probability `(1 − p)^g`. At SFT's mean mul/div success rate, p = 0.09375, the homogeneous approximation gives **67.5%** for g = 4. Because `(1 − p)^g` is convex for g ≥ 2, variation between questions raises the expected all-wrong rate relative to using their true mean p. The measured mean itself has sampling uncertainty.

The saved counts permit a more direct diagnostic. For each question with c successes in its n = 32 evaluation responses, compute `C(32 − c, g) / C(32, g)` and average across questions. This is the exact all-wrong fraction among subsets of the saved pools, and an estimator for fresh groups under independent, identical sampling. It equals `1 − pass@g` for these pools. All-correct groups also have zero reward advantage; their subset probability is `C(c, g) / C(32, g)`.

| SFT question type | Group size | All wrong: homogeneous approximation | All wrong: saved-pool subsets | Constant reward: saved-pool subsets |
| --- | ---: | ---: | ---: | ---: |
| Add/sub solvable | 4 | 18.8% | 30.8% | 36.4% |
| Requires mul/div | 4 | 67.5% | 70.7% | 70.8% |
| Add/sub solvable | 16 | 0.1% | 9.6% | 9.7% |
| Requires mul/div | 16 | 20.7% | 36.5% | 36.5% |

These are SFT evaluation diagnostics, not observed training-group frequencies. Constant-reward groups lose GRPO's reward-derived policy signal; the sampled k3 regularizer can still contribute gradients, and shared parameters can change through other questions. RFT and PPO have different signal paths, so the same mechanism cannot simply be assigned to all methods. [Rebuild this table and figure](reproduce.md#rebuild-the-reader-facing-analysis).

**Next experiment, proposed:** compare GRPO group sizes 4 and 16 from the same initializer and seeds. Log all-wrong, all-correct and mixed groups by band over training, plus reward and KL contributions, and evaluate band-specific pass@1/pass@32 at fixed checkpoints. Prespecify response budgets and prompt exposure: keeping 32 responses per rollout changes eight prompts to two, while keeping eight prompts quadruples responses. Those are different controls and should be reported separately. The current runtime hard-codes groups of four and would need an implementation/validation change. Reduced zero-signal groups together with better mul/div coverage would support the hypothesis; better coverage alone would leave other explanations open.

## Learned versus fixed-zero values

Paired differences below are **fixed-zero minus learned**, in percentage points. Each difference is formed within seed before computing its sample SD.

| Population | Metric | Mean ± sample SD | Seed 17 | Seed 29 | Seed 43 |
| --- | --- | ---: | ---: | ---: | ---: |
| CONFIRM | pass@1 | +3.3 ± 1.7 | +1.4 | +4.8 | +3.6 |
| CONFIRM | pass@32 | +4.9 ± 8.4 | −2.3 | +14.1 | +3.1 |
| Historical 256 | pass@1 | +3.3 ± 3.7 | −0.6 | +3.8 | +6.8 |
| Historical 256 | pass@32 | +4.6 ± 5.3 | −1.6 | +7.8 | +7.4 |

Fixed-zero PPO has higher mean scores in this recipe, with negative seed-17 exceptions, and remains below SFT coverage. At λ = 0.95, removing learned values changes temporal credit and the estimator, followed by changes in whitening, clipping and online trajectories. This comparison is broader than a baseline-variance ablation.

**Critic fit is an unresolved alternative explanation.** The head starts at zero, receives 256 updates at LR 1e-4, and has no separate warmup. That setup does not establish underfitting, but the public release provides no fitted-value time series to assess it. [`diagnostics`](../petitzero/ppo_runtime.py) already computes token-weighted `EV = 1 − Var(value − target) / Var(target)` and MSE. [`prepare_targets`](../petitzero/v2/methods.py) records prefit diagnostics against both λ-return targets and shaped Monte Carlo returns. EV is undefined when target variance is zero.

The next report should export these diagnostics by seed and rollout, specify target/weighting and prefit versus postfit timing, and include a critic-warmup or longer-critic-training control with its added compute reported. Endpoint counts cannot recover critic fit. “Critics are unnecessary” and “the critic was undertrained” are both stronger than the available evidence.

## Statistical units and resources

For each question, c is the number of successes among 32 samples. For k in {1, 2, 4, 8, 16, 32}, `pass@k = 1 − C(32 − c, k) / C(32, k)`, averaged equally across questions. Greedy outcomes are separate. Failures and duplicate answers remain in denominators. Finite pass@32 measures observed question coverage; seed SD measures endpoint spread. Samples and k values add neither independent questions nor training seeds.

Recorded training-phase measurements are available in [resource data](../data/source_tables/training_resources.csv): learned PPO takes about 2,322–2,338 seconds and 18.2–18.3 GiB peak allocated memory; fixed-zero takes about 1,933–1,965 seconds and 12.2–12.3 GiB. These phase records exclude parts of end-to-end execution. Each learned arm has 256 actor and 256 critic steps; fixed-zero has 256 actor steps. The recovered learned seed-43 trajectory also limits time comparisons.

## Limitations and reproduction

The five central limitations are [scope, observed populations, unresolved critic fit, recovered PPO seed 43, and missing reproduction assets](limitations.md). The public package reproduces statistics from 4,992 count rows and tests synthetic objective/runtime contracts. Exact historical prompts, SFT supervision and weights remain absent. A later bounded learned-PPO save/exit/resume smoke establishes a specific engineering capability; it contributes no endpoint results. See the [reproduction guide](reproduce.md), [historical provenance](provenance.md) and [references](references/SOURCES.md).
