# A walkthrough of the verifier and training objectives

The examples here use synthetic algebra and tensors. They exercise the numerical contracts without loading a model. Run them through the [guarded CPU tests](reproduce.md#run-the-guarded-cpu-tests).

## Exact verification

For numbers `[2, 3, 4]` and target 14, the expression `2*(3+4)` is valid. [`countdown.py`](../petitzero/countdown.py) checks the entire response with an AST allowlist and exact `Fraction` arithmetic, including number multiplicities. Intermediate fractions are legal. Unary signs, powers, decimals, fences, equations and prose are rejected. The solver enumerates arithmetic trees; the verifier independently parses the answer.

## Which tokens receive credit

For a two-token prompt `[8, 9]` and actions `[4, 151645]`, `action_labels` produces:

```text
input IDs: [8,    9,    4, 151645]
labels:    [-100, -100, 4, 151645]
```

The action at index t uses logit position **C − 1 + t**, where C is prompt length. Here the positions are `[1, 2]`. Another response with one real EOS action has mask `[true, false]` after padding. The mask distinguishes real EOS from padding even if their token IDs match.

With synthetic six-way zero logits, every selected log probability is `−log(6)`. The test differentiates those selected probabilities and verifies that logit position 3 is unused. Actual native-generation/teacher-forced agreement is a separate [numerical gate](numerical_consistency.md).

## PPO rewards, GAE and normalization

Take two real actions with old log probabilities `[−1, −1]`, reference log probabilities `[−2, −2]`, task reward 1 and zero old values. Sampled k1 shaping gives:

```text
shaped rewards = [−0.02, 0.98]
raw GAE        = [−0.02 + 0.95 × 0.98, 0.98] = [0.911, 0.98]
```

The task reward lands on the final real action. With γ = 1, λ = 0.95 and terminal bootstrap 0, the TD residuals equal these shaped rewards. Add a one-action, zero-reward trajectory with advantage 0. Global whitening then uses **three valid actions**, their mean `0.630333…`, and population variance plus 1e-8. The padded fourth entry contributes nothing.

With zero values, λ-return targets equal raw advantages. Learned values change residuals and temporal credit. Fixed-zero PPO at λ = 0.95 therefore differs from λ = 1 REINFORCE.

[`prepare_targets`](../petitzero/v2/methods.py) fixes every old value to FP32 zero for `ppo_zero`, then calls the same [`rollout_targets`](../petitzero/ppo_runtime.py) helper as learned PPO. The fixed-zero roles are actor/reference, with no critic or head. Targets and the full-rollout valid-action denominator are frozen before both passes. Microbatch loss contributions sum against that same denominator; the test verifies their total and checks that targets remain unchanged.

## GRPO and online RFT

GRPO uses groups of four, population reward standard deviation plus 1e-4, and exactly zero reward advantage for constant groups. Its clipped policy term and sampled k3 regularizer average tokens per response, then divide by all 32 rollout responses. A constant group still belongs in the denominator, and its KL term can contribute a gradient.

Online RFT selects the actor's own verified-positive responses, retains duplicates, averages token cross-entropy per response and divides by the full rollout's positive count. If that count is zero, the update returns before touching an optimizer or backward. A sentinel that fails on every attribute access checks this empty-batch path.

## Critic diagnostics and persistence

The critic helper computes token-weighted MSE and explained variance against both λ-return targets and shaped Monte Carlo returns. The implementation is available; historical fit curves are missing from this release. See the [critic comparison](technical_report.md#learned-versus-fixed-zero-values).

Two passes consume each frozen rollout. At the end of rollout b, the nominal update index is 2b; actual RFT optimizer steps may lag because of empty-positive skips. An actor adapter alone lacks optimizer, RNG and request-cursor state. The portable runtime binds those payloads and the cursor to a checkpoint before resume. CPU tests use synthetic dictionaries; the later bounded learned-PPO smoke exercised real save/exit/resume. The [historical recovery record](provenance.md) distinguishes this from learned PPO seed 43's earlier failure.
