# PetitZero

**Higher single-sample accuracy can hide a sharp loss of question coverage.** PetitZero studies GRPO, online verified-positive RFT and PPO on a three-number Countdown task, using Qwen2.5-1.5B-Instruct, a shared LoRA SFT initializer and one RTX 4090. Across three-seed method means, gains concentrate on questions solvable with addition/subtraction; coverage falls most on questions requiring multiplication/division.

![Single-sample success and 32-sample coverage by question type, with individual seeds and sample SD](results/reader_summary/confirm_by_band.png)

On the 128-question CONFIRM set (64 questions per type), multiplication/division coverage falls from **76.6% to 13.5–39.1%**, while single-sample success stays at **6.7–9.3%**, versus **9.4%** for SFT. These ranges are method means, including the later fixed-zero PPO intervention. This supports a shift toward easier question types; identifying an operator-level strategy requires the generated expressions.

A possible mechanism is sparse reward signal: GRPO samples four responses per question. From SFT's saved evaluation pools, **70.7%** of four-response subsets on multiplication/division questions are all wrong. Such groups have zero reward advantage, although the KL regularizer can still contribute gradients. This is an offline diagnostic; testing the training mechanism requires a group-size intervention. [Derivation and proposed experiment →](docs/technical_report.md#sparse-reward-signal-a-testable-hypothesis)

## Results at the fixed endpoint

CONFIRM results, percent; mean ± sample SD across seeds 17, 29 and 43. SFT has one evaluation pool. `pass@1` estimates single-sample success; `pass@32` is the fraction of questions with at least one correct answer in 32 samples.

| Policy | pass@1 | pass@32 |
| --- | ---: | ---: |
| Shared SFT | 21.8 | 85.2 |
| GRPO | 31.8 ± 1.4 | 64.1 ± 2.3 |
| Online RFT | 33.4 ± 2.1 | 46.1 ± 0.8 |
| Learned PPO | 31.0 ± 1.7 | 54.9 ± 7.5 |
| Fixed-zero PPO (later intervention) | 34.3 ± 0.4 | 59.9 ± 0.9 |

RFT learns from its own verified-positive responses using supervised learning. The [report](docs/technical_report.md) gives per-type results, the separate 256-question evaluation, and the critic comparison.

## Run locally

Verification and saved-count analysis use the Python standard library:

```bash
python pz.py verify --numbers 2 3 4 --target 14 --expression '2*(3+4)'
python pz.py analyze --counts data/endpoint_counts.csv --output offline_results
```

The [reproduction guide](docs/reproduce.md) covers dependencies, the 38 guarded CPU tests, rebuilding the figure, and available GPU paths. Full training reproduction still needs the historical datasets and shared adapter.

## Scope and limitations

1. One model, one SFT initializer, three seeds and a small arithmetic task; budgets match requests and nominal updates, with different compute costs.
2. Both evaluation sets are now observed; CONFIRM is a same-range residual slice. Finite coverage and seed SD describe these sampled endpoints.
3. The critic starts from a zero head and receives 256 updates. Public critic-fit curves and a warm-start control are missing.
4. Learned PPO seed 43 used a recovered checkpoint with incomplete provenance; a matched-seeds 17/29 sensitivity table accompanies the primary results.
5. Published counts support offline analysis. Exact historical prompts, SFT examples and adapters are absent; portable GPU validation covers only a bounded learned-PPO resume smoke.

## Context and documentation

This is a small reproduction and diagnostic study of a phenomenon reported by [Yue et al. (2025)](https://arxiv.org/abs/2504.13837), using the Countdown task family also explored by [TinyZero](https://github.com/Jiayi-Pan/TinyZero). Its contribution is a question-type breakdown, explicit objective/accounting checks, and a scoped learned-versus-zero-value PPO comparison.

[Technical report](docs/technical_report.md) · [Code walkthrough](docs/code_walkthrough.md) · [Data schema](data/SCHEMA.md) · [Provenance](docs/provenance.md) · [References](docs/references/SOURCES.md)

By Yang Qi, with [coding-agent assistance](AUTHORS.md). Project code: [Apache-2.0](LICENSE); [upstream notices and release scope](docs/license_status.md).
