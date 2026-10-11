# Released data and statistics

`endpoint_counts.csv` contains 4,992 policy-question rows: 13 policies × (256 historical evaluation questions + 128 CONFIRM questions). The policies are one shared SFT control, nine main endpoints and three later fixed-zero PPO endpoints. Reused controls appear once.

| Field | Meaning |
| --- | --- |
| `policy` | `SFT`, or `GRPO`, `RFT`, `PPO`, `PPO_ZERO` followed by the training seed |
| `seed` | Empty for SFT; otherwise 17, 29 or 43 |
| `population` | `HISTORICAL_FINAL256_OBSERVED` or `CONFIRM128_RESERVED`; both are now observed |
| `original_band` | `add_sub_solvable` or `requires_mul_or_div`, defined by the arithmetic oracle |
| `question_id` | Stable question identifier; the prompt and solution are absent |
| `greedy_correct` | One separate greedy result: 0 or 1 |
| `c` | Correct responses among 32 samples: an integer from 0 to 32 |
| `n` | Always 32; failures and duplicate responses remain in the pool |

Each population is balanced between bands. “Add/sub solvable” means an addition/subtraction-only solution exists, while “requires mul/div” means every valid solution uses multiplication or division. These labels describe the problem, not the operations used by a sampled answer.

## Estimators

Per-question `pass@k = 1 − C(32 − c, k) / C(32, k)` for k = 1, 2, 4, 8, 16, 32; `C(a, k) = 0` when a < k. Average equally across questions. At k = 1 this is `c / 32`; at k = 32 this is 1 if any sampled response is correct, else 0. Greedy results remain separate.

Method summaries report the mean and sample SD (ddof = 1) of three training-seed endpoints. SFT has one pool and no training-seed SD. Fixed-zero minus learned differences are formed within seed before computing their mean and SD. The existing matched-seeds 17/29 analysis is secondary for both branches. Learned seed 43 and its paired difference carry the [checkpoint-recovery limitation](../docs/provenance.md#learned-ppo-seed-43-recovery).

The reader-facing [group diagnostics](../results/reader_summary/sft_group_signal.csv) apply the same subset logic to SFT evaluation counts: all wrong is `C(32 − c, g) / C(32, g)` and all correct is `C(c, g) / C(32, g)`. Their sum estimates constant-reward groups. These are evaluation-pool diagnostics, not logged training frequencies. The [derivation](../docs/technical_report.md#sparse-reward-signal-a-testable-hypothesis) states the sampling assumptions.

## Other files

- `source_tables/` retains the original numerical source tables, paired/secondary rows and measured resource phases.
- `synthetic_prompts.jsonl` contains 16 prompt-only engineering fixtures, with synthetic scheduling/exposure labels. These fixtures are separate from the historical study.
- `../results/` contains full-precision derived statistics and the original figures; `../results/reader_summary/` contains the new per-band presentation and diagnostic outputs.

Raw answers, exact historical prompts, SFT demonstrations, model tensors and optimizer histories are absent. The [reproduction guide](../docs/reproduce.md#data-construction-and-missing-assets) links the public construction primitives and the missing-data inventory.
