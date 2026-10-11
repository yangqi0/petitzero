# Numerical consistency and evidence boundaries

The downstream FP32 execution profile loads stored BF16 base values and promotes them in memory. Actor, reference and critic use independent stores; active unmerged LoRA is FP32, dropout is zero, attention uses math SDPA, autocast/TF32 are disabled, and native cached generation uses physical batch size 1. Real EOS is an action; padding is excluded by masks. Action log probabilities and critic states use C − 1 + t positions. The [report](technical_report.md#objectives-and-update-accounting) specifies frozen targets and denominators.

## Generation and scoring agreement

The native-generation versus teacher-forced selected-log-probability bound is:

```text
absolute difference ≤ 2e-4 + 1e-5 × abs(native_logp)
```

The main historical training gate observed a maximum absolute difference of approximately 1.16e-4. The later portable learned-PPO smoke observed rollout maxima of approximately 4.82e-5 and 5.44e-5; both same-layout pre-pass-1 differences were zero. These are finite agreement checks for the measured shapes and environment. Exact historical values remain in [provenance](provenance.md).

## Save and resume

The journal snapshot repair detaches JSON event snapshots from mutable target-enrichment records. Mutation, reopen, reconciliation and tamper regressions are part of the 38-test CPU suite.

The portable learned-PPO smoke exercised actual model/head, ordered optimizer state/moments/steps, RNG and request restoration across a process exit. It verified a committed 32-response boundary and resumed to 64 unique requests, retaining all three checkpoints. It did not include an uninterrupted comparison. Learned PPO seed 43's earlier missing checkpoint identity remains a separate limitation.

## Source and analysis revisions

The original release-preparation stage changed two CLI/help strings after the portable smoke. That historical change is recorded in [provenance.json](../provenance.json). Runtime source hashes bind a run to its original code; use the retained original source for its checkpoints.

The current documentation revision adds a separate [reader-summary tool](../tools/reader_summary.py), derived band/group tables and a figure. It leaves the historical count tables, original results, objective helpers and execution runtime unchanged. Group-signal diagnostics are computed from saved evaluation counts, with no new model work. Presentation percentages round to one decimal; machine-readable tables retain full precision. Cross-version floating-point comparison should be numerical rather than bytewise.
