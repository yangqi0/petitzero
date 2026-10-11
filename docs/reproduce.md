# Reproduce the available results

The public repository supports three different activities: recomputing statistics from saved counts, checking verifier/objective/runtime contracts on CPU, and running the portable model runtime with supplied local assets. Full historical training and evaluation cannot yet be reproduced from this checkout because the original datasets and shared SFT adapter are missing.

## Recompute statistics without a model

Run from the repository root. These commands use only the Python standard library:

```bash
python pz.py verify --numbers 2 3 4 --target 14 --expression '2*(3+4)'
python pz.py fixture
python pz.py analyze --counts data/endpoint_counts.csv --output offline_results
```

The verifier should return `correct: true` and `reward: 1.0`. Analysis reads all 4,992 policy-question rows and writes `statistics.json` plus five CSV tables. Choose a new output directory for each invocation; the analyzer rejects an existing directory. Compare with the committed `results/` tables numerically, allowing floating-point rounding across Python versions (the source-table checks use a tolerance of 1e-10 percentage points).

The counts include 13 policies × (256 historical questions + 128 CONFIRM questions). They preserve question identity, band and success count, allowing per-type and paired analyses. They do not contain generated expressions, so this workflow recomputes statistics rather than rerunning reward verification. See the [data schema](../data/SCHEMA.md).

## Run the guarded CPU tests

The test suite requires PyTorch and NumPy. Historical package versions are recorded in [environment.json](../environment.json) and [requirements-recorded.txt](../requirements-recorded.txt); the CPU/plot subset is [requirements-cpu.txt](../requirements-cpu.txt). That subset records the original CUDA-enabled PyTorch wheel, even though these tests run on CPU. It is an environment record, not a standalone CPU-wheel installation recipe.

```bash
python tests/guarded.py tests
```

The suite has 38 tests. Guards reject model/tokenizer loading, optimizer construction, model forwards, CUDA operations and network access. Tests cover exact verification, masks and causal alignment, loss normalization, GAE, empty-positive RFT skips, saved-count agreement, and synthetic journal/checkpoint contracts. Passing synthetic execution tests does not validate native GPU training.

## Rebuild the reader-facing analysis

The new figure requires Matplotlib; the table calculations use the standard library. The tool reads the released counts and regenerates the README figure, full-precision per-band summaries, and SFT group-signal diagnostics:

```bash
python tools/reader_summary.py --output offline_results/reader_summary
```

Compare with [results/reader_summary](../results/reader_summary/). To update the committed presentation assets, use `--output results/reader_summary`. This tool overwrites its three named outputs. Its four- and sixteen-response diagnostics enumerate subset probabilities algebraically; it neither draws new model responses nor measures training-group frequencies.

For the original full pass@k curves, in a fresh directory:

```bash
python pz.py analyze --counts data/endpoint_counts.csv --output offline_with_figures --figures
```

## Inspect a model run before execution

The plan command prints an intention without loading a model:

```bash
python pz.py plan --operation train --method ppo \
  --base assets/base --sft assets/m1a \
  --data data/synthetic_prompts.jsonl --config configs/new_execution.json \
  --output planned_run
python pz.py --help
```

`configs/new_execution.json` belongs to the planning interface. Native execution uses `configs/runtime.json` and requires explicit `--execute`, local authenticated assets, output limits and a fresh run identity. The 16 supplied synthetic prompts are engineering fixtures, with synthetic exposure labels; they are separate from the study data.

| Native operation | Recorded validation |
| --- | --- |
| Learned PPO smoke with save, process exit and fresh-process resume | Passed on the recorded RTX 4090/environment: 64 training responses, 4 actor and 4 critic updates |
| GRPO, online RFT and fixed-zero PPO portable GPU paths | Unvalidated |
| Standalone actor evaluation, other devices/shapes and full historical replay | Unvalidated |
| Equivalence to an uninterrupted trajectory | Unestablished |

The [historical two-process command sequence](provenance.md#completed-two-process-sequence) supplies the exact command shape, asset hashes, validation details and limitations. Runtime source hashes bind checkpoints to the source that produced them; retain that source for resume. The current native helpers use runtime assertions, so use ordinary Python execution, without `-O` or `PYTHONOPTIMIZE`.

## Data construction and missing assets

Some generation logic is already public:

- [`calibration.build_calibration`](../petitzero/calibration.py) deterministically constructs the 64 calibration groups.
- [`data_logic.partition_groups` and `target_for`](../petitzero/data_logic.py) split the remaining 1,476 number multisets into 1,024 TRAIN, 64 DEV, 256 historical evaluation and 132 unused groups, then alternate mathematical bands and select targets by hash.
- [`cold_start_subset`](../petitzero/data_logic.py) selects 256 TRAIN examples per band; [`reachable_targets`](../petitzero/countdown.py) produces exact arithmetic witnesses.

These primitives make the construction inspectable. The public package lacks a complete authenticated export/rebuild path, including the exact historical row serialization and CONFIRM selection. A newly generated corpus should be labeled as a reconstruction until it matches the recorded identities.

To complete historical reproduction, the release needs:

| Missing material | Verification available or needed |
| --- | --- |
| Exact TRAIN/DEV/historical evaluation JSONL and 512 SFT demonstrations | File sizes and SHA-256 values in [`configs/m1a_recorded.json`](../configs/m1a_recorded.json), under `data_freeze.files` |
| Exact CONFIRM questions and construction/selection manifest | Match the 128 question IDs and mathematical bands in the released counts |
| Shared SFT LoRA adapter and config | Weight/config hashes in the [asset record](provenance.md#authenticated-local-assets) |
| SFT rebuild driver and data formatting | Match the recorded 512-example, 64-update recipe and completion-plus-EOS supervision |
| Per-rollout critic diagnostics and raw endpoint expressions | Needed for critic-fit and operator-use claims; success counts are insufficient |

The historical release exclusions are a packaging choice, not a finding that synthetic arithmetic questions must remain private. This checkout contains no original artifacts to authenticate and add. [License/release scope](license_status.md) distinguishes project code, data availability and upstream model notices. No GPU rerun is needed to make these existing materials available once located.
