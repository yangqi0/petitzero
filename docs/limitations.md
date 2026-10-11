# Limitations

1. **Scale and comparison.** One 1.5B instruction-tuned model, one shared supervised initializer, three training seeds and 256 nominal actor updates on a strict three-number arithmetic task. Online RFT is supervised learning on verified positives. Request/update budgets match; compute differs by recipe.

2. **Populations and interpretation.** The 256-question historical set and 128-question CONFIRM set are separate, now-observed populations. CONFIRM is a residual slice from the same number range, and both populations were observed before the detailed fixed-zero intervention. Finite pass@32 measures sampled question coverage, not complete policy support; endpoint SD describes three-seed spread. Band-level success counts cannot identify actual operator use. The zero-signal analysis is an SFT evaluation diagnostic and a training hypothesis.

3. **Critic comparison.** A zero-initialized head receives 256 updates at LR 1e-4 without separate warmup. The code computes explained variance and MSE, but public time series and a warm-start control are missing. Underfitting remains a possible explanation, not an established finding. Removing values at λ = 0.95 also changes temporal credit and subsequent trajectories. Fixed-zero minus learned CONFIRM differences are +3.3 ± 1.7 pp for pass@1 and +4.9 ± 8.4 pp for pass@32; seed 17 loses 2.3 pp of coverage. These results do not isolate gradient variance or establish that critics are unnecessary.

4. **Recovered learned PPO seed 43.** Training continued from a post-failure recovered update-192 state without its original committed identity. Historical roundtrip and uninterrupted-trajectory equivalence remain unresolved. All three pairs stay primary, with a [matched-seeds 17/29 secondary analysis](../results/secondary_matched17_29.csv) for both branches. The later portable resume validation does not resolve this gap.

5. **Reproduction and execution coverage.** Public counts and code support offline analysis and guarded CPU tests. Exact study prompts, SFT demonstrations, adapters, raw answers and optimizer histories are absent. Portable native validation covers only a bounded learned-PPO save/exit/resume smoke on the recorded RTX 4090/environment. Other methods, devices/shapes, standalone evaluation and full historical replay remain unvalidated. The smoke contributes no scientific result rows.

See the [technical report](technical_report.md), [reproduction guide](reproduce.md) and [historical provenance](provenance.md) for supporting details.
