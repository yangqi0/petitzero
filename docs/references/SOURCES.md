# References and upstream sources

## Related experiments

Checked against the primary sources on 2026-10-11.

- **Pan, Jiayi; Zhang, Junjie; Wang, Xingyao; Yuan, Lifan; Peng, Hao; and Suhr, Alane (2025). [TinyZero](https://github.com/Jiayi-Pan/TinyZero).** A reproduction of DeepSeek R1-Zero on Countdown and multiplication tasks, built on veRL. This is relevant task/experimental context; PetitZero uses its own strict three-number task and shared supervised initializer.
- **Yue et al. (2025). [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837)** arXiv:2504.13837. Reports improved small-k pass rates and lower large-k coverage after RLVR in the studied settings. PetitZero examines a similar pattern at much smaller scale and adds a mathematical question-type breakdown; its k ≤ 32 measurements and SFT control provide a narrower comparison.

## Algorithms and diagnostic interpretation

The existing reference notes cover [GRPO/RFT and numerical behavior](M2.md), [PPO and GAE](M3.md), and [diagnostic interpretation](M4.md). These sources explain background methods; PetitZero's measured results come from its released count tables.

## Model and libraries

The following source links and 2026-09-28 access date are retained from the original record. Their current contents were not all rechecked during the documentation revision.

- [Qwen2.5-1.5B-Instruct official model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct): model/template information and published license metadata.
- [TRL GRPO documentation](https://huggingface.co/docs/trl/grpo_trainer): online rollouts and group advantages; defaults depend on version.
- [Transformers generation guidance](https://huggingface.co/docs/transformers/llm_tutorial).
- [Transformers 4.56.2 package](https://pypi.org/project/transformers/4.56.2/).
- [Hugging Face Hub 0.35.3 package](https://pypi.org/project/huggingface-hub/0.35.3/).
- [Official PyTorch 2.8.0 wheel options](https://pytorch.org/get-started/previous-versions/#v280).

See the [recorded environment](../../environment.json) and [reproduction guide](../reproduce.md) for tested scope. The [Qwen license notice](../../notices/Qwen-LICENSE) and [project release scope](../license_status.md) are retained separately.
