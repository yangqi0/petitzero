# License and release scope

PetitZero project code is released under [Apache-2.0](../LICENSE). Upstream components and model assets retain their applicable licenses and notices; the [Qwen license notice](../notices/Qwen-LICENSE) is preserved separately.

The repository includes code, synthetic prompt-only engineering fixtures, per-question success counts, aggregate results and figures. It currently excludes exact historical study prompts, SFT demonstrations, model adapters, base weights, optimizer states and private engineering evidence. These are historical packaging exclusions; this document does not assert that a licensing restriction prevents release of the synthetic task data.

A fuller data/model release needs the actual artifacts, verified identities and the applicable attribution/notices. The [reproduction guide](reproduce.md#data-construction-and-missing-assets) lists the missing materials and existing hashes. Public code and statistics are not a backup of model tensors.

Yang Qi is the project owner and primary author. External models, libraries and research references retain their respective attribution and licenses.

The `release_preparation` entry in [provenance.json](../provenance.json) describes an earlier packaging stage, not the current publication state.
