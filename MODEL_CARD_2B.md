---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
datasets:
- HuggingFaceFW/fineweb-edu
library_name: statetrace
tags:
- interpretability
- mechanistic-interpretability
- transcoders
- circuit-tracing
- attribution-graphs
- gated-deltanet
- qwen3.5
---

# statetrace transcoders for Qwen3.5-2B

Per-layer transcoders for all 24 layers of [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), a hybrid model with 18 Gated DeltaNet layers and 6 full-attention layers.

Each transcoder reads the MLP input and predicts the MLP output through 16,384 sparse JumpReLU features. They were trained for [statetrace](https://github.com/Madhav-Bhanushali/statetrace), which computes exact attribution graphs for hybrid models, with the same recipe as the [Qwen3.5-0.8B transcoders](https://huggingface.co/Fealtyy/statetrace-qwen3.5-0.8b-transcoders).

The files are in [circuit-tracer](https://github.com/safety-research/circuit-tracer)'s transcoder format:
- `config.yaml`, with hooks `mlp.hook_in` → `mlp.hook_out`;
- `layer_{i}.safetensors`, holding `W_enc [16384, 2048]`, `W_dec [16384, 2048]`, `b_enc`, `b_dec` and `activation_function.threshold`, all in fp32.

## Usage

```python
from statetrace.replacement import ReplacementModel
from statetrace.attribution import attribute

rm = ReplacementModel.from_pretrained(
    "Qwen/Qwen3.5-2B",
    "Fealtyy/statetrace-qwen3.5-2b-transcoders",
    local_files_only=False,
)
rm.prepend_special = False
graph = attribute("The Eiffel Tower is located in the city of", rm, max_feature_nodes=8192)
```

## Training

| | |
|---|---|
| Objective | BatchTopK (k = 48) with an AuxK dead-feature loss; exported with JumpReLU thresholds |
| Data | 400M tokens of FineWeb-Edu |
| Features | 16,384 per layer, 24 layers |
| Time / peak GPU memory | 4.9 h / 35.9 GB on one H200 |

## Quality (held-out tokens)

| Metric | Value |
|---|---|
| Cross-entropy, original model | 2.605 |
| Cross-entropy, all 24 MLPs replaced | 3.400 (+0.795 nats) |
| Fraction of variance unexplained, mean over layers | 0.301 |
| Active features per token (L0), mean | 48 |
| Dead features | 0 |

The dictionary has the same size as the 0.8B one for a residual stream twice as wide, so reconstruction is weaker than at 0.8B (FVU 0.230, +0.610 nats). On the paper's 42 prompts the graphs reach a replacement score of 0.60 and a completeness score of 0.91.

## Citation

```bibtex
@misc{bhanushali2026statetrace,
  author    = {Madhav Bhanushali},
  title     = {Circuit Tracing Through Recurrent State: Exact Attribution Graphs for Hybrid Linear-Attention Language Models},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24715992},
  url       = {https://doi.org/10.5281/zenodo.24715992},
  note      = {Code: https://github.com/Madhav-Bhanushali/statetrace}
}
```

License: Apache-2.0.
