---
license: apache-2.0
base_model: Qwen/Qwen3.5-0.8B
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

# statetrace transcoders for Qwen3.5-0.8B

Per-layer transcoders (PLTs) for all 24 layers of [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B). That model is a hybrid: 18 Gated DeltaNet layers and 6 full-attention layers.

Each transcoder reads the MLP input and predicts the MLP output through 16,384 sparse JumpReLU features. They were trained for [statetrace](https://github.com/Madhav-Bhanushali/statetrace), which computes attribution graphs (circuit tracing) for hybrid linear-attention models.

The files are in [circuit-tracer](https://github.com/safety-research/circuit-tracer)'s transcoder format:
- `config.yaml`, with hooks `mlp.hook_in` → `mlp.hook_out`;
- `layer_{i}.safetensors`, holding `W_enc [16384, 1024]`, `W_dec [16384, 1024]`, `b_enc`, `b_dec` and `activation_function.threshold`, all in fp32.

## Usage

```python
from statetrace.replacement import ReplacementModel
from statetrace.attribution import attribute

rm = ReplacementModel.from_pretrained(
    "Qwen/Qwen3.5-0.8B",
    "Fealtyy/statetrace-qwen3.5-0.8b-transcoders",
    local_files_only=False,
)
graph = attribute("The Eiffel Tower is located in the city of", rm)
```

Loading a layer directly:

```python
from safetensors.torch import load_file
sd = load_file("layer_12.safetensors")
```

In plain tensor terms, with `θ = activation_function.threshold`:

```
f   = JumpReLU_θ(x @ W_enc.T + b_enc)
out = f @ W_dec + b_dec
```

## Training

| | |
|---|---|
| Data | FineWeb-Edu `sample-10BT`, 1024-token contexts, shuffled activation pool |
| Tokens | 399.6M per layer (all 24 layers trained together on the same tokens) |
| Width | 16,384 features per layer (16× the 1024-d residual) |
| Sparsity | BatchTopK with k = 48 during training, converted to per-feature JumpReLU thresholds at export |
| Dead features | AuxK loss (k_aux = 512, coefficient 1/32) |
| Optimizer | Adam, lr 2e-4, 1k warmup steps, linear decay over the last 20% of steps |
| Normalisation | folded into the weights; decoder rows are unit-norm |
| Compute | 3.5 h on one H200 (about 25 GB) |

## Quality

These numbers come from 32,736 held-out FineWeb-Edu tokens.

| Metric | Value |
|---|---|
| Next-token CE of the original model | 2.855 |
| CE with **all 24** transcoders spliced in at once | 3.464 (+0.61 nats) |
| CE with one transcoder spliced in | +0.008 to +0.022 nats for layers 0–22, +0.071 for layer 23 |
| Fraction of variance unexplained (mean over layers) | 0.230 (from 0.070 for layer 23 to 0.355 for layer 9) |
| Active features per token (L0) | ≈ 48 for every layer |
| Dead features | 0 % |

FVU per layer:

| layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FVU | .099 | .190 | .194 | .232 | .246 | .277 | .298 | .323 | .353 | .355 | .338 | .321 |

| layer | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FVU | .285 | .260 | .182 | .198 | .180 | .187 | .153 | .181 | .196 | .214 | .183 | .070 |

Layers 3, 7, 11, 15, 19 and 23 are the full-attention layers; all others are Gated DeltaNet.

Attribution graphs built with these transcoders on 42 short prompts have a mean replacement score of 0.72 and a mean completeness score of 0.93. See the statetrace README for those graphs and for the faithfulness checks.

## Limitations

- Trained only on English educational web text, so quality on code, chat-formatted text or other languages is unmeasured.
- The splice penalty for all 24 layers (+0.61 nats) is large, as it is for any PLT stack at this scale. Graph error nodes absorb the remainder.
- The features have not been auto-interpreted or labelled.
- These are per-layer transcoders, not cross-layer transcoders (CLTs).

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

Licensed under the Apache License 2.0. If you redistribute these weights, keep the [NOTICE](https://github.com/Madhav-Bhanushali/statetrace/blob/main/NOTICE) with its attribution. The file format follows circuit-tracer (MIT).
