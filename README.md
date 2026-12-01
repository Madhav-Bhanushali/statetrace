# statetrace

**See inside hybrid language models.** statetrace builds exact attribution graphs (circuit tracing) for models that mix recurrent linear-attention layers with a few attention layers, such as Qwen3.5. Until now this only worked for pure-attention transformers.

[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b)](paper/main.pdf)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24715992.svg)](https://doi.org/10.5281/zenodo.24715992)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab)](pyproject.toml)

**[Paper (PDF)](paper/main.pdf)** · [Results in detail](docs/RESULTS.md) · [Reproduce](docs/REPRODUCE.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig_g_route_cuts_dark.png">
  <img alt="Left: share of a far-back sentence's influence carried on recurrent and attention paths. Right: whether the model still answers correctly after each route is cut." src="figures/fig_g_route_cuts_light.png">
</picture>

**The surprise.** In Qwen3.5, the circuit graphs say information from far back in the context travels more through the recurrent layers than through attention. But block those layers and the model still answers 98% of 660 test prompts. Block the six attention layers and it fails at exact recall every time. What a graph shows and what a model needs are different things, and this holds at two model sizes.

## What this is

- **A method.** Freezing the gates of a Gated DeltaNet (GDN) layer turns each head into a fixed attention matrix with a closed form. Attribution graphs then work on hybrids exactly as they do on transformers.
- **A tool.** An engine that builds these graphs for Qwen3.5 (18 GDN + 6 attention layers), agrees with [circuit-tracer](https://github.com/safety-research/circuit-tracer) on a pure-attention model to 3e-6, and exports to its viewer.
- **Transcoders.** Trained for every layer of Qwen3.5-0.8B and Qwen3.5-2B, and for Qwen3-0.6B as a matched pure-attention baseline.

## Main findings

1. **The hybrid moves more computation between token positions** than the pure-attention model: 50% of edge influence against 39%. Most of it travels on recurrent paths.
2. **In the graphs, the two layer types specialise.** Copying (induction) runs through attention heads; two-hop recall runs mostly through the recurrent state.
3. **Recurrent influence fades with distance; attention does not.** Over 100–370 token contexts, the recurrent share of influence from a far-back sentence falls as the gap grows, while the attention share stays flat.
4. **What the graphs show is not what the model needs.** When we cut each route in the real model, exact recall depends on the attention layers, and on two of the six in particular: layer 15 does the copying, layer 19 the retrieval. The recurrent route is a backup.
5. **All of this holds at two model sizes**, Qwen3.5-0.8B and Qwen3.5-2B.

The causal test behind finding 4. A far-back "needle" sentence holds the answer; we block it from travelling through one layer type and check whether the model still answers correctly.

| Answer still correct after cutting… | the recurrent route | the attention route | both |
|---|---|---|---|
| Retrieval (240 prompts) | 95% | 0% | 0% |
| Copying / induction (240) | 100% | 0% | 0% |
| Two-hop (180) | 98% | 83% | 24% |

## Quickstart

```bash
pip install -e .        # torch >= 2.4, transformers >= 5.0
python examples/quickstart.py --transcoders Fealtyy/statetrace-qwen3.5-0.8b-transcoders --serve
```

```python
from statetrace.replacement import ReplacementModel
from statetrace.attribution import attribute
from statetrace.graph import compute_graph_scores, create_graph_files, serve

rm = ReplacementModel.from_pretrained("Qwen/Qwen3.5-0.8B", "Fealtyy/statetrace-qwen3.5-0.8b-transcoders",
                                      local_files_only=False)
rm.prepend_special = False                          # trace the raw prompt
graph = attribute("Fact: the capital of the country where the Colosseum stands is", rm, max_feature_nodes=8192)
print(compute_graph_scores(graph))                  # (replacement, completeness) -> about (0.75, 0.94)
create_graph_files(graph, "colosseum", "graphs", tokenizer=rm.tokenizer)
serve("graphs")                                     # interactive viewer on http://127.0.0.1:8032
```

This needs about 6 GB of GPU memory. The transcoder repository is private until the paper is out; until then, pass a local checkpoint path instead of the repo id.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig_d_effective_attention_dark.png">
  <img alt="Effective attention matrices of frozen Gated DeltaNet heads next to softmax attention heads" src="figures/fig_d_effective_attention_light.png">
</picture>

*A frozen Gated DeltaNet head is an attention matrix. Left: recurrent heads in Qwen3.5. Right: ordinary attention heads in the same model.*

A GDN head keeps a matrix state that it updates at every token and reads with a query. Unrolled, its output is a weighted sum over earlier tokens, `o_t = Σ_s A[t,s] · v_s`, with

```
A = [(QKᵀ) ∘ Γ] · (I + tril₋₁(diag(β) KKᵀ ∘ Γ))⁻¹ · diag(β)        Γ[t,s] = Π α_r  for r = s+1..t
```

The queries, keys, write strengths β and decays α play the role of an attention pattern. Freeze them at their values on the prompt and the head becomes the fixed linear map `o = A v`, the same thing circuit tracing does with attention patterns. With norms frozen too, the whole model is linear in the residual stream, so every edge in the graph is an exact direct effect. The derivation is in Section 2 of the [paper](paper/main.pdf).

## Results at a glance

| | Qwen3.5-0.8B | Qwen3.5-2B | Qwen3-0.6B (pure attention) |
|---|---|---|---|
| Graphs add up exactly (largest error) | 1.1e-6 | 4.4e-7 | 1.3e-6 |
| Graph quality: replacement / completeness | 0.72 / 0.93 | 0.60 / 0.91 | 0.64 / 0.93 |
| Influence that crosses token positions | 0.50 | 0.44 | 0.39 |
| … recurrent-only / attention-only / mixed | 0.39 / 0.07 / 0.05 | 0.34 / 0.06 / 0.03 | — / 0.39 / — |
| Agreement with real-model ablations (Spearman) | 0.32 | 0.28 | 0.21 |

42 prompts and 8,400 single-feature ablations per model; all three use transcoders trained with the same recipe. Full tables, confidence intervals, the validation checks and the transcoder metrics are in [docs/RESULTS.md](docs/RESULTS.md).

## Repository layout

```
src/statetrace/   the engine: frozen layers, attribution, graph export, transcoders, viewer
training/         transcoder training
experiments/      every experiment in the paper
results/          all numbers behind the paper (JSON / CSV)
figures/          figure script and rendered figures
paper/            LaTeX source and PDF; every number is generated from results/
docs/             detailed results and reproduction commands
tests/            exactness, linearity, agreement with circuit-tracer
```

## Limitations

- **One architecture family.** Qwen3.5 at two sizes. Other recurrent layers (Mamba-2, Kimi Delta Attention) need their own linearisation.
- **Template prompts.** 42 short and 42 long hand-built prompts for the graphs, and 660 generated from three templates for the causal test.
- **Graphs show influence, not necessity.** As finding 4 shows, a route can carry a large share of influence and still be dispensable.
- **Per-layer transcoders.** The 2B dictionaries are the same size as the 0.8B ones and reconstruct less well.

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

## Acknowledgements and license

- The method follows Ameisen et al., *Circuit Tracing: Revealing Computational Graphs in Language Models* (2025).
- The graph format, pruning and viewer are adapted from [circuit-tracer](https://github.com/safety-research/circuit-tracer) (MIT; see `src/statetrace/frontend/LICENSE-circuit-tracer`).
- Gated DeltaNet: Yang, Kautz and Hatamizadeh, *Gated Delta Networks: Improving Mamba2 with Delta Rule* (ICLR 2025).
- Models: Qwen3.5 and Qwen3 by the Qwen team.

Apache License 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Third-party parts keep their own MIT licenses. To cite, use the entry above or [CITATION.cff](CITATION.cff).
