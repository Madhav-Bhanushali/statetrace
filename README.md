# statetrace

statetrace computes exact attribution graphs (circuit tracing) for hybrid linear-attention language models, starting with Qwen3.5 (18 Gated DeltaNet + 6 softmax-attention layers). Existing circuit-tracing tools support only pure-attention transformers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig_d_effective_attention_dark.png">
  <img alt="Effective attention matrices of frozen Gated DeltaNet heads next to softmax attention heads" src="figures/fig_d_effective_attention_light.png">
</picture>

*Frozen Gated DeltaNet (GDN) heads shown as attention matrices, next to softmax heads (|A|, row-normalised, sqrt colour scale).*
- **Top row:** on *"…Eiffel Tower is in Paris. … Paris is in France. The Eiffel Tower is in the country of"*, the GDN head (L20 H4) and attention head (L19 H1) that write the most from " Eiff" (outlined, 22 tokens back) to the answer position. L20 H4 keeps a persistent " Eiff" column.
- **Bottom row:** on an induction prompt, a GDN head dominated by a sink on the first content token, and the attention induction head L11 H1.

| Result | Qwen3.5-0.8B (hybrid) | Qwen3-0.6B (pure attention) |
|---|---|---|
| Exactness: max completeness error of the answer logit, 42 graphs | 9.1e-7 | 7.5e-7 |
| Faithfulness to real-model ablations, pooled Spearman (700 ablations) | 0.36 | 0.16 |
| Influence that moves between token positions | 0.52 | 0.43 |
| … carried by GDN-only / attention-only paths | 0.40 / 0.07 | — / 0.43 |

## Key idea

A GDN head updates a matrix state `S_t = α_t S_{t-1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ` and reads it out with `o_t = S_t q_t`. Unrolling gives `o_t = Σ_{s≤t} A_{t,s} v_s` with

```
A_{t,s} = β_s k_sᵀ [ Π_{r=s+1..t} α_r (I − β_r k_r k_rᵀ) ] q_t
A       = [(QKᵀ) ∘ Γ] · (I + tril₋₁(diag(β) KKᵀ ∘ Γ))⁻¹ · diag(β),     Γ_{t,s} = Π_{r=s+1..t} α_r
```

q, k, β and α are the GDN counterparts of the query–key products that set a softmax attention pattern. Freezing them at their values on the prompt is therefore the exact counterpart of circuit tracing's frozen attention patterns: the head becomes the fixed linear map `o = A v`.

With norms and gates frozen the same way, the whole model is linear in the residual stream. Every edge in the graph is then an exact direct effect, as in [Ameisen et al. (2025)](https://transformer-circuits.pub/2025/attribution-graphs/methods.html). The derivation and the closed form are in [report/statetrace_report.md](report/statetrace_report.md).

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
graph = attribute("Fact: the capital of the country where the Colosseum stands is", rm, max_feature_nodes=8192)
print(compute_graph_scores(graph))                  # (replacement, completeness)
create_graph_files(graph, "colosseum", "graphs", tokenizer=rm.tokenizer)
serve("graphs")                                     # circuit-tracer viewer on http://127.0.0.1:8032
```

Output of `examples/quickstart.py` on one H200, using the local checkpoint:

```
peak VRAM (attribution): 3.8 GB
prompt       : 'Fact: the capital of the country where the Colosseum stands is'
top logits   : [(' Rome', 0.466), ('<|im_end|>', 0.186), (' the', 0.085)]
feature nodes: 8192
replacement  : 0.754   completeness: 0.937
viewer files : graphs/quickstart.json  ({'n_nodes': 2619, 'n_links': 968266})
peak VRAM (total):  5.9 GB
```

The transcoder repo is private until the first release; until then, pass the local checkpoint path instead of the repo id. Keeping all ~16k active features (`max_feature_nodes=None`) takes 14.4 GB on this prompt. The engine also runs Qwen3 with circuit-tracer-format transcoders, for example `mwhanna/qwen3-0.6b-transcoders-lowl0`.

## Results

We traced 42 prompts in 8 categories (factual, two-hop, induction, translation, antonym, completion, agreement, arithmetic) on both models. Every graph keeps all active features.

Each cross-position edge is split exactly by re-running the frozen backward pass three times:
- **GDN-only:** attention layers restricted to the diagonal (self-position only);
- **attention-only:** GDN layers restricted to the diagonal;
- **mixed:** the remainder.

All numbers are means over prompts and come from [results/](results).

**Confound: the transcoders differ between the two models.** Qwen3.5 uses ours (16k features, JumpReLU, 400M tokens). Qwen3 uses the public `mwhanna/qwen3-0.6b-transcoders-lowl0`. The gaps in replacement score (0.72 vs 0.37), completeness score (0.93 vs 0.83) and error-node influence (0.09 vs 0.23) are therefore mostly a statement about transcoder quality, not about architecture.

**1. Most cross-token influence in Qwen3.5 flows through GDN layers, but per layer the two mixer types are close.**
- GDN-only paths carry 0.40 of all edge influence and attention-only paths 0.07, with 0.05 mixed.
- Qwen3.5 has 18 GDN layers and 6 attention layers. Per layer, the allocated cross-position mass is 0.023 for a GDN layer and 0.017 for an attention layer. Feature influence per layer is 0.029 vs 0.025.
- The ordering holds in every prompt category ([fig a](figures/fig_a_paths_by_category_light.png)).
- Assigning a mixed path to individual layers is a heuristic (proportional to mixer write norms). The three-way split is exact.

**2. Copying runs through attention heads; long-range two-hop recall runs through the recurrent state.**
- The strongest induction heads are all attention heads (L11 H1 induction score 0.95, L15 H7 0.92). Per layer, attention also carries more far (≥ 4 tokens) influence on induction prompts: 0.0128 vs 0.0059 per GDN layer, with sink edges excluded.
- On two-hop prompts, influence from 4 or more tokens back is 0.236 GDN-only against 0.034 attention-only ([fig b](figures/fig_b_distance_light.png)). With every edge sourced at positions 0–1 removed, it is 0.225 vs 0.038, or 0.0125 vs 0.0063 per layer. GDN leads on all 4 two-hop prompts ([results/qwen35_sinks](results/qwen35_sinks/FINDINGS.md)).
- In the Eiffel prompt, the strongest edge reaches 22 tokens back from " Eiff" to the answer. Its weight is 0.75 GDN-only out of 1.09.
  - At head level, the largest single direct write along that edge is attention L19 H1 (0.36), then GDN L20 H4 (0.28) ([experiments/gdn_head_contrib.py](experiments/gdn_head_contrib.py)). The GDN share is spread over many heads.
- **Sinks:** many GDN heads put large weight on positions 0–1, and in 2 of the 4 two-hop prompts at least 84% of the influence in the 10 strongest cross-position edges starts there. But the long tail of content-sourced edges carries most of the far GDN mass: on two-hop prompts only 21% of it starts at a sink. Across all 42 prompts sinks matter more (56% of far GDN-only mass vs 44% for attention), and without them the per-layer far mass of the two mixer types is about equal (0.0047 vs 0.0040).

**3. Faithfulness: the hybrid's graphs are as faithful as the pure-attention ones, and better only in late layers.**

We ablated the 50 most influential features in each of 14 shared prompts and compared the measured change in the answer logit with the graph's predicted total effect. Layers are banded by relative depth.

| Spearman (predicted, measured) | early | mid | late | pooled |
|---|---|---|---|---|
| Qwen3.5, real model | 0.11 | 0.20 | 0.58 | 0.36 |
| Qwen3, real model | 0.13 | 0.24 | 0.39 | 0.16 |
| Qwen3.5, frozen model | 0.74 | 0.80 | 0.96 | 0.81 |
| Qwen3, frozen model | 0.82 | 0.94 | 0.96 | 0.85 |

- Early and mid layers are indistinguishable between the two models.
- Part of the pooled gap is composition: 41% of Qwen3.5's top-50 ablated features are late-layer, against 11% for Qwen3. Re-weighted to a common band mix, the pooled values are 0.18 vs 0.18 (Qwen3's mix) or 0.32 vs 0.25 (Qwen3.5's).
- Agreement with the frozen model is high for both, so the remaining gap is the real model compensating for the ablation, not an engine error.
- Early-layer effects are over-predicted by a median of 11.5× (Qwen3.5) and 21.6× (Qwen3) ([fig c](figures/fig_c_faithfulness_light.png); per-layer feature mass in [fig e](figures/fig_e_layers_light.png)).

## Validation

| Check | Result | Source |
|---|---|---|
| Frozen Qwen3.5 forward vs HF forward (final logits) | 4.8e-7 relative | `results/validation/test_report.json` |
| Frozen GDN is linear: Jacobian at x equals Jacobian at x₀ | < 1e-12 relative (asserted) | `tests/test_frozen.py` |
| Same graphs as circuit-tracer on Qwen3-0.6B, 8 prompts, 34.4M edges | min Pearson 0.99999999999, max rel. L2 3.1e-6 | `test_report.json` |
| Completeness, 42 Qwen3.5 graphs (logit / feature rows) | ≤ 9.1e-7 / ≤ 4.5e-5 | `results/qwen35/summary.json` |
| ε-intervention vs predicted total effect (Qwen3.5, 20 features) | max rel. error 1.8e-6 | `test_report.json` |
| Test suite | 107 passed | `pytest tests` |

## Transcoders

24 per-layer transcoders for Qwen3.5-0.8B: 16,384 features each, trained with BatchTopK (k = 48) and exported with JumpReLU thresholds, 400M FineWeb-Edu tokens. The model card is [MODEL_CARD.md](MODEL_CARD.md).

| CE original | CE all 24 spliced | worst single splice | FVU mean | L0 | dead |
|---|---|---|---|---|---|
| 2.855 | 3.464 | 2.926 (layer 23) | 0.230 | 48 | 0.0 |

## Reproduce

Runtimes and peak VRAM below were measured on one H200.

| Step | Command | Time | Peak VRAM |
|---|---|---|---|
| Train transcoders | `python training/train_transcoders.py --run qwen35_plt16k_k48 --total-tokens 4e8` | 3.5 h | 25.4 GB |
| Qwen3.5 case studies (graphs, path split, faithfulness) | `python experiments/run_case_studies.py runs/transcoders/qwen35_plt16k_k48/ckpt_000399M --out runs/qwen35` | 29 s / prompt | 14.4 GB |
| Qwen3 baseline | `python experiments/run_case_studies_qwen3.py --out runs/qwen3/graphs` | 3.9 s / prompt (attribution) | 6.1 GB |
| Aggregate | `python experiments/qwen35_aggregate.py && python experiments/summarize_qwen3.py` | < 1 min | CPU |
| Head contributions (Eiffel) | `python experiments/gdn_head_contrib.py --prompt-index 29 --source 4` | < 1 min | 2.9 GB |
| Figures | `python figures/make_figures.py` | seconds | CPU |
| README number check | `python scripts/check_readme_numbers.py` | seconds | CPU |

## Repository layout

```
src/statetrace/   frozen.py (exact frozen GDN / attention / norms), replacement.py, attribution.py,
                  graph.py (pruning, scores, circuit-tracer JSON export), transcoders.py, frontend/
training/         transcoder training and checkpoint checks
experiments/      case studies, path split, faithfulness, aggregation
results/          all numbers behind this README (JSON / CSV)
figures/          make_figures.py and rendered figures (light and dark)
report/           technical report draft
tests/            107 tests (exactness, linearity, circuit-tracer agreement, faithfulness)
```

## Limitations

- **One hybrid model.** 0.8B parameters, prompts of at most 27 tokens. Long contexts, where a recurrent state matters most, are untested.
- **Prepended `<|im_end|>`.** We follow circuit-tracer and prepend `<|im_end|>`. This changes some answers:
  - Qwen3 ranks the expected answer's first token first on 28 of 42 prompts, and gets the full answer right on 26 (two multi-token answers diverge after the first token);
  - on 7 Qwen3.5 prompts the expected token was forced as the traced logit;
  - Qwen3 traces the first sub-token of 6 multi-token answers.
- **Small ablation sample.** 50 ablations per prompt on 14 prompts, so per-layer faithfulness is noisy.
- **Per-layer transcoders, not CLTs.** Features are not yet labelled.
- **Unmatched baseline.** A fair architecture comparison needs Qwen3 transcoders trained with our recipe; see the confound note under Results.

## Citation

```bibtex
@misc{statetrace2026,
  author = {Madhav Bhanushali},
  title  = {statetrace: Exact Circuit Tracing for Hybrid Linear-Attention Language Models},
  year   = {2026},
  url    = {https://github.com/Madhav-Bhanushali/statetrace}
}
```

## Acknowledgements

- The method follows Ameisen et al., *Circuit Tracing: Revealing Computational Graphs in Language Models* (2025).
- The graph format, pruning and viewer are adapted from [circuit-tracer](https://github.com/safety-research/circuit-tracer) (MIT; see `src/statetrace/frontend/LICENSE-circuit-tracer`).
- Gated DeltaNet: Yang, Kautz and Hatamizadeh, *Gated Delta Networks: Improving Mamba2 with Delta Rule* (ICLR 2025).
- Models: Qwen3.5 and Qwen3 by the Qwen team. Qwen3 transcoders: `mwhanna/qwen3-0.6b-transcoders-lowl0`.

**License:** all rights reserved. You may read the code and cite this work, but any other use (running, copying, modifying, redistributing, or using the transcoders) needs prior written permission; open an issue to ask. Third-party parts keep their own MIT licenses; see [LICENSE](LICENSE).
