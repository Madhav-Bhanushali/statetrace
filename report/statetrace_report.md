# Circuit Tracing Through Recurrent State: Exact Attribution Graphs for Hybrid Linear-Attention Language Models

*Draft, 2026-11-16. Author: Madhav Bhanushali. All numbers come from `results/` in the statetrace repository; `scripts/check_readme_numbers.py` checks the README copies of them.*

## Abstract

Attribution graphs trace a language model's computation on a prompt through sparse transcoder features. They have so far been limited to pure-attention transformers. Many recent open models are hybrids that interleave a few softmax-attention layers with recurrent linear-attention layers such as Gated DeltaNet (GDN).

We show that freezing a GDN layer's queries, keys, write strengths and decays — the exact counterpart of freezing softmax attention patterns — turns the layer into a fixed lower-triangular *effective attention* matrix. This matrix has a closed form, `A = [(QKᵀ)∘Γ](I + tril₋₁(diag(β)KKᵀ∘Γ))⁻¹diag(β)`. As a result, the standard attribution-graph construction applies to hybrids without approximation.

We implement this in statetrace and validate it:
- it matches circuit-tracer edge for edge on Qwen3-0.6B (8 prompts, 34.4M edges, relative L2 error ≤ 3.1e-6);
- graph completeness holds to 9.1e-7 on 42 Qwen3.5-0.8B prompts.

We train 16k-feature per-layer transcoders for all 24 Qwen3.5-0.8B layers. With all of them spliced in, CE rises from 2.855 to 3.464, and mean FVU is 0.230.

Comparing Qwen3.5 against Qwen3-0.6B on the same prompts, we find:
1. In the hybrid, more of the influence on the answer crosses token positions (0.52 vs 0.43), and most of it travels on GDN-only paths (0.40 vs 0.07 attention-only). Per layer, the two mixer types are close (0.023 vs 0.017).
2. Induction is implemented by attention heads, whereas influence from four or more tokens back runs mostly on GDN-only paths (0.19 vs 0.05 on induction and two-hop prompts). Part of this mass is sink-like.
3. On real-model ablations, the hybrid's graphs are at least as faithful as the pure-attention baseline's: pooled Spearman 0.36 vs 0.16. The difference is concentrated in late layers and partly reflects which layers the top features come from.

The comparison is confounded by different transcoders for the two models, which we discuss.

## 1. Introduction

Attribution graphs (Ameisen et al., 2025; Lindsey et al., 2025) build a *replacement model* in which:
- the MLPs are replaced by sparse transcoders (Dunefsky et al., 2024);
- the remaining nonlinearities (attention patterns, normalisation scales) are frozen at their values on the prompt;
- the reconstruction error is kept as constant error nodes.

The replacement model is linear in the residual stream. Its direct effects between features, token embeddings, error nodes and logits therefore form an exact, additive graph. The open implementation, circuit-tracer, supports pure-attention transformers.

Hybrid architectures are now common among open models. Examples include Qwen3-Next and Qwen3.5 (Gated DeltaNet interleaved with gated attention, roughly 3:1; Qwen Team, 2025, 2026), Kimi Linear (Kimi Delta Attention, a channel-wise-gated refinement of Gated DeltaNet, interleaved 3:1 with MLA; Kimi Team, 2025), Nemotron-H (Mamba-2 layers with a few self-attention layers; NVIDIA, 2025) and Falcon-H1 (attention and Mamba-2 heads in parallel within each block; Falcon-LLM Team, 2025). Their recurrent layers have no attention pattern to freeze, and to our knowledge no attribution-graph tooling exists for them. Two questions follow:
- Can the method be extended exactly, rather than by gradient approximation?
- Do hybrids route information differently from pure-attention models?

Our contributions:
1. **An exact linearisation of Gated DeltaNet.** It yields a per-head effective attention matrix with a closed form (§2), and it is the precise analogue of freezing softmax patterns.
2. **A standalone engine.** It runs on transformers 5, reproduces circuit-tracer on Qwen3-0.6B, and exports circuit-tracer's graph format, so its viewer works unchanged (§3).
3. **Transcoders for Qwen3.5-0.8B,** covering all 24 layers (§4).
4. **An exact path decomposition.** It splits cross-position influence into GDN-only, attention-only and mixed paths. We use it, together with ablation-based faithfulness, to compare a hybrid with a pure-attention model (§5).

## 2. Method

### 2.1 Gated DeltaNet

A GDN head (Yang, Kautz & Hatamizadeh, 2025) maintains a state `S_t ∈ R^{d_v×d_k}`:

```
S_t = α_t S_{t-1} (I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ,      o_t = S_t q_t
```

- `q_t`, `k_t` are L2-normalised.
- `β_t ∈ (0,1)` is the write strength.
- `α_t = exp(g_t) ∈ (0,1)` is the decay.

In Qwen3.5:
- q, k and v pass through a short causal depthwise convolution followed by SiLU;
- the head output passes through an RMSNorm gated by `SiLU(z_t)`;
- an output projection follows.

### 2.2 Unrolling to an effective attention matrix

Write `D_r = α_r (I − β_r k_r k_rᵀ)`. Unrolling the recurrence gives

```
o_t = Σ_{s≤t} β_s v_s k_sᵀ (Π_{r=s+1..t} D_r) q_t  =  Σ_{s≤t} A_{t,s} v_s,
A_{t,s} = β_s k_sᵀ [Π_{r=s+1..t} α_r (I − β_r k_r k_rᵀ)] q_t.
```

`A` depends only on `q, k, β, α`. Freezing these four quantities therefore makes the head an exact linear map `v ↦ A v`.

Freezing a softmax pattern `P = softmax(QKᵀ/√d)` makes an attention head the linear map `v ↦ P v`. The GDN analogue is to freeze everything that does not flow through the values. In both cases, freezing the same quantities that are frozen in standard circuit tracing yields the same kind of object: a fixed, causal, per-head mixing matrix.

**Closed form.** Rewrite the delta rule as `S_t = α_t S_{t-1} + u_t k_tᵀ`, where `u_t = β_t (v_t − α_t S_{t-1} k_t)`. Then:
- `S_t = Σ_{s≤t} Γ_{t,s} u_s k_sᵀ`, with `Γ_{t,s} = Π_{r=s+1..t} α_r` and `Γ_{t,t} = 1`.
- Substituting into the definition of `u_t` gives `u_t + β_t Σ_{s<t} Γ_{t,s} (k_tᵀ k_s) u_s = β_t v_t`.
- In matrix form, `(I + L) U = diag(β) V` with `L = tril₋₁(diag(β) (KKᵀ ∘ Γ))`.
- Then `o_t = Σ_s Γ_{t,s} (k_sᵀ q_t) u_s`.

Hence

```
O = [(QKᵀ) ∘ Γ] (I + L)⁻¹ diag(β) V,        A = [(QKᵀ) ∘ Γ] (I + L)⁻¹ diag(β).
```

`I + L` is unit lower-triangular, so `A` costs one triangular solve per head. We compute it in fp64 from fp32 inputs. On a single prompt, `A` is an O(T²)-per-head object, the same size as an attention pattern.

### 2.3 The rest of the frozen model

- **Value path.** It stays linear: the input projection rows for v, then the causal depthwise convolution (linear), then SiLU. The SiLU is written as `c · σ(c)` with `σ(c)` detached at the clean value.
- **GDN output.** The `SiLU(z)` gate and the gated RMSNorm's `1/rms` are frozen.
- **Attention layers.** The softmax pattern (with q/k norms, partial RoPE and GQA) and the sigmoid output gate are frozen.
- **RMSNorms.** All are frozen at their scale, including Qwen3.5's `(1 + w)` form.
- **MLPs.** They are replaced by transcoders: MLP outputs are constants written at the MLP-output points, and gradients stop at the MLPs, as in circuit-tracer.

The resulting map is exactly linear: from the token embeddings and MLP-output writes to every MLP input and to the final normed residual. An edge's weight is the gradient of its target's pre-activation with respect to its source, times the source activation. Error nodes, demeaned logits, node ordering, pruning thresholds (0.8 for nodes, 0.98 for edges), replacement and completeness scores all follow circuit-tracer.

### 2.4 Exact path decomposition

For a cross-position edge, every path from source to target must cross positions in at least one mixer. Let `A_full` be the adjacency matrix. We recompute it twice:
- `A_gdn`, with every attention layer restricted to the diagonal of its pattern;
- `A_attn`, with every GDN layer restricted to the diagonal of its effective attention matrix.

`A_gdn` contains exactly the paths that cross positions only in GDN layers, and `A_attn` those that cross only in attention layers. Same-position edges must be identical in all three backends; this holds to 4.8e-7 relative. Define `A_mixed = A_full − A_gdn − A_attn`. Each cross-position edge's influence is then split in proportion to `|A_gdn|`, `|A_attn|` and `|A_mixed|`.

We also report a per-layer allocation of cross-position mass, weighted by the norm of each mixer's write from each source position. This allocation is exact for paths that cross a single mixer and heuristic otherwise.

Edge influence is circuit-tracer's: row-normalised `|A|`, propagated from the logits weighted by their probabilities.

## 3. Validation

All validation numbers are in `results/validation/test_report.json` and `results/qwen35/summary.json`. The suite has 107 tests, and all pass.

| Property | Result |
|---|---|
| Frozen Qwen3.5 forward vs the HF forward (final logits, fp32) | 4.8e-7 relative |
| Frozen GDN Jacobian at x equals the Jacobian at x₀ (linearity) | < 1e-12 relative (asserted) |
| Closed-form `A` vs the step-by-step recurrence | < 1e-6 relative (asserted) |
| Agreement with circuit-tracer on Qwen3-0.6B (8 prompts, same transcoders, 34.4M edges) | min Pearson > 0.99999999999, max relative L2 error 3.1e-6 |
| Completeness on 42 Qwen3.5 graphs, logit rows / feature rows | ≤ 9.1e-7 / ≤ 4.5e-5 |
| ε-intervention on a feature vs the graph's total effect (Qwen3.5, 20 features) | max relative error 1.8e-6 |
| Determinism | bitwise-identical graphs across runs |

FLA's Triton GDN kernel is accurate to only about 1e-3 in fp32. We therefore assert exactness against HF's pure-torch reference implementation, not the kernel.

## 4. Transcoders

We trained per-layer transcoders (MLP input → MLP output) for all 24 layers jointly on the same activations:
- 16,384 features per layer;
- BatchTopK with k = 48 during training (Bussmann et al., 2024), plus an AuxK dead-feature loss (Gao et al., 2024);
- converted to per-feature JumpReLU thresholds at export (Rajamanoharan et al., 2024);
- 399.6M FineWeb-Edu tokens, 1024-token contexts;
- Adam at lr 2e-4, with linear decay over the last 20% of steps;
- 3.5 h on one H200, peak 25.4 GB.

On 32,736 held-out tokens:

| Metric | Value |
|---|---|
| CE, original model | 2.855 |
| CE, all 24 layers spliced in | 3.464 |
| CE, one layer spliced in | +0.008 to +0.022 nats (layers 0–22); +0.071 (layer 23) |
| FVU | 0.230 mean (0.070 at layer 23 to 0.355 at layer 9) |
| L0 | ≈ 48 |
| Dead features | 0 |

The Qwen3-0.6B baseline uses the public `mwhanna/qwen3-0.6b-transcoders-lowl0` (ReLU). We did not train comparable transcoders for Qwen3 (§7).

## 5. Experiments

**Prompts.** 42 prompts in 8 categories, all of which Qwen3.5-0.8B answers correctly without a prefix: factual (6), two-hop (4), induction (3), translation (6), antonym (9), completion (4), agreement (2), arithmetic (8).

The engine prepends `<|im_end|>`, following circuit-tracer. With that prefix:
- 7 Qwen3.5 prompts no longer have the expected token at top-1, and it is traced as a forced logit;
- Qwen3 ranks the expected answer first on 28 of 42 prompts;
- on 6 prompts with multi-token Qwen3 answers we trace the first sub-token.

**Graphs.** All active features are kept (mean 9.2k per graph for Qwen3.5). Means per graph for Qwen3.5: 29 s and peak 14.4 GB, including path decomposition. Qwen3 attribution takes 3.9 s (median) per prompt.

**Faithfulness.** On 14 shared prompts, we ablate each of the 50 most influential features in turn (700 ablations per model). We compare the measured change in the demeaned answer logit with the graph's predicted total effect, `a·(I + N + N² + …)` with `N = A/act`. We do this in the real model and in the frozen replacement model. Layers are banded early / mid / late by relative depth.

## 6. Results

### 6.1 Graph quality

| Mean over 42 prompts | Qwen3.5 | Qwen3 |
|---|---|---|
| Replacement score | 0.72 | 0.37 |
| Completeness score | 0.93 | 0.83 |
| Influence through error nodes | 0.09 | 0.23 |

These differences mostly reflect the transcoders (§7), not the architectures.

### 6.2 Where information crosses positions

| Share of total edge influence | Qwen3.5 | Qwen3 |
|---|---|---|
| Same-position | 0.48 | 0.57 |
| Cross-position | 0.52 | 0.43 |
| … GDN-only / attention-only / mixed | 0.40 / 0.07 / 0.05 | — / 0.43 / — |
| Allocated per layer, GDN / attention | 0.023 / 0.017 | — |
| Feature influence per layer, GDN / attention | 0.029 / 0.025 | — |

Cross-position influence is higher in the hybrid in every category: two-hop 0.59 vs 0.44, factual 0.53 vs 0.39, translation 0.56 vs 0.44, induction 0.56 vs 0.54. Most of it runs on GDN-only paths.

Normalised per layer, however, a GDN layer carries only about 1.3× the cross-position mass of an attention layer. So the large totals are mainly a consequence of the 18:6 layer ratio, not of GDN layers being individually more important.

Feature influence by layer is highest in the first three GDN layers (0.12, 0.08 and 0.07 for layers 0–2), with a secondary peak at the last attention layer, layer 23 (0.035).

### 6.3 Copying and long-range retrieval

**Induction.** The heads with the highest induction scores are all attention heads: L11 H1 0.95, L15 H7 0.92, then L19 H6 and L23 H3. On two of the three induction prompts, the edge from the copied token to the answer is mostly attention-only: " ulo" 1.73 attention vs 0.66 GDN; " Mango" 1.26 vs 0.78. On the third, with distance 3, GDN-only is larger (1.81 vs 1.59).

**Distance profile.** Over all prompts, the cross-position influence profiles by distance are similar for the two models. Over the 7 induction and two-hop prompts, influence from 4 or more tokens back is 0.19 on GDN-only paths, 0.05 attention-only and 0.06 mixed.

**Eiffel → France.** The prompt is *"Fact: the Eiffel Tower is in Paris. Fact: Paris is in France. The Eiffel Tower is in the country of"*. The strongest long-range edge runs from " Eiff" (22 tokens back) to the answer. Its weight is 1.09, of which 0.75 is GDN-only, 0.09 attention-only and 0.25 mixed.

At head level, we decompose each mixer's write to the answer position by source position (`experiments/gdn_head_contrib.py`, exact under the frozen linear map). The largest single write from " Eiff" is attention L19 H1 (0.36), then GDN L20 H4 (0.28) and GDN L17 H12 (0.14). The GDN contribution is spread over many heads. L20 H4's effective attention keeps a persistent " Eiff" column across the rest of the context (Figure d).

**Sink caveat.** Many GDN heads put large effective weight on positions 0–1: the prepended token and the first content token. In 2 of the 4 two-hop prompts, at least 84% of the influence in the ten strongest cross-position edges starts at those positions. We therefore recomputed the exact path split with every edge sourced at positions 0–1 removed (`experiments/sink_paths.py`; `results/qwen35_sinks/`). On two-hop prompts the far (≥ 4 tokens) GDN-only mass is barely affected: 0.236 → 0.225, against 0.034 → 0.038 for attention-only, or 0.0125 vs 0.0063 per layer, and GDN leads on all 4 prompts. Only 21% of far GDN-only mass on these prompts starts at a sink: the top edges are sink-heavy, but the long tail of content-sourced edges carries most of the mass. On induction prompts attention leads per layer once sinks are removed (0.0128 vs 0.0059). Across all 42 prompts sinks matter more (56% of far GDN-only mass vs 44% for attention), and without them the two mixer types carry about equal far mass per layer (0.0047 vs 0.0040).

### 6.4 Faithfulness

| Spearman, predicted vs measured total effect | early | mid | late | pooled |
|---|---|---|---|---|
| Qwen3.5, real | 0.11 | 0.20 | 0.58 | 0.36 |
| Qwen3, real | 0.13 | 0.24 | 0.39 | 0.16 |
| Qwen3.5, frozen | 0.74 | 0.80 | 0.96 | 0.81 |
| Qwen3, frozen | 0.82 | 0.94 | 0.96 | 0.85 |
| Band sizes, Qwen3.5 / Qwen3 | 321 / 485 | 89 / 137 | 290 / 78 | 700 / 700 |

- **Frozen model.** Predictions agree well with ablations in both models. Agreement is not perfect: ablations are full, not infinitesimal, and some push other features across their thresholds.
- **Real model.** Early-layer effects are over-predicted by a median of 11.5× (Qwen3.5) and 21.6× (Qwen3), against 2.1× and 3.0× for late layers. This is consistent with the real model compensating for removed early features, as reported for circuit-tracer.
- **The pooled gap.** Qwen3.5's real-model advantage (0.36 vs 0.16) comes from the late band (0.58 vs 0.39). Early and mid bands are indistinguishable. Band composition explains part of it: 41% of Qwen3.5's ablated features are late-layer, against 11% for Qwen3. A weighted mean of within-band values at a common band mix gives 0.18 vs 0.18 (Qwen3's mix) or 0.32 vs 0.25 (Qwen3.5's).
- **By layer type within Qwen3.5.** Features in attention layers are somewhat more faithful than features in GDN layers: 0.43 vs 0.33 real, 0.88 vs 0.78 frozen.

## 7. Limitations

- **Transcoder confound.** The two models use different transcoders, differing in training data, width, sparsity and activation function. Replacement score, error mass and faithfulness differences cannot be attributed to the architecture without training matched transcoders for Qwen3. Doing so is the most important next experiment.
- **Unequal layer counts.** Totals are dominated by the 18:6 ratio, so we report per-layer numbers alongside them.
- **Per-layer allocation is heuristic** for paths that cross several mixers. The three-way split in §2.4 is exact.
- **Scale.** One hybrid model at 0.8B parameters; prompts of at most 27 tokens; 50 ablations per prompt on 14 prompts. Long contexts, where a recurrent state should matter most, are untested.
- **Per-layer transcoders only.** Cross-layer transcoders would likely lower error mass. Features are not yet auto-interpreted.

## 8. Related work

- **Attribution graphs and transcoders.** Ameisen et al. (2025) and Lindsey et al. (2025) introduce attribution graphs with cross-layer transcoders. Dunefsky, Chlenski & Nanda (2024) introduce transcoders for circuit analysis. circuit-tracer (Hanna, Piotrowski, Lindsey & Ameisen, 2025) provides the open implementation and the viewer we reuse.
- **Sparse dictionaries.**
  - Sparse autoencoders: Bricken et al. (2023); Cunningham et al. (2024).
  - TopK and AuxK: Gao et al. (2024).
  - BatchTopK: Bussmann et al. (2024).
  - JumpReLU: Rajamanoharan et al. (2024).
- **Linear attention and the delta rule.**
  - Katharopoulos et al. (2020).
  - Fast-weight view: Schlag, Irie & Schmidhuber (2021).
  - Parallel DeltaNet: Yang et al. (2024).
  - Gated DeltaNet: Yang, Kautz & Hatamizadeh (2025).

  Our closed form is the per-sequence (single-chunk) form of the WY/UT representation those papers use for chunkwise training.
- **Implicit attention in recurrent models.** Ali, Zimerman & Wolf (2025, *The Hidden Attention of Mamba Models*) and Zimerman, Ali & Wolf (2025), who extend the view to gated linear RNNs such as RWKV and Griffin, express Mamba-style layers as data-dependent attention matrices for attribution and visualisation. They do not build feature-level attribution graphs or check exactness against a linearised model.
- **Interpretability of recurrent and hybrid LMs.** Paulo, Marshall & Belrose (2024) transfer transformer interpretability methods to RNNs. Sen Sharma, Atkinson & Bau (2024) locate factual associations in Mamba.
- **Mechanisms.** Induction heads: Olsson et al. (2022). Attention sinks: Xiao et al. (2024).

## References

- Ali, A., Zimerman, I., & Wolf, L. (2025). The Hidden Attention of Mamba Models. ACL 2025 (Long Papers), 1516–1534. arXiv:2403.01590.
- Ameisen, E., Lindsey, J., et al. (2025). Circuit Tracing: Revealing Computational Graphs in Language Models. Transformer Circuits Thread.
- Bricken, T., et al. (2023). Towards Monosemanticity: Decomposing Language Models With Dictionary Learning. Transformer Circuits Thread.
- Bussmann, B., Leask, P., & Nanda, N. (2024). BatchTopK Sparse Autoencoders. arXiv:2412.06410.
- Cunningham, H., Ewart, A., Riggs, L., Huben, R., & Sharkey, L. (2024). Sparse Autoencoders Find Highly Interpretable Features in Language Models. ICLR.
- Dunefsky, J., Chlenski, P., & Nanda, N. (2024). Transcoders Find Interpretable LLM Feature Circuits. NeurIPS.
- Falcon-LLM Team (2025). Falcon-H1: A Family of Hybrid-Head Language Models Redefining Efficiency and Performance. arXiv:2507.22448.
- Gao, L., et al. (2024). Scaling and Evaluating Sparse Autoencoders. arXiv:2406.04093.
- Hanna, M., Piotrowski, M., Lindsey, J., & Ameisen, E. (2025). Circuit-Tracer: A New Library for Finding Feature Circuits. BlackboxNLP 2025, 239–249.
- Katharopoulos, A., Vyas, A., Pappas, N., & Fleuret, F. (2020). Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention. ICML.
- Kimi Team (2025). Kimi Linear: An Expressive, Efficient Attention Architecture. arXiv:2510.26692.
- Lindsey, J., et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread.
- NVIDIA (2025). Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models. arXiv:2504.03624.
- Olsson, C., et al. (2022). In-context Learning and Induction Heads. Transformer Circuits Thread.
- Paulo, G., Marshall, T., & Belrose, N. (2024). Does Transformer Interpretability Transfer to RNNs? arXiv:2404.05971.
- Qwen Team (2025). Qwen3 Technical Report. arXiv:2505.09388.
- Qwen Team (2025). Qwen3-Next. Qwen blog, September 2025.
- Qwen Team (2026). Qwen3.5: Towards Native Multimodal Agents. Qwen / Alibaba Cloud blog, February 2026. No technical report has been published; architecture details follow the model cards.
- Rajamanoharan, S., et al. (2024). Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders. arXiv:2407.14435.
- Schlag, I., Irie, K., & Schmidhuber, J. (2021). Linear Transformers Are Secretly Fast Weight Programmers. ICML.
- Sen Sharma, A., Atkinson, D., & Bau, D. (2024). Locating and Editing Factual Associations in Mamba. COLM.
- Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). Efficient Streaming Language Models with Attention Sinks. ICLR.
- Yang, S., Wang, B., Zhang, Y., Shen, Y., & Kim, Y. (2024). Parallelizing Linear Transformers with the Delta Rule over Sequence Length. NeurIPS.
- Yang, S., Kautz, J., & Hatamizadeh, A. (2025). Gated Delta Networks: Improving Mamba2 with Delta Rule. ICLR.
- Zimerman, I., Ali, A., & Wolf, L. (2025). Explaining Modern Gated-Linear RNNs via a Unified Implicit Attention Formulation. ICLR 2025. arXiv:2405.16504.
