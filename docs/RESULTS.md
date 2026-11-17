# Results in detail

The short version is in the [README](../README.md); the full account is the [paper](../paper/main.pdf). Every number here comes from [results/](../results).

## Setup


- Prompts: 42 short prompts (6–27 tokens) in 8 categories that Qwen3.5-0.8B answers correctly: factual, two-hop, induction, translation, antonym, completion, agreement and arithmetic. Every graph keeps all active features.
- Baseline: Qwen3-0.6B traced with transcoders we trained on the identical recipe ("matched"), and with the public `mwhanna/qwen3-0.6b-transcoders-lowl0` for reference.
- Path split: each cross-position edge is split exactly by re-running the frozen backward pass with attention, or with GDN, restricted to its diagonal:
  - **recurrent-only:** paths that cross positions only in GDN layers;
  - **attention-only:** paths that cross positions only in attention layers;
  - **mixed:** the remainder.

All numbers are means over prompts and come from [results/np](../results/np).

**Protocol: no prepended token.** circuit-tracer prepends `<|im_end|>`, which changes the answers. With no prefix, Qwen3.5 answers 42/42 prompts and Qwen3 36/42. With `<|im_end|>` the counts are 35 and 29; with `<|endoftext|>`, 22 and 31. We therefore trace the raw prompt. Position 0 is then the first content token: its MLP write is folded into a constant, and its embedding remains a node.

**1. The hybrid moves more of its computation across positions, mostly on recurrent paths.**
- Cross-position influence is 0.50 in Qwen3.5 against 0.39 in Qwen3: 11.7 points higher, paired over the 42 prompts (95% bootstrap interval 10.8 to 12.6). Qwen3 gives 0.39 with either set of transcoders, so this does not depend on the dictionary.
- In Qwen3.5, recurrent-only paths carry 0.39 of all edge influence, attention-only 0.07 and mixed 0.05: a 5.6× gap. Most of it reflects the 18:6 layer ratio. Per layer the gap is 1.9× (0.022 per GDN layer vs 0.012 per attention layer).

**2. In the attribution graphs, copying runs through attention heads and two-hop recall through the recurrent state.**
- The strongest induction heads are all attention heads (L11 H1 induction score 0.95, L15 H7 0.91).
- On induction prompts, attention carries more far (≥ 4 tokens) influence per layer than GDN: 0.0136 vs 0.0051 with sink edges excluded, and on all 3 induction prompts.
- On two-hop prompts it is the reverse: 0.203 recurrent-only against 0.036 attention-only, or 0.0113 vs 0.0060 per layer. GDN leads on all 4 two-hop prompts ([fig b](../figures/fig_b_distance_light.png)).
- In the Eiffel prompt, the edge from " Eiff", 22 tokens back, to the answer has weight 1.00, of which 0.73 is recurrent-only.
- **Sinks.** These figures exclude every edge sourced at positions 0–1. Many GDN heads put large weight there, as attention heads do on attention sinks. Removing those edges takes out 58% of far recurrent-only mass over all prompts (51% for attention), but only 29% on two-hop prompts.

**3. Long contexts: recurrent attribution fades with distance, attention does not.** We built 42 prompts of 100–370 tokens in three families. In each, a needle sentence comes early, 1, 3 or 6 paragraphs of filler follow, and a query at the end needs the needle: *retrieval* ("The secret word for today is W."), *two-hop* (a person's city, later that city's country) and *induction* (a nonsense code repeated at the end).
- 0.21 of all influence on the Qwen3.5 answer starts in the needle sentence; 0.33 in Qwen3 (matched transcoders).
- Intervals below are 95% bootstrap intervals over prompts.
- Of the needle's cross-position influence in Qwen3.5, 48% is on recurrent-only paths (0.077 of total), 22% attention-only (0.036) and 29% mixed. Per layer, attention carries more: 0.0059 vs 0.0043.
- As the needle–query distance grows from 81 to 286 tokens, the recurrent-only share falls from 0.089 to 0.067. The attention-only share stays at 0.036. Paired over the same 14 needles, the recurrent-only share drops by 2.1 points (interval 1.9 to 2.3) and the attention-only share by 0.0 (−0.3 to +0.3). This is what a decaying state that forgets, next to attention that does not, should look like ([fig f](../figures/fig_f_long_context_light.png)).

**4. Causal test: the real network needs attention for exact recall; the recurrent route is redundant.** Attribution describes the linearised replacement model, not what the real network depends on. So we cut routes in the real, unfrozen Qwen3.5 on all 57 long prompts the model answers ([experiments/route_ablation.py](../experiments/route_ablation.py)).
- **Method.** Every mixer of one type runs twice: once normally, and once with the needle positions removed as sources. For GDN that means zero q/k/v input and β = 0 at the needle, which also blocks the causal conv. For attention it means zero values at the needle. The two outputs are spliced by query position, so the needle is still processed in place but cannot leave through the cut route.

| Δ log p(answer), nats / answer still top-1 | cut recurrent | cut attention | cut both | control (filler span, both cut) |
|---|---|---|---|---|
| Retrieval (24) | −0.13 / 100% | −10.96 / 0% | −13.63 / 0% | +0.02 |
| Induction (15) | −0.02 / 100% | −10.41 / 0% | −11.30 / 0% | −0.00 |
| Two-hop (18) | −0.44 / 100% | −1.07 / 78% | −3.34 / 17% | +0.00 |

**Larger generated set (660 prompts per model).** Same three templates with 40 secret words, 30 person–city–country triples and 40 random nonsense codes, three gaps, two filler offsets ([experiments/route_ablation_large.py](../experiments/route_ablation_large.py)).

| Δ log p(answer), nats / answer still top-1 | cut recurrent | cut attention | cut both | control |
|---|---|---|---|---|
| 0.8B · Retrieval (240) | −0.13 / 95% | −10.29 / 0% | −12.89 / 0% | +0.02 |
| 0.8B · Induction (240) | −0.01 / 100% | −8.89 / 0% | −9.59 / 0% | −0.00 |
| 0.8B · Two-hop (180) | −0.37 / 98% | −0.99 / 83% | −2.85 / 24% | +0.04 |
| 2B · Retrieval (240) | −0.26 / 98% | −8.78 / 0% | −11.63 / 0% | +0.01 |
| 2B · Induction (240) | −0.02 / 100% | −8.79 / 0% | −9.31 / 0% | −0.00 |
| 2B · Two-hop (179) | −0.08 / 100% | −1.08 / 81% | −2.66 / 32% | +0.05 |

Over all 660 prompts on the 0.8B: cutting the recurrent route costs 0.15 nats (95% interval 0.13 to 0.17), cutting attention 7.24 (6.91 to 7.58).

**Which attention layers.** Δ log p when the needle is cut out of every attention layer except one. Values near zero mean that layer alone suffices.

| | all cut | L3 | L7 | L11 | L15 | L19 | L23 |
|---|---|---|---|---|---|---|---|
| 0.8B · Retrieval | −10.29 | −10.83 | −9.61 | −9.69 | −7.28 | **−4.13** | −8.73 |
| 0.8B · Induction | −8.89 | −8.78 | −8.49 | −8.47 | **−2.57** | −6.63 | −7.17 |
| 0.8B · Two-hop | −0.99 | −0.81 | −0.90 | −0.81 | −0.62 | **+0.19** | −1.27 |
| 2B · Retrieval | −8.78 | −8.30 | −7.64 | −7.33 | −5.29 | **−2.37** | −5.04 |
| 2B · Induction | −8.79 | −8.64 | −8.66 | −7.73 | **−2.99** | −5.58 | −6.87 |
| 2B · Two-hop | −1.08 | −0.87 | −0.81 | −0.57 | −0.51 | **+0.09** | −1.07 |

- Layer 15 does the copying and layer 19 the retrieval and two-hop recall, at both sizes.
- No single part is necessary on its own: the worst single GDN layer costs 0.13 nats, and the most important single head (L19 H1, retrieval) costs 0.74.

- On two-hop prompts the routes back each other up: either alone mostly suffices, and only cutting both breaks most answers.
- Recurrent paths carry about half of the needle's *attributed* influence, but the network does not *depend* on them while attention is available. They matter once attention is gone: cutting both routes costs 2.7 nats more than cutting attention alone on retrieval, and 2.3 nats more on two-hop.
- Attribution and necessity diverge whenever computation is redundant, and hybrids are a natural case of it. Read attribution graphs of hybrids as "where influence flows", not "what is required".

**5. Faithfulness: the hybrid's graphs are at least as faithful.** For each prompt we ablated, one at a time, the 200 features with the largest predicted total effect on the answer. That is 8,400 ablations per model. We then compared the measured change in the answer logit with the graph's prediction. Layers are banded by relative depth.

| Spearman (predicted, measured) | early | mid | late | pooled |
|---|---|---|---|---|
| Qwen3.5, real model | 0.13 | 0.22 | 0.56 | **0.32** |
| Qwen3 (matched), real model | 0.09 | 0.13 | 0.55 | 0.21 |
| Qwen3 (public), real model | 0.06 | 0.32 | 0.46 | 0.15 |
| Qwen3.5, frozen model | 0.56 | 0.69 | 0.92 | 0.67 |
| Qwen3 (matched), frozen model | 0.61 | 0.73 | 0.89 | 0.65 |
| Qwen3 (public), frozen model | 0.87 | 0.97 | 0.95 | 0.89 |

- Re-weighted to a common early/mid/late mix of ablated features, Qwen3.5 stays ahead: 0.29 vs 0.25 at Qwen3.5's mix, 0.24 vs 0.20 at Qwen3's.
- Frozen-model agreement is below 1 because full ablations push other features across their thresholds. This depends on the dictionary, not the architecture: it is 0.67 / 0.65 with our JumpReLU transcoders against 0.89 with the public ones.
- Early-layer effects are over-predicted by a median of 7.4× in the real Qwen3.5 model; the real model compensates for removed early features ([fig c](../figures/fig_c_faithfulness_light.png)).

**6. Scale: the findings hold on Qwen3.5-2B.** We repeated the whole pipeline on Qwen3.5-2B: same 18 GDN + 6 attention layout at twice the width, same prompts, same transcoder recipe and dictionary size.

| | Qwen3.5-0.8B | Qwen3.5-2B |
|---|---|---|
| Transcoder FVU / added CE loss (nats) | 0.230 / 0.610 | 0.301 / 0.795 |
| Replacement / completeness score | 0.72 / 0.93 | 0.60 / 0.91 |
| Influence that crosses positions | 0.50 | 0.44 |
| … recurrent-only / attention-only / mixed | 0.39 / 0.07 / 0.05 | 0.34 / 0.06 / 0.03 |
| Recurrent : attention, per layer | 1.9× | 1.8× |
| Two-hop, far influence per layer (GDN vs attention) | 0.0113 vs 0.0060 | 0.0098 vs 0.0053 |
| Induction, far influence per layer (GDN vs attention) | 0.0051 vs 0.0136 | 0.0046 vs 0.0130 |
| Faithfulness to real-model ablations, pooled Spearman | 0.32 | 0.28 |
| Long contexts: needle share of influence | 0.21 | 0.26 |
| … recurrent-only share, shortest → longest gap | 0.089 → 0.067 | 0.101 → 0.083 |
| … attention-only share, shortest → longest gap | 0.036 → 0.036 | 0.047 → 0.050 |
| Answer still top-1 after cutting recurrent / attention / both: retrieval | 100% / 0% / 0% | 100% / 0% / 0% |
| … induction | 100% / 0% / 0% | 100% / 0% / 0% |
| … two-hop | 100% / 78% / 17% | 100% / 67% / 17% |

- The causal result replicates: the 2B also needs attention for exact recall, and cutting the recurrent route costs 0.13 nats on average.
- Graph quality is lower on the 2B. The dictionary has the same 16k features per layer for a residual stream twice as wide, so reconstruction is worse; a larger dictionary is the natural fix.
- Before any cut, the 2B has the answer at top-1 on 98% of the long prompts (94% of two-hop).

**7. Features form readable circuits.** We took the 60 most influential features across 12 graphs and labelled them by hand from their top contexts in 381k held-out tokens and from the tokens they promote. 35 have a clear label, and 10 are dense last-layer features without one ([results/features](../results/features/qwen35_labels.json)). Examples:
- **Antonym, "big →":** a layer-3 *size* feature on "big" feeds a layer-18 feature that promotes "small" / "large".
- **Arithmetic, "6+7=1":** early "+" and "=" features lead to layer-21/22 *three* features that promote "3".
- **Two-hop:** layer-18 features promote *country names* or *language names*, depending on what the prompt asks for.

## Validation

| Check | Result | Source |
|---|---|---|
| Frozen Qwen3.5 forward vs HF forward (final logits) | 4.8e-7 relative | `results/validation/test_report.json` |
| Frozen GDN is linear: Jacobian at x equals Jacobian at x₀ | < 1e-12 relative (asserted) | `tests/test_frozen.py` |
| Same graphs as circuit-tracer on Qwen3-0.6B, 8 prompts, 34.4M edges | min Pearson 0.99999999999, max rel. L2 3.1e-6 | `test_report.json` |
| Completeness, 42 Qwen3.5 graphs (logit / feature rows) | ≤ 1.1e-6 / ≤ 3.8e-5 | `results/np/qwen35/summary.json` |
| Path backends: same-position edges identical | ≤ 1.0e-6 relative | `results/np/qwen35/summary.json` |
| ε-intervention vs predicted total effect (Qwen3.5, 20 features) | max rel. error 1.8e-6 | `test_report.json` |
| Test suite | all pass | `pytest tests` |


## Transcoders

All three models use per-layer transcoders with 16,384 features each. They are trained with BatchTopK (k = 48) plus an AuxK dead-feature loss, exported with JumpReLU thresholds, on 400M FineWeb-Edu tokens. The model card is [MODEL_CARD.md](../MODEL_CARD.md).

| Model | CE original | CE all layers spliced | ΔCE | FVU mean | L0 | dead | train time / peak VRAM |
|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B (24 layers) | 2.855 | 3.464 | 0.610 | 0.230 | 48 | 0 | 3.5 h / 25.4 GB |
| Qwen3-0.6B (28 layers) | 3.111 | 3.643 | 0.532 | 0.206 | 48 | 0 | 5.0 h / 29.2 GB |
| Qwen3.5-2B (24 layers) | 2.605 | 3.400 | 0.795 | 0.301 | 48 | 0 | 4.9 h / 35.9 GB |

