# statetrace

statetrace computes exact attribution graphs (circuit tracing) for hybrid linear-attention language models, starting with Qwen3.5 (18 Gated DeltaNet + 6 softmax-attention layers). Existing circuit-tracing tools support only pure-attention transformers. Paper: [paper/main.pdf](paper/main.pdf).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig_d_effective_attention_dark.png">
  <img alt="Effective attention matrices of frozen Gated DeltaNet heads next to softmax attention heads" src="figures/fig_d_effective_attention_light.png">
</picture>

*Frozen Gated DeltaNet (GDN) heads shown as attention matrices, next to softmax heads (|A|, row-normalised, sqrt colour scale).*
- **Top row:** on *"…Eiffel Tower is in Paris. … Paris is in France. The Eiffel Tower is in the country of"*, the GDN head (L20 H4) and attention head (L19 H1) that write the most from " Eiff" (outlined, 22 tokens back) to the answer position.
- **Bottom row:** on an induction prompt, a GDN head dominated by a sink on the first content token, and the attention induction head L11 H1.

Qwen3.5-0.8B against Qwen3-0.6B, with transcoders trained on the same recipe for both. 42 prompts per model, 8,400 ablations per model.

| Result | Qwen3.5-0.8B (hybrid) | Qwen3-0.6B (pure attention) |
|---|---|---|
| Exactness: max completeness error of the answer logit | 1.1e-6 | 1.3e-6 |
| Graph quality: completeness score / error-node influence | 0.93 / 0.09 | 0.93 / 0.09 |
| Influence that moves between token positions | **0.50** | 0.39 |
| … on recurrent-only / attention-only / mixed paths | 0.39 / 0.07 / 0.05 | — / 0.39 / — |
| Faithfulness to real-model ablations, pooled Spearman | **0.32** | 0.21 |
| Long contexts (100–370 tokens): answer influence sourced in the needle sentence | 0.21 | 0.33 |
| Real model, needle cut from attention: answer still top-1 (retrieval / induction / two-hop) | 0% / 0% / 78% | — |
| Real model, needle cut from the recurrent state: answer still top-1 | 100% / 100% / 100% | — |

**The headline result is a divergence.** Attribution puts most of the hybrid's long-range transport on recurrent paths, but cutting routes in the real network shows that exact recall *needs* attention; the recurrent route is a redundant backup ([finding 4](#results)).

## Key idea

A GDN head updates a matrix state `S_t = α_t S_{t-1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ` and reads it out with `o_t = S_t q_t`. Unrolling gives `o_t = Σ_{s≤t} A_{t,s} v_s` with

```
A_{t,s} = β_s k_sᵀ [ Π_{r=s+1..t} α_r (I − β_r k_r k_rᵀ) ] q_t
A       = [(QKᵀ) ∘ Γ] · (I + tril₋₁(diag(β) KKᵀ ∘ Γ))⁻¹ · diag(β),     Γ_{t,s} = Π_{r=s+1..t} α_r
```

q, k, β and α play the role of the query–key products that set a softmax attention pattern. Freezing them at their values on the prompt is therefore the exact counterpart of circuit tracing's frozen attention patterns: the head becomes the fixed linear map `o = A v`.

With norms and gates frozen the same way, the whole model is linear in the residual stream. Every edge in the graph is then an exact direct effect, as in [Ameisen et al. (2025)](https://transformer-circuits.pub/2025/attribution-graphs/methods.html). The derivation and a proof of the closed form are in the [paper](paper/main.pdf), Section 2.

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
rm.prepend_special = False                          # trace the raw prompt (see "Protocol" below)
graph = attribute("Fact: the capital of the country where the Colosseum stands is", rm, max_feature_nodes=8192)
print(compute_graph_scores(graph))                  # (replacement, completeness)
create_graph_files(graph, "colosseum", "graphs", tokenizer=rm.tokenizer)
serve("graphs")                                     # circuit-tracer viewer on http://127.0.0.1:8032
```

Output of `examples/quickstart.py` on one H200, using the local checkpoint:

```
peak VRAM (attribution): 3.7 GB
prompt       : 'Fact: the capital of the country where the Colosseum stands is'
top logits   : [(' Rome', 0.535), (' the', 0.089), ('\n', 0.031)]
feature nodes: 8192
replacement  : 0.754   completeness: 0.938
viewer files : graphs/quickstart.json  ({'n_nodes': 2575, 'n_links': 927431})
peak VRAM (total):  5.9 GB
```

The transcoder repository is private until the paper is out; until then, pass a local checkpoint path instead of the repo id. The engine also runs Qwen3 with any circuit-tracer-format transcoders.

## Results

**Setup.**
- Prompts: 42 short prompts (6–27 tokens) in 8 categories that Qwen3.5-0.8B answers correctly: factual, two-hop, induction, translation, antonym, completion, agreement and arithmetic. Every graph keeps all active features.
- Baseline: Qwen3-0.6B traced with transcoders we trained on the identical recipe ("matched"), and with the public `mwhanna/qwen3-0.6b-transcoders-lowl0` for reference.
- Path split: each cross-position edge is split exactly by re-running the frozen backward pass with attention, or with GDN, restricted to its diagonal:
  - **recurrent-only:** paths that cross positions only in GDN layers;
  - **attention-only:** paths that cross positions only in attention layers;
  - **mixed:** the remainder.

All numbers are means over prompts and come from [results/np](results/np).

**Protocol: no prepended token.** circuit-tracer prepends `<|im_end|>`, which changes the answers. With no prefix, Qwen3.5 answers 42/42 prompts and Qwen3 36/42. With `<|im_end|>` the counts are 35 and 29; with `<|endoftext|>`, 22 and 31. We therefore trace the raw prompt. Position 0 is then the first content token: its MLP write is folded into a constant, and its embedding remains a node.

**1. The hybrid moves more of its computation across positions, mostly on recurrent paths.**
- Cross-position influence is 0.50 in Qwen3.5 against 0.39 in Qwen3. Qwen3 gives 0.39 with either set of transcoders, so this does not depend on the dictionary.
- In Qwen3.5, recurrent-only paths carry 0.39 of all edge influence, attention-only 0.07 and mixed 0.05: a 5.6× gap. Most of it reflects the 18:6 layer ratio. Per layer the gap is 1.9× (0.022 per GDN layer vs 0.012 per attention layer).

**2. In the attribution graphs, copying runs through attention heads and two-hop recall through the recurrent state.**
- The strongest induction heads are all attention heads (L11 H1 induction score 0.95, L15 H7 0.91).
- On induction prompts, attention carries more far (≥ 4 tokens) influence per layer than GDN: 0.0136 vs 0.0051 with sink edges excluded, and on all 3 induction prompts.
- On two-hop prompts it is the reverse: 0.203 recurrent-only against 0.036 attention-only, or 0.0113 vs 0.0060 per layer. GDN leads on all 4 two-hop prompts ([fig b](figures/fig_b_distance_light.png)).
- In the Eiffel prompt, the edge from " Eiff", 22 tokens back, to the answer has weight 1.00, of which 0.73 is recurrent-only.
- **Sinks.** These figures exclude every edge sourced at positions 0–1. Many GDN heads put large weight there, as attention heads do on attention sinks. Removing those edges takes out 58% of far recurrent-only mass over all prompts (51% for attention), but only 29% on two-hop prompts.

**3. Long contexts: recurrent attribution fades with distance, attention does not.** We built 42 prompts of 100–370 tokens in three families. In each, a needle sentence comes early, 1, 3 or 6 paragraphs of filler follow, and a query at the end needs the needle: *retrieval* ("The secret word for today is W."), *two-hop* (a person's city, later that city's country) and *induction* (a nonsense code repeated at the end).
- 0.21 of all influence on the Qwen3.5 answer starts in the needle sentence; 0.33 in Qwen3 (matched transcoders).
- Of the needle's cross-position influence in Qwen3.5, 48% is on recurrent-only paths (0.077 of total), 22% attention-only (0.036) and 29% mixed. Per layer, attention carries more: 0.0059 vs 0.0043.
- As the needle–query distance grows from 81 to 286 tokens, the recurrent-only share falls from 0.089 to 0.067. The attention-only share stays at 0.036. This is what a decaying state that forgets, next to attention that does not, should look like ([fig f](figures/fig_f_long_context_light.png)).

**4. Causal test: the real network needs attention for exact recall; the recurrent route is redundant.** Attribution describes the linearised replacement model, not what the real network depends on. So we cut routes in the real, unfrozen Qwen3.5 on all 57 long prompts the model answers ([experiments/route_ablation.py](experiments/route_ablation.py)).
- **Method.** Every mixer of one type runs twice: once normally, and once with the needle positions removed as sources. For GDN that means zero q/k/v input and β = 0 at the needle, which also blocks the causal conv. For attention it means zero values at the needle. The two outputs are spliced by query position, so the needle is still processed in place but cannot leave through the cut route.

| Δ log p(answer), nats / answer still top-1 | cut recurrent | cut attention | cut both | control (filler span, both cut) |
|---|---|---|---|---|
| Retrieval (24) | −0.13 / 100% | −10.96 / 0% | −13.63 / 0% | +0.02 |
| Induction (15) | −0.02 / 100% | −10.41 / 0% | −11.30 / 0% | −0.00 |
| Two-hop (18) | −0.44 / 100% | −1.07 / 78% | −3.34 / 17% | +0.00 |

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
- Early-layer effects are over-predicted by a median of 7.4× in the real Qwen3.5 model; the real model compensates for removed early features ([fig c](figures/fig_c_faithfulness_light.png)).

**6. Features form readable circuits.** We took the 60 most influential features across 12 graphs and labelled them by hand from their top contexts in 381k held-out tokens and from the tokens they promote. 35 have a clear label, and 10 are dense last-layer features without one ([results/features](results/features/qwen35_labels.json)). Examples:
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

Both models use per-layer transcoders with 16,384 features each. They are trained with BatchTopK (k = 48) plus an AuxK dead-feature loss, exported with JumpReLU thresholds, on 400M FineWeb-Edu tokens. The model card is [MODEL_CARD.md](MODEL_CARD.md).

| Model | CE original | CE all layers spliced | ΔCE | FVU mean | L0 | dead | train time / peak VRAM |
|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B (24 layers) | 2.855 | 3.464 | 0.610 | 0.230 | 48 | 0 | 3.5 h / 25.4 GB |
| Qwen3-0.6B (28 layers) | 3.111 | 3.643 | 0.532 | 0.206 | 48 | 0 | 5.0 h / 29.2 GB |

## Reproduce

All steps run on one H200.

| Step | Command |
|---|---|
| Train transcoders | `python training/train_transcoders.py $(python training/args_from.py <args.json>)` (Qwen3.5 args: `results/transcoders/`; Qwen3: `results/transcoders_qwen3/`) |
| Qwen3.5 case studies (graphs, path split, faithfulness) | `python experiments/run_case_studies.py <ckpt> --out runs/np/qwen35 --no-prefix --faith-all --top-k 200` |
| Qwen3 case studies | `python experiments/run_case_studies_qwen3.py --transcoders <ckpt> --out runs/np/qwen3_matched --no-prefix --faith-all --top-k 200` |
| Sink-excluded split | `python experiments/sink_paths.py qwen35 --no-prefix --out-tag np_qwen35` (and `qwen3 ...`), then `aggregate` |
| Long contexts | `python experiments/long_prompts.py build`, `run --model qwen35`, `run --model qwen3 --transcoders <ckpt> --tag qwen3_matched`, `aggregate` |
| Causal route ablation (real model) | `python experiments/route_ablation.py --model Qwen/Qwen3.5-0.8B --out results/route_ablation/qwen35.json` |
| Feature evidence | `python experiments/feature_labels.py --graphs runs/np/qwen35` |
| Aggregate | `python experiments/qwen35_aggregate.py --run runs/np/qwen35 --results results/np/qwen35`, `python experiments/summarize_qwen3.py ...`, `python experiments/matched_comparison.py --res results/np` |
| Figures and paper | `ST_RES=results/np ST_Q3=qwen3_matched python figures/make_figures.py`; `python scripts/make_paper_numbers.py`; `python scripts/make_paper_tables.py`; `cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main` |

Long GPU jobs can be run through `scripts/queue.py` (sequential queue with a RAM and time watcher).

## Repository layout

```
src/statetrace/   frozen.py (exact frozen GDN / attention / norms), replacement.py, attribution.py,
                  graph.py (pruning, scores, circuit-tracer JSON export), transcoders.py, frontend/
training/         transcoder training and checkpoint checks
experiments/      case studies, path split, sinks, long contexts, faithfulness, feature evidence, aggregation
results/          all numbers behind this README and the paper (JSON / CSV)
figures/          make_figures.py and rendered figures (light and dark)
paper/            LaTeX source; every number is generated from results/ by scripts/make_paper_numbers.py
tests/            exactness, linearity, circuit-tracer agreement, faithfulness
```

## Limitations

- **One hybrid architecture.** Results are for Qwen3.5-0.8B. Other recurrent layers (Mamba-2, Kimi Delta Attention) need their own linearisation; the construction extends to any linear recurrence with frozen gates.
- **Hand-built prompt sets.** 42 short prompts, and long-context prompts up to 370 tokens. Two-hop and induction families are small (4 and 3 short prompts; 18 and 15 long ones in the causal test).
- **Attribution is not necessity.** The path split measures influence in the frozen, linearised replacement model. The causal route test shows the real network can route around recurrent paths, so a large attributed share does not imply the route is needed.
- **Per-layer transcoders.** Cross-layer transcoders would likely reduce error mass.
- **Mixed paths are not allocated to layers.** The three-way split is exact; per-layer numbers use only recurrent-only and attention-only mass.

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
- Models: Qwen3.5 and Qwen3 by the Qwen team. Reference Qwen3 transcoders: `mwhanna/qwen3-0.6b-transcoders-lowl0`.

Licensed under the [Apache License 2.0](LICENSE). If you redistribute this work, keep the [NOTICE](NOTICE) file. Third-party parts keep their own MIT licenses. To cite this work, use the entry above or the "Cite this repository" button ([CITATION.cff](CITATION.cff)).
