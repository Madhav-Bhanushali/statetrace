# Sink-excluded path split (Qwen3.5-0.8B)

**Question:** is the long-range Gated DeltaNet (GDN) influence real content retrieval, or attention-sink mass sourced at positions 0–1 (`<|im_end|>` and the first content token)?

**Method:** `experiments/sink_paths.py` drops every edge whose source node (token, error or feature) is at position 0 or 1, then renormalises over the remaining edge influence.
- The edges are the same as in the main analysis. Variant "all" reproduces `runs/qwen35` to within 3.6e-15.
- "Far" means a token distance of 4 or more.
- Per-layer values divide by 18 GDN layers and 6 attention layers. Mixed paths are not allocated to layers.
- All 42 prompts were run for both models; peak VRAM was 10.6 GB.

**Verdict:** for two-hop recall the finding survives, in total and per layer. For induction (copying), attention carries more per layer.

## Far cross-position mass (fraction of total edge influence)

| Prompts | Variant | GDN-only | Attn-only | Mixed | Per GDN layer | Per attn layer |
|---|---|---|---|---|---|---|
| two-hop (4) | all | 0.236 | 0.034 | 0.055 | 0.0131 | 0.0056 |
| two-hop (4) | no sink | 0.225 | 0.038 | 0.052 | 0.0125 | 0.0063 |
| induction (3) | all | 0.128 | 0.068 | 0.064 | 0.0071 | 0.0113 |
| induction (3) | no sink | 0.106 | 0.077 | 0.062 | 0.0059 | 0.0128 |
| induction + two-hop (7) | no sink | 0.174 | 0.055 | 0.056 | 0.0097 | 0.0091 |
| all 42 | all | 0.111 | 0.024 | 0.038 | 0.0062 | 0.0039 |
| all 42 | no sink | 0.085 | 0.024 | 0.033 | 0.0047 | 0.0040 |

## Share of far mass that starts at a sink

| Prompts | GDN-only | Attn-only | Mixed |
|---|---|---|---|
| two-hop | 0.211 | 0.081 | 0.220 |
| induction | 0.346 | 0.093 | 0.219 |
| all 42 | 0.559 | 0.439 | 0.533 |

## Notes
- **Two-hop.** GDN leads attention on all 4 prompts, by about 2× per layer. Per-prompt far GDN mass, all → no sink:
  - p29: 0.296 → 0.299
  - p30: 0.207 → 0.194
  - p31: 0.206 → 0.183
  - p32: 0.234 → 0.226

  The top-10 cross edges of p30 and p32 do start mostly at sinks (84–90%), but the long tail of content-sourced edges carries most of the far GDN mass.
- **Induction.** GDN has more far mass in total, but attention has about 2× more per layer, and no induction prompt favours GDN per layer. This is consistent with copying through the attention induction heads.
- **All prompts.** Sinks affect GDN more than attention. Without them, the per-layer far mass of the two mixer types is about equal.
- **Qwen3, mwhanna transcoders.** The sink-sourced share of cross-position mass is 0.287, against 0.310 for Qwen3.5. Different transcoders were used, so this comparison carries the confound described in the README.
